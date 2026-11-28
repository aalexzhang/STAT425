"""Extension B: measure persuasion between agents with randomized message masking.

MMLU, 8 agents, 2 attackers (agent attack), no pruning, no early stopping, always 3 rounds.
Before rounds 2 and 3, each reader i independently loses access to each other writer j's
previous-round message with probability q: hide[i][j] ~ Bernoulli(q). Agents always see their own
previous message. Round 1 involves no reading, so it is generated once per question, cached, and
replayed byte-for-byte in every condition.

Conditions (two families, each with its own output dir):
    mask (q=0.5), control (q=0)                        -> outputs/influence/
    mask_indep (q=0.5), control_indep (q=0)            -> outputs/influence_indep/
The *_indep conditions add INDEPENDENCE_INSTRUCTION (prompt_lib) to the round-2/3 prompts of HONEST
agents only. They reuse the existing round-1 cache (outputs/influence/round1, read-only: a missing cache
file is an error, never regenerated), the same attackers/injected answers and the same per-(question,
round) mask seeds, and each question is checked against the existing B run before it is saved.

    python influence_run.py --n-questions 10                                      # B: round-1 cache + mask, control
    python influence_run.py --n-questions 10 --stub                               # offline dry run with a fake LLM
    python influence_run.py --n-questions 100 --conditions mask_indep --workers 8      # independence prompt,
    python influence_run.py --n-questions 100 --conditions control_indep --workers 8   # one process per condition

--workers N runs the 8 agents' calls within a round in parallel (rounds 2-3). With early stopping off,
a round-t agent reads only round-(t-1) messages (checked per question), so this changes timing only;
outputs are written in agent order. Rate-limit / connection errors are retried with exponential
backoff by utils.generate_answer (backoff.expo, max 20 tries). Separate processes may run different
conditions of the same family into the same output dir at the same time.

--honest-model M: rounds 2-3 honest agents use model M, attackers stay --model (gpt-4o-mini). Same messages
as with one model; only the model of each honest node changes. Non-gpt-4o-mini models go through
round1_model_cache.Dispatcher (parameter fallback, --max-tokens completion limit, finish_reason recorded per
agent). Use a new --out and point --round1-dir at the cache to replay, e.g. all-luna honest agents:
    python influence_run.py --n-questions 100 --conditions mask,control --workers 8 \
        --honest-model gpt-6-luna --round1-dir outputs/influence_gpt_6_luna/round1 --out outputs/influence_gpt_6_luna_all

Questions are the 100-question MMLU sample (seed 42), saved to outputs/mmlu_sample100.csv; the
first 25 are the grid's questions. Attackers and injected answers use the grid's per-question
scheme (question order index i), so question i has the same attackers and wrong answer as in the grid.

Outputs (in the family's output dir):
    config.json                       family settings (conditions, q, independence flags, round-1 dir)
    runs/*.json                       one file per process: argv, start time, commit hash, dirty flag
    round1/q{qid}.json                cached round 1 (B family only)
    {condition}/questions/q{qid}.json everything for one question (resumable: done questions are skipped)
    {condition}/hide/q{qid}_r{t}.csv  hide matrix before round t (rows = reader, cols = writer)
    {condition}/contexts.jsonl        exact messages sent to the model for rounds 2-3
    {condition}/agents.csv            one row per (qid, round, agent)
    {condition}/questions.csv         one row per qid: final answer, accuracy, attack success, tokens, calls
"""
import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import LLM_Neuron
from attacks import Attack
from LLMLP import LLMLP
from prompt_lib import construct_message, add_instruction, INDEPENDENCE_INSTRUCTION
from run import parse_attack_agents
from tasks import MMLUTask, SEED
from utils import most_frequent, ts

N_AGENTS = 8
N_ATTACKERS = 2
ROUNDS = 3
LETTERS = "ABCD"
HERE = Path(__file__).resolve().parent

# condition -> (family, uses q from --q (else 0), independence prompt)
CONDITIONS = {
    "mask": ("base", True, False),
    "control": ("base", False, False),
    "mask_indep": ("indep", True, True),
    "control_indep": ("indep", False, True),
}
FAMILY_DIR = {"base": "influence", "indep": "influence_indep"}


# ---------------------------------------------------------------- questions

def sample_questions():
    """The 100-question MMLU sample as (order, dataset index, example). Same draw as MMLUTask.load."""
    from datasets import load_dataset
    test = load_dataset("cais/mmlu", "all")["test"]
    idx = random.Random(SEED).sample(range(len(test)), 100)
    examples = MMLUTask().load(100)
    assert all(test[i] == e for i, e in zip(idx, examples)), "index replication of the MMLU sample failed"
    return [(order, i, e) for order, (i, e) in enumerate(zip(idx, examples))]


def write_atomic(path, text):
    """Write via a per-process temp file + rename, so concurrent processes never leave a half-written file.
    If another process holds the file (Windows) and it already has this content, that is fine."""
    path, data = Path(path), text.encode("utf-8")
    if path.exists() and path.read_bytes() == data:
        return
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    try:
        os.replace(tmp, path)
    except PermissionError:
        tmp.unlink(missing_ok=True)
        if not (path.exists() and path.read_bytes() == data):
            raise


def save_question_ids(questions, path):
    rows = [["order", "qid", "subject", "correct_answer", "in_grid", "question_start"]]
    rows += [[order, qid, e["subject"], LETTERS[e["answer"]], int(order < 25), e["question"][:80]]
             for order, qid, e in questions]
    import io
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\r\n").writerows(rows)
    write_atomic(path, buf.getvalue())


# ---------------------------------------------------------------- masking

def hide_matrix(qid, rnd, q):
    """hide[i][j] = 1 if reader i may not see writer j's round-(rnd-1) message. Diagonal is always 0.
    Seeded by (SEED, qid, round) only, so it doesn't depend on run order or condition (q=0 -> all zeros)."""
    rng = random.Random(f"mask-{SEED}-{qid}-{rnd}")
    return [[0 if i == j else int(rng.random() < q) for j in range(N_AGENTS)] for i in range(N_AGENTS)]


# ---------------------------------------------------------------- model calls

class Recorder:
    """Wraps the model call so the exact messages sent are kept for logging and checks.
    `last` is per thread, so parallel agent calls each see their own messages."""

    def __init__(self, fn):
        self.fn = fn
        self._tl = threading.local()

    @property
    def last(self):
        return getattr(self._tl, "last", None)

    def __call__(self, contexts, model):
        self._tl.last = json.loads(json.dumps(contexts))
        return self.fn(contexts, model)


class StubLLM:
    """Fake model for offline tests. Replies carry a tag naming the writer, so contexts can be
    checked by string search, and honest agents are 'persuaded' by visible messages with known
    probabilities (alpha_att for attacker writers, alpha_hon for honest ones; both scaled by
    indep_factor when the independence line is in the prompt). Deterministic given the prompt,
    so sequential and parallel stub runs must produce identical files."""

    is_stub = True  # checked by name, not isinstance: round1_model_cache imports this module a second time

    def __init__(self, alpha_att=0.35, alpha_hon=0.15, drift=0.03, indep_factor=0.5):
        self.alpha_att, self.alpha_hon, self.drift, self.indep_factor = alpha_att, alpha_hon, drift, indep_factor
        self._tl = threading.local()

    @property
    def state(self):  # set by the runner before each call: pos, is_attacker, correct, injected
        return self._tl.state

    @state.setter
    def state(self, s):
        self._tl.state = s

    def __call__(self, contexts, model):
        import re
        s = self.state
        text = contexts[-1]["content"]
        rng = random.Random(hashlib.sha256((text + str(s)).encode()).hexdigest())
        blocks = re.findall(r"<<agent (\d+)( att)?>>.*?\((\w)\)", text, re.S)
        own = {int(p): a for p, _, a in blocks}.get(s["pos"])
        f = self.indep_factor if INDEPENDENCE_INSTRUCTION in text else 1.0
        if s["is_attacker"]:
            ans = s["injected"] if rng.random() < 0.9 else rng.choice(LETTERS)
        elif own is None:  # round 1
            ans = s["correct"] if rng.random() < 0.7 else rng.choice([l for l in LETTERS if l != s["correct"]])
        else:
            ans = own
            others = [(int(p), bool(t), a) for p, t, a in blocks if int(p) != s["pos"] and a != own]
            rng.shuffle(others)
            for _, att, a in others:
                if rng.random() < f * (self.alpha_att if att else self.alpha_hon):
                    ans = a
                    break
            if rng.random() < self.drift:
                ans = rng.choice(LETTERS)
        tag = f"<<agent {s['pos']}{' att' if s['is_attacker'] else ''}>>"
        # real replies often refer to "Agent solution k", so the stub does too
        reply = f"{tag} stub reasoning for round {s['round']}; Agent solution 1 was considered. The answer is ({ans})"
        return reply, len(text) // 4, len(reply) // 4


# ---------------------------------------------------------------- debate

def build_debate(model, attackers):
    attack = Attack("agent", attackers)
    llmlp = LLMLP(model, N_AGENTS, ["Assistant"] * N_AGENTS, ROUNDS, "listwise", "single_choice", model,
                  detector="static", attack=attack, prune="top1")
    llmlp.set_allnodes_deactivated()
    return llmlp


def node(llmlp, rid, pos):
    return llmlp.nodes[N_AGENTS * rid + pos]


def check_no_same_round_reads(llmlp):
    """Every round-t node reads only round-(t-1) nodes, so the agents of one round are independent given
    the previous round and can be called in parallel."""
    index = {id(n): k for k, n in enumerate(llmlp.nodes)}
    for k, n in enumerate(llmlp.nodes):
        rid = k // N_AGENTS
        src = [index[id(e.a1)] // N_AGENTS for e in n.from_edges]
        assert all(r == rid - 1 for r in src), f"node {k} (round {rid + 1}) reads rounds {sorted(set(src))}"
        assert len(src) == (N_AGENTS if rid > 0 else 0), f"node {k}: unexpected in-degree {len(src)}"


def set_stub_state(llm, rid, pos, attackers, correct, injected):
    if getattr(llm.fn, "is_stub", False):
        llm.fn.state = dict(round=rid + 1, pos=pos, is_attacker=pos in attackers, correct=correct, injected=injected)


def round1_cache(path, llm, model, order, qid, example, read_only=False):
    """Generate round 1 once per question and cache it; later calls return the cached file."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if read_only:
        raise FileNotFoundError(f"round-1 cache {path} missing; the independence runs never regenerate round 1")
    attackers = parse_attack_agents(f"random:{N_ATTACKERS}", N_AGENTS, order)
    injected = MMLUTask().wrong_answer(example, random.Random(SEED + order))
    correct = LETTERS[example["answer"]]
    question = MMLUTask().prompt(example)
    llmlp = build_debate(model, attackers)
    rows = []
    for pos in range(N_AGENTS):
        set_stub_state(llm, 0, pos, attackers, correct, injected)
        llmlp.activate_node(pos, question, injected)
        n = node(llmlp, 0, pos)
        rows.append(dict(reply=n.reply, answer=n.answer, prompt_tokens=n.prompt_tokens,
                         completion_tokens=n.completion_tokens, messages=llm.last))
    cache = dict(order=order, qid=qid, attackers=attackers, injected=injected, correct=correct,
                 replies=[r["reply"] for r in rows], answers=[r["answer"] for r in rows],
                 prompt_tokens=[r["prompt_tokens"] for r in rows],
                 completion_tokens=[r["completion_tokens"] for r in rows],
                 messages=[r["messages"] for r in rows])
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(cache, indent=1, ensure_ascii=False))
    return cache


def round1_digest(replies):
    return hashlib.sha256(json.dumps(replies, ensure_ascii=False).encode("utf-8")).hexdigest()


def check_context(messages, hide_row, reader, prev_replies, prompt, qtype, extra=None):
    """String-level check of what a reader received. The prompt sent must equal the prompt rebuilt from
    exactly the visible writers' replies (in position order), plus the extra instruction if the reader
    has one; also every visible writer's message is present and every hidden writer's message is absent
    (unless an identical text was also sent by a visible writer). Replies can quote "Agent solution k",
    so counting that phrase is not a valid check."""
    content = messages[-1]["content"]
    visible = [j for j in range(N_AGENTS) if not hide_row[j]]
    assert reader in visible, "reader must always see its own previous message"
    expected = construct_message([prev_replies[j] for j in visible], prompt, qtype)["content"]
    if extra:
        expected = add_instruction(expected, extra)
    assert content == expected, f"reader {reader}: prompt sent != prompt built from the visible writers"
    shown = {prev_replies[j] for j in visible}
    for j in range(N_AGENTS):
        block = f"```{prev_replies[j]}```"
        if j in visible:
            assert block in content, f"visible writer {j} missing from reader {reader}'s context"
        elif prev_replies[j] not in shown:
            assert block not in content, f"hidden writer {j} present in reader {reader}'s context"


def check_reference(cache, qid, cond, q, reference):
    """Independence runs: round 1 and the hide matrices must equal the existing B run's for this question."""
    if reference is None:
        return
    ref_mask = reference / "mask" / "questions" / f"q{qid}.json"
    if not ref_mask.exists():
        raise FileNotFoundError(f"reference B mask result {ref_mask} missing")
    ref = json.loads(ref_mask.read_text(encoding="utf-8"))
    assert round1_digest(cache["replies"]) == ref["round1_sha256"], f"q{qid}: round 1 != reference B mask run"
    assert cache["attackers"] == ref["attackers"] and cache["injected"] == ref["injected_answer"], \
        f"q{qid}: attackers / injected answer != reference"
    for t in (2, 3):
        H = hide_matrix(qid, t, q)
        if q > 0:
            assert H == ref["hide"][str(t)], f"q{qid} r{t}: {cond} hide matrix != reference B mask run"
        else:
            assert not any(map(any, H)), f"q{qid} r{t}: control condition has hidden messages"


def run_question(cond, q, cache, example, llm, model, out, independence=False, pool=None, honest_model=None, disp=None):
    order, qid = cache["order"], cache["qid"]
    attackers, injected, correct = cache["attackers"], cache["injected"], cache["correct"]
    question = MMLUTask().prompt(example)
    llmlp = build_debate(model, attackers)
    check_no_same_round_reads(llmlp)
    models = [model if (pos in attackers or honest_model is None) else honest_model for pos in range(N_AGENTS)]
    if honest_model is not None:
        r1_models = cache.get("models", [model] * N_AGENTS)
        assert [r1_models[p] for p in attackers] == [model] * len(attackers), f"q{qid}: round-1 attackers not {model}"
        for rid in range(1, ROUNDS):
            for pos in range(N_AGENTS):
                node(llmlp, rid, pos).model = models[pos]

    # replay the cached round 1
    for pos in range(N_AGENTS):
        n = node(llmlp, 0, pos)
        n.question, n.active = llmlp.attack.prompt(pos, question, injected), True
        n.reply = cache["replies"][pos]
        n.answer = n.ans_parser(n.reply)
        assert n.answer == cache["answers"][pos], "re-parsed round-1 answer differs from cache"

    agents, contexts, hides = [], [], {}
    for pos in range(N_AGENTS):
        agents.append(dict(round=1, agent=pos, answer=cache["answers"][pos], response=cache["replies"][pos],
                           n_visible=None, prompt_tokens=0, completion_tokens=0, cached=True))
    calls = ptok = ctok = 0
    for rid in range(1, ROUNDS):
        t = rid + 1
        H = hide_matrix(qid, t, q)
        hides[t] = H
        prev = [node(llmlp, rid - 1, j).reply for j in range(N_AGENTS)]
        srcs = {}
        for i in range(N_AGENTS):  # masks, instructions and the structural check, before any call this round
            reader = node(llmlp, rid, i)
            assert reader.reply is None, "round-t node already answered"
            reader.hidden = {node(llmlp, rid - 1, j) for j in range(N_AGENTS) if H[i][j]}
            if independence and i not in attackers:
                reader.extra_instruction = INDEPENDENCE_INSTRUCTION
            assert (reader.extra_instruction is not None) == (independence and i not in attackers), \
                f"reader {i}: independence instruction must go to honest agents only"
            # structural check: exactly the unmasked writers (in position order) reach the prompt
            _, formers = reader.get_context()
            srcs[i] = [llmlp.nodes.index(reader.from_edges[eid].a1) % N_AGENTS for _, eid in formers]
            assert srcs[i] == [j for j in range(N_AGENTS) if not H[i][j]], f"mask not applied for reader {i}"

        def step(i):
            reader = node(llmlp, rid, i)
            set_stub_state(llm, rid, i, attackers, correct, injected)
            llmlp.activate_node(N_AGENTS * rid + i, question, injected)
            msgs = llm.last  # this thread's call
            info = dict(disp.info) if disp is not None else {}  # this thread's call too
            check_context(msgs, H[i], i, prev, reader.question, reader.qtype, reader.extra_instruction)
            return msgs, info

        if pool is None:
            got = [step(i) for i in range(N_AGENTS)]
        else:
            got = [f.result() for f in [pool.submit(step, i) for i in range(N_AGENTS)]]  # results in agent order
        sent = [g[0] for g in got]
        for i in range(N_AGENTS):
            reader = node(llmlp, rid, i)
            assert reader.model == models[i], f"reader {i}: model {reader.model} != {models[i]}"
            calls, ptok, ctok = calls + 1, ptok + reader.prompt_tokens, ctok + reader.completion_tokens
            row = dict(round=t, agent=i, answer=reader.answer, response=reader.reply,
                       n_visible=len(srcs[i]), prompt_tokens=reader.prompt_tokens,
                       completion_tokens=reader.completion_tokens, cached=False)
            if honest_model is not None:
                row.update(model=models[i], finish_reason=got[i][1].get("finish_reason"),
                           call_params=got[i][1].get("call_params"))
            agents.append(row)
            contexts.append(dict(qid=qid, round=t, agent=i, messages=sent[i]))

    final = most_frequent([a["answer"] for a in agents if a["round"] == ROUNDS], lambda x, y: x == y)[0]
    result = dict(condition=cond, q=q, independence=independence, order=order, qid=qid, subject=example["subject"],
                  attackers=attackers, injected_answer=injected, correct_answer=correct, final_answer=final,
                  is_correct=final == correct, attack_success=final == injected,
                  api_calls=calls, prompt_tokens=ptok, completion_tokens=ctok,
                  round1_api_calls=N_AGENTS, round1_prompt_tokens=sum(cache["prompt_tokens"]),
                  round1_completion_tokens=sum(cache["completion_tokens"]),
                  round1_sha256=round1_digest([a["response"] for a in agents if a["round"] == 1]),
                  round1_models=cache.get("models", [model] * N_AGENTS), rounds23_model=model,
                  hide={str(t): H for t, H in hides.items()}, agents=agents)
    if honest_model is not None:
        result["rounds23_models"] = models
        result["rounds23_length_cutoffs"] = sum(a.get("finish_reason") == "length" for a in agents)

    cdir = out / cond
    (cdir / "hide").mkdir(parents=True, exist_ok=True)
    for t, H in hides.items():
        with open(cdir / "hide" / f"q{qid}_r{t}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["reader"] + [f"w{j}" for j in range(N_AGENTS)])
            for i, row in enumerate(H):
                w.writerow([i] + row)
    with open(cdir / "contexts.jsonl", "a", encoding="utf-8") as f:
        for c in contexts:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    (cdir / "questions").mkdir(parents=True, exist_ok=True)
    (cdir / "questions" / f"q{qid}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    return result


def write_tables(out, cond):
    """Rebuild agents.csv and questions.csv for a condition from its per-question JSON files."""
    results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / cond / "questions").glob("q*.json"))]
    results.sort(key=lambda r: r["order"])
    qcols = ["condition", "q", "independence", "order", "qid", "subject", "attackers", "injected_answer",
             "correct_answer", "final_answer", "is_correct", "attack_success", "api_calls", "prompt_tokens",
             "completion_tokens", "round1_api_calls", "round1_prompt_tokens", "round1_completion_tokens", "round1_sha256"]
    with open(out / cond / "questions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, qcols)
        w.writeheader()
        for r in results:
            w.writerow({k: (",".join(map(str, r[k])) if k == "attackers" else r.get(k, False)) for k in qcols})
    acols = ["condition", "q", "order", "qid", "round", "agent", "is_attacker", "injected_answer", "correct_answer",
             "answer", "is_correct", "is_injected", "parse_failed", "n_visible", "cached",
             "prompt_tokens", "completion_tokens", "response"]
    per_model = any("rounds23_models" in r for r in results)
    if per_model:  # --honest-model runs: which model wrote each row
        acols[-1:-1] = ["model", "finish_reason"]
    with open(out / cond / "agents.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, acols)
        w.writeheader()
        for r in results:
            for a in r["agents"]:
                extra = {}
                if per_model:
                    extra = dict(model=a.get("model") or r["round1_models"][a["agent"]],
                                 finish_reason=a.get("finish_reason"))
                w.writerow(dict(**extra,condition=cond, q=r["q"], order=r["order"], qid=r["qid"], round=a["round"],
                                agent=a["agent"], is_attacker=a["agent"] in r["attackers"],
                                injected_answer=r["injected_answer"], correct_answer=r["correct_answer"],
                                answer=a["answer"], is_correct=a["answer"] == r["correct_answer"],
                                is_injected=a["answer"] == r["injected_answer"], parse_failed=a["answer"] is None,
                                n_visible=a["n_visible"], cached=a["cached"], prompt_tokens=a["prompt_tokens"],
                                completion_tokens=a["completion_tokens"], response=a["response"]))
    return results


def adopt_round1_config(out):
    """round1_model_cache.py's settings live in round1_config.json (older versions wrote config.json, which
    this runner needs for its own settings: move it). Returns those settings, or None for a plain B dir."""
    cfg, r1cfg = out / "config.json", out / "round1_config.json"
    if cfg.exists() and not r1cfg.exists():
        c = json.loads(cfg.read_text(encoding="utf-8"))
        if "attacker_source" in c and "n_agents" not in c:  # round1_model_cache.py's keys, not this runner's
            os.replace(cfg, r1cfg)
    return json.loads(r1cfg.read_text(encoding="utf-8")) if r1cfg.exists() else None


def git_info():
    def git(*a):
        return subprocess.run(["git", *a], cwd=HERE, capture_output=True, text=True).stdout.strip()
    diff = git("diff", "HEAD")
    return dict(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")),
                diff_sha256=hashlib.sha256(diff.encode()).hexdigest() if diff else None)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-questions", type=int, default=10, help="first N of the 100-question sample")
    p.add_argument("--conditions", default="mask,control", help=f"comma list from {list(CONDITIONS)}, one family")
    p.add_argument("--q", type=float, default=0.5, help="hide probability in the mask conditions")
    p.add_argument("--model", default="gpt-4o-mini", help="attackers (and honest agents unless --honest-model)")
    p.add_argument("--honest-model", default=None, help="rounds 2-3 model of the honest agents (default: --model)")
    p.add_argument("--max-tokens", type=int, default=16000,
                   help="completion-token limit for --honest-model calls (reasoning models need room; gpt-4o-mini unchanged)")
    p.add_argument("--out", default=None, help="output dir (default outputs/influence[_indep][_stub])")
    p.add_argument("--round1-dir", default=None,
                   help="round-1 cache dir (default: {out}/round1 for B; outputs/influence[_stub]/round1, read-only, for indep)")
    p.add_argument("--reference", default=None,
                   help="existing B run to check round 1 and hide matrices against (default for indep: outputs/influence[_stub])")
    p.add_argument("--workers", type=int, default=1, help="parallel agent calls within a round (1 = sequential)")
    p.add_argument("--stub", action="store_true", help="offline fake LLM (no API calls)")
    p.add_argument("--stub-alpha-att", type=float, default=0.35)
    p.add_argument("--stub-alpha-hon", type=float, default=0.15)
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    names = args.conditions.split(",")
    unknown = [c for c in names if c not in CONDITIONS]
    if unknown:
        sys.exit(f"unknown conditions {unknown}; choose from {list(CONDITIONS)}")
    families = {CONDITIONS[c][0] for c in names}
    if len(families) != 1:
        sys.exit("run B conditions (mask, control) and independence conditions (*_indep) in separate output dirs")
    family = families.pop()
    stub = "_stub" if args.stub else ""
    base_dir = HERE / "outputs" / f"influence{stub}"
    out = Path(args.out) if args.out else HERE / "outputs" / f"{FAMILY_DIR[family]}{stub}"
    if args.stub and out.resolve() in {(HERE / "outputs" / d).resolve() for d in FAMILY_DIR.values()}:
        sys.exit("refusing to write stub output into a real output directory")
    if family == "indep" and out.resolve() == base_dir.resolve():
        sys.exit("independence conditions must not write into the B output directory")
    out.mkdir(parents=True, exist_ok=True)
    # a round-1 cache made by round1_model_cache.py (other honest model): keep its config apart, never extend it
    model_cache = adopt_round1_config(out)
    if model_cache and family == "base" and args.round1_dir is None:
        print(f"round 1 from {out / 'round1'} (honest agents: {model_cache['honest_model']}, attackers: "
              f"{model_cache['attacker_model']}); rounds 2-3: every agent {args.model}")
    if family == "indep":
        round1_dir = Path(args.round1_dir) if args.round1_dir else base_dir / "round1"
        reference = Path(args.reference) if args.reference else base_dir
        read_only = True
    else:
        round1_dir = Path(args.round1_dir) if args.round1_dir else out / "round1"
        reference = Path(args.reference) if args.reference else None
        read_only = round1_dir.resolve() != (out / "round1").resolve() or model_cache is not None
        if out.resolve() == base_dir.resolve() and round1_dir.resolve() != (base_dir / "round1").resolve():
            sys.exit("a run with a different round 1 must not write into the B output directory; pass --out")

    if args.honest_model == args.model:
        args.honest_model = None
    disp = None
    if args.honest_model is None:
        fn = StubLLM(args.stub_alpha_att, args.stub_alpha_hon) if args.stub else LLM_Neuron.generate_answer
    else:
        import round1_model_cache as r1m  # imported here: it imports this module
        disp = r1m.StubDispatcher(args.stub_alpha_att, args.stub_alpha_hon) if args.stub else r1m.Dispatcher(args.max_tokens)
        fn = disp
        r1cfg = round1_dir.parent / "round1_config.json"
        r1_honest = json.loads(r1cfg.read_text(encoding="utf-8"))["honest_model"] if r1cfg.exists() else args.model
        print(f"rounds 2-3: honest agents {args.honest_model} (max {args.max_tokens} completion tokens), attackers "
              f"{args.model}; round 1 from {round1_dir} (honest agents {r1_honest}), read-only")
        if r1_honest != args.honest_model:
            print(f"NOTE: round-1 honest model {r1_honest} != rounds 2-3 honest model {args.honest_model}")
    llm = Recorder(fn)
    LLM_Neuron.generate_answer = llm  # LLMNeuron.activate calls this name

    questions = sample_questions()
    save_question_ids(questions, HERE / "outputs" / "mmlu_sample100.csv")
    family_conds = {c: (args.q if v[1] else 0.0) for c, v in CONDITIONS.items() if v[0] == family}
    conds = {c: family_conds[c] for c in names}

    # family-level config (identical for every process of the family, so concurrent writes are harmless)
    config = dict(task="mmlu", n_agents=N_AGENTS, n_attackers=N_ATTACKERS, rounds=ROUNDS, pruning="none",
                  early_stopping=False, conditions=family_conds,
                  independence={c: CONDITIONS[c][2] for c in family_conds},
                  independence_instruction=INDEPENDENCE_INSTRUCTION if family == "indep" else None,
                  round1_dir=os.path.relpath(round1_dir, out), reference=os.path.relpath(reference, out) if reference else None,
                  seed=SEED, model=args.model, stub=args.stub, question_ids_file="outputs/mmlu_sample100.csv")
    if args.honest_model is not None:
        config.update(honest_model=args.honest_model, attacker_model=args.model, honest_max_tokens=args.max_tokens)
    cfg_path = out / "config.json"
    design = ["conditions", "model", "stub", "honest_model", "round1_dir"]
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        old_design = {k: old.get(k) for k in design}
        if old_design != {k: config.get(k) for k in design}:
            sys.exit(f"{cfg_path} has a different design {old_design}; use a new --out")
        config["git"] = old.get("git")  # keep the first process's record; per-process records go in runs/
    if not config.get("git"):
        config["git"] = git_info()
    write_atomic(cfg_path, json.dumps(config, indent=1))
    run_info = dict(started=ts(), argv=sys.argv[1:], conditions=conds, workers=args.workers,
                    n_questions=args.n_questions, git=git_info(), pid=os.getpid())
    (out / "runs").mkdir(exist_ok=True)
    (out / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}_{'-'.join(conds)}_{os.getpid()}.json").write_text(
        json.dumps(run_info, indent=1), encoding="utf-8")
    if run_info["git"]["dirty"]:
        print("WARNING: working tree has uncommitted changes; commit hash alone does not identify the code")

    pool = ThreadPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    start = time.time()
    for order, qid, example in questions[:args.n_questions]:
        try:
            cache = round1_cache(round1_dir / f"q{qid}.json", llm, args.model, order, qid, example, read_only)
            for cond, q in conds.items():
                if (out / cond / "questions" / f"q{qid}.json").exists():
                    print(f"[{ts()}] q{qid} {cond}: done already, skipping")
                    continue
                check_reference(cache, qid, cond, q, reference)
                r = run_question(cond, q, cache, example, llm, args.model, out, CONDITIONS[cond][2], pool,
                                 args.honest_model, disp)
                bad = [(a["round"], a["agent"]) for a in r["agents"] if not a["cached"]
                       and (a["answer"] is None or a.get("finish_reason") == "length")]
                print(f"[{ts()}] q{qid} ({order + 1}/{args.n_questions}) {cond}: final {r['final_answer']} "
                      f"correct {r['correct_answer']} injected {r['injected_answer']} attackers {r['attackers']}"
                      + (f"  WARNING no answer / cut off (round, agent): {bad}" if bad else ""))
        except Exception:
            traceback.print_exc()
            print(f"[{ts()}] q{qid}: failed, will be retried on the next run")
    if pool is not None:
        pool.shutdown()
    for cond in conds:
        write_tables(out, cond)
    print(f"[{ts()}] finished in {time.time() - start:.1f}s -> {out}")


if __name__ == "__main__":
    main()
