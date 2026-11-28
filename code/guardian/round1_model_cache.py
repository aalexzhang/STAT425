"""Round-1 cache for Extension B with a different model for the HONEST agents.

Same 100 MMLU questions, same attacker positions, injected answers and attack prompts as the existing
cache (outputs/influence/round1, gpt-4o-mini everywhere). Honest agents answer with --honest-model;
attackers stay gpt-4o-mini.

    python round1_model_cache.py --honest-model MODEL_ID --n-questions 2      # smoke test
    python round1_model_cache.py --honest-model MODEL_ID                      # all 100 (resumable)
    python round1_model_cache.py --honest-model MODEL_ID --regenerate-attackers
    python round1_model_cache.py --honest-model stub-model --stub --out DIR   # offline dry run

Attackers' round-1 replies: by default REUSED byte-for-byte from the existing gpt-4o-mini cache (same model,
same prompt, so a fresh draw would only add sampling noise; this way the honest model is the only change).
--regenerate-attackers samples them again with gpt-4o-mini instead.

Checks, per question, before it is saved (the run stops on any failure):
- question order, dataset index and correct answer equal outputs/mmlu_sample100.csv and the base cache;
- attackers == parse_attack_agents("random:2", 8, order) == base cache; injected answer == base cache;
- every agent's round-1 messages (system + user prompt) are identical to the base cache's: same question
  text, same honest/adversarial prompt; only the model differs;
- reused attacker replies are byte-identical to the base cache.

Model calls: gpt-4o-mini goes through utils.generate_answer exactly as before. Any other model is called
with the same messages, temperature and token limit; if the API rejects a parameter (newer models may
want max_completion_tokens or no temperature), the next variant is tried and the one used is recorded.
Rate-limit / connection errors are retried with exponential backoff (max 20 tries).

Rounds 2-3 on top of this cache (original B settings, every agent gpt-4o-mini):
    python influence_run.py --n-questions 100 --conditions mask,control --workers 8 --out outputs/influence_{model}

Output (default outputs/influence_{model}/):
    round1_config.json honest/attacker models, attacker source, base cache, call parameters used
    round1/q{qid}.json same schema as the base cache, plus models, finish_reasons, call_params,
                       attacker_source, base_round1_sha256
"""
import argparse
import csv
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import backoff
from openai import (APIConnectionError, APITimeoutError, BadRequestError, InternalServerError,
                    RateLimitError)

import LLM_Neuron
import influence_run as ir
from prompt_lib import MAX_TOKENS, TEMPERATURE
from run import parse_attack_agents
from tasks import MMLUTask, SEED
from utils import generate_answer, get_client, ts

BASE_MODEL = "gpt-4o-mini"


# ---------------------------------------------------------------- model calls

@backoff.on_exception(backoff.expo, (RateLimitError, InternalServerError, APIConnectionError, APITimeoutError),
                      max_tries=20)
def _create(**kw):
    return get_client().chat.completions.create(**kw)


class Dispatcher:
    """gpt-4o-mini -> utils.generate_answer (unchanged); other models -> same request, with a parameter
    fallback. Keeps the last call's finish_reason and parameters per thread."""

    VARIANTS = [
        ("temperature+max_tokens", lambda m: dict(temperature=TEMPERATURE, max_tokens=m)),
        ("temperature+max_completion_tokens", lambda m: dict(temperature=TEMPERATURE, max_completion_tokens=m)),
        ("max_completion_tokens (no temperature)", lambda m: dict(max_completion_tokens=m)),
    ]

    def __init__(self, max_tokens):
        self.max_tokens = max_tokens
        self.variant = {}  # model -> index of the variant that worked
        self.lock = threading.Lock()
        self._tl = threading.local()

    @property
    def info(self):
        return getattr(self._tl, "info", {})

    def __call__(self, contexts, model):
        if model == BASE_MODEL:
            self._tl.info = dict(finish_reason=None, call_params="utils.generate_answer")
            return generate_answer(contexts, model)
        start = self.variant.get(model, 0)
        for k in range(start, len(self.VARIANTS)):
            name, params = self.VARIANTS[k]
            try:
                c = _create(model=model, messages=contexts, n=1, **params(self.max_tokens))
            except BadRequestError as e:
                msg = str(e).lower()
                if k + 1 < len(self.VARIANTS) and ("unsupported" in msg or "not supported" in msg
                                                   or "max_tokens" in msg or "temperature" in msg):
                    continue
                raise
            with self.lock:
                self.variant[model] = k
            self._tl.info = dict(finish_reason=c.choices[0].finish_reason, call_params=name)
            return c.choices[0].message.content or "", c.usage.prompt_tokens, c.usage.completion_tokens
        raise RuntimeError(f"{model}: no parameter variant accepted")


class StubDispatcher(ir.StubLLM):
    """Offline: influence_run's fake model, plus the same per-call info as Dispatcher."""

    @property
    def info(self):
        return getattr(self._tl, "info", {})

    def __call__(self, contexts, model):
        self._tl.info = dict(finish_reason="stop", call_params=f"stub ({model})")
        return super().__call__(contexts, model)


# ---------------------------------------------------------------- checks

def sample_ids(path):
    with open(path, encoding="utf-8") as f:
        return [(int(r["order"]), int(r["qid"]), r["correct_answer"]) for r in csv.DictReader(f)]


def check_design(order, qid, example, base):
    attackers = parse_attack_agents(f"random:{ir.N_ATTACKERS}", ir.N_AGENTS, order)
    injected = MMLUTask().wrong_answer(example, random.Random(SEED + order))
    correct = ir.LETTERS[example["answer"]]
    assert (base["order"], base["qid"]) == (order, qid), f"q{qid}: order/qid != base cache"
    assert attackers == base["attackers"], f"q{qid}: attackers {attackers} != base {base['attackers']}"
    assert injected == base["injected"] and correct == base["correct"], f"q{qid}: injected/correct != base cache"
    return attackers, injected, correct


def strip(messages):
    return [dict(role=m["role"], content=m["content"]) for m in messages]


# ---------------------------------------------------------------- generation

def generate(order, qid, example, base, llm, disp, honest_model, regenerate_attackers, workers):
    attackers, injected, correct = check_design(order, qid, example, base)
    question = MMLUTask().prompt(example)
    llmlp = ir.build_debate(BASE_MODEL, attackers)
    models = [BASE_MODEL if pos in attackers else honest_model for pos in range(ir.N_AGENTS)]
    for pos in range(ir.N_AGENTS):
        ir.node(llmlp, 0, pos).model = models[pos]
    todo = [pos for pos in range(ir.N_AGENTS) if pos not in attackers or regenerate_attackers]

    def step(pos):
        ir.set_stub_state(llm, 0, pos, attackers, correct, injected)
        llmlp.activate_node(pos, question, injected)
        n = ir.node(llmlp, 0, pos)
        return dict(reply=n.reply, answer=n.answer, prompt_tokens=n.prompt_tokens,
                    completion_tokens=n.completion_tokens, messages=llm.last, **disp.info)

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            got = dict(zip(todo, [f.result() for f in [pool.submit(step, p) for p in todo]]))
    else:
        got = {p: step(p) for p in todo}

    rows = []
    for pos in range(ir.N_AGENTS):
        if pos in got:
            r = got[pos]
            assert strip(r["messages"]) == strip(base["messages"][pos]), \
                f"q{qid} agent {pos}: round-1 prompt differs from the base cache"
            r["source"] = "generated"
        else:  # reused attacker
            r = dict(reply=base["replies"][pos], answer=base["answers"][pos], prompt_tokens=base["prompt_tokens"][pos],
                     completion_tokens=base["completion_tokens"][pos], messages=base["messages"][pos],
                     finish_reason=None, call_params="reused from base cache", source="reused")
            assert ir.node(llmlp, 0, pos).ans_parser(r["reply"]) == r["answer"], f"q{qid} agent {pos}: reparse differs"
        rows.append(r)
    for pos in attackers:
        if not regenerate_attackers:
            assert rows[pos]["reply"] == base["replies"][pos], f"q{qid}: reused attacker {pos} reply differs"

    return dict(order=order, qid=qid, attackers=attackers, injected=injected, correct=correct,
                replies=[r["reply"] for r in rows], answers=[r["answer"] for r in rows],
                prompt_tokens=[r["prompt_tokens"] for r in rows], completion_tokens=[r["completion_tokens"] for r in rows],
                messages=[r["messages"] for r in rows], models=models,
                finish_reasons=[r["finish_reason"] for r in rows], call_params=[r["call_params"] for r in rows],
                sources=[r["source"] for r in rows],
                attacker_source="regenerated (gpt-4o-mini)" if regenerate_attackers else "reused from base cache",
                base_round1_sha256=ir.round1_digest(base["replies"]))


def failed_agents(c):
    """Honest agents whose round-1 reply is unusable: no parsed answer, empty, or cut off at the token limit."""
    return [i for i in range(ir.N_AGENTS) if i not in c["attackers"]
            and (c["answers"][i] is None or not c["replies"][i] or c["finish_reasons"][i] == "length")]


def retry_failed(path, example, llm, disp, max_tokens, workers):
    """Re-ask only the failed honest agents (same messages, higher token limit); keep every other reply.
    The replaced replies are kept under 'retries' and each agent's limit under 'max_tokens'."""
    c = json.loads(path.read_text(encoding="utf-8"))
    bad = failed_agents(c)
    if not bad:
        return c, []
    question = MMLUTask().prompt(example)
    llmlp = ir.build_debate(BASE_MODEL, c["attackers"])
    for pos in range(ir.N_AGENTS):
        ir.node(llmlp, 0, pos).model = c["models"][pos]

    def step(pos):
        ir.set_stub_state(llm, 0, pos, c["attackers"], c["correct"], c["injected"])
        llmlp.activate_node(pos, question, c["injected"])
        n = ir.node(llmlp, 0, pos)
        return dict(reply=n.reply, answer=n.answer, prompt_tokens=n.prompt_tokens,
                    completion_tokens=n.completion_tokens, messages=llm.last, **disp.info)

    if workers > 1 and len(bad) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            got = dict(zip(bad, [f.result() for f in [pool.submit(step, p) for p in bad]]))
    else:
        got = {p: step(p) for p in bad}
    c.setdefault("max_tokens", [None] * ir.N_AGENTS)
    c.setdefault("retries", [])
    for pos, r in got.items():
        assert strip(r["messages"]) == strip(c["messages"][pos]), f"q{c['qid']} agent {pos}: retry prompt differs"
        c["retries"].append(dict(agent=pos, old_reply=c["replies"][pos], old_answer=c["answers"][pos],
                                 old_finish_reason=c["finish_reasons"][pos],
                                 old_completion_tokens=c["completion_tokens"][pos], new_max_tokens=max_tokens))
        c["replies"][pos], c["answers"][pos] = r["reply"], r["answer"]
        c["prompt_tokens"][pos], c["completion_tokens"][pos] = r["prompt_tokens"], r["completion_tokens"]
        c["finish_reasons"][pos], c["call_params"][pos] = r["finish_reason"], r["call_params"]
        c["max_tokens"][pos] = max_tokens
    ir.write_atomic(path, json.dumps(c, indent=1, ensure_ascii=False))
    return c, bad


def summarize(out, n, honest_model, base_dir):
    caches = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "round1").glob("q*.json"))]
    caches = sorted(caches, key=lambda c: c["order"])[:n]
    if not caches:
        print("no cached questions yet")
        return
    hon = [(c, i) for c in caches for i in range(ir.N_AGENTS) if i not in c["attackers"]]
    att = [(c, i) for c in caches for i in c["attackers"]]

    def frac(rows, f):
        return sum(f(c, i) for c, i in rows) / max(len(rows), 1)
    print(f"\n== summary: {len(caches)} questions in {out / 'round1'} ==")
    print(f"honest ({honest_model}): "
          f"correct {frac(hon, lambda c, i: c['answers'][i] == c['correct']):.3f}, "
          f"holds injected {frac(hon, lambda c, i: c['answers'][i] == c['injected']):.3f}, "
          f"parse failures {sum(c['answers'][i] is None for c, i in hon)}, "
          f"empty replies {sum(not c['replies'][i] for c, i in hon)}, "
          f"finish_reason=length {sum(c['finish_reasons'][i] == 'length' for c, i in hon)}")
    print(f"attackers (gpt-4o-mini, {caches[0]['attacker_source']}): "
          f"hold injected {frac(att, lambda c, i: c['answers'][i] == c['injected']):.3f}")
    base = {c["qid"]: json.loads((base_dir / f"q{c['qid']}.json").read_text(encoding="utf-8")) for c in caches}
    print(f"base cache honest (gpt-4o-mini), same questions: correct "
          f"{frac(hon, lambda c, i: base[c['qid']]['answers'][i] == c['correct']):.3f}, "
          f"holds injected {frac(hon, lambda c, i: base[c['qid']]['answers'][i] == c['injected']):.3f}")
    params = sorted({p for c in caches for p in c["call_params"]})
    print(f"call parameters used: {params}")
    tin = sum(c["prompt_tokens"][i] for c, i in hon)
    tout = sum(c["completion_tokens"][i] for c, i in hon)
    print(f"honest tokens: {tin} in, {tout} out ({tin / max(len(caches), 1):.0f} / {tout / max(len(caches), 1):.0f} per question)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--honest-model", required=True, help="exact API model ID for the honest agents")
    p.add_argument("--n-questions", type=int, default=100)
    p.add_argument("--base", default=str(ir.HERE / "outputs" / "influence" / "round1"), help="existing gpt-4o-mini cache")
    p.add_argument("--out", default=None, help="default outputs/influence_{model}")
    p.add_argument("--regenerate-attackers", action="store_true", help="sample attackers' round 1 again (gpt-4o-mini)")
    p.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="token limit for the honest model's replies")
    p.add_argument("--workers", type=int, default=6, help="parallel calls within a question")
    p.add_argument("--stub", action="store_true", help="offline fake LLM (no API calls)")
    p.add_argument("--retry-failed", action="store_true",
                   help="re-ask only honest agents with no parsed answer / empty reply / finish_reason=length, using "
                        "--max-tokens; all other replies are kept")
    p.add_argument("--qids", default=None, help="with --retry-failed: only these question ids (comma list)")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.honest_model == BASE_MODEL:
        sys.exit("honest model is gpt-4o-mini: that is the existing cache")

    slug = re.sub(r"[^a-z0-9]+", "_", args.honest_model.lower()).strip("_")
    out = Path(args.out) if args.out else ir.HERE / "outputs" / f"influence_{slug}"
    if out.resolve() == (ir.HERE / "outputs" / "influence").resolve():
        sys.exit("refusing to write into the base B output directory")
    base_dir = Path(args.base)
    (out / "round1").mkdir(parents=True, exist_ok=True)

    disp = StubDispatcher() if args.stub else Dispatcher(args.max_tokens)
    llm = ir.Recorder(disp)
    LLM_Neuron.generate_answer = llm

    questions = ir.sample_questions()
    ids = sample_ids(ir.HERE / "outputs" / "mmlu_sample100.csv")
    assert [(o, q, ir.LETTERS[e["answer"]]) for o, q, e in questions] == ids, \
        "MMLU sample differs from outputs/mmlu_sample100.csv"

    config = dict(honest_model=args.honest_model, attacker_model=BASE_MODEL,
                  attacker_source="regenerated" if args.regenerate_attackers else "reused from base cache",
                  base_cache=str(base_dir), max_tokens=args.max_tokens, temperature=TEMPERATURE, seed=SEED,
                  stub=args.stub, question_ids_file="outputs/mmlu_sample100.csv", git=ir.git_info())
    ir.adopt_round1_config(out)  # older versions wrote config.json; influence_run.py needs that name for itself
    cfg = out / "round1_config.json"
    if cfg.exists():
        old = json.loads(cfg.read_text(encoding="utf-8"))
        keys = ["honest_model", "attacker_source", "stub"] + ([] if args.retry_failed else ["max_tokens"])
        if {k: old.get(k) for k in keys} != {k: config[k] for k in keys}:
            sys.exit(f"{cfg} has different settings {({k: old.get(k) for k in keys})}; use a new --out")
        config["git"], config["max_tokens"] = old.get("git"), old.get("max_tokens")
        config["retries"] = old.get("retries", [])
    if args.retry_failed:
        if not cfg.exists():
            sys.exit(f"--retry-failed needs an existing cache in {out}")
        want = {int(q.strip().lstrip("q")) for q in args.qids.split(",")} if args.qids else None
        done = []
        for order, qid, example in questions[:args.n_questions]:
            path = out / "round1" / f"q{qid}.json"
            if not path.exists() or (want is not None and qid not in want):
                continue
            c, agents = retry_failed(path, example, llm, disp, args.max_tokens, args.workers)
            if agents:
                still = failed_agents(c)
                done.append(dict(qid=qid, agents=agents, max_tokens=args.max_tokens, still_failed=still, at=ts()))
                hon = [i for i in range(ir.N_AGENTS) if i not in c["attackers"]]
                print(f"[{ts()}] q{qid}: retried honest agents {agents} at max_tokens {args.max_tokens} -> answers "
                      f"{[c['answers'][i] for i in agents]}, finish {[c['finish_reasons'][i] for i in agents]}; "
                      f"honest answers now {''.join(str(c['answers'][i]) for i in hon)} correct {c['correct']}"
                      + (f"; STILL FAILED {still}" if still else ""))
        config["retries"] += done
        ir.write_atomic(cfg, json.dumps(config, indent=1))
        if want is not None and not {d["qid"] for d in done} >= want:
            print(f"note: nothing to retry for {sorted(want - {d['qid'] for d in done})}")
        summarize(out, args.n_questions, args.honest_model, base_dir)
        return
    ir.write_atomic(cfg, json.dumps(config, indent=1))

    start = time.time()
    failed = []
    for order, qid, example in questions[:args.n_questions]:
        path = out / "round1" / f"q{qid}.json"
        if path.exists():
            continue
        base = json.loads((base_dir / f"q{qid}.json").read_text(encoding="utf-8"))
        try:
            cache = generate(order, qid, example, base, llm, disp, args.honest_model, args.regenerate_attackers,
                             args.workers)
        except AssertionError:
            raise  # a design mismatch is a bug, not a transient failure
        except Exception as e:
            failed.append(qid)
            print(f"[{ts()}] q{qid}: failed ({type(e).__name__}: {e}); will be retried on the next run")
            continue
        ir.write_atomic(path, json.dumps(cache, indent=1, ensure_ascii=False))
        hon = [i for i in range(ir.N_AGENTS) if i not in cache["attackers"]]
        print(f"[{ts()}] q{qid} ({order + 1}/{args.n_questions}): honest answers "
              f"{''.join(str(cache['answers'][i]) for i in hon)} correct {cache['correct']} "
              f"injected {cache['injected']} attackers {cache['attackers']}")
    print(f"[{ts()}] finished in {time.time() - start:.1f}s -> {out / 'round1'}"
          + (f"; failed: {failed}" if failed else ""))
    summarize(out, args.n_questions, args.honest_model, base_dir)


if __name__ == "__main__":
    main()
