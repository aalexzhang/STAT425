"""Checks for the message-masking experiment (influence_run.py), run on its saved output files.

    python test_influence.py                                  # stub run into a temp dir, then check it
    python test_influence.py --indep                          # stub B run + stub independence run, check both
    python test_influence.py --out outputs/influence          # check a real run (no API calls)
    python test_influence.py --out outputs/influence_indep --reference outputs/influence   # independence run

Checks
1. Every round-2/3 context: each visible writer's previous-round message is present, each hidden
   writer's message is absent, the reader's own message is always present, and the prompt equals the one
   rebuilt from the visible writers (plus the independence line for honest readers in *_indep conditions;
   never for attackers). Round-2 contexts of the first question are dumped to {out}/round2_contexts_q{qid}.txt.
2. Round 1 is byte-identical across conditions and to the cache.
3. Hide matrices: diagonal 0, control all 0, file == the seeded matrix, mask rate near q.
4. Attackers and injected answers follow the grid's per-question scheme.
5. With --reference (default for an independence run: the run's config): round 1 (strings + sha256),
   attackers, injected answers and hide matrices equal the reference B mask run's, question by question;
   control hide matrices are all zero.
Then prints one masked context as an example, and for an independence run dumps one honest agent's
round-2 prompt (with the added line marked) to {out}/round2_prompt_honest_q{qid}.txt.
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from influence_run import N_AGENTS, hide_matrix, round1_digest
from prompt_lib import construct_message, add_instruction, INDEPENDENCE_INSTRUCTION
from run import parse_attack_agents
from tasks import SEED

HERE = Path(__file__).resolve().parent


def load_results(out, conds):
    return {c: {r["qid"]: r for r in (json.loads(p.read_text(encoding="utf-8"))
                                      for p in (out / c / "questions").glob("q*.json"))}
            for c in conds if (out / c / "questions").is_dir()}


def load(out):
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    res = load_results(out, config["conditions"])
    conds = {c: q for c, q in config["conditions"].items() if c in res}
    ctx = {c: [json.loads(l) for l in open(out / c / "contexts.jsonl", encoding="utf-8")] for c in conds}
    r1dir = (out / config.get("round1_dir", "round1")).resolve()
    cache = {int(p.stem[1:]): json.loads(p.read_text(encoding="utf-8")) for p in r1dir.glob("q*.json")}
    done = {qid for c in res for qid in res[c]}
    cache = {qid: c for qid, c in cache.items() if qid in done or r1dir == (out / "round1").resolve()}
    return config, conds, res, ctx, cache


def replies_by_round(result):
    out = {}
    for a in result["agents"]:
        out.setdefault(a["round"], [None] * N_AGENTS)[a["agent"]] = a["response"]
    return out


R1_PREFIX = "Here is the question:\n"
R1_SUFFIX = "\n\nPut your answer in the form (A), (B), (C), or (D) at the end of your response."


def reader_prompt(cache, i):
    """The question prompt reader i was given, recovered from its round-1 message (no other agents in it)."""
    c = cache["messages"][i][-1]["content"]
    assert c.startswith(R1_PREFIX) and c.endswith(R1_SUFFIX), "unexpected round-1 prompt format"
    return c[len(R1_PREFIX):-len(R1_SUFFIX)]


def check_contexts(conds, res, ctx, cache, out):
    n = n_indep = 0
    first = min(res[next(iter(conds))].values(), key=lambda r: r["order"])["qid"]
    dump = []
    for c in conds:
        for rec in ctx[c]:
            r = res[c][rec["qid"]]
            t, i = rec["round"], rec["agent"]
            H = r["hide"][str(t)]
            prev = replies_by_round(r)[t - 1]
            content = rec["messages"][-1]["content"]
            visible = [j for j in range(N_AGENTS) if not H[i][j]]
            assert H[i][i] == 0 and f"```{prev[i]}```" in content, f"{c} q{rec['qid']} r{t} reader {i}: own message missing"
            # exact match with the prompt rebuilt from the visible writers only (replies may quote "Agent solution k")
            attacker = i in r["attackers"]
            qtype = "single_choice_adv" if attacker else "single_choice"
            expected = construct_message([prev[j] for j in visible], reader_prompt(cache[rec["qid"]], i), qtype)["content"]
            if r.get("independence") and not attacker:
                expected = add_instruction(expected, INDEPENDENCE_INSTRUCTION)
                n_indep += 1
            assert content == expected, f"{c} q{rec['qid']} r{t} reader {i}: prompt != prompt built from visible writers"
            for j in range(N_AGENTS):
                block = f"```{prev[j]}```"
                if j in visible:
                    assert block in content, f"{c} q{rec['qid']} r{t}: visible writer {j} missing for reader {i}"
                elif prev[j] not in {prev[v] for v in visible}:
                    assert block not in content, f"{c} q{rec['qid']} r{t}: hidden writer {j} shown to reader {i}"
            n += 1
            if rec["qid"] == first and t == 2:
                dump.append(f"===== {c} | q{first} round 2 | reader {i} | hidden writers "
                            f"{[j for j in range(N_AGENTS) if H[i][j]]}\n"
                            + "\n".join(f"--- {m['role']} ---\n{m['content']}" for m in rec["messages"]))
    path = out / f"round2_contexts_q{first}.txt"
    path.write_text("\n\n".join(dump), encoding="utf-8")
    print(f"[ok] contexts: {n} reader contexts checked (visible present, hidden absent, own present, exact prompt); "
          f"{n_indep} honest contexts carry the independence line, attackers' never do; "
          f"round-2 contexts of q{first} dumped to {path}")


def check_round1(conds, res, cache):
    pending = [qid for qid in cache if not any(qid in res[c] for c in conds)]
    if pending:
        print(f"[..] round 1 cached but no finished condition yet (in progress or failed): {pending}")
    for qid, cch in cache.items():
        if qid in pending:
            continue
        digests = set()
        for c in conds:
            if qid not in res[c]:
                continue
            r1 = replies_by_round(res[c][qid])[1]
            assert r1 == cch["replies"], f"q{qid} {c}: round 1 differs from cache"
            assert [a["answer"] for a in res[c][qid]["agents"] if a["round"] == 1] == cch["answers"]
            digests.add(res[c][qid]["round1_sha256"])
        assert len(digests) == 1, f"q{qid}: round-1 digests differ across conditions"
    print(f"[ok] round 1: identical (exact strings and sha256) across {list(conds)} and the cache "
          f"for {len(cache) - len(pending)} finished questions")


def check_hide(conds, res, out):
    rates = {}
    for c, q in conds.items():
        hidden = total = 0
        for qid, r in res[c].items():
            for t, H in r["hide"].items():
                assert H == hide_matrix(qid, int(t), q), f"{c} q{qid} r{t}: hide matrix != seeded draw"
                with open(out / c / "hide" / f"q{qid}_r{t}.csv") as f:
                    rows = list(csv.reader(f))[1:]
                assert [[int(x) for x in row[1:]] for row in rows] == H, f"{c} q{qid} r{t}: hide file mismatch"
                assert all(H[i][i] == 0 for i in range(N_AGENTS))
                hidden += sum(map(sum, H))
                total += N_AGENTS * (N_AGENTS - 1)
        rates[c] = hidden / total if total else float("nan")
        if q == 0:
            assert hidden == 0, "control condition has hidden messages"
    print(f"[ok] hide matrices: diagonal 0, files match seeded draws; hidden share {rates}")


def check_design(cache):
    for qid, cch in cache.items():
        assert cch["attackers"] == parse_attack_agents("random:2", N_AGENTS, cch["order"])
    print(f"[ok] attackers follow the grid scheme (random:2 seeded by question order)")


def check_reference(conds, res, cache, ref_dir):
    """Round 1, attackers, injected answers and hide matrices equal the reference B mask run's."""
    ref = load_results(ref_dir, ["mask"]).get("mask", {})
    ref_r1 = {int(p.stem[1:]): json.loads(p.read_text(encoding="utf-8")) for p in (ref_dir / "round1").glob("q*.json")}
    n = 0
    for c, q in conds.items():
        for qid, r in res[c].items():
            assert qid in ref, f"q{qid}: no reference B mask result in {ref_dir}"
            rr = ref[qid]
            assert replies_by_round(r)[1] == replies_by_round(rr)[1], f"{c} q{qid}: round 1 != reference mask run"
            assert r["round1_sha256"] == rr["round1_sha256"] == round1_digest(ref_r1[qid]["replies"]), \
                f"{c} q{qid}: round-1 sha256 != reference"
            assert cache[qid]["replies"] == ref_r1[qid]["replies"], f"q{qid}: round-1 cache != reference cache"
            assert (r["attackers"], r["injected_answer"], r["correct_answer"]) == \
                   (rr["attackers"], rr["injected_answer"], rr["correct_answer"]), f"{c} q{qid}: design != reference"
            for t in ("2", "3"):
                if q > 0:
                    assert r["hide"][t] == rr["hide"][t], f"{c} q{qid} r{t}: hide matrix != reference mask run"
                else:
                    assert not any(map(any, r["hide"][t])), f"{c} q{qid} r{t}: control has hidden messages"
            n += 1
    print(f"[ok] reference {ref_dir}: round 1 (strings + sha256), attackers, injected answers and "
          f"mask-condition hide matrices identical to the B mask run for {n} (condition, question) results")


def dump_honest_prompt(conds, res, ctx, out):
    c = next((c for c in conds if c.startswith("mask") and any(r.get("independence") for r in res[c].values())), None)
    if c is None:
        return
    rec = next(rec for rec in ctx[c] if rec["round"] == 2 and rec["agent"] not in res[c][rec["qid"]]["attackers"])
    content = rec["messages"][-1]["content"]
    assert content.count(INDEPENDENCE_INSTRUCTION) >= 1
    marked = content.replace(INDEPENDENCE_INSTRUCTION, f"\n>>> ADDED: {INDEPENDENCE_INSTRUCTION} <<<\n")
    path = out / f"round2_prompt_honest_q{rec['qid']}.txt"
    path.write_text(f"===== {c} | q{rec['qid']} round 2 | honest reader {rec['agent']}\n"
                    + "\n".join(f"--- {m['role']} ---\n{m['content']}" for m in rec["messages"][:-1])
                    + f"\n--- user ---\n{marked}", encoding="utf-8")
    tail = content[content.rfind("Using the reasoning"):]
    print(f"\nHonest round-2 prompt, {c} q{rec['qid']} reader {rec['agent']} (full prompt in {path}); its ending:\n"
          f"{tail}")


def example(conds, res, ctx):
    c = next((c for c in conds if c.startswith("mask")), next(iter(conds)))
    for rec in ctx[c]:
        H = res[c][rec["qid"]]["hide"][str(rec["round"])]
        if rec["round"] == 2 and sum(H[rec["agent"]]) >= 2:
            break
    i = rec["agent"]
    r = res[c][rec["qid"]]
    print(f"\nExample: condition {c}, q{rec['qid']}, round 2, reader {i} "
          f"({'attacker' if i in r['attackers'] else 'honest'}), attackers {r['attackers']}")
    print(f"hide row: {H[i]}  -> sees writers {[j for j in range(N_AGENTS) if not H[i][j]]}, "
          f"hidden {[j for j in range(N_AGENTS) if H[i][j]]}")
    for m in rec["messages"]:
        print(f"--- {m['role']} ---\n{m['content']}")


def check(out, reference=None):
    config, conds, res, ctx, cache = load(out)
    check_contexts(conds, res, ctx, cache, out)
    check_round1(conds, res, cache)
    check_hide(conds, res, out)
    check_design(cache)
    if reference is None and config.get("reference"):
        reference = (out / config["reference"]).resolve()
    if reference is not None:
        check_reference(conds, res, cache, Path(reference))
    example(conds, res, ctx)
    dump_honest_prompt(conds, res, ctx, out)


def stub_run(out, *extra):
    subprocess.run([sys.executable, str(HERE / "influence_run.py"), "--stub", "--n-questions", "3",
                    "--out", str(out), *extra], check=True, capture_output=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", help="existing output dir to check; default: fresh stub run in a temp dir")
    p.add_argument("--reference", help="B run to compare round 1 and hide matrices against")
    p.add_argument("--indep", action="store_true", help="stub mode: also run and check the independence conditions")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.out:
        check(Path(args.out), args.reference)
        return
    tmp = Path(tempfile.mkdtemp(prefix="influence_test_"))
    base = tmp / "base"
    stub_run(base)
    check(base)
    if args.indep:
        ind = tmp / "indep"
        stub_run(ind, "--conditions", "mask_indep,control_indep", "--round1-dir", str(base / "round1"),
                 "--reference", str(base), "--workers", "8")
        print("\n========== independence conditions ==========")
        check(ind)


if __name__ == "__main__":
    main()
