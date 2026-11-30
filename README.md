# GUARDIAN extension

An extension of **GUARDIAN: Safeguarding LLM Multi-Agent Collaborations with Temporal Graph Modeling** by Jialong Zhou, Lichao Wang and Xiao Yang ([paper](https://arxiv.org/abs/2505.19234), [original code](https://github.com/JialongZhou666/GUARDIAN)). The method and original code are theirs. Citation is at the bottom.

This repo does two things:

1. It scales GUARDIAN to more agents and several attackers, and adds threshold pruning (`run.py`).
2. It measures how much agents persuade each other, using random message masking (`influence_run.py`).

## Quick recap of GUARDIAN

LLM agents debate a question over 3 rounds. Each round becomes a graph: agents are nodes and their answers are node features. A graph autoencoder scores each agent's anomaly, and the most anomalous agent is removed from later rounds. GUARDIAN uses a temporal model across rounds. GUARDIAN.s is the static variant, which only looks at the current round.

![Examples of safety issues](./figures/demo_a2a.png)
![GUARDIAN architecture](./figures/framework.png)

## Setup

```bash
pip install -r code/requirements.txt
pip install "math-verify[antlr4_13_2]"   # optional: symbolic answer comparison for MATH
export OPENAI_API_KEY=sk-...              # PowerShell: $env:OPENAI_API_KEY = "sk-..."  (optional: OPENAI_API_BASE)
cd code/guardian
```

You need a CUDA GPU. `bert-base-uncased` downloads on the first run.

## Code layout (`code/guardian/`)

| File | Purpose |
|---|---|
| `run.py` | GUARDIAN experiments (debate, attack, detection, pruning) |
| `influence_run.py` | Message-masking persuasion experiment |
| `round1_model_cache.py` | Round-1 cache with a different model for the honest agents |
| `tasks.py`, `attacks.py`, `prompt_lib.py` | Tasks (MATH, MMLU, FEVER, biography), attacks, prompts |
| `LLMLP.py`, `LLM_Neuron.py` | Debate loop with pruning, and a single agent |
| `model_static.py`, `model_temporal_gib.py` | Detectors (unchanged) |
| `utils.py` | Answer parsing and comparison, API calls |
| `parse_outputs.py` | Turns `run.py` logs into `questions.csv` / `agents.csv` |
| `test_influence.py`, `compare_runs.py` | Checks on `influence_run.py` outputs |

The original repo had three near-identical copies of the code, one per experiment. They are merged here.

## `run.py`: GUARDIAN experiments

```bash
python run.py --task math --attack agent                                   # agent-targeted attack
python run.py --task mmlu --attack communication --detector static         # communication attack, GUARDIAN.s
python run.py --task math --attack agent --agents 8 --attack-agents random:2 --prune threshold
python run.py --task math --n-samples 2                                    # quick test
```

Main options:

- `--task`: `math`, `mmlu`, `fever` or `biography`.
- `--attack`: `none` (hallucination amplification), `agent` or `communication`.
- `--agents`: number of agents (default 4).
- `--attack-agents`: which agents are adversarial. Pass positions such as `0,2`, or `random:K` for K positions drawn per question. The draw is seeded by the question, so runs stay paired question by question.
- `--prune`: `top1` removes the highest-scoring agent each round, as in the paper. `threshold` removes every agent whose score is above mean + k·std of that round's scores. Set k with `--prune-k` (default 1.0). Pruning never leaves fewer than `--min-agents` agents (default 2).
- `--detector`: `temporal` (GUARDIAN) or `static` (GUARDIAN.s).
- `--model` (default `gpt-4o-mini`). `--honest-model` gives the honest agents a different model while the attackers stay on `--model`.
- `--no-early-stop`: always runs all 3 rounds, so the detector always runs.
- `--attack-style` (MATH agent attack):
  - `plausible`: a wrong answer in the same form as the correct one;
  - `consistent`: the attacker's steps lead to its wrong answer;
  - `both`: both changes.
- `--output`: path of the log file (default `res.txt`, overwritten on each run).

## `influence_run.py`: persuasion through message masking

The setup is MMLU, 8 agents, 2 attackers, no pruning and always 3 rounds. Before rounds 2 and 3, each agent loses access to each other agent's previous message with probability q. The draws are independent, and agents always see their own previous message. You can then estimate persuasion as α = P(switch to the writer's answer | message seen) − P(switch | hidden), separately for messages from attackers and from honest agents.

Round 1 involves no reading, so it is generated once per question. It is cached and replayed byte for byte in every condition. All conditions also share the questions, the attackers and the mask seeds.

```bash
python influence_run.py --n-questions 10 --stub                                    # offline dry run, no API calls
python influence_run.py --n-questions 100 --conditions mask,control --workers 8     # q = 0.5 vs q = 0
python influence_run.py --n-questions 100 --conditions mask_indep,control_indep --workers 8
```

- `--conditions`:
  - `mask` hides messages with probability q (`--q`, default 0.5);
  - `control` shows every message;
  - the `_indep` variants add an independence instruction to the honest agents' prompts: change your answer only if you find an error in your own reasoning.
- `--workers`: parallel agent calls within a round. This changes only the timing, not the outputs.
- `--honest-model`, `--round1-dir`, `--out`: run with a different model for the honest agents (see below).

Each question is written to `{out}/{condition}/questions/q{qid}.json`. Finished questions are skipped, so runs can be resumed. Each condition also writes `agents.csv`, `questions.csv`, the hide matrices and the exact contexts sent to the model. `python test_influence.py --out DIR` checks a finished run. It verifies that hidden messages are really absent, that round 1 is identical everywhere, and that the masks match their seeds.

### Stronger honest agents

`round1_model_cache.py` builds a round-1 cache in which the honest agents use another model. Attackers keep their gpt-4o-mini replies from the base cache. You can then replay it with gpt-4o-mini in rounds 2–3, or with the new model in all rounds:

```bash
python round1_model_cache.py --honest-model gpt-6-luna                     # outputs/influence_gpt_6_luna/round1
python round1_model_cache.py --honest-model gpt-6-luna --retry-failed --max-tokens 16000
python influence_run.py --n-questions 100 --conditions mask,control --workers 8 \
    --round1-dir outputs/influence_gpt_6_luna/round1 --out outputs/influence_gpt_6_luna          # luna round 1 only
python influence_run.py --n-questions 100 --conditions mask,control --workers 8 --honest-model gpt-6-luna \
    --round1-dir outputs/influence_gpt_6_luna/round1 --out outputs/influence_gpt_6_luna_all      # luna in every round
```

## Changes from the original code

**Setup**
- `lighteval/MATH` is gone, so the code uses `EleutherAI/hendrycks_math`. It has the same 5,000 test problems, but the 100 sampled questions differ from the paper's.
- `gpt-3.5-turbo` is no longer available, so the default model is `gpt-4o-mini`.
- Updated to the `openai` ≥ 1.0 API. The API key is read from the environment instead of being hard-coded.

**Bugs fixed**
- **MATH answers were extracted twice, which could mangle them** (`\frac{42}{5}` → `5`). LaTeX fractions were never compared numerically either. Answers are now extracted once and compared exactly, then numerically, then symbolically (`math-verify`). This also changes early stopping and the majority vote, since they use the same comparison.
- **Hallucination experiment:** round-1 agents were never actually called.
- **Agent attack:** the attacker only got its wrong answer in round 1.
- **Communication attack:** it effectively never ran. It was off by default, threw away the attacked agent's reply, never fired in round 2, and always claimed the answer was "1.0". It now attacks agent 0 in round 1 and agents 0 and 1 in round 2, with a different wrong answer per question.
- **Wrong settings for other tasks:** MMLU, FEVER and biography ran with MATH settings unless you edited the code.
- **Silent errors:** errors were skipped without notice. They are now printed.

**Additions**
- **Several attackers per debate**, plus threshold pruning that can remove zero, one or several agents per round. Agents are tracked by ID, because the old index arithmetic only worked with one removal per round.
- **Logging:** timestamps, every agent's anomaly score per round, the threshold, who was pruned, and the correct answer per question.

## Observations

- **GUARDIAN assumes the majority is correct.** A correct minority gets pruned, or outvoted by early stopping.
- **Many debates end before the detector does anything.** Agreement in round 1 triggers early stopping first.
- **With a single model, agents tend to be all right or all wrong together.**
- **Mixing models has its own problem.** The detector compares text embeddings, so differences in writing style may count as anomalies whether or not the answer is correct.

## Citation

```bibtex
@article{zhou2025guardian,
  title={GUARDIAN: Safeguarding LLM Multi-Agent Collaborations with Temporal Graph Modeling},
  author={Zhou, Jialong and Wang, Lichao and Yang, Xiao},
  journal={arXiv preprint arXiv:2505.19234},
  year={2025}
}
```
