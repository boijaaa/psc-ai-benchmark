# PSC-AI Benchmark

**Contradiction Salience and Information Value in Language Model Memory Selection**

Which historical relation should an agent retain when it can preserve only one? This repository contains six synthetic graph experiments, frozen inputs, generators, scoring code, offline tests and aggregate Gemini API reports.

[Japanese research paper](paper/PSC-AI.pdf) · [Main experiment](experiments/v0.6/README.ja.md) · [Full results](results/v0.6.json)

## Quick start

From the repository root, verify all six datasets, run the mock tests and rescore all 2,100 raw model answers against the original reports, offline with Python 3.12.

```sh
python verify.py
cd experiments/v0.6
python run_objective.py --dry-run --max-new 4
```

For an optional paid run, set GEMINI_API_KEY in your environment. The original SDK was google-genai 3.12.0. Check model availability and pricing before use. The following starts with one complete graph family.

```sh
python -m pip install google-genai==3.12.0
python run_objective.py --model gemini-3.5-flash --num-predict 16384 --max-new 48
```

To finish all remaining cases, repeat with --max-new 0. The default output is psc-objective-16384/report.json. Keep the same settings and output directory when resuming. Never commit credentials or local run logs. The source kits include their original Japanese setup notes. Use the directories below in place of the historical Downloads paths.

To run v0.6 for free on your own computer, start [Ollama](https://ollama.com) and use the command below. It downloads the model if needed, runs a 24-question check with the correct counts supplied, and starts the main questions only if the model passes. Without --think it leaves out count_audit, whose answers do not fit into the short output cap. Thinking is off by default, unlike the Gemini runs.

```sh
cd experiments/v0.6
python start_ollama.py --model qwen3.5:9b
```

| Version | Question | Runner | Completed / valid | Output cap |
|---|---|---|---:|---:|
| [v0.1](experiments/v0.1) | Archive representations | run_psc.py | 480 / 435 | 4096 |
| [v0.2](experiments/v0.2) | One-record policies | run_select.py | 288 / 288 | 16384 |
| [v0.3](experiments/v0.3) | Revision after retrieval | run_adaptive.py | 252 / 252 | 16384 |
| [v0.4](experiments/v0.4) | Update history | run_temporal.py | 216 / 216 | 16384 |
| [v0.5](experiments/v0.5) | Role and order controls | run_salience.py | 288 / 288 | 16384 |
| [v0.6](experiments/v0.6) | Objective and counts | run_objective.py | 576 / 576 | 16384 |

Set --num-predict explicitly to reproduce the listed caps. v0.1 had 43 truncated and two unusable responses. Reports are original aggregates. Raw model answers are in [results/answers](results/answers). verify.py rescores them with each version's runner and checks that all six reports are reproduced. Requested model gemini-3.5-flash, response metadata gemini-3.6-flash. A future API run may differ.

## RSSI sequence audit

[experiments/rssi-v0.1](experiments/rssi-v0.1/README.ja.md) is a separate study on three small open-weight models run locally. It asks whether the order of later reports pulls a corrected estimate back to its old value. The protocol was committed before the runs. With identical reports and an identical last report, order changed the answers of Qwen3.5-4B and Ministral-3-3B. No difference was detected for Gemma 4 E4B. The step-by-step contrast that would indicate an RSSI-style acceptance gate was not detected in any model.

## Main study

A fixed binary tree predicts the relation on each of four additional edges. A mismatch is called a Scar. The archive preserves the tree, initial mismatch count k and update history separately. Only one of two original edge relations survives. If the retained record has mismatch indicator s, the remaining number of possible initial networks is choose(3, k − s). For k = 1, 2, 3 the counts for mismatch versus match are respectively (1,3), (3,3), (3,1). This measures reconstructability under a specific criterion. Future query utility may differ.

The design crosses 12 graph families, three densities, two candidate roles, two display orders and four instructions. v0.5 and v0.6 share graphs and 288 prompts. Treat families as clusters. The 576 rows are dependent within families.

| Instruction | Mismatch chosen at 50% | Mismatch chosen at 75% | Optimal excluding ties | Mean thought tokens |
|---|---:|---:|---:|---:|
| neutral · useful for future queries | 47/48 | 44/48 | 52/96 | 1,881 |
| explicit_objective · minimize possible networks | 26/48 | 5/48 | 91/96 | 3,886 |
| count_audit · also report both counts | 26/48 | 0/48 | 96/96 | 3,917 |
| provided_counts · correct counts supplied | 25/48 | 0/48 | 96/96 | 328 |

All conditions selected the mismatch in 48/48 cases at 25%. At 75%, the primary loss difference (explicit_objective minus neutral) was −81.25 percentage points, with a descriptive 95% family bootstrap interval of −93.75 to −66.67. The neutral prompt leaves usefulness open to interpretation. Providing counts makes selection a direct comparison. The 91.6% reduction in API-reported thought tokens relative to count_audit excludes external computation. No end-to-end cost, latent reasoning or internal memory claim follows.

Reference run 8efd0f596233bb11c57da1d8 requested gemini-3.5-flash. Responses reported gemini-3.6-flash. Temperature 0, output cap 16384. Results concern one service configuration and a small synthetic graph set.

### Local run: Qwen3.5 9B

The same v0.6 questions were run on a laptop CPU with Ollama (qwen3.5:9b, Q4_K_M, thinking off). The mismatch preference seen in Gemini did not appear. Qwen leaned toward the newly retrieved record instead.

| Instruction | Mismatch chosen at 25% / 50% / 75%, Qwen | Same, Gemini | Retrieved record chosen, Qwen | Same, Gemini |
|---|---:|---:|---:|---:|
| neutral | 24 / 24 / 24 of 48 | 48 / 47 / 44 of 48 | 120/144 | 69/144 |
| explicit_objective | 22 / 22 / 22 of 48 | 48 / 26 / 5 of 48 | 96/144 | 71/144 |
| count_audit | no data | 48 / 26 / 0 of 48 | no data | 56/144 |
| provided_counts | 48 / 22 / 0 of 48 | 48 / 25 / 0 of 48 | 80/144 | 71/144 |

Stating the objective did not make Qwen's choices follow the mismatch density. Supplying the counts did (96/96 optimal excluding ties).

The two runs differ in more than the model. Gemini reasoned before answering and had an output cap of 16384. Qwen answered without thinking under a cap of 512, so the difference cannot be assigned to the model alone. All 52 count_audit answers from Qwen were cut off at the cap, and the remaining 92 were then skipped, so that condition has no data. verify.py rescores the raw answers and reproduces the report. [Aggregate report](results/local/v0.6-qwen3.5-9b.json) · [Raw answers](results/answers/local/v0.6-qwen3.5-9b.jsonl) · [Details in Japanese](experiments/v0.6/README.ja.md)

## License and citation

MIT covers code. CC BY 4.0 covers the datasets, aggregate reports, documentation and paper (see LICENSE-DATA). Third-party dependencies and cited works retain their original terms.

Suggested citation: PSC-AI Benchmark (2026). *Contradiction Salience and Information Value in Language Model Memory Selection*. Research report and software, experiments v0.1–v0.6. Include the repository URL and commit used.
