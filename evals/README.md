# Evals

Fixed tests for Paper2Proto, so every stage can show it got better, per field and per failure type.

## Layout
```
evals/<group>/papers.json   answer keys: ml, signal_processing, communications, survey (5 each), stress (8)
evals/ml/round2.json        ViT, BatchNorm, Dropout, YOLOv1 keys kept for round 2 (not loaded)
evals/score.py              automatic checks, report per group / failure type, results_log.csv
evals/judge.py              LLM judge with the rubrics in p2c/rubrics/
evals/runner.py             runs the agent on the eval papers (with the Critic unless --no-critic)
evals/calibrate.py          checks the Critic's verdicts against the answer keys and the judge
```
Adding a category = adding `evals/<name>/papers.json`. No code changes.

## Commands
```bash
p2c eval --quick                 # quick set (9 papers), then score
p2c eval --judge                 # all 28 papers, LLM judge, score: the end-of-stage run
p2c eval --group stress          # one group
p2c eval --run-name base --quick # same name again resumes a stopped run
p2c eval --run-name base --only vae --redo  # run chosen papers again from scratch (e.g. after a prompt fix)
p2c judge runs/<run>             # judge an existing run, then re-score
p2c judge runs/<run> --fresh     # re-grade everything (after changing the judge model or a rubric)
p2c score runs/<run>             # re-score only, no model calls
p2c calibrate runs/<run>         # Critic alone on a run's outputs, vs the judge and the keys (Stage 2)
p2c eval --no-critic ...         # agent without the Critic (Stage 1 behaviour)
```
Results: `runs/<run>/results.md` (per paper + summary) and one row per slice in
`evals/results_log.csv` (slices: each group, `tag:<failure type>`, `all`).

## Answer key format
```json
{"id": "resnet", "name": "...", "arxiv": "1512.03385", "field": "ml", "quick": true,
 "stress": ["two_column", "tables"],
 "expect": {"paper_type": "ml", "implementable": true, "has_experiments": true},
 "checks": [{"field": "hyperparams", "desc": "lr 0.1", "number": 0.1},
            {"field": "method", "desc": "residual learning", "patterns": ["residual"], "critical": true}],
 "judge_notes": "What a careful reader would extract; the judge trusts this over the output."}
```
- `paper_type` may be a list when two domains are both right.
- `stress` tags: `tutorial` (no experiments), `equations`, `worked_numbers`, `two_column`, `tables`.
- Check `field`: an Extraction field (`hyperparams`), `extraction` (all of it), `overview.<field>`,
  `method_steps`, or `any` (extraction, overview and method steps together). One of: `patterns` (case-insensitive regexes, one must match),
  `number` (that value appears; 1e-4, 0.0001 and 10^-4 all count), `equals`, `empty`.
- `critical: true` marks facts a researcher cannot do without; reported apart.

## Metrics
| Metric | Meaning |
|---|---|
| valid | Reader, Explainer and Diagrammer all gave schema-valid output |
| facts | share of answer-key checks found |
| critical_ok | papers with no critical check missed |
| route | paper_type and implementable right; no code for non-implementable papers |
| experiments | has_experiments right (where the key says) |
| diagram | 3+ steps, valid edges, renders |
| clean_text | no glued PDF words |
| judge_pass / judge_ratio | rubric results from the LLM judge (all critical checks + pass ratio) |

Answer keys and rubrics are written by people and frozen for a stage once its baseline is logged.
