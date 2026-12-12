# Paper2Proto

![Paper2Proto: a researcher's assistant that turns your paper into a runnable prototype](docs/assets/banner.svg)

**A researcher's assistant that turns your paper into a runnable prototype.**

Give it an arXiv link or a PDF. Paper2Proto reads the method, writes a small implementation
of it, runs it, and hands you the code with a run log, so you have a working starting point
instead of a blank file.

## What you get

**When the paper has a method that can be implemented** (the main feature):
- Runnable code or a simulation of the paper's method, using the paper's own dataset where
  it is freely available (a small sample if it is large, or a synthetic stand-in if it is gated).
- A run log with the results, shown next to the paper's reported numbers for reference.
- Everything in the overview pack below.

**When there is nothing to implement** (theory, surveys, or no tool fits yet):
- A clear overview: the problem, the key idea, the contribution and the stated limitations.
- The method as a step-by-step diagram.
- Further reading: related papers, official code and datasets.

Paper2Proto does not judge whether a paper's claims are correct. The prototype is a starting
point to read, run and adapt, not a verified reproduction.

## Where it is strongest
| Area | Prototype | Status |
|---|---|---|
| Machine learning | PyTorch | First target |
| Signal processing | NumPy / SciPy simulations | Planned |
| Communications | NumPy / SciPy simulations | Planned |
| Surveys and theory papers | Overview pack only | Planned |

Other fields get the overview pack. Prototypes are limited to small runs that finish on a
CPU in about 10 minutes, so large models are scaled down.

## Status
Early stage. Stage 0 is built: for any paper it writes the extraction, a one-page overview,
the method as a Mermaid diagram, and a report. An early prototype preview (`--implement`)
writes, runs and fixes code on toy data. Stage 1 adds the eval harness (28 papers with answer
keys, automatic checks, an LLM judge with rubrics). Stage 2 adds a Critic: every output is
reviewed against its rubric by a model from another family and sent back for fixes (turn it off
with `--no-critic`). See the [roadmap](#roadmap).

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # use ".[dev,ml]" to add PyTorch
cp .env.example .env               # set P2C_PROVIDER and a free API key, then export them
pytest                             # offline tests, no key needed
p2c run 1512.03385                 # overview, method diagram, report
p2c run my_paper.pdf --implement   # plus the early prototype preview
p2c eval --quick                   # agent on 9 eval papers, scored (see evals/README.md)
p2c calibrate runs/<eval_run>      # the Critic alone on saved outputs, vs the judge and the keys
```
Each run writes `runs/<paper_id>/`: `report.md`, `overview.md`, `method.md` (with the
diagram), `method.mmd`, `extraction.json` and `state.json`. Re-running a paper skips the
steps already done; add `--fresh` to start over.

**Warning:** generated code runs on your machine in a subprocess with a timeout. That is not
a sandbox. Read it first, or run it inside Docker, Kaggle or Colab.

## Free to run
Every part uses free tiers. Pick a model provider with `P2C_PROVIDER`:

| Provider | Notes |
|---|---|
| `gemini` (default) | Long context, whole papers fit |
| `groq` | Fast; low tokens per minute on the free tier |
| `openrouter` | `:free` models, about 50 requests a day |
| `cerebras`, `ollama` | Free API, or fully local |

Free quotas change often; check the provider's page.

## Layout
```
config.yaml        providers, model tiers, budgets
p2c/
  llm.py           one client for every provider, model tiers from config.yaml
  agent.py         the shared agent loop: prompt + schema + tools + tier
  pipeline.py      fixed order: Reader -> Explainer -> Diagrammer -> Reporter, each with the Critic loop
  critic.py        Critic: reviews an output against its rubric; with_critic() revises until it passes
  checks/          code checks the Critic runs without an LLM call (numbers in the paper, results)
  state.py         run state, saved after every step
  registry.py      loads domains, prompts and backends from their folders
  agents/          reader, explainer, diagrammer, librarian, critic, data_agent, coder, tester, orchestrator, reporter
  schemas/         output schemas per agent
  tools/           @tool functions (paper, search, data, files, sandbox)
  backends/        prototype runners: pytorch, numpy
  domains/         one .yaml per field (ml, signal_processing, communications, survey)
  prompts/         <agent>.md, with <domain>/<agent>.md overrides
  rubrics/         pass/fail checklists per output (Stage 2)
  templates/       report templates
evals/<group>/     28 test papers with answer keys, scored per field and failure type (evals/README.md)
tests/             offline tests (no network)
```
Adding a field, prototype backend, tool, model or eval category means adding files, not
editing the core.

## Roadmap
| Stage | Adds |
|---|---|
| 0 | Method extraction, overview, step diagram, report |
| 1 | Evaluation on 20 papers across 4 fields, plus 8 stress papers |
| 2 | A critic that checks each output against the paper |
| 3 | Tools: paper search, further reading, dataset finding |
| 4 | Prototype loop: write code, run, fix from errors |
| 5 | Planning: decide what each paper needs |
| 6 | Separate agents with their own models |
| 7 | Memory and human approval for long runs |
| 8 | Tracing: cost, time and success rate |
| 9 | MCP server |

## Future work
Ideas, not commitments:
- More prototype backends, such as GNU Octave for signal processing and KiCad's Python API
  for circuit papers.
- More fields, such as medical imaging and mechanical engineering.

## Notes
Papers are cached in `.cache/` and git-ignored. Do not commit or redistribute them.

## License
MIT
