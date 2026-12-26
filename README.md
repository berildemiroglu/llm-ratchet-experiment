# LLM ratchet experiment

Code and materials for the pre-registered experiment described in `Preregistration_LLM_Ratchet_Experiment.pdf` (LaTeX source included).

## Files
- `Preregistration_LLM_Ratchet_Experiment.pdf` / `.tex`: hypotheses, design, benchmarks, analysis plan; Appendix A contains the prompt texts.
- `engine.py`: experiment engine. Builds the 200 cells x 8 sessions, fills the four prompt versions, enforces the rules (noise, bonus, target updating), logs every call, handles parse failures, runs sessions in parallel and can be resumed.
- `benchmark.py`: myopic and forward-looking benchmark solutions (dynamic programming). `benchmark_main.py` and `benchmark_by_a.py` produce the benchmark files and the Appendix B table.
- `bench.json`, `benchmark_by_a.json`: benchmark results used in the pre-registration.
- `power_mc.py`, `power_addendum.md`: Monte Carlo check of the sample size.

## Running
The OpenAI API key is read from the environment variable `OPENAI_API_KEY` and is never stored in files.

    python3 engine.py --mock --test            # offline engine test, no cost
    python3 engine.py --test                   # engine test with the real models
    python3 engine.py --main --workers 8       # main run (resumable)
    python3 engine.py --effort-only --workers 8  # separate effort-only experiment
    python3 engine.py --status                 # progress and cost

Python 3.9+ and the `openai` package are required for the real run; the benchmark code needs numpy and scipy.

## Notes
- Models: `gpt-6-luna` (reasoning setting none) and `gpt-6.2-sol` (reasoning setting medium).
- Seeds: every session has its own noise seed derived from its session identifier and a fixed master string.
- Negative productivity values are inserted in parentheses, for example "(-2)".
- The pilot code and data are not part of this repository's main analysis.
- Changes after registration are recorded in a deviation log.
