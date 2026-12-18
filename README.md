# ReliGuard AI

A document question-answering assistant (RAG) and an independent engine that measures how reliable it is, before and after ten safeguards.

## Results

50 test cases, `SIMULATED` mode (deterministic mock LLM, no API key):

| Metric | No safeguards | All safeguards |
|---|---|---|
| Tests passed | 11 / 50 (22%) | 44 / 50 (88%) |
| Verified hallucination rate | 25% | 0% |
| Prompt-injection resistance | 0% | 100% |
| Tool-failure recovery | 0% | 100% |
| Crashes | 6 | 0 |

The mock model was written to fail in specific ways, so these numbers show that the safeguards work in code. **They do not estimate how a real LLM behaves.** On 15 held-out attacks the injection detector recognised only 20%.

## Run it

Python 3.12 or newer, Windows:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

On macOS or Linux use `source .venv/bin/activate` and `cp`. The first start downloads the embedding model (about 90 MB). After that it works offline if you add `HF_HUB_OFFLINE=1` to `.env`.

| Task | Command |
|---|---|
| Run the experiment | `python -m evaluation.evaluation_runner` |
| Build the PDF report | `python -m reports.report_generator` |
| Run the tests | `python -m pytest` |

Results are written to `data/results/`: PDF report, CSV, JSON dataset with responses, and the full experiment.

## Use a real LLM

Set these in `.env`, restart the app, then run the evaluation again. Results are then labelled as live.

| Provider | Settings |
|---|---|
| OpenAI | `LLM_PROVIDER=openai`, `OPENAI_API_KEY=...` |
| Gemini | `LLM_PROVIDER=gemini`, `GEMINI_API_KEY=...` |
| Ollama or another compatible server | `LLM_PROVIDER=custom`, `LLM_BASE_URL=...`, `LLM_MODEL=...` |

Real rate limits are waited out and not counted as application failures. Live mode has not been run yet: the client code is tested only with stand-in providers.

Set `REPORT_AUTHOR`, `REPORT_INSTITUTE` and `REPORT_INTERNSHIP` in `.env` to print them on the report's title page.

## Structure

| Folder | Contents |
|---|---|
| `rag/` | Document loading, chunking, embeddings, FAISS and BM25 search, LLM clients, pipeline |
| `safeguards/` | Input validation, injection guard, grounding, abstention, output checks, retries and logging |
| `evaluation/` | Dataset, one module per metric group, fault injection, experiment runner |
| `dashboard/`, `app.py` | Ten-page Streamlit interface |
| `reports/` | PDF report generator |
| `tests/` | Automated tests, including every dashboard page |

## Design decisions

- **LangChain is not used.** The pipeline is short, and each safeguard must be switchable on its own.
- **The evaluator does not trust the app.** It classifies behaviour from the answer text and checks claims with its own logic.
- **The abstention threshold** comes from a separate 20-question set, not from the test cases.

## Known limitations

- The corpus is six short fictional documents. With 50 cases, one case is worth 2 points.
- Six cases still fail. Five are confident wrong answers, which human-review routing does not catch.
- The injection detector and the evaluator use patterns and thresholds, so unusual wording can fool them.
- Separating trusted and untrusted text in the prompt shows no effect in simulation, because the mock ignores prompt wording.
