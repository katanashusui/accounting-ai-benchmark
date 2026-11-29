# Accounting AI Benchmark

Research project for *Architecture of Computers* (CII3SE003CI), Winter Semester 2026/2027.

Paper: *Can AI Make Accountants' Work Easier? A Benchmark of Local and Cloud Language Models on Routine Accounting Tasks.*

**Research question:** To what extent can current large language models (LLMs) reduce the manual effort of routine accounting tasks, and how do models running locally on a consumer laptop compare with cloud models in accuracy, speed and resource use?

The benchmark has three tasks:

| Task | Input | What is measured |
|---|---|---|
| 1. Invoice data extraction | 40 invoices (English, Polish, European number format, EUR reverse charge) | 12 fields per invoice: field accuracy, share of invoices with every field correct |
| 2. Transaction categorisation | 100 purchase-ledger entries, 13 accounts | Accuracy (share assigned to the correct account) |
| 3. Error detection | The same ledger with **15 planted errors** of 6 types | Precision, recall, F1, and whether the error type was named correctly |

For every model it also records time per request, tokens, tokens per second, and (for the local model) memory use and the share of the model held by the GPU. Every task is repeated 3 times to measure consistency.

All companies, tax IDs and amounts are **fictional**, so no real client data is used. That is also why it is safe to send the data to cloud AIs.

---

## Folder contents

```
data/
  invoices_pdf/          40 invoices as PDF (for you, in the manual part)
  invoices_text/         the same invoices as text (what the AI models receive)
  chart_of_accounts.csv
  ledger_for_categorisation.csv
  ledger_for_review.csv
  answer_key/            correct answers
prompts/                 the exact instructions sent to every model (identical for all models)
scripts/
  generate_dataset.py    how the data was made (seeded, reproducible; you don't need to run it)
  run_benchmark_v2.py    sends the tasks to a model and saves the answers
  score.py               compares the answers with the answer key
manual_baseline/         the author's manual answers and times
results/                 the answers and score tables are saved here
```

The scripts need only Python 3, with nothing extra to install.

---

## Results (3 runs per model, run 20–26 November 2026)

| Metric | Llama 3.2 3B (local, Apple M2 8 GB) | GPT-OSS 120B (Groq) | Gemini 3.8 Flash (Google) | Manual (author) |
|---|---|---|---|---|
| Invoice field accuracy | 98.1% | 100% | 100% | 83.3% (100% ignoring legal forms) |
| Seconds per invoice (median) | 4.0 | 1.4 | 6.3 | 154 |
| Categorisation accuracy | 65.0% | 100% | 100% | 85% (20 entries) |
| Error detection precision / recall | 17.5% / 93.3% | 97.0% / 57.8% | 100% / 93.3% | 100% / 53.3% |

Full tables: `results/summary.csv`, `results/manual_comparison.csv` and the other CSV files in `results/`.

---

## How to reproduce (macOS)

Requirements: Python 3 (standard library only). For the local model: [Ollama](https://ollama.com/download).

**Local model**
```
ollama pull llama3.2:3b
python3 scripts/run_benchmark_v2.py --backend ollama --model llama3.2:3b
```

**Cloud models** (any OpenAI-compatible API; keys are read from environment variables and never stored)
```
export GROQ_API_KEY="..."
python3 scripts/run_benchmark_v2.py --backend openai --base-url https://api.groq.com/openai/v1 \
    --api-key-env GROQ_API_KEY --model openai/gpt-oss-120b --label gpt-oss-120b --sleep 3 \
    --reasoning-effort low --reasoning-tasks errors

export GEMINI_API_KEY="..."
python3 scripts/run_benchmark_v2.py --backend openai \
    --base-url https://generativelanguage.googleapis.com/v1beta/openai \
    --api-key-env GEMINI_API_KEY --model gemini-3.8-flash --sleep 2
```
The runner is resumable: if it stops (rate limit, network), run the same command again.

**Score**
```
python3 scripts/score.py
```

Notes:
- `scripts/run_benchmark_v2.py` is the version used for the cloud runs (it adds retry handling for rate limits, a fallback when a provider rejects JSON mode, and the reasoning-effort option). `scripts/run_benchmark.py` is the earlier version used for the local runs; both send identical prompts.
- For GPT-OSS on the ledger task, reasoning effort was set to "low" and JSON mode was not used, because at the default setting the model's hidden reasoning used up the output allowance and returned an empty answer.
- Model names change: Llama 3.3 70B (Groq) and Gemini 2.5 Flash were planned but were no longer available to new users in November 2026.
- Manual baseline: `manual_baseline/` holds the author's own answers and timings (one untimed practice invoice, INV_011, beforehand).

## Planted error types (task 3)
`duplicate` (3), `vat_calculation` (3), `gross_mismatch` (3), `wrong_vat_rate` (2), `wrong_account` (3), `date_outside_period` (1).

## Known limitations
- The invoices are synthetic and given to the models as text extracted from PDF. Scanned or photographed invoices (OCR) are not tested.
- 40 invoices and 100 ledger entries is a small sample, so results show tendencies, not precise population values.
- The manual baseline is one person, who is a student rather than an experienced accountant.
- Cloud models and their free limits change over time. The run dates are saved in every result file.
