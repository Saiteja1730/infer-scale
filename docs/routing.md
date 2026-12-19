# Model routing

The router answers one question per request: given what the query looks like,
what is actually available, and what each option would cost, which model should
serve it, and why. Every decision is returned with its reasons, stored on the
request record, and shown on the Model Router page.

## Policy: `complexity-tier-v1`

1. Predict query complexity: `simple`, `moderate` or `complex`.
2. Map it to a target tier: simple -> small (<=1B), moderate -> medium (1-4B),
   complex -> large (>4B).
3. Score every available candidate:

   `score = |tier - target tier| + predicted_latency / 10s + penalties`

   Penalties: `+2` for a simulated provider (it runs no model), `+5` when the
   request's theoretical KV cache does not fit the memory budget.
4. Take the lowest score. If the caller pinned a provider or model, the router
   evaluates only that candidate and explains the pin instead of overriding it.

When only one real model is available the router cannot change the model, and
it says so in the decision (`mode: single-model`, plus a note about the missing
tier). Complexity then still sets the expected cost and the memory estimate the
scheduler uses. That is the current state on a single-model box: honest rather
than theatrical.

## Complexity classifier

Features (`backend/app/routing/features.py`, one implementation shared by
training and serving): prompt tokens, length, word and sentence counts, question
marks, code signals (fences, inline code, keywords), maths signals, reasoning
markers, constraint count, supplied-context tokens, conversation depth, task
type (nine classes), vocabulary statistics, instruction-verb count and an
explicit output-size hint.

**Data.** Prompts are real and human-written, from five public datasets:
oasst1 (chat), Databricks Dolly-15k (task instructions, some with a document),
GSM8K (maths word problems), MBPP and HumanEval (code problems). 72 further
prompts were written for this project to cover hard, multi-part work. Sources,
licences and counts are in `ml/datasets/data/dataset_card.md`.

**Labels are synthetic.** They come from `ml/datasets/complexity_rubric.py`, a
documented weighted rubric with fixed thresholds. They are not human annotations
and not production traffic. A classifier trained on them learns to reproduce the
rubric. That is stated everywhere the labels surface.

**Training.** `ml/training/train_complexity_classifier.py` fits logistic
regression, random forest and XGBoost, each twice: on tabular features, and on
tabular features plus a 384-dimension `all-MiniLM-L6-v2` embedding. Splits are
70/15/15, stratified. The champion is picked by validation macro-F1.

Measured on the held-out test split (287 rows):

| model | features | test accuracy | test macro-F1 |
| --- | --- | --- | --- |
| **XGBoost (selected)** | tabular | **0.969** | **0.963** |
| XGBoost | tabular + embedding | 0.958 | 0.949 |
| logistic regression | tabular | 0.951 | 0.941 |
| random forest | tabular | 0.951 | 0.933 |
| logistic regression | tabular + embedding | 0.861 | 0.831 |

Per class (selected model): simple P/R/F1 0.983/0.978/0.980, moderate
0.939/0.951/0.945, complex 0.964/0.964/0.964.

**The independent check.** 48 prompts were labelled by hand without using the
rubric. Accuracy 0.750, macro-F1 0.739. The failure mode is visible in the
numbers: complex recall 0.44 with precision 1.00. The model under-calls
"complex", because only ~9% of rubric labels are complex, so the cheap mistake
(sending a hard query to a smaller tier) is the one it makes most often. The
disagreements are listed in `ml/artifacts/complexity_metrics.json` rather than
summarised away.

Embeddings made the model worse at this dataset size (1,323 training rows).
They are kept in the comparison and the serving path uses the tabular champion;
the embedding variant is only used when the champion itself was trained with
them.

## Latency predictor

`ml/benchmarks/measure_latency.py` measures real generation on this machine:
the local Qwen2.5-0.5B-Instruct Q4_K_M GGUF, executed on CPU by llama.cpp, timed
with a wall clock. The grid varies prompt length (short/medium/long), output
budget (32/64/128 tokens) and concurrency (1-3, one llama.cpp context per
in-flight request), which is 126 recorded requests so far.

`ml/training/train_latency_predictor.py` fits ridge, random forest and gradient
boosting on those rows, with splits grouped by run id so a repeat of the same
configuration cannot land on both sides. Features include interaction terms
(tokens x concurrency), because latency is close to linear in both.

Measured on 26 held-out rows:

| model | MAE | RMSE | R2 |
| --- | --- | --- | --- |
| **gradient boosting (selected)** | **853 ms** | **1266 ms** | **0.931** |
| random forest | 1184 ms | — | 0.90 |
| ridge | 1765 ms | — | 0.81 |
| documented heuristic | 3800 ms | 4567 ms | 0.105 |

Time-to-first-token is fitted separately and is weaker: MAE 1101 ms, R2 0.355.
Every prediction carries its basis (`measured-regression` or `heuristic`), the
training row count, the measured MAE, and a caveat. With no artifact the
heuristic answers and says so. These are measurements of one box and one model;
they do not transfer to other hardware without re-measuring.

## Endpoints

| method | path | what it returns |
| --- | --- | --- |
| GET | `/api/v1/router/info` | classifier and predictor status, models, tiers |
| POST | `/api/v1/router/decide` | a full decision for a query, without generating |
| GET | `/api/v1/router/stats` | complexity distribution, models served, admission outcomes, recent decisions, metrics |

The same decision is attached to every completion response (`routing`) and the
stream's `meta` event, and stored on the request row.
