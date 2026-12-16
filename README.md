# Kaggle: Name That LLM

Authorship attribution of short passages: given a 40–250 word text, predict which of
**18 frontier LLMs** wrote it (OpenAI, Google, Anthropic, Qwen, ZAI, Moonshot).
Metric: **balanced accuracy** (macro recall). Code competition, output is `submission.parquet`.

Goals of this repo: learn the techniques properly, keep a clean log of experiments,
and try to win.

## Data facts (from EDA)

- `train.csv`: 2699 passages, 150 prompts x 18 models (about 150 per model, balanced).
- Every prompt is answered by **all** models -> validation must be **grouped by `prompt_id`**
  (`GroupKFold`), otherwise topic leaks between folds and CV is over-optimistic.
- `test.csv` has no `prompt_id`; the test class mix is unequal and differs on public/private LB.
- Mean length is 100-125 words per model; length differs a bit by model but is a weak feature alone.

## Layout

```
src/baseline.py   TF-IDF (char 1-5 + word 1-2) + LogReg / LinearSVC, 5-fold GroupKFold
data/             competition files (git-ignored, download from Kaggle)
```

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install pandas scikit-learn pyarrow scipy
# put train.csv / test.csv into data/
.venv/bin/python src/baseline.py
```

## Experiment log

| # | Approach | CV balanced acc (GroupKFold by prompt) | Notes |
|---|----------|----------------------------------------|-------|
| 1 | TF-IDF char+word + LogReg (C=20) | 0.353 | chance = 0.056 |
| 2 | TF-IDF char+word + LinearSVC | 0.342 | |

## Ideas / TODO

- Stylometric features: punctuation (em-dash, colons, quotes), sentence/word length stats, markdown, lists.
- Naive Bayes / NB-SVM, calibrated probability ensembles.
- Transformer embeddings (DeBERTa / ModernBERT) fine-tuned with grouped CV.
- Model-family confusion analysis (Claude vs Claude versions, Gemini flash variants are likely the hardest).
- Final: ensemble, with class-prior handling for the shifted test mix.
