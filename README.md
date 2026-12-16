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
src/baseline.py                    TF-IDF (char 1-5 + word 1-2) + LogReg / LinearSVC, 5-fold GroupKFold
notebooks/02_improved_pipeline.ipynb  v2: style features + ensemble + prompt-group recovery + Hungarian assignment
scripts/build_notebook.py          regenerates the notebook (edit code there, then re-execute)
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
| 3 | + stylometric features (LogReg) | 0.376 | punctuation, lengths, typography |
| 4 | + ComplementNB blend (w=0.05) | 0.379 | NB alone 0.255, tiny gain |
| 5 | + prompt-group clustering + Hungarian | **0.490** | all rows kept; 0.448 with 30% rows dropped, 0.439 with 50% dropped |

### Key finding: prompt groups
Every prompt is answered by 18 *different* models, so inside one prompt group each author appears at most once.
Clustering texts by topic (TF-IDF -> SVD -> average-link, distance threshold 0.85) recovers train prompts with
ARI = 0.99; a one-to-one assignment (Hungarian) over the group then adds **+0.05 to +0.11** balanced accuracy.
Since the hidden test mix is unbalanced, the dropped-rows numbers are the realistic estimate.

### Weakest classes (per-class recall, CV)
claude-fable-5 0.21, glm-5.3 0.23, glm-5.3-flash 0.27; main confusions are within a family
(gemini-3.7 <-> 3.8-flash, glm-5.3 <-> flash, gpt-5.6 luna/sol/terra).

## Ideas / TODO

- Sibling-pair specialists (gemini flash trio, glm pair, gpt-5.6 trio, claude): dedicated binary/ternary classifiers.
- Use *within-group relative* features (a text vs. the other 17 answers to the same prompt) to cancel topic effects.
- Probability calibration (temperature) before the Hungarian step; prior correction for the shifted test mix.
- Transformer embeddings (DeBERTa / ModernBERT) fine-tuned with grouped CV.
- Model-family confusion analysis (Claude vs Claude versions, Gemini flash variants are likely the hardest).
- Final: ensemble, with class-prior handling for the shifted test mix.
