"""Builds notebooks/02_improved_pipeline.ipynb (run: python scripts/build_notebook.py)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s))

md("""# Name That LLM — improved pipeline (v2)

Lightweight, CPU-only, runs locally and on Kaggle. Changes vs the baseline (`src/baseline.py`):

1. **Grouped CV** by `prompt_id` (no topic leakage).
2. **Stylometric features** (punctuation, lengths, markdown, typography) next to TF-IDF.
3. **Ensemble** of LogReg on TF-IDF+style and Complement Naive Bayes on char n-grams.
4. **Prompt-group recovery**: every prompt is answered by *different* models (at most one text per model per prompt).
   We cluster test texts by topic to recover the prompt groups, then assign authors **jointly**
   with the Hungarian algorithm (each model used at most once per group).
   Idea inspired by the public "Deep Forensic EDA" notebook; implementation here is our own.

Each section reports a CV score so every change is measurable.""")

code('''import os, re, time, warnings
import numpy as np, pandas as pd
from pathlib import Path
from scipy.sparse import hstack, csr_matrix
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score, adjusted_rand_score, confusion_matrix
warnings.filterwarnings("ignore")

ON_KAGGLE = Path("/kaggle/input").exists()
DATA = Path("/kaggle/input/competitions/name-that-llm") if ON_KAGGLE else next(p for p in [Path("data"), Path("../data")] if p.exists())
OUT = Path("/kaggle/working") if ON_KAGGLE else Path(".")
train = pd.read_csv(DATA / "train.csv"); test = pd.read_csv(DATA / "test.csv")
LABELS = sorted(train.model.unique()); K = len(LABELS)
yi = train.model.map({m: i for i, m in enumerate(LABELS)}).values
print(train.shape, test.shape, K)''')

md("## 1. Features: TF-IDF + stylometry")
code('''def style_features(texts):
    rows = []
    for t in texts:
        w = t.split(); n = max(len(t), 1); nw = max(len(w), 1)
        sents = [s for s in re.split(r"(?<=[.!?])\\s+", t) if s]
        sl = [len(s.split()) for s in sents] or [0]
        rows.append([
            np.log1p(len(t)), np.log1p(nw), np.mean([len(x) for x in w]) if w else 0,
            np.mean(sl), np.std(sl), len(sents),
            *[t.count(c) / n * 1000 for c in [",", ".", ";", ":", "—", "–", "-", "(", '"', "“", "'", "’", "?", "!", "*", "#", "\\n"]],
            sum(c.isupper() for c in t) / n * 100, sum(c.isdigit() for c in t) / n * 100,
            sum(ord(c) > 127 for c in t) / n * 100,
            len(set(x.lower() for x in w)) / nw,                       # type-token ratio
            t.count("\\n\\n"), int(t.rstrip().endswith((".", "!", "?", '"', "”"))),
        ])
    return np.array(rows, dtype=float)

class Feats:
    """Fit on train part only; returns sparse matrices for the two model views."""
    def fit(self, texts):
        self.ch = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=3, sublinear_tf=True,
                                  lowercase=False, max_features=300_000).fit(texts)
        self.wd = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=False,
                                  token_pattern=r"(?u)\\b\\w+\\b|[^\\w\\s]").fit(texts)
        self.cv = CountVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, lowercase=False,
                                  max_features=200_000).fit(texts)
        self.sc = StandardScaler().fit(style_features(texts))
        return self
    def lr_view(self, texts):
        s = np.clip(self.sc.transform(style_features(texts)), -5, 5) * 0.15
        return hstack([self.ch.transform(texts), self.wd.transform(texts), csr_matrix(s)]).tocsr()
    def nb_view(self, texts):
        return self.cv.transform(texts)''')

md("## 2. Grouped CV — out-of-fold probabilities for each model")
code('''folds = list(GroupKFold(5).split(train, yi, train.prompt_id))
oof_lr = np.zeros((len(train), K)); oof_nb = np.zeros((len(train), K))
t0 = time.time()
for a, b in folds:
    F = Feats().fit(train.text.iloc[a])
    lr = LogisticRegression(C=20, max_iter=300).fit(F.lr_view(train.text.iloc[a]), yi[a])
    oof_lr[b] = lr.predict_log_proba(F.lr_view(train.text.iloc[b]))
    nbm = ComplementNB(alpha=0.3).fit(F.nb_view(train.text.iloc[a]), yi[a])
    # ComplementNB scores are not calibrated: turn them into a softmax with a temperature
    jl = nbm.predict_log_proba(F.nb_view(train.text.iloc[b]))
    oof_nb[b] = jl
    print(f"fold done {time.time()-t0:.0f}s", flush=True)
ba = lambda P: balanced_accuracy_score(yi, P.argmax(1))
print(f"LogReg (tfidf+style): {ba(oof_lr):.4f}   ComplementNB: {ba(oof_nb):.4f}")''')

md("""## 3. Ensemble weights

Blend log-probabilities. NB outputs are over-confident, so we compare a few weights and keep the best on CV.""")
code('''def norm(L): return L - logsumexp(L, axis=1, keepdims=True)
res = {}
for w in [0, 0.05, 0.1, 0.2, 0.35, 0.5]:
    res[w] = ba(norm(oof_lr) + w * norm(oof_nb))
print(pd.Series(res).round(4).to_string())
W_NB = max(res, key=res.get); print("best NB weight:", W_NB)
oof_ens = norm(oof_lr) + W_NB * norm(oof_nb)''')

md("""## 4. Recovering prompt groups

Texts answering the same prompt share topic vocabulary. We embed with TF-IDF (content words) → SVD, then
average-link agglomerative clustering with a distance threshold (unknown number of prompts in test).
The threshold is tuned by Adjusted Rand Index on ALL of train (and a 70% subsample) so the clustering scale
matches the real test (~4000 rows). Tuning per CV fold (~30 prompts) gave thr=0.85, which fell apart at test
scale (ARI 0.24; LB 0.351). Clusters > 18 rows are impossible, so they are recursively re-split.""")
code('''topic_vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2, max_df=0.3)
topic_vec.fit(pd.concat([train.text, test.text]))

def split_big(Z, cl, cap=K, rounds=3):
    """Clusters larger than 18 are impossible (one answer per model per prompt) -> re-split them."""
    for _ in range(rounds):
        out, nxt = cl.copy(), cl.max() + 1
        for c in np.unique(cl):
            idx = np.where(cl == c)[0]
            if len(idx) > cap:
                sub = AgglomerativeClustering(n_clusters=int(np.ceil(len(idx) / cap)), metric="cosine",
                                              linkage="average").fit_predict(Z[idx])
                for s_ in np.unique(sub):
                    out[idx[sub == s_]] = nxt; nxt += 1
        cl = out
    return cl

def group_prompts(texts, thr, dims=100):
    n = len(texts)
    if n < 3: return np.zeros(n, int)
    X = topic_vec.transform(texts)
    d = min(dims, X.shape[1] - 1, n - 1)
    Z = TruncatedSVD(d, random_state=0).fit_transform(X)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    cl = AgglomerativeClustering(n_clusters=None, distance_threshold=thr, metric="cosine",
                                 linkage="average").fit_predict(Z)
    return split_big(Z, cl)

# IMPORTANT: cluster at the scale of the real test (thousands of rows, ~200 prompts), NOT per CV fold.
# Per-fold (~30 prompts) tuning picked thr=0.85, which collapses at test scale (ARI 0.99 -> 0.24).
rng = np.random.RandomState(0)
rows = []
for thr in [0.3, 0.4, 0.5, 0.6, 0.7]:
    aris, over = [], []
    for keep in [1.0, 0.7]:
        b = np.sort(rng.choice(len(train), int(len(train) * keep), replace=False))
        cl = group_prompts(train.text.iloc[b], thr)
        aris.append(adjusted_rand_score(train.prompt_id.iloc[b], cl)); over.append(np.bincount(cl).max())
    rows.append((thr, np.mean(aris), max(over)))
g = pd.DataFrame(rows, columns=["thr", "ARI", "max_cluster"]).round(3); print(g.to_string(index=False))
THR = g.loc[g.ARI.idxmax(), "thr"]; print("threshold:", THR)''')

md("""## 5. Joint (Hungarian) assignment inside each group

Within a recovered group each model should appear at most once, so we maximise the total log-probability
under a one-to-one constraint. Groups larger than 18 are impossible → keep plain argmax for them.""")
code('''def joint_assign(P, cl, cap=K):
    pred = P.argmax(1).copy()
    for c in np.unique(cl):
        idx = np.where(cl == c)[0]
        if len(idx) < 2 or len(idx) > cap: continue
        r, cc = linear_sum_assignment(-P[idx]); pred[idx[r]] = cc
    return pred

def eval_joint(P, thr, keep_frac=None, seed=1):
    rng = np.random.RandomState(seed)
    b = np.arange(len(train)) if not keep_frac else np.sort(rng.choice(len(train), int(len(train) * keep_frac), replace=False))
    cl = group_prompts(train.text.iloc[b], thr)       # one clustering over all rows = test-like scale
    pa, pj = P[b].argmax(1), joint_assign(P[b], cl)
    return balanced_accuracy_score(yi[b], pa), balanced_accuracy_score(yi[b], pj)

for kf in [None, 0.7, 0.5]:
    a, j = eval_joint(oof_ens, THR, kf)
    print(f"rows kept={kf or 1.0:>4}: argmax={a:.4f} -> joint={j:.4f}  (+{j-a:.4f})")''')

md("## 6. Where do we still fail? (per-class recall + top confusions)")
code('''pj_all = joint_assign(oof_ens, group_prompts(train.text, THR))
cm = confusion_matrix(yi, pj_all, normalize="true")
rec = pd.Series(np.diag(cm), index=LABELS).sort_values()
print(rec.round(2).to_string())
off = [(LABELS[i], LABELS[j], cm[i, j]) for i in range(K) for j in range(K) if i != j]
print("\\ntop confusions:"); [print(f"  {a} -> {b}: {v:.2f}") for a, b, v in sorted(off, key=lambda x: -x[2])[:8]]''')

md("## 7. Fit on full train, predict test, write `submission.parquet`")
code('''F = Feats().fit(train.text)
lr = LogisticRegression(C=20, max_iter=300).fit(F.lr_view(train.text), yi)
nbm = ComplementNB(alpha=0.3).fit(F.nb_view(train.text), yi)
P = norm(lr.predict_log_proba(F.lr_view(test.text))) + W_NB * norm(nbm.predict_log_proba(F.nb_view(test.text)))
cl = group_prompts(test.text, THR)
print("test clusters:", len(np.unique(cl)), "max size:", np.bincount(cl).max())
pred = joint_assign(P, cl)
sub = pd.DataFrame({"id": test["id"], "model": [LABELS[i] for i in pred]})
assert sub.id.is_unique and sub.model.isin(LABELS).all() and sub.notna().all().all() and len(sub) == len(test)
sub.to_parquet(OUT / "submission.parquet", index=False)
print(sub.model.value_counts().head(), "\\nsaved", OUT / "submission.parquet")''')

nbf.write(nb, "notebooks/02_improved_pipeline.ipynb")
