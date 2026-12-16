"""Baseline: TF-IDF (char + word n-grams) + linear models, grouped CV by prompt_id.

Each prompt is answered by all 18 models, so we split by prompt_id
to avoid topic leakage between train and validation folds.
"""
import sys
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

train = pd.read_csv("data/train.csv")
y = train["model"].values
groups = train["prompt_id"].values


def make_features(fit_texts, texts_list):
    # lowercase=False keeps capitalization / punctuation style, a strong signal
    char = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=3,
                           sublinear_tf=True, lowercase=False, max_features=300_000)
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                           sublinear_tf=True, lowercase=False,
                           token_pattern=r"(?u)\b\w+\b|[^\w\s]")
    char.fit(fit_texts); word.fit(fit_texts)
    return [hstack([char.transform(t), word.transform(t)]).tocsr() for t in texts_list]


models = {
    "logreg": lambda: LogisticRegression(C=20, max_iter=2000),
    "linearsvc": lambda: LinearSVC(C=0.5),
}

gkf = GroupKFold(n_splits=5)
for name, mk in models.items():
    oof = np.empty(len(train), dtype=object)
    for tr, va in gkf.split(train, y, groups):
        Xtr, Xva = make_features(train.text.iloc[tr], [train.text.iloc[tr], train.text.iloc[va]])
        clf = mk().fit(Xtr, y[tr])
        oof[va] = clf.predict(Xva)
    print(f"{name}: balanced acc = {balanced_accuracy_score(y, oof):.4f}", flush=True)
