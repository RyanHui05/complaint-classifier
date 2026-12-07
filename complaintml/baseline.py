"""Baseline text classifier: TF-IDF on word 1-2 grams + multinomial logistic regression.

(Character n-grams were tried in the design but need ~8 GB on 222k long narratives; word n-grams are the
standard strong baseline for this kind of text and fit in memory.)
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class TfidfLogReg:
    def __init__(self, C=4.0, max_words=200_000, class_weight=None):
        self.C, self.class_weight = C, class_weight
        self.words = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=max_words, sublinear_tf=True,
                                     token_pattern=r"(?u)\b[a-z][a-z]+\b", dtype=np.float32)
        self.clf = None

    def fit(self, texts, y):
        X = self.words.fit_transform(texts)
        self.clf = LogisticRegression(C=self.C, max_iter=300, class_weight=self.class_weight, solver="saga",
                                      tol=1e-3, random_state=0)
        self.clf.fit(X, y)
        return self

    def logits(self, texts) -> np.ndarray:
        """Decision scores; softmax of these equals predict_proba for the multinomial model."""
        return self.clf.decision_function(self.words.transform(texts))

    def vocabulary(self) -> set:
        return {t for t in self.words.vocabulary_ if " " not in t}

    def top_terms(self, labels, k=12):
        """Highest-weight word features per class, for the model card."""
        names = self.words.get_feature_names_out()
        return {lab: [names[j] for j in np.argsort(-self.clf.coef_[i])[:k]] for i, lab in enumerate(labels)}
