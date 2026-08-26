"""CAFE-FND: a calibrated stacking ensemble of four traditional views for fake news detection.

Views:
  sgd_char     character n-grams (TF-IDF) -> logistic regression trained by SGD
  hgb_style    25 dense stylometric / affective features -> histogram gradient boosting
  svm_logodds  supervised log-odds term weighting (NBSVM style) -> calibrated linear SVM
  cnb_word     word TF-IDF -> complement naive Bayes

The meta-learner is a logistic regression on the four out-of-fold view probabilities.
Everything is classical machine learning; there are no embeddings and no neural networks.
"""
import re
import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin, clone
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import normalize
from sklearn.model_selection import StratifiedKFold, cross_val_predict


class LogOddsTermWeighting(BaseEstimator, TransformerMixin):
    """Supervised term weighting by the class log-odds of term presence (Wang and Manning, 2012).

    w(t) = |log( p(t|fake) / p(t|real) )|, with Laplace-smoothed presence probabilities
    estimated on the training documents only. With a linear classifier downstream the
    absolute value is equivalent to the signed NBSVM log-count ratio, since the classifier
    absorbs the sign into its coefficients.
    """

    def __init__(self, ngram_range=(1, 2), min_df=3, max_features=60000,
                 alpha=1.0, sublinear=True, l2=True):
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_features = max_features
        self.alpha = alpha
        self.sublinear = sublinear
        self.l2 = l2

    def fit(self, X, y):
        y = np.asarray(y)
        self.vec_ = CountVectorizer(ngram_range=self.ngram_range, min_df=self.min_df,
                                    max_features=self.max_features, binary=True)
        present = self.vec_.fit_transform(X)
        n_fake = max(int((y == 1).sum()), 1)
        n_real = max(int((y == 0).sum()), 1)
        df_fake = np.asarray(present[y == 1].sum(axis=0)).ravel()
        df_real = np.asarray(present[y == 0].sum(axis=0)).ravel()
        p_fake = (df_fake + self.alpha) / (n_fake + 2 * self.alpha)
        p_real = (df_real + self.alpha) / (n_real + 2 * self.alpha)
        self.weights_ = np.abs(np.log(p_fake / p_real))
        self.count_vec_ = CountVectorizer(vocabulary=self.vec_.vocabulary_,
                                          ngram_range=self.ngram_range)
        return self

    def transform(self, X):
        counts = self.count_vec_.transform(X).astype(np.float64)
        if self.sublinear:
            counts = counts.copy()
            counts.data = 1.0 + np.log(counts.data)
        out = counts @ sp.diags(self.weights_)
        if self.l2:
            out = normalize(out, norm="l2", axis=1)
        return out


_FUNCTION = set("the a an of to and in that is for on with as was are be by it "
                "this his her at from but not they you we he she".split())
_FIRST = set("i we me my our us mine ours".split())
_SECOND = set("you your yours yourself".split())
_THIRD = set("he she they them his her their its him".split())
_HEDGE = set("maybe perhaps possibly allegedly reportedly claim claims claimed "
             "rumor rumour apparently supposedly seemingly likely probably "
             "suggests purportedly".split())
_CLICKBAIT = set("shocking breaking unbelievable secret exposed wow incredible "
                 "insane outrageous bombshell stunning destroys slams epic "
                 "miracle terrifying horrifying watch revealed".split())
_POS = set("good great best win wins happy success peace strong support hope "
           "improve benefit positive agree honest truth growth".split())
_NEG = set("bad worst lie lies fake hoax fraud crisis attack fail fear angry "
           "corrupt scandal danger threat illegal evil hate".split())
_VOWELS = "aeiouy"

STYLO_NAMES = [
    "n_chars", "n_words", "n_sents", "avg_word_len", "avg_sent_len",
    "type_token_ratio", "r_exclaim", "r_question", "r_comma", "r_quote",
    "r_upper_word", "r_allcaps_word", "r_digit", "r_first", "r_second",
    "r_third", "r_hedge", "r_clickbait", "r_pos", "r_neg",
    "r_function", "flesch", "exclaim_per_sent", "caps_per_sent", "word_len_std",
]


def _syllables(word):
    word = word.lower()
    n = len(re.findall(r"[%s]+" % _VOWELS, word))
    if word.endswith("e") and n > 1:
        n -= 1
    return max(n, 1)


def _doc_features(text):
    text = text if isinstance(text, str) else ""
    n_chars = len(text)
    words = re.findall(r"[A-Za-z']+", text)
    nw = max(len(words), 1)
    sents = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    ns = max(len(sents), 1)
    lower = [w.lower() for w in words]
    wlens = [len(w) for w in words]
    avg_word_len = np.mean(wlens) if wlens else 0.0
    ttr = len(set(lower)) / nw
    exclaim = text.count("!")
    question = text.count("?")
    comma = text.count(",")
    quote = text.count('"') + text.count("'")
    upper_word = sum(1 for w in words if w[:1].isupper())
    allcaps = sum(1 for w in words if len(w) > 1 and w.isupper())
    digit = sum(c.isdigit() for c in text)

    def frac(s):
        return sum(1 for w in lower if w in s) / nw

    syl = sum(_syllables(w) for w in words)
    flesch = 206.835 - 1.015 * (nw / ns) - 84.6 * (syl / nw)
    return [
        n_chars, nw, ns, avg_word_len, nw / ns,
        ttr, exclaim / nw, question / nw, comma / nw, quote / nw,
        upper_word / nw, allcaps / nw, digit / max(n_chars, 1),
        frac(_FIRST), frac(_SECOND), frac(_THIRD), frac(_HEDGE),
        frac(_CLICKBAIT), frac(_POS), frac(_NEG), frac(_FUNCTION),
        flesch, exclaim / ns, allcaps / ns, np.std(wlens) if wlens else 0.0,
    ]


class StylometricFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray([_doc_features(t) for t in X], dtype=np.float64)


class CafeFnd(BaseEstimator, ClassifierMixin):
    """Two-layer stacking ensemble: four views, then a logistic-regression meta-learner
    fitted on their out-of-fold probabilities."""

    def __init__(self, n_folds=3, random_state=42):
        self.n_folds = n_folds
        self.random_state = random_state

    def _make_views(self):
        return {
            "sgd_char": Pipeline([
                ("v", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                      min_df=3, max_features=60000, sublinear_tf=True)),
                ("c", SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=30, random_state=0))]),
            "hgb_style": Pipeline([
                ("v", StylometricFeatures()),
                ("c", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                                     random_state=0))]),
            "svm_logodds": Pipeline([
                ("v", LogOddsTermWeighting()),
                ("c", CalibratedClassifierCV(LinearSVC(), method="sigmoid", cv=3))]),
            "cnb_word": Pipeline([
                ("v", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=60000,
                                      sublinear_tf=True)),
                ("c", ComplementNB())]),
        }

    def fit(self, X, y):
        X = list(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        skf = StratifiedKFold(self.n_folds, shuffle=True, random_state=self.random_state)
        views = self._make_views()
        self.view_names_ = list(views)
        oof = np.zeros((len(X), len(views)))
        self.views_ = {}
        for j, name in enumerate(self.view_names_):
            oof[:, j] = cross_val_predict(views[name], X, y, cv=skf, method="predict_proba")[:, 1]
            self.views_[name] = clone(views[name]).fit(X, y)
        self.meta_ = LogisticRegression(max_iter=1000).fit(oof, y)
        return self

    def view_probabilities(self, X):
        return np.column_stack([self.views_[n].predict_proba(X)[:, 1] for n in self.view_names_])

    def predict_proba(self, X):
        return self.meta_.predict_proba(self.view_probabilities(list(X)))

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
