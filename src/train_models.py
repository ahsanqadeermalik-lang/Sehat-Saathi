"""Model comparison on the REAL Kaggle symptom-disease patterns (symptom vector -> disease).

Evaluation = leave-one-pattern-out (138 unique patterns): every pattern is predicted by a model that
never saw it. Two settings: full symptom report, and an incomplete report (40% of symptoms dropped).
Families: classical ML + neural network (ANN/MLP) + unsupervised (K-Means, PCA, t-SNE).
"""
import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "results/figures"
sys.path.insert(0, str(Path(__file__).parent))
import triage as T


def models():
    return {
        "Bernoulli Naive Bayes": lambda: BernoulliNB(alpha=0.5),
        "Logistic Regression": lambda: LogisticRegression(C=5, max_iter=3000),
        "Linear SVM": lambda: LinearSVC(C=1.0),
        "KNN (k=3, Jaccard)": lambda: KNeighborsClassifier(3, metric="jaccard", weights="distance", algorithm="brute"),
        "Decision Tree": lambda: DecisionTreeClassifier(random_state=0),
        "Random Forest": lambda: RandomForestClassifier(200, random_state=0, n_jobs=2),
        "Extra Trees": lambda: ExtraTreesClassifier(200, random_state=0, n_jobs=2),
        "Soft-Voting Ensemble (LR+NB+RF)": lambda: VotingClassifier(
            [("lr", LogisticRegression(C=5, max_iter=3000)), ("nb", BernoulliNB(alpha=0.5)),
             ("rf", RandomForestClassifier(150, random_state=0, n_jobs=2))], voting="soft"),
        "ANN (MLP 128-64)": lambda: MLPClassifier((128, 64), alpha=1e-2, max_iter=600, random_state=0),
    }


def scores(m, x):
    if hasattr(m, "predict_proba"): return m.predict_proba(x)
    d = m.decision_function(x); return d


def main():
    pat = pd.read_csv(ROOT / "data/symptom_matrix.csv")
    X, y = pat[T.KEYS].values, pat.disease.values
    classes = np.array(sorted(set(y)))
    rng = np.random.RandomState(0)
    Xmask = X.copy()
    for i in range(len(X)):                                   # incomplete report: drop 40% of present symptoms
        on = np.where(X[i] == 1)[0]; drop = on[rng.rand(len(on)) < 0.4]
        if len(drop) == len(on): drop = drop[1:]
        Xmask[i, drop] = 0
    print(len(X), "patterns, avg symptoms", X.sum(1).mean().round(1), "-> masked", Xmask.sum(1).mean().round(1))
    rows = []
    for name, ctor in models().items():
        t0 = time.time(); res = {"full": [0, 0], "partial": [0, 0]}
        for i in range(len(X)):
            tr = np.ones(len(X), bool); tr[i] = False
            m = ctor().fit(X[tr], y[tr])
            for tag, Xe in (("full", X), ("partial", Xmask)):
                s = scores(m, Xe[i:i + 1])[0]; order = m.classes_[np.argsort(s)[::-1]]
                res[tag][0] += order[0] == y[i]; res[tag][1] += y[i] in order[:3]
        n = len(X)
        rows.append(dict(model=name, family="ANN" if "ANN" in name else "Classical ML", top1_full=res["full"][0] / n, top3_full=res["full"][1] / n,
                         top1_partial=res["partial"][0] / n, top3_partial=res["partial"][1] / n, seconds=round(time.time() - t0, 1)))
        print(f"{name:34s} full top1={rows[-1]['top1_full']:.3f} top3={rows[-1]['top3_full']:.3f} | partial top1={rows[-1]['top1_partial']:.3f} top3={rows[-1]['top3_partial']:.3f}")
    df = pd.DataFrame(rows).sort_values("top1_full", ascending=False)
    df.to_csv(RES / "disease_models.csv", index=False)

    d = df.sort_values("top1_partial")
    fig, ax = plt.subplots(figsize=(8.5, 4.8)); h = .38; y_ = np.arange(len(d))
    ax.barh(y_ + h / 2, d.top1_full, h, label="full symptom report", color="#0f6b57")
    ax.barh(y_ - h / 2, d.top1_partial, h, label="incomplete report (40% dropped)", color="#d9892b")
    ax.set_yticks(y_); ax.set_yticklabels(d.model, fontsize=8); ax.set_xlim(0, 1); ax.set_xlabel("top-1 accuracy (leave-one-pattern-out)")
    ax.legend(loc="lower right", fontsize=8); ax.grid(axis="x", alpha=.3); plt.tight_layout(); plt.savefig(FIG / "disease_model_comparison.png", dpi=170); plt.close()

    # ---- unsupervised ----
    yi = pd.Categorical(y, categories=classes).codes
    km = KMeans(len(classes), n_init=10, random_state=0).fit(X)
    un = dict(kmeans_k21_silhouette=float(silhouette_score(X, km.labels_)), kmeans_k21_ARI=float(adjusted_rand_score(yi, km.labels_)),
              kmeans_k21_NMI=float(normalized_mutual_info_score(yi, km.labels_)))
    print(un); json.dump(un, open(RES / "unsupervised.json", "w"), indent=2)
    p2 = PCA(2, random_state=0).fit_transform(X)
    t2 = TSNE(2, perplexity=15, random_state=0, init="pca").fit_transform(X)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for a, Z, t in ((ax[0], p2, "PCA (2-D)"), (ax[1], t2, "t-SNE (2-D)")):
        a.scatter(Z[:, 0], Z[:, 1], c=yi, cmap="tab20", s=22); a.set_title(t + " - colour = true disease"); a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); plt.savefig(FIG / "unsupervised_clusters.png", dpi=150)


if __name__ == "__main__":
    main()
