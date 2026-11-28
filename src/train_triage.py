"""Train the symptom extractor, fit P(symptom|disease) and evaluate the interactive triage.

Honest evaluation: the Kaggle file has only ~138 UNIQUE symptom patterns (the rest are copies), so we use
leave-one-pattern-out testing: the held-out pattern is never seen when fitting theta, and the simulated
patient answers yes/no exactly according to that held-out pattern.
Outputs: models/triage.joblib, results/triage_eval.json, results/figures/triage_*.png
"""
import json
import random
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).parent))
import triage as T
from preprocess import normalize

ROOT = Path(__file__).resolve().parent.parent
RES, FIG, MODELS = ROOT / "results", ROOT / "results/figures", ROOT / "models"
for p in (RES, FIG, MODELS): p.mkdir(exist_ok=True, parents=True)


def Y(df):
    y = np.zeros((len(df), len(T.KEYS)), dtype=int)
    for r, s in enumerate(df.symptoms.fillna("")):
        for k in filter(None, s.split(";")): y[r, T.K2I[k]] = 1
    return y


def main():
    out = {}
    pat = pd.read_csv(ROOT / "data/symptom_matrix.csv")
    classes = sorted(pat.disease.unique())
    nlu = pd.read_csv(ROOT / "data/nlu_sentences.csv"); hard = pd.read_csv(ROOT / "data/nlu_hard_test.csv")
    for d in (nlu, hard): d["clean"] = d.text.map(normalize)
    tr, te = train_test_split(nlu, test_size=0.2, random_state=0)

    # ---- 1. symptom extractor ----------------------------------------------------------
    ext = Pipeline([("tf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
                    ("clf", OneVsRestClassifier(LogisticRegression(C=20, max_iter=3000), n_jobs=2))]).fit(tr.clean, Y(tr))
    theta = T.fit_theta(pat, classes)
    bundle = dict(extractor=ext, theta=theta, classes=classes, threshold=0.5)
    joblib.dump(bundle, MODELS / "triage.joblib")
    tri = T.Triage(bundle=bundle)
    for name, df in [("test", te), ("hard", hard)]:
        yt = Y(df); yml = (ext.predict_proba(df.clean) >= 0.5).astype(int)
        ycb = np.zeros_like(yt)
        for r, t in enumerate(df.text):
            for k in tri.extract(t): ycb[r, T.K2I[k]] = 1
        out[f"extractor_{name}_microF1_ml_only"] = round(f1_score(yt, yml, average="micro"), 4)
        out[f"extractor_{name}_microF1_ml_plus_phrases"] = round(f1_score(yt, ycb, average="micro"), 4)
        out[f"extractor_{name}_exact_set_match"] = round(float((ycb == yt).all(1).mean()), 4)
    neg = hard[hard.symptoms.isna()]
    out["non_health_sentences_with_no_symptom_found"] = f"{sum(len(tri.extract(t)) == 0 for t in neg.text)}/{len(neg)}"
    from lexicon import OOD_RO, OOD_UR
    ood = OOD_UR + OOD_RO
    out["held_out_ood_no_symptom_found"] = f"{sum(len(tri.extract(t)) == 0 for t in ood)}/{len(ood)}"
    print(out)

    # ---- 2. leave-one-pattern-out simulated dialogue evaluation -----------------------
    rng = random.Random(5)
    first_utts = {k: SYMPTOMS_UTT for k, SYMPTOMS_UTT in ((k, v) for k, v in T.SYMPTOMS.items())}

    def run(max_q, stop_conf):
        T.MAX_Q, T.STOP_CONF = max_q, stop_conf
        top1 = top3 = 0; qs = []
        for i in range(len(pat)):
            row = pat.iloc[i]; truth = row.disease
            rest = pat.drop(index=i)
            th = T.fit_theta(rest, classes)
            eng = T.Triage(bundle=dict(extractor=ext, theta=th, classes=classes))
            have = [k for k in T.KEYS if row[k] == 1]
            first = random.Random(i).choice(have)
            ur, ro = T.SYMPTOMS[first]
            utter = random.Random(i + 1).choice(ur + ro)
            resp = eng.step(None, text=utter); g = 0
            while resp["type"] in ("question", "safety") and g < 30:
                g += 1
                if resp["type"] == "safety": resp = eng.step(resp["state"], safety="no"); continue
                k = resp["symptom"]
                resp = eng.step(resp["state"], answer=dict(symptom=k, value="yes" if k in have else "no"))
            if resp["type"] != "result":
                qs.append(0); continue
            labels = [p["label"] for p in resp["predictions"]]
            top1 += labels[0] == truth; top3 += truth in labels; qs.append(resp["state"]["n_q"])
        n = len(pat)
        return top1 / n, top3 / n, float(np.mean(qs))

    rows = []
    for q in [0, 1, 2, 3, 4, 6, 8, 10, 12]:
        a1, a3, aq = run(q, 2.0)                      # exactly q questions (never stop early)
        rows.append((q, a1, a3)); print(f"{q:2d} questions: top-1 {a1:.3f}  top-3 {a3:.3f}")
    a1, a3, aq = run(10, 0.70); print(f"default rule: top-1 {a1:.3f} top-3 {a3:.3f} avg questions {aq:.2f}")
    T.MAX_Q, T.STOP_CONF = 10, 0.70
    out["triage_eval_patterns"] = len(pat)
    out["top1_by_questions"] = {str(q): round(a, 3) for q, a, _ in rows}
    out["top3_by_questions"] = {str(q): round(a, 3) for q, _, a in rows}
    out["default_rule"] = dict(top1=round(a1, 3), top3=round(a3, 3), avg_questions=round(aq, 2))
    json.dump(out, open(RES / "triage_eval.json", "w"), indent=2)

    plt.figure(figsize=(6.4, 3.9))
    plt.plot([q for q, _, _ in rows], [a * 100 for _, a, _ in rows], marker="o", color="#0f6b57", label="top-1")
    plt.plot([q for q, _, _ in rows], [a * 100 for _, _, a in rows], marker="s", color="#d9892b", label="top-3")
    plt.xlabel("follow-up questions asked"); plt.ylabel("accuracy (%)"); plt.legend(); plt.grid(alpha=.3)
    plt.title("Interactive triage - leave-one-pattern-out"); plt.tight_layout(); plt.savefig(FIG / "triage_questions.png", dpi=150)


if __name__ == "__main__":
    main()
