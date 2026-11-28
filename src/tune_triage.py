"""Tune leak + temperature of the Naive-Bayes triage on (a) noisy leave-one-pattern-out and
(b) an independent hand-written 'textbook patient' benchmark (NOT from the Kaggle file)."""
import sys, itertools, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import triage as T
KEYS, K2I = T.KEYS, T.K2I
pat = pd.read_csv(ROOT / "data/symptom_matrix.csv"); classes = sorted(pat.disease.unique())
TEXTBOOK = {
 "allergy": [["sneezing","watering_eyes","itching","skin_rash"],["runny_nose","sneezing","redness_of_eyes","itching"],["skin_rash","itching","throat_irritation"]],
 "gerd": [["acidity","indigestion","chest_pain","vomiting"],["acidity","throat_irritation","nausea"],["indigestion","abdominal_pain","acidity"]],
 "peptic_ulcer": [["abdominal_pain","indigestion","nausea","loss_of_appetite"],["abdominal_pain","vomiting","acidity"],["abdominal_pain","indigestion","weight_loss"]],
 "diabetes": [["polyuria","excessive_hunger","fatigue","weight_loss"],["polyuria","blurred_vision","fatigue","irregular_sugar"],["excessive_hunger","polyuria","lack_of_concentration"]],
 "gastroenteritis": [["diarrhoea","vomiting","dehydration","abdominal_pain"],["diarrhoea","nausea","fever"],["vomiting","diarrhoea","sunken_eyes"]],
 "asthma": [["breathlessness","cough","phlegm","chest_pain"],["breathlessness","cough","fatigue"],["breathlessness","phlegm","fast_heart_rate"]],
 "hypertension": [["headache","dizziness","chest_pain","lack_of_concentration"],["headache","dizziness","fast_heart_rate"],["headache","blurred_vision","dizziness"]],
 "migraine": [["headache","nausea","blurred_vision","irritability"],["headache","vomiting","pain_behind_eyes"],["headache","nausea","depression"]],
 "stroke": [["weakness_one_side","headache","altered_sensorium","loss_of_balance"],["weakness_one_side","blurred_vision","dizziness"],["weakness_one_side","loss_of_balance","altered_sensorium"]],
 "jaundice": [["yellowing","dark_urine","vomiting","fatigue"],["yellowing","itching","weight_loss","loss_of_appetite"],["yellowing","abdominal_pain","dark_urine"]],
 "malaria": [["chills","fever","sweating","headache"],["chills","fever","vomiting","body_ache"],["fever","sweating","nausea","chills"]],
 "chickenpox": [["skin_rash","fever","itching","fatigue"],["red_spots","itching","fever","headache"],["skin_rash","itching","loss_of_appetite"]],
 "dengue": [["fever","headache","pain_behind_eyes","joint_pain"],["fever","body_ache","skin_rash","nausea"],["fever","joint_pain","vomiting","fatigue"]],
 "typhoid": [["fever","headache","abdominal_pain","loss_of_appetite"],["fever","constipation","fatigue","nausea"],["fever","diarrhoea","headache","chills"]],
 "hepatitis_a": [["yellowing","nausea","vomiting","dark_urine"],["fatigue","loss_of_appetite","abdominal_pain","yellowing"],["nausea","fever","joint_pain","yellowing"]],
 "tuberculosis": [["cough","blood_in_sputum","weight_loss","fever"],["cough","sweating","weight_loss","fatigue"],["cough","phlegm","loss_of_appetite","chills"]],
 "common_cold": [["runny_nose","sneezing","cough","congestion"],["throat_irritation","runny_nose","headache","fever"],["congestion","sneezing","cough","body_ache"]],
 "pneumonia": [["cough","fever","breathlessness","chest_pain"],["cough","phlegm","fever","chills"],["breathlessness","fast_heart_rate","fever","cough"]],
 "heart_attack": [["chest_pain","sweating","breathlessness","nausea"],["chest_pain","sweating","dizziness","cold_hands_feet"],["chest_pain","breathlessness","fatigue"]],
 "hypothyroidism": [["fatigue","weight_gain","cold_hands_feet","constipation"],["enlarged_thyroid","fatigue","weight_gain","depression"],["fatigue","brittle_nails","mood_swings","weight_gain"]],
 "uti": [["burning_urine","bladder_discomfort","abdominal_pain"],["burning_urine","polyuria","fever"],["burning_urine","bladder_discomfort","back_pain"]],
}
import clinical_prior as CP
PRIOR = CP.matrix(classes, KEYS)
W = 0.5
def theta_from(df, leak, w=None):
    w = W if w is None else w
    th = w * T.fit_theta(df, classes) + (1 - w) * PRIOR
    return np.clip(leak + (1 - leak) * th, 0.0, 0.97)
def post(th, pres, temp):
    lp = np.zeros(len(classes))
    for s in pres: lp += np.log(th[:, K2I[s]])
    lp *= temp; p = np.exp(lp - lp.max()); return p / p.sum()
rng = np.random.default_rng(0)
def noisy(sym):
    s = [x for x in sym if rng.random() > 0.3] or [sym[0]]
    for _ in range(rng.integers(0, 3)): s.append(KEYS[rng.integers(len(KEYS))])
    return list(set(s))
def evaluate(leak, temp, reps=4):
    full = theta_from(pat, leak); res = {}
    tb1 = tb3 = n = 0; conf_wrong = []
    for d, sets in TEXTBOOK.items():
        for s in sets:
            p = post(full, s, temp); o = np.argsort(-p); n += 1
            tb1 += classes[o[0]] == d; tb3 += d in [classes[i] for i in o[:3]]
            if classes[o[0]] != d: conf_wrong.append(p[o[0]])
    # noisy LOO
    n1 = n3 = m = 0; cw = []
    for idx in range(len(pat)):
        rest = pat.drop(index=idx); th = theta_from(rest, leak)
        row = pat.iloc[idx]; sym = [k for k in KEYS if row[k] == 1]
        for _ in range(reps):
            s = noisy(sym); p = post(th, s, temp); o = np.argsort(-p); m += 1
            n1 += classes[o[0]] == row.disease; n3 += row.disease in [classes[i] for i in o[:3]]
            if classes[o[0]] != row.disease: cw.append(p[o[0]])
    return dict(leak=leak, temp=temp, tb_top1=tb1/n, tb_top3=tb3/n, tb_wrongconf=float(np.mean(conf_wrong)) if conf_wrong else 0,
                noisy_top1=n1/m, noisy_top3=n3/m, noisy_wrongconf=float(np.mean(cw)) if cw else 0)
if __name__ == "__main__":
    rows = []
    for w in [1.0, 0.7, 0.5, 0.3]:
        W = w
        for l, t in itertools.product([0.03, 0.08, 0.15], [1.0, 0.6, 0.4]):
            r = evaluate(l, t); r["w_kaggle"] = w; rows.append(r)
    df = pd.DataFrame(rows).round(3); print(df.to_string()); df.to_csv(ROOT / "results/tune_triage.csv", index=False)
    full = pd.read_csv(ROOT / "data/symptom_matrix.csv")
