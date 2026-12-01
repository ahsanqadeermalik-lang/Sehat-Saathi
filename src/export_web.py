"""Export everything the phone needs into app/static/model.json so the assistant runs fully on-device
(no server, works offline): symptom sections, disease catalogue, P(symptom|disease), phrase lists,
pruned symptom-extractor weights, safety patterns and the Urdu knowledge base."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import lexicon as L
import safety as S
import triage as T
from preprocess import normalize

ROOT = Path(__file__).resolve().parent.parent
PRUNE = 0.12

SECTIONS = [
    ("general", "🌡️", "بخار اور عمومی کیفیت", ["fever", "chills", "fatigue", "malaise", "body_ache", "sweating", "dehydration", "weight_loss", "weight_gain", "obesity", "cold_hands_feet"]),
    ("head", "🧠", "سر اور اعصاب", ["headache", "dizziness", "loss_of_balance", "weakness_one_side", "altered_sensorium", "stiff_neck"]),
    ("eyes", "👁️", "آنکھیں", ["blurred_vision", "pain_behind_eyes", "redness_of_eyes", "watering_eyes", "sunken_eyes", "puffy_face_eyes"]),
    ("throat", "👃", "ناک، گلا اور منہ", ["congestion", "runny_nose", "sneezing", "loss_of_smell", "throat_irritation", "ulcers_on_tongue", "swelled_lymph_nodes", "enlarged_thyroid"]),
    ("chest", "🫁", "سانس اور کھانسی", ["cough", "phlegm", "blood_in_sputum", "breathlessness"]),
    ("heart", "❤️", "سینہ اور دل", ["chest_pain", "fast_heart_rate"]),
    ("stomach", "🍽️", "معدہ اور پیٹ", ["abdominal_pain", "acidity", "indigestion", "nausea", "vomiting", "diarrhoea", "constipation", "loss_of_appetite", "excessive_hunger", "passage_of_gases"]),
    ("urine", "🚻", "پیشاب اور شوگر", ["burning_urine", "bladder_discomfort", "polyuria", "dark_urine", "irregular_sugar"]),
    ("skin", "🧴", "جلد اور ناخن", ["skin_rash", "red_spots", "itching", "brittle_nails", "yellowing"]),
    ("joints", "🦴", "جوڑ، کمر اور سوجن", ["joint_pain", "back_pain", "swollen_extremities"]),
    ("mind", "😔", "ذہنی کیفیت", ["depression", "irritability", "mood_swings", "restlessness", "lack_of_concentration"]),
]
assert sorted(k for s in SECTIONS for k in s[3]) == sorted(L.SYMPTOMS), "every symptom must be in exactly one section"

d = joblib.load(ROOT / "models/triage.joblib")
# how Urdu speech recognition often writes English / mispronounced words (added as extra exact phrases)
EXTRA = {"fever": ["فیور", "فافور", "فیوور", "فیور ہے", "تپ", "حرارت", "جسم گرم", "ٹمپریچر", "ٹیمپریچر"],
         "pain_behind_eyes": ["آنکھ میں درد", "آنکھوں میں درد", "آنکھ درد", "آنکھوں کا درد", "aankh dard", "aankh mein dard", "aankhon mein dard", "ankh dard", "eye pain"],
         "headache": ["ہیڈک", "ہیڈ ایک", "سر پھٹ رہا", "سر بھاری"], "cough": ["کف", "کھانسی", "کھانسا"],
         "vomiting": ["الٹیاں", "الٹی", "ومٹ"], "diarrhoea": ["دست", "ڈائریا", "پتلے پاخانے", "پیچش"],
         "body_ache": ["بدن درد", "جسم درد", "بدن ٹوٹ", "ہڈیاں درد"], "runny_nose": ["نزلہ", "زکام", "ناک بہ", "zukam", "zukaam", "nazla", "nazlah", "nazla zukam"],
         "sneezing": ["چھینکیں", "چھینک"], "chest_pain": ["سینے میں درد", "سینہ درد"], "abdominal_pain": ["پیٹ درد", "پیٹ میں مروڑ", "معدے میں درد"],
         "nausea": ["جی متلا", "متلی", "جی خراب"], "weakness_one_side": ["آدھا جسم", "ایک طرف کمزوری"]}
ext, theta, classes = d["extractor"], d["theta"], d["classes"]
tf, clf = ext.named_steps["tf"], ext.named_steps["clf"]
vocab, idf = tf.vocabulary_, tf.idf_
W = np.vstack([e.coef_[0] for e in clf.estimators_])          # (65, V)
B = np.array([e.intercept_[0] for e in clf.estimators_])
feat = {}
kept = 0
for g, j in vocab.items():
    pairs = []
    for c in range(W.shape[0]):
        if abs(W[c, j]) >= PRUNE:
            pairs += [c, round(float(W[c, j]), 3)]
    feat[g] = [round(float(idf[j]), 4), pairs]; kept += len(pairs) // 2      # features without weights stay: they count in the L2 norm
print(f"features kept {len(feat)}/{len(vocab)}, weights kept {kept}/{W.size}")

kb = json.loads((ROOT / "knowledge/health_kb.json").read_text(encoding="utf-8"))
diseases = []
for i, c in enumerate(classes):
    order = np.argsort(theta[i])[::-1]
    sy = [T.KEYS[j] for j in order if theta[i][j] >= 0.40][:12]
    diseases.append(dict(key=c, symptoms=sy, serious=c in L.EMERGENCY_DISEASES))

model = dict(
    keys=T.KEYS, classes=classes, theta=[[round(float(x), 4) for x in r] for r in theta],
    symptoms={k: dict(ur=v[0], ro=v[1] + EXTRA.get(k, []), q=T.question_ur(k)) for k, v in L.SYMPTOMS.items()},
    sections=[dict(id=s[0], icon=s[1], title=s[2], keys=s[3]) for s in SECTIONS],
    diseases=diseases, kb=kb["conditions"], disclaimer=kb["disclaimer"],
    yes=sorted(set(L.YES_WORDS)), no=sorted(set(L.NO_WORDS)), unknown=sorted(set(L.UNKNOWN_WORDS)),
    safety=dict(flags=[dict(type=k, label=l, pats=p) for k, l, p in S.RED_FLAGS],
                mental=dict(type=S.MENTAL[0], pats=S.MENTAL[1]), emergency_msg=S.EMERGENCY_MSG, mental_msg=S.MENTAL_MSG),
    messages=dict(safety_q=T.SAFETY_Q, unclear=T.UNCLEAR, emergency=T.EMERGENCY_MSG),
    params=dict(stop_conf=T.STOP_CONF, max_q=T.MAX_Q, min_present=T.MIN_PRESENT, min_gain=T.MIN_GAIN, serious_p=T.SERIOUS_P, prior=[T.PRIOR[c] for c in classes], prior_exp=T.PRIOR_EXP, absent_w=T.ABSENT_W, topk_q=T.TOPK_Q, rel_n=T.REL_N, rel_ratio=T.REL_RATIO, rel_theta=T.REL_THETA, temp=T.TEMP, chest_combo=sorted(T.CHEST_COMBO), thr=0.5, emergency_diseases=sorted(L.EMERGENCY_DISEASES)),
    extractor=dict(bias=[round(float(b), 4) for b in B], feat=feat),
)
out = ROOT / "app/static/model.json"
out.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print("model.json", round(out.stat().st_size / 1e6, 2), "MB")

# ---- parity of the pruned extractor vs the sklearn one -----------------------------------
def char_wb(text, lo=2, hi=5):
    grams = []
    for w in text.split():
        w = " " + w + " "
        for n in range(lo, hi + 1):
            off = 0
            grams.append(w[off:off + n])
            while off + n < len(w):
                off += 1; grams.append(w[off:off + n])
                if False: break
    return grams


def pruned_predict(text):
    t = normalize(text); cnt = {}
    for g in char_wb(t):
        if g in feat: cnt[g] = cnt.get(g, 0) + 1
        norm = np.sqrt(sum(((1 + np.log(c)) * feat[g][0]) ** 2 for g, c in cnt.items())) or 1.0
    score = B.copy()
    for g, c in cnt.items():
        v = (1 + np.log(c)) * feat[g][0] / norm
        p = feat[g][1]
        for i in range(0, len(p), 2): score[p[i]] += p[i + 1] * v
    return score >= 0


for name in ("nlu_sentences.csv", "nlu_hard_test.csv"):
    df = pd.read_csv(ROOT / "data" / name).sample(600, random_state=1)
    full = ext.predict_proba(df.text.map(normalize))[:, :] >= 0.5
    pr = np.vstack([pruned_predict(t) for t in df.text])
    print(name, "agreement with sklearn extractor:", round(float((pr == full).mean()), 5), "| exact-row match:", round(float((pr == full).all(1).mean()), 4))
