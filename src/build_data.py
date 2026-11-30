"""Build the datasets from the real Kaggle 'Disease Symptom Prediction' file.

1. data/symptom_matrix.csv : unique (symptom-pattern, disease) rows over our 65 merged symptoms
   (the Kaggle file repeats each pattern 120 times, so we de-duplicate; ~138 unique patterns remain)
2. data/nlu_sentences.csv  : Urdu / Roman-Urdu sentences describing those symptoms (to train the
   speech-text -> symptoms extractor) + non-health sentences as negatives
3. data/nlu_hard_test.csv  : noisier sentences for a robustness test
"""
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import lexicon as L

ROOT = Path(__file__).resolve().parent.parent
KEYS = list(L.SYMPTOMS)

NEG_UR = ["آج موسم صاف ہے", "کھانے میں کیا پکا ہے", "میچ دیکھنے جا رہا ہوں", "بس اڈے کا راستہ بتائیں", "موبائل کا چارجر کھو گیا ہے",
          "کل دفتر میں میٹنگ ہے", "پیٹرول کی قیمت بڑھ گئی ہے", "امتحان کی تیاری کر رہا ہوں", "شادی میں جانا ہے",
          "انٹرنیٹ بہت سست ہے", "دکان کتنے بجے بند ہوتی ہے", "بچوں کو اسکول چھوڑنا ہے", "بارش ہونے والی ہے",
          "قسط کی رقم کب جمع کروانی ہے", "فریج خراب ہو گیا ہے", "لاہور کا ٹکٹ چاہیے", "ڈاکٹر صاحب سلام", "السلام علیکم", "مدد چاہیے", "کرایہ بہت زیادہ ہے", "کام بہت زیادہ ہے", "پانی کا بل زیادہ ہے", "ٹریفک بہت زیادہ تھی"]
NEG_RO = ["aaj mausam saaf hai", "khane mein kya pakka hai", "match dekhne ja raha hun", "bus adday ka rasta batayein",
          "mobile ka charger kho gaya hai", "kal office mein meeting hai", "petrol ki qeemat barh gayi hai",
          "exam ki tayyari kar raha hun", "shadi mein jana hai", "internet bohat slow hai", "dukaan kitne baje band hoti hai",
          "bachon ko school chhorna hai", "barish hone wali hai", "qist ki raqam kab jama karwani hai", "fridge kharab ho gaya hai",
          "lahore ka ticket chahiye", "doctor sahab salam", "assalam o alaikum", "madad chahiye", "kiraya bohat zyada hai", "kaam bohat zyada hai", "pani ka bill zyada hai", "traffic bohat zyada thi"]


def load_patterns():
    df = pd.read_csv(ROOT / "data/kaggle_training_data.csv")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df.columns = [c.strip() for c in df.columns]
    df["prognosis"] = df.prognosis.str.strip()
    dis = {k.strip(): v for k, v in L.DISEASES.items()}
    cm = {k.strip(): v for k, v in L.COLUMN_MAP.items()}
    df = df[df.prognosis.isin(dis)]
    X = np.zeros((len(df), len(KEYS)), dtype=int)
    for col in df.columns:
        if col != "prognosis" and col in cm:
            X[:, KEYS.index(cm[col])] |= df[col].values.astype(int)
    out = pd.DataFrame(X, columns=KEYS)
    out["disease"] = df.prognosis.map(dis).values
    return out.drop_duplicates().reset_index(drop=True)


def typo(s, rng, p):
    out = []
    for ch in s:
        r = rng.random()
        if ch != " " and r < p / 3: continue
        out.append(ch)
        if ch != " " and p / 3 <= r < 2 * p / 3: out.append(ch)
    return "".join(out)


def sentence(symptoms, rng, noise):
    script = rng.choice(["ur", "ro"]); i = 0 if script == "ur" else 1
    parts = [rng.choice(L.SYMPTOMS[s][i]) for s in symptoms]
    join = rng.choice(L.JOIN_UR if script == "ur" else L.JOIN_RO)
    pre = rng.choice(L.PREFIX_UR if script == "ur" else L.PREFIX_RO)
    suf = rng.choice(L.SUFFIX_UR if script == "ur" else L.SUFFIX_RO)
    t = " ".join(x for x in [pre, join.join(parts), suf] if x)
    if script == "ro" or noise > 0.5:
        t = typo(t, rng, 0.02 + noise * 0.06)
    return t, script


NAMES_RO = ("zubair ali ahmed ahsan hamza usman bilal hassan hussain talha umar omar faisal imran kamran adnan saad saim sara ayesha fatima zainab maryam hina "
            "bushra noor asad danish junaid waqas shahid tariq rashid sajid nadeem naveed irfan fahad zeeshan owais rizwan haris abdullah ibrahim "
            "ismail yousaf yusuf anas talal sohail kashif asif arslan salman shoaib hello hi hey test testing ok okay thanks thank you bye good morning "
            "abc xyz qwerty asdf lahore karachi islamabad pakistan university project demo trial check one two three name mera naam hai yaar bhai dost").split()
NAMES_UR = "زبیر علی احمد احسن حمزہ عثمان بلال حسن حسین طلحہ عمر فیصل عمران کامران عدنان سعد سارہ عائشہ فاطمہ زینب مریم ہیلو ٹیسٹ شکریہ خدا حافظ ٹھیک ہے جی اچھا لاہور کراچی پاکستان میرا نام ہے دوست بھائی".split()


def name_negatives(rng, n):
    out = []
    for _ in range(n):
        if rng.random() < 0.6:
            w = [rng.choice(NAMES_RO) for _ in range(rng.choice([1, 1, 2, 3]))]
            t = " ".join(w); out.append((t.title() if rng.random() < .3 else t, "", "ro"))
        else:
            t = " ".join(rng.choice(NAMES_UR) for _ in range(rng.choice([1, 1, 2, 3]))); out.append((t, "", "ur"))
    for _ in range(n // 4):
        out.append(("".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(3, 9))), "", "ro"))
    return out


def make_nlu(pat, n, seed, noise):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        r = pat.iloc[rng.randrange(len(pat))]
        have = [k for k in KEYS if r[k] == 1]
        k = rng.choices([1, 2, 3, 4], [.25, .30, .30, .15])[0]
        chosen = rng.sample(have, min(k, len(have)))
        if rng.random() < noise * 0.3: chosen.append(rng.choice(KEYS))      # distractor symptom
        chosen = list(dict.fromkeys(chosen))
        t, sc = sentence(chosen, rng, noise)
        rows.append((t, ";".join(chosen), sc))
    for _ in range(max(40, n // 25)):                                        # negatives: no symptom
        sc = rng.choice(["ur", "ro"]); src = NEG_UR if sc == "ur" else NEG_RO
        pre = rng.choice(L.PREFIX_UR if sc == "ur" else L.PREFIX_RO)
        t = " ".join(x for x in [pre, rng.choice(src)] if x)
        rows.append((typo(t, rng, noise * 0.06) if sc == "ro" else t, "", sc))
    rows += name_negatives(rng, max(300, n // 12))                           # names, greetings, random words: must give NO symptom
    return pd.DataFrame(rows, columns=["text", "symptoms", "script"]).drop_duplicates("text").sample(frac=1, random_state=seed)


if __name__ == "__main__":
    pat = load_patterns()
    pat.to_csv(ROOT / "data/symptom_matrix.csv", index=False)
    print("unique patterns:", len(pat), "| diseases:", pat.disease.nunique(), "| symptoms:", len(KEYS))
    print(pat.disease.value_counts().to_string())
    make_nlu(pat, 9000, 1, 0.0).to_csv(ROOT / "data/nlu_sentences.csv", index=False)
    make_nlu(pat, 1200, 99, 0.8).to_csv(ROOT / "data/nlu_hard_test.csv", index=False)
    print(pd.read_csv(ROOT / "data/nlu_sentences.csv").sample(4, random_state=3).to_string())
