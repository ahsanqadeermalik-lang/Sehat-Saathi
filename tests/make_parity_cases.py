"""Run 400 simulated dialogues through the PYTHON engine and save traces; tests/parity.js replays them in JS."""
import json, random, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import triage as T
eng = T.Triage(ROOT / "models/triage.joblib")
pat = pd.read_csv(ROOT / "data/symptom_matrix.csv")
nlu = pd.read_csv(ROOT / "data/nlu_hard_test.csv"); nlu = nlu[nlu.symptoms.notna()]
rng = random.Random(3); cases = []
for i in range(400):
    row = pat.iloc[rng.randrange(len(pat))]; truth = [k for k in T.KEYS if row[k] == 1]
    first = nlu.iloc[rng.randrange(len(nlu))].text
    extra = ["seene mein dard", "mujhe bukhar hai", "kal chutti hai"][i % 3] if i % 9 == 0 else ""   # some safety / noise cases
    text = (first + " " + extra).strip()
    resp, trace = eng.step(None, text=text), []
    g = 0
    while resp["type"] in ("question", "safety") and g < 30:
        g += 1; trace.append([resp["type"], resp.get("symptom")])
        if resp["type"] == "safety": resp = eng.step(resp["state"], safety="no"); continue
        k = resp["symptom"]; resp = eng.step(resp["state"], answer=dict(symptom=k, value="yes" if k in truth else "no"))
    trace.append([resp["type"], [p["label"] for p in resp.get("predictions", [])], [p["confidence"] for p in resp.get("predictions", [])], sorted(resp["state"]["present"])])
    cases.append(dict(text=text, truth=truth, trace=trace))
json.dump(cases, open(ROOT / "tests/parity_cases.json", "w"), ensure_ascii=False)
from collections import Counter; print(len(cases), Counter(c["trace"][-1][0] for c in cases))
