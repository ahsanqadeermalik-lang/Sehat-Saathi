"""Interactive triage engine (voice-friendly question-and-answer dialogue).

1. Symptom EXTRACTOR : speech text -> set of symptoms (multi-label ML + exact phrase match)
2. Disease MODEL     : Bernoulli Naive-Bayes over symptoms, P(symptom | disease) learned from the
                       real Kaggle symptom-disease patterns; unknown symptoms are simply ignored
3. Question SELECTOR : asks the symptom with the highest expected information gain
4. SAFETY            : red-flag rules on every utterance + a mandatory emergency screening question +
                       serious-disease check (heart attack / stroke)
"""
import re
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lexicon as L  # noqa: E402
from preprocess import normalize  # noqa: E402
from safety import check_red_flags  # noqa: E402

SYMPTOMS = L.SYMPTOMS
KEYS = list(SYMPTOMS)
K2I = {k: i for i, k in enumerate(KEYS)}
STOP_CONF, MAX_Q, MIN_PRESENT, MIN_GAIN = 0.70, 6, 2, 0.02
REL_N, REL_RATIO, REL_THETA = 3, 0.5, 0.45   # ask ONLY about symptoms typical (theta>=0.45) of the leading disease(s)
TOPK_Q = 5                 # questions are chosen among the 5 most plausible diseases
ABSENT_W = 0.5             # a spoken 'no' is weaker evidence than a spoken 'yes' (people forget / mild cases)
W_KAGGLE, LEAK, TEMP = 0.5, 0.03, 0.9   # tuned in src/tune_triage.py
CHEST_COMBO = {"sweating", "breathlessness", "cold_hands_feet", "fast_heart_rate", "dizziness", "nausea"}
PRIOR = {  # rough everyday-frequency weights for a Pakistani outpatient (ASSUMPTION, draft - needs doctor review)
    "common_cold": .20, "gastroenteritis": .12, "typhoid": .08, "allergy": .06, "uti": .06, "gerd": .06, "malaria": .05, "dengue": .05,
    "hypertension": .05, "diabetes": .05, "asthma": .04, "pneumonia": .04, "migraine": .04, "peptic_ulcer": .03, "jaundice": .02,
    "hepatitis_a": .02, "tuberculosis": .02, "chickenpox": .02, "hypothyroidism": .02, "heart_attack": .015, "stroke": .01}
PRIOR_EXP = 0.5            # soften the prior so the symptoms still decide
SERIOUS_P = 0.30           # if total probability of a time-critical disease exceeds this -> emergency advice

SAFETY_Q = "ایک ضروری سوال: کیا آپ کو ان میں سے کوئی بات ہے: سینے میں شدید درد، سانس لینے میں سخت دشواری، بے ہوشی، یا خون کی قے؟"
UNCLEAR = "معاف کیجیے، مجھے آپ کی علامت سمجھ نہیں آئی۔ براہِ کرم بتائیں کیا تکلیف ہے، مثلاً: بخار ہے اور سر میں درد ہے۔"
EMERGENCY_MSG = "یہ سنگین ہو سکتا ہے۔ فوراً ریسکیو 1122 پر کال کریں یا قریبی ہسپتال کی ایمرجنسی میں جائیں۔ انتظار نہ کریں۔"

_YES = {normalize(w) for w in L.YES_WORDS}
_NO = {normalize(w) for w in L.NO_WORDS}
_UNK = {normalize(w) for w in L.UNKNOWN_WORDS}


_Q_OVERRIDE = {"loss_of_appetite": "کیا آپ کی بھوک کم ہو گئی ہے؟", "lack_of_concentration": "کیا آپ کا دھیان یا توجہ کم ہو گئی ہے؟"}


def question_ur(key):
    # negative phrasings ("بھوک نہیں لگتی") make yes/no confusing, so they get hand-written questions
    return _Q_OVERRIDE.get(key) or "کیا " + SYMPTOMS[key][0][0] + "؟"


def symptom_ur(key):
    return SYMPTOMS[key][0][0]


def parse_yes_no(text):
    """Return 'yes' / 'no' / 'skip' if the utterance is just an answer, else None."""
    t = normalize(text)
    if not t or len(t.split()) > 4:
        return None
    if t in _UNK: return "skip"
    if t in _NO or t.split()[0] in {"نہیں", "nahi", "nahin", "nai", "no"}: return "no"
    if t in _YES or t.split()[0] in {"ہاں", "haan", "han", "جی", "ji", "jee", "yes", "bilkul"}: return "yes"
    return None


def red_symptom_combo(present):
    """Symptom combinations that must always trigger an urgent-care warning, whatever the model says."""
    p = set(present)
    return ("chest_pain" in p and bool(p & CHEST_COMBO)) or "weakness_one_side" in p or ("stiff_neck" in p and bool(p & {"fever", "headache", "nausea", "vomiting", "chills"}))


def entropy(p):
    p = np.clip(p, 1e-12, 1)
    return float(-(p * np.log2(p)).sum())


def fit_theta(patterns, classes, alpha=0.5, w=W_KAGGLE, leak=LEAK):
    """P(symptom | disease): Kaggle patterns (Laplace smoothed) blended with textbook profiles, plus a leak floor
    so that one unusual symptom can never rule a disease out."""
    import clinical_prior as CP
    th = np.zeros((len(classes), len(KEYS)))
    for i, c in enumerate(classes):
        sub = patterns[patterns.disease == c][KEYS].values
        th[i] = (sub.sum(0) + alpha) / (len(sub) + 2 * alpha)
    th = w * th + (1 - w) * CP.matrix(list(classes), KEYS)
    return np.clip(leak + (1 - leak) * th, 0.0, 0.97)


class Triage:
    def __init__(self, path=None, bundle=None):
        d = bundle or joblib.load(path)
        self.extractor, self.theta, self.classes = d["extractor"], d["theta"], d["classes"]
        self.thr = d.get("threshold", 0.5)
        self.temp = d.get("temp", TEMP)
        self.logprior = PRIOR_EXP * np.log(np.array([PRIOR[c] for c in self.classes]))
        self.serious = [i for i, c in enumerate(self.classes) if c in L.EMERGENCY_DISEASES]
        self.phrases = [(normalize(ph), k) for k, (ur, ro) in SYMPTOMS.items() for ph in ur + ro]

    # 1 -------------------------------------------------------------------------------
    def extract(self, text):
        t = normalize(text)
        found = {k for ph, k in self.phrases if ph in t}
        if self.extractor is not None:
            proba = self.extractor.predict_proba([t])[0]
            found |= {KEYS[i] for i in np.where(proba >= self.thr)[0]}
        return found

    # 2 -------------------------------------------------------------------------------
    def posterior(self, present, absent):
        logp = np.zeros(len(self.classes))
        for s in present: logp += np.log(self.theta[:, K2I[s]])
        for s in absent: logp += ABSENT_W * np.log(1 - self.theta[:, K2I[s]])
        logp = logp * self.temp + self.logprior              # calibration (Naive Bayes is over-confident) + everyday-frequency prior
        p = np.exp(logp - logp.max())
        return p / p.sum()

    def _upd(self, post, lik):
        q = post * lik ** self.temp
        return q / q.sum()

    # 3 -------------------------------------------------------------------------------
    def next_question(self, present, absent, skipped):
        post = self.posterior(present, absent)
        keep = sorted(range(len(post)), key=lambda i: (-post[i], i))[:TOPK_Q]       # ask only what separates the diseases that are still plausible
        p0 = self.posterior(present, set())                                                  # anchored on what the person SAID (not on the 'no' answers)
        o0 = sorted(range(len(p0)), key=lambda i: (-p0[i], i))
        lead = [i for i in o0[:REL_N] if p0[i] >= REL_RATIO * p0[o0[0]]]                      # the disease(s) the person most probably has
        relevant = self.theta[lead].max(0) >= REL_THETA
        mask = np.zeros(len(post)); mask[keep] = 1; post = post * mask; post = post / post.sum()
        h0, best = entropy(post), (None, 0.0)
        for k in KEYS:
            if k in present or k in absent or k in skipped or not relevant[K2I[k]]:
                continue
            th = self.theta[:, K2I[k]]
            p_yes = float((post * th).sum())
            if not 1e-6 < p_yes < 1 - 1e-6:
                continue
            gain = h0 - (p_yes * entropy(self._upd(post, th)) + (1 - p_yes) * entropy(self._upd(post, (1 - th) ** ABSENT_W)))
            if gain > best[1] + 1e-9:                     # exact ties (identical symptoms) keep the first -> same as the JS engine
                best = (k, gain)
        return best

    # 4 -------------------------------------------------------------------------------
    def step(self, state=None, text=None, answer=None, answer_text=None, pending=None, safety=None, add=None):
        """One dialogue turn. State is sent back by the client every time (stateless server)."""
        st = dict(present=[], absent=[], skipped=[], n_q=0, safety_done=False)
        st.update(state or {})
        present, absent, skipped = set(st["present"]), set(st["absent"]), set(st["skipped"])

        # a spoken / typed reply to the pending question
        if answer_text and pending:
            flag = check_red_flags(answer_text)
            if flag: return self._emergency(st, flag)
            yn = parse_yes_no(answer_text)
            if yn is not None:
                if pending == "__safety__": safety = yn
                else: answer = dict(symptom=pending, value=yn)
            else:
                text = (text or "") + " " + answer_text          # not a yes/no -> treat as new symptom text
        if safety is not None:
            if safety == "yes":
                return self._emergency(st, dict(type="screen", label_ur="خطرے کی علامات", message_ur=EMERGENCY_MSG))
            if safety == "no":
                st["safety_done"] = True
        if answer and answer.get("symptom") in K2I:
            k, v = answer["symptom"], answer["value"]
            if v == "yes": present.add(k); absent.discard(k)
            elif v == "no": absent.add(k); present.discard(k)
            else: skipped.add(k)
            st["n_q"] += 1
        if text and text.strip():
            flag = check_red_flags(text)
            if flag: return self._emergency(st, flag)
            new = self.extract(text)
            present |= new; absent -= new
        for k in (add or []):                          # symptoms picked by tapping in the symptom sections
            if k in K2I:
                present.add(k); absent.discard(k); skipped.discard(k)
        st.update(present=sorted(present), absent=sorted(absent), skipped=sorted(skipped))

        if not present:
            return dict(type="unclear", message_ur=UNCLEAR, state=st, pending=pending)
        if safety is not None and safety != "no":            # unanswered safety question -> ask again
            return dict(type="safety", question_ur=SAFETY_Q, state=st)

        post = self.posterior(present, absent)
        top = float(post.max())
        key, gain = self.next_question(present, absent, skipped)
        done = (top >= STOP_CONF and len(present) >= MIN_PRESENT) or st["n_q"] >= MAX_Q or key is None or gain < MIN_GAIN
        if not done:
            return dict(type="question", symptom=key, question_ur=question_ur(key), state=st,
                        progress=dict(asked=st["n_q"], max=MAX_Q))
        if not st["safety_done"]:
            return dict(type="safety", question_ur=SAFETY_Q, state=st)
        order = sorted(range(len(post)), key=lambda i: (-post[i], i))[:3]     # deterministic tie-break (same as the JS engine)
        serious_p = float(post[self.serious].sum()) if self.serious else 0.0
        return dict(type="result", state=st, serious=(serious_p >= SERIOUS_P) or red_symptom_combo(present), serious_p=round(serious_p, 3),
                    predictions=[dict(label=self.classes[i], confidence=round(float(post[i]), 3)) for i in order],
                    present_ur=[symptom_ur(k) for k in sorted(present)], absent_ur=[symptom_ur(k) for k in sorted(absent)])

    @staticmethod
    def _emergency(st, flag):
        return dict(type="emergency", emergency=flag, message_ur=flag["message_ur"], state=st)
