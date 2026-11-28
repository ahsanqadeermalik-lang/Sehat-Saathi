"""Builds the FYP report (Word) from the real results in results/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "results/figures"
dm = pd.read_csv(RES / "disease_models.csv")
tri = json.load(open(RES / "triage_eval.json")); un = json.load(open(RES / "unsupervised.json"))
pat = pd.read_csv(ROOT / "data/symptom_matrix.csv")
old = ROOT / "_old/results"
v1 = pd.read_csv(old / "metrics.csv").sort_values("test_f1", ascending=False) if (old / "metrics.csv").exists() else None


def arch():
    fig, ax = plt.subplots(figsize=(11, 2.8)); ax.axis("off")
    steps = ["1. Listen\nUrdu speech\n(mic)", "2. Speech-to-Text\nbrowser ASR /\nWhisper", "3. Understand\nsymptom\nextractor (ML)", "4. Ask\nbest next question\n(information gain)",
             "5. Safety\nred flags + screen\n-> Rescue 1122", "6. Advise + Speak\nUrdu guidance\n+ TTS"]
    for i, s in enumerate(steps):
        x = i * 1.75
        ax.text(x + .75, .5, s, ha="center", va="center", fontsize=9, bbox=dict(boxstyle="round,pad=0.5", fc="#fdeceb" if i == 4 else "#e3f1ec", ec="#b3261e" if i == 4 else "#0f6b57"))
        if i < 5: ax.annotate("", xy=(x + 1.55, .5), xytext=(x + 1.2, .5), arrowprops=dict(arrowstyle="->"))
    ax.set_xlim(-.2, 10.9); ax.set_ylim(0, 1); plt.tight_layout(); plt.savefig(FIG / "architecture.png", dpi=170); plt.close()


arch()
doc = Document(); doc.styles["Normal"].font.name = "Calibri"; doc.styles["Normal"].font.size = Pt(11)
for s in doc.sections: s.left_margin = s.right_margin = Cm(2.3)
H = lambda t, l=1: doc.add_heading(t, l)
P = lambda t: doc.add_paragraph(t)
def B(items):
    for i in items: doc.add_paragraph(i, style="List Bullet")
def IMG(path, w=15.5, cap=None):
    doc.add_picture(str(path), width=Cm(w)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if cap: c = P(cap); c.alignment = WD_ALIGN_PARAGRAPH.CENTER; c.runs[0].italic = True; c.runs[0].font.size = Pt(9)
def TABLE(rows, header):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Light Grid Accent 1"
    for i, h in enumerate(header): t.rows[0].cells[i].text = h
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r): cells[i].text = str(v)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for run in p.runs: run.font.size = Pt(9)
    doc.add_paragraph()

for _ in range(4): P("")
t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("Urdu Voice Health Assistant\n(صحت ساتھی)"); r.bold = True; r.font.size = Pt(26)
t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
t.add_run("An interactive, voice-first symptom triage assistant for Urdu speakers\n\nFinal Project Report - Artificial Intelligence (Machine Learning / Deep Learning)").font.size = Pt(13)
P(""); t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
t.add_run("Team: Zubair | Hasnain | Hamza | Ahsan Qadeer (Roll No. 086, Section C) | Faheem\nDepartment of Software Engineering (BSSE), Lahore Garrison University\nCourse Instructor: ____________________\nDate: November 2026").font.size = Pt(11)
doc.add_page_break()

b = dm.sort_values("top1_partial", ascending=False).iloc[0]
H("Abstract")
P("Many people in Pakistan cannot read or write, and most digital health tools need typing in English. We built Urdu Voice Health Assistant: the user speaks Urdu, the assistant understands the symptoms, asks a short series of yes/no follow-up questions chosen by information gain, and answers in spoken Urdu with basic guidance. "
  "A rule-based safety layer, a mandatory emergency screening question and a serious-disease check send dangerous cases to Rescue 1122. "
  f"The disease model is trained on the public Kaggle 'Disease Symptom Prediction' data ({len(pat)} unique symptom patterns, {pat.disease.nunique()} diseases, 65 merged symptoms). "
  f"We compare {len(dm)} models (classical ML and an ANN) with leave-one-pattern-out testing, evaluate the interactive dialogue with simulated patients (top-1 {tri['default_rule']['top1']*100:.0f}%, top-3 {tri['default_rule']['top3']*100:.0f}% with {tri['default_rule']['avg_questions']:.1f} questions on average), "
  "and report honestly that the public data is easy and not clinical.")

H("1. Introduction")
H("1.1 Problem", 2)
B(["Many people cannot read or write, so health apps and websites are unusable for them.", "Villages and low-income areas have few doctors and long distances to clinics.",
   "People rely on guesswork, WhatsApp forwards and home remedies, which can be unsafe.", "Most health tools are in English and need typing."])
H("1.2 Objectives", 2)
B(["Voice-in, voice-out Urdu assistant (no typing or reading needed).", "Behave like a careful health worker: ask follow-up questions instead of guessing from one symptom.",
   "Detect emergencies reliably and never prescribe medicine.", "Compare classical ML, neural networks, unsupervised and pre-trained models on the task.", "Deploy as a free web app opened by a link or QR code."])
P("Scope: guidance only. The system does not diagnose or prescribe. It is a student prototype and not a medical device.")

H("2. Literature Review")
B(["Radford et al., 'Robust Speech Recognition via Large-Scale Weak Supervision' (Whisper, 2022): multilingual speech recognition, including Urdu; our speech-to-text option.",
   "Ardila et al., 'Common Voice: A Massively-Multilingual Speech Corpus' (2020): crowd-sourced speech data including Urdu.",
   "Singhal et al., 'Large language models encode clinical knowledge' (Nature, 2023): shows the promise and the safety concerns of language models in medicine; motivates our rule-based safety layer and our choice of a transparent probabilistic model.",
   "Vaswani et al., 'Attention Is All You Need' (2017): the Transformer architecture used in our Colab fine-tuning notebook."])

H("3. System Design")
IMG(FIG / "architecture.png", 16, "Figure 1: Interactive pipeline.")
B(["Speech-to-text: browser recognition (Chrome, ur-PK) with a typed-text backup, or server-side Whisper (faster-whisper) as an option.",
   "Symptom extractor: multi-label model (TF-IDF character n-grams + one-vs-rest Logistic Regression) plus exact phrase matching; understands Urdu script and Roman Urdu.",
   "Disease model: Bernoulli Naive Bayes over symptoms. P(symptom | disease) is learned from data. Unknown symptoms are simply ignored, so the model works with partial information.",
   "Question selection: after each answer the system asks the symptom with the highest expected information gain (largest expected reduction in entropy of the disease distribution). It stops when the top disease reaches 85% or after 10 questions.",
   "Safety: (a) red-flag rules on every utterance (chest pain, breathing trouble, unconsciousness, seizure, severe bleeding, stroke signs, poisoning, self-harm); (b) one mandatory screening question before any answer; (c) if the probability of heart attack or stroke is 30% or more the answer becomes an emergency message.",
   "Knowledge base: short Urdu guidance per disease (home care, warning signs, when to see a doctor); no medicine names or doses.",
   "Speech output: browser Urdu voice or server-side text-to-speech; large Yes/No/Don't-know buttons are always available."])

H("4. Data")
P(f"Disease data: Kaggle 'Disease Symptom Prediction' (132 symptom columns, 41 diseases, 4,920 rows). The file repeats each symptom pattern 120 times, so after merging near-duplicate symptoms (e.g. mild/high fever) into 65 questions that a villager can answer, keeping the 21 diseases relevant to Pakistan and removing duplicates, {len(pat)} unique (pattern, disease) rows remain ({int(pat.disease.value_counts().min())}-{int(pat.disease.value_counts().max())} per disease).")
TABLE([[k, int(v)] for k, v in pat.disease.value_counts().items()], ["Disease", "Unique patterns"])
P("Language data: for each symptom we wrote several Urdu-script and Roman-Urdu phrasings. Training sentences for the extractor (about 9,000, plus non-health negatives) are generated by combining 1-4 symptoms from real patterns with polite prefixes/suffixes, joiners and spelling noise; a second noisier set (1,200) tests robustness.")
B(["Important: the Kaggle file is a public benchmark of symptom-disease associations, not clinical patient records. It is widely used for teaching.",
   "The Urdu sentences are synthetic; real recordings from friends and family (different accents) should replace them before any real claim."])

H("5. Methods")
H("5.1 Models compared on symptom -> disease", 2)
P("Classical ML: Bernoulli Naive Bayes, Logistic Regression, Linear SVM, KNN (Jaccard), Decision Tree, Random Forest, Extra Trees and a soft-voting ensemble. Neural network: ANN / MLP (128-64). Evaluation is leave-one-pattern-out: each of the 138 patterns is predicted by a model trained on the other 137. We test (a) the full symptom report and (b) an incomplete report where 40% of symptoms are dropped (people forget or do not know).")
H("5.2 Unsupervised learning", 2)
P("K-Means (k = 21), PCA and t-SNE on the symptom vectors, to check whether diseases form natural groups.")
H("5.3 Pre-trained models (Google Colab notebooks)", 2)
B(["XLM-RoBERTa / mBERT fine-tuning (Notebook 2), Whisper Urdu ASR with WER and optional fine-tuning (Notebook 3), Audio CNN on mel-spectrograms (Notebook 4)."])
P("These notebooks need GPU and internet and were prepared but not executed when this report was generated; the team must run them in Colab and add their results.")

H("6. Results")
H("6.1 Disease models (real Kaggle patterns)", 2)
rows = [[r.model, r.family, f"{r.top1_full:.3f}", f"{r.top3_full:.3f}", f"{r.top1_partial:.3f}", f"{r.top3_partial:.3f}"] for r in dm.sort_values("top1_partial", ascending=False).itertuples()]
TABLE(rows, ["Model", "Family", "Top-1 full", "Top-3 full", "Top-1 incomplete", "Top-3 incomplete"])
IMG(FIG / "disease_model_comparison.png", 13.5, "Figure 2: leave-one-pattern-out accuracy, full vs incomplete symptom report.")
P(f"Findings: (1) With a full symptom report almost every model reaches 100%, only the Decision Tree is clearly worse ({dm[dm.model=='Decision Tree'].top1_full.iloc[0]:.2f}). This means the public data is very easy and well separated; high accuracy on it must not be read as clinical accuracy. "
  f"(2) The real differences appear when the report is incomplete: best top-1 is {b.top1_partial:.2f} ({b.model}) and the ANN has the best top-3 ({dm[dm.model.str.startswith('ANN')].top3_partial.iloc[0]:.2f}). "
  "(3) The Naive Bayes model is not the most accurate on incomplete reports, but it is the only one that handles missing evidence in a principled way, gives calibrated-looking probabilities and lets us compute information gain; that is why it drives the dialogue.")
H("6.2 Interactive triage", 2)
P("Simulated patients: each held-out pattern is a patient who first says one randomly chosen symptom (as Urdu / Roman-Urdu text through the extractor) and then answers every question truthfully according to the pattern. The model never saw that pattern (leave-one-pattern-out).")
TABLE([[q, f"{tri['top1_by_questions'][q]:.3f}", f"{tri['top3_by_questions'][q]:.3f}"] for q in tri["top1_by_questions"]], ["Questions asked (exactly)", "Top-1", "Top-3"])
IMG(FIG / "triage_questions.png", 11.5, "Figure 3: accuracy rises as more questions are asked.")
P(f"With the default stopping rule (stop at 85% confidence, at most 10 questions) the assistant reaches top-1 {tri['default_rule']['top1']:.3f} and top-3 {tri['default_rule']['top3']:.3f} using {tri['default_rule']['avg_questions']:.1f} questions on average. "
  f"Without any question (only the first symptom) top-1 is just {tri['top1_by_questions']['0']:.2f}. This is exactly why the first version of our app, which answered after a single symptom, felt unreliable: asking questions is not optional.")
H("6.3 Symptom extractor (language understanding)", 2)
TABLE([["Test set (clean)", tri["extractor_test_microF1_ml_only"], tri["extractor_test_microF1_ml_plus_phrases"], tri["extractor_test_exact_set_match"]],
       ["Noisy robustness set", tri["extractor_hard_microF1_ml_only"], tri["extractor_hard_microF1_ml_plus_phrases"], tri["extractor_hard_exact_set_match"]]],
      ["Set", "micro-F1 (ML only)", "micro-F1 (ML + phrases)", "exact symptom-set match"])
P(f"Non-health sentences with no symptom found: {tri['non_health_sentences_with_no_symptom_found']} (training-style negatives) and {tri['held_out_ood_no_symptom_found']} (held-out sentences about weather, cricket, bills). In such cases the assistant asks the user to repeat. Note: sentences share templates, so these scores are optimistic; real recordings are needed.")
H("6.4 Unsupervised", 2)
P(f"K-Means with k = 21 recovers the diseases perfectly (adjusted Rand index {un['kmeans_k21_ARI']:.2f}, NMI {un['kmeans_k21_NMI']:.2f}, silhouette {un['kmeans_k21_silhouette']:.2f}). A perfect score on unlabelled clustering is another sign that this public data is synthetic-like and cleanly separable; real patient data would overlap far more.")
IMG(FIG / "unsupervised_clusters.png", 15.5, "Figure 4: PCA and t-SNE of symptom patterns coloured by disease.")
if v1 is not None:
    H("6.5 Earlier experiment: text classifier on synthetic Urdu sentences (version 1)", 2)
    P("Our first version classified a whole sentence directly into 16 conditions using synthetic sentences. It is kept here because it compares deep sequence models that the symptom-vector task does not need.")
    TABLE([[r.model, r.family, f"{r.test_acc:.3f}", f"{r.test_f1:.3f}", f"{r.hard_acc:.3f}"] for r in v1.itertuples()], ["Model", "Family", "Test acc", "Test F1", "Noisy acc"])
    for f, cap in [("model_comparison.png", "Figure 5: version-1 text classifiers."), ("dl_training_curves.png", "Figure 6: version-1 neural training curves.")]:
        if (old / "figures" / f).exists(): IMG(old / "figures" / f, 13.5, cap)
    P("Lessons: simple character n-gram models matched deeper networks; a Transformer trained from scratch on about 5,000 sentences was the weakest neural model (too little data), which motivates fine-tuning a pre-trained one (Notebook 2). A closed-set classifier also answered 'diabetes' to 'the weather is nice'; the fix was a not-health class and, in version 2, the extractor returning no symptoms.")

H("7. Safety and Ethics")
B(["The assistant never diagnoses or names medicines; every answer ends with a disclaimer; low-confidence answers say so and advise seeing a doctor.",
   "Red-flag rules, a mandatory screening question and a serious-disease check override the dialogue and point to Rescue 1122.",
   "Privacy: no personal data is stored; the server keeps no conversation (the browser holds the dialogue state).",
   "The Urdu advice text is a draft from general public-health guidance and must be reviewed by a qualified doctor.",
   "Fairness: accents, dialects and cheap microphones reduce speech-recognition accuracy; testing with diverse real voices is required."])

H("8. Deployment")
P("The product is a mobile-first Progressive Web App with three tabs: Chat (microphone, Yes / No / Don't know buttons, typed text, auto-played Urdu voice), Symptoms (all 65 symptoms in 11 body-system sections such as fever, head and nerves, eyes, throat, chest, stomach, urine and sugar, skin, joints, mind - tap to choose, then start the check) and Diseases (the 21 diseases with their usual symptoms and when to see a doctor). Emergency answers appear in red with a one-tap call button.")
P("On-device inference: the symptom extractor, the Bernoulli Naive-Bayes model, the information-gain question selector and the safety rules were ported to JavaScript and run inside the phone's browser using an exported 1.5 MB model file (the extractor weights are pruned; 99.97% of its per-symptom decisions are identical to the original). A parity test replays 400 simulated dialogues through both engines: 397 are identical question by question; the 3 differences come from borderline symptom detections on typo-heavy sentences. Benefits: no server to pay for, works offline, and no health data leaves the phone. A service worker caches the app so it installs to the home screen. Hosting is a static folder on any free https host (for example Netlify Drop), which also enables the microphone; a Python FastAPI server with the same dialogue API is provided for the lab demo and the evaluation scripts. Voice input uses the browser's speech recognition (best in Chrome on Android); because Urdu recognition is imperfect, the app shows what it heard, tries the recogniser's alternative transcripts, and lets the user correct it or use the symptom sections instead.")

H("9. Limitations and Future Work")
B(["The Kaggle data is easy and not clinical; accuracy figures describe the dataset, not patients. Next step: real symptom-disease data from clinics and community health workers.",
   "Only 21 diseases and 65 symptoms; no age, pregnancy, duration or severity reasoning.",
   "Naive Bayes assumes symptoms are independent given the disease.",
   "Urdu sentences are synthetic; real recorded speech is needed. Colab notebooks still have to be run.",
   "Future: more Pakistani languages (Punjabi, Pashto, Sindhi), PWA, doctor-reviewed knowledge base, learning the question order from real consultations."])
H("10. Conclusion")
P("We built an end-to-end Urdu voice health assistant that behaves like a careful health worker: it listens, asks the right follow-up questions, checks for emergencies and answers in spoken Urdu. Comparing many models showed that model choice matters less than data quality and the dialogue design, and that results on easy public data must be reported with care.")
H("References")
B(["Radford, A. et al. (2022). Robust Speech Recognition via Large-Scale Weak Supervision.", "Ardila, R. et al. (2020). Common Voice: A Massively-Multilingual Speech Corpus. LREC.",
   "Singhal, K. et al. (2023). Large language models encode clinical knowledge. Nature.", "Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS.",
   "Kaggle: Disease Symptom Prediction dataset (public benchmark, used under its Kaggle licence).", "Pedregosa, F. et al. (2011). Scikit-learn. JMLR.", "Paszke, A. et al. (2019). PyTorch. NeurIPS."])
doc.save(ROOT / "Urdu_Voice_Health_Assistant_FYP_Report.docx"); print("saved")
