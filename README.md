# صحت ساتھی – Urdu Voice Health Assistant (AI / ML / DL Final Project) – version 3 (mobile)

Voice-first health guidance in Urdu for people who cannot read or type.
**Flow:** you speak → the assistant understands your symptoms → asks short yes/no follow-up questions
(the most informative one first) → emergency check → Urdu advice, spoken aloud.
It guides only: no diagnosis, no medicine names; emergencies → *Rescue 1122*.

## Run it (Windows)
```
cd "D:\Project New\urdu_health_assistant_v3"      (the folder that contains requirements.txt)
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```
Open **Chrome**: http://127.0.0.1:8000  (leave the terminal open; Ctrl+C stops the app).
Models are already trained and included, so nothing else is needed.

Microphone notes: voice input uses the browser's speech recognition, which works best in Chrome with internet.
Edge often reports a "network" error: the app shows the exact reason; use Chrome, or type in the box, or install
offline Whisper on the server (`pip install faster-whisper`, may not support very new Python versions).

## On your phone (no server needed)
The whole assistant (symptom extractor, disease model, question selection, safety rules, Urdu advice) also runs **inside the browser**
(`app/static/engine.js` + `model.json`), so nothing is sent anywhere and it works offline.
1. **Free https link (best, mic works):** go to https://app.netlify.com/drop and drag the `phone_web` folder onto the page. Open the link on your phone in
   Chrome → menu → *Add to Home screen / Install app*. It then opens like a normal app, even without internet.
2. **Just try it:** send `Sehat_Saathi_standalone.html` to your phone (WhatsApp / USB) and open it. Everything works except the microphone
   (browsers only allow the mic on https pages); use the *Symptoms* tab or typing.
3. **Same Wi-Fi test:** `python -m uvicorn app.main:app --host 0.0.0.0 --port 8000`, then open `http://<your-PC-IP>:8000` on the phone
   (mic is blocked on plain http; symptoms/typing work).
After editing the models rebuild the web files with `python src/export_web.py` and `python src/build_standalone.py`.
`node tests/parity.js` checks that the JavaScript engine gives the same dialogues as the Python engine.

## What is inside
| Part | Files |
|---|---|
| Data from the real Kaggle file | `src/build_data.py` → `data/symptom_matrix.csv`, `data/nlu_*.csv` |
| Model comparison (NB, LR, SVM, KNN, DT, RF, ExtraTrees, Ensemble, ANN) + K-Means/PCA/t-SNE | `src/train_models.py` |
| Symptom extractor + question-asking triage + simulated-patient evaluation | `src/triage.py`, `src/train_triage.py` |
| Safety rules (red flags) | `src/safety.py` |
| Urdu advice (needs doctor review) | `knowledge/make_kb.py` → `health_kb.json` |
| Web app (server) | `app/main.py` (also serves the web app) |
| Mobile / on-device app (PWA) | `app/static/` (`index.html`, `engine.js`, `model.json`, `sw.js`, `manifest.webmanifest`), `src/export_web.py`, `src/build_standalone.py` |
| Symptom sections (11 groups, all 65 symptoms) + disease reference | `src/export_web.py` (SECTIONS), tabs *علامات* / *بیماریاں* |
| JS-vs-Python parity test | `tests/make_parity_cases.py`, `tests/parity.js` |
| Colab notebooks | `notebooks/` (1 everything, 2 XLM-R extractor, 3 Whisper Urdu ASR, 4 audio CNN) |
| Report | `Urdu_Voice_Health_Assistant_FYP_Report.docx` (`src/make_report.py` rebuilds it from `results/`) |
| Version-1 experiment (synthetic sentences, CNN/LSTM/GRU/Transformer) | `_old/` |

Retrain everything: `pip install torch matplotlib seaborn python-docx` then
`python src/build_data.py`, `python src/train_models.py`, `python src/train_triage.py`, `python src/make_report.py`.

## Honest limitations (say them in your viva)
* The Kaggle "Disease Symptom Prediction" file is a public teaching benchmark, **not clinical data**. With a full symptom list almost every model scores 100% and K-Means is perfect — that shows the data is easy, not that the app is a doctor.
* Only ~138 unique symptom patterns exist (the file repeats each 120×), so we test with leave-one-pattern-out and with incomplete symptom reports.
* Urdu / Roman-Urdu sentences are generated from phrase lists; record real voices before claiming real-world accuracy.
* Health advice is a draft and must be reviewed by a doctor. Not a medical device.

## v4 update: prediction quality fix
- Problem: Naive Bayes over only 138 unique Kaggle patterns was over-confident (e.g. TB 88% for a mixed symptom set).
- Fix: Kaggle probabilities blended 50/50 with hand-written textbook profiles (`src/clinical_prior.py`, DRAFT - needs doctor review),
  leak floor 0.08, probability temperature 0.4, stop confidence 0.70. Tuned with `src/tune_triage.py` (results/tune_triage.csv).
- Honest numbers: leave-one-pattern-out top-1 0.83 / top-3 0.97; author-written textbook benchmark top-1 ~0.84 / top-3 ~0.98
  (NOT independent of the profiles, treat as sanity check only). Mixed/contradictory symptoms now give spread-out, low-confidence results.
- Chest pain + sweating/breathlessness/etc. always triggers the emergency advice.

## v7 fixes
- Added an everyday-frequency prior over diseases (`PRIOR` in `src/triage.py`, softened with exponent 0.5; an ASSUMPTION that needs doctor review), so a single common symptom such as fever no longer points to rare diseases (e.g. UTI).
- Textbook sanity benchmark with the prior: top-1 0.81 / top-3 0.97.
- Voice: whatever the phone hears is now always sent to the chat (previously it only filled the text box when no symptom was recognised). Extra spellings of how Urdu speech recognition writes "fever", "headache", etc. were added.

## v10 (presentation build)
- Sharper probabilities (temperature 0.9, 'no' answers weigh half of 'yes', up to 8 questions). Dialogue simulation on the author-written textbook patients: top-1 0.79, top-3 0.98 (sanity check only, not independent).
- Three result types: a named disease (with confidence), "general viral/cold guidance" (only for mild cold-like symptoms with no clear disease), and "does not match - see a doctor" for unusual combinations.
- Always-urgent combos: chest pain + sweating/breathlessness/etc., one-sided weakness, stiff neck + fever/headache/nausea.

## v11
- Extractor retrained with 363 negative examples (names, greetings, random words) so inputs like "zubair" no longer start a chat; 363/363 non-health inputs give no symptom.
- Latest leave-one-pattern-out simulated dialogue (default rule, ~5.5 questions): top-1 0.884, top-3 0.942 (results/triage_eval.json).
- Updates without reinstalling: the Android app now loads the web app from GitHub Pages (service worker keeps an offline copy); the laptop/phone PWA uses network-first caching.

## v19
- Questions are now chosen among the 5 most plausible diseases (so they differ per symptom instead of repeating generic ones); leak floor 0.03; eye-pain phrases added.
- Latest leave-one-pattern-out dialogue simulation (default rule, ~4.6 questions): top-1 0.90, top-3 0.935 (results/triage_eval.json).

## v20
- Follow-up questions are restricted to symptoms typical (>=0.45) of the disease(s) that the person's OWN words point to (anchored on stated symptoms, not on 'no' answers), max 6 questions. Leave-one-pattern-out dialogue simulation: top-1 0.83, top-3 0.92, ~4.0 questions on average.
