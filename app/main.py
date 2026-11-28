"""FastAPI backend - interactive Urdu voice health assistant.

Run (from the project root):  python -m uvicorn app.main:app --reload
The browser keeps the dialogue state and sends it back with every turn (/api/chat).
"""
import io
import json
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import triage as T  # noqa: E402

ENGINE = T.Triage(ROOT / "models/triage.joblib")
KB = json.loads((ROOT / "knowledge/health_kb.json").read_text(encoding="utf-8"))
app = FastAPI(title="Urdu Voice Health Assistant")


class Turn(BaseModel):
    state: Optional[dict] = None
    text: Optional[str] = None            # new free text (spoken / typed symptoms)
    answer: Optional[dict] = None         # {"symptom": key, "value": "yes"|"no"|"skip"}  (button press)
    answer_text: Optional[str] = None     # spoken / typed reply to the pending question
    pending: Optional[str] = None         # symptom key being asked, or "__safety__"
    safety: Optional[str] = None          # "yes" | "no"  (button press on the safety question)
    add: Optional[list] = None            # symptom keys picked in the symptom sections


def build_result(r):
    preds = []
    for p in r["predictions"]:
        c = KB["conditions"][p["label"]]
        preds.append(dict(label=p["label"], name_ur=c["ur"], name_en=c["en"], confidence=p["confidence"]))
    top = KB["conditions"][preds[0]["label"]]
    sure = preds[0]["confidence"] >= 0.6
    r.update(predictions=preds, advice=dict(home=top["home"], warn=top["warn"], doctor=top["doctor"]), disclaimer=KB["disclaimer"], sure=sure)
    intro = (f"آپ کی علامات سے {top['ur']} کا امکان لگتا ہے۔" if sure else
             f"میں پورے یقین سے نہیں کہہ سکتا، لیکن {top['ur']} کا امکان ہو سکتا ہے۔ ڈاکٹر سے ملنا بہتر ہے۔")
    parts = [intro, "گھر پر خیال: " + "۔ ".join(top["home"]) + "۔", "ان باتوں پر فوراً ڈاکٹر کے پاس جائیں: " + "، ".join(top["warn"]) + "۔", top["doctor"], KB["disclaimer"]]
    if r.get("serious"):
        parts.insert(0, T.EMERGENCY_MSG)
    r["answer_ur"] = " ".join(parts)
    return r


@app.post("/api/chat")
def chat(t: Turn):
    r = ENGINE.step(t.state, text=t.text, answer=t.answer, answer_text=t.answer_text, pending=t.pending, safety=t.safety, add=t.add)
    if r["type"] == "result":
        r = build_result(r)
    elif r["type"] == "question":
        r["speak_ur"] = r["question_ur"]
    elif r["type"] == "safety":
        r["speak_ur"] = r["question_ur"]
    elif r["type"] == "emergency":
        r["speak_ur"] = r["message_ur"]
    else:
        r["speak_ur"] = r.get("message_ur", "")
    return r


@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    """Optional offline Urdu speech-to-text with Whisper:  pip install faster-whisper"""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise HTTPException(501, "faster-whisper is not installed on the server")
    global _whisper
    if "_whisper" not in globals():
        _whisper = WhisperModel("small", compute_type="int8")
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as f:
        f.write(await audio.read()); name = f.name
    segs, _ = _whisper.transcribe(name, language="ur")
    return dict(text=" ".join(s.text for s in segs).strip())


@app.get("/api/tts")
def tts(text: str):
    """Optional server-side Urdu text-to-speech (needs internet): pip install gTTS"""
    try:
        from gtts import gTTS
    except ImportError:
        raise HTTPException(501, "gTTS is not installed")
    buf = io.BytesIO(); gTTS(text[:900], lang="ur").write_to_fp(buf); buf.seek(0)
    return StreamingResponse(buf, media_type="audio/mpeg")


@app.get("/api/health")
def health():
    return dict(ok=True, diseases=len(ENGINE.classes), symptoms=len(T.KEYS), whisper_available=_has("faster_whisper"), tts_available=_has("gtts"))


def _has(mod):
    import importlib.util
    return importlib.util.find_spec(mod) is not None


# the web app (index.html, engine.js, model.json, manifest, service worker, icons) is served from the root
app.mount("/", StaticFiles(directory=ROOT / "app/static", html=True), name="web")
