"""
Backend del detector Humano vs IA.
Usa un modelo BETO (BERT en español) afinado, entrenado en Google Colab.
"""
import io
import os

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
BETO_DIR = os.path.join(MODEL_DIR, "beto-detector-final")

app = FastAPI(title="Detector Humano vs IA")

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# --- Cargar modelo BETO al iniciar el servidor -------------------------------
tokenizer = None
model = None
device = "cuda" if torch.cuda.is_available() else "cpu"


@app.on_event("startup")
def load_model():
    global tokenizer, model
    if not os.path.exists(BETO_DIR):
        print(f"⚠️  No se encontró el modelo en {BETO_DIR}. "
              "Verifica que la carpeta beto-detector-final esté dentro de /model.")
        return
    tokenizer = AutoTokenizer.from_pretrained(BETO_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BETO_DIR)
    model.to(device)
    model.eval()
    print(f"Modelo BETO cargado correctamente (device: {device}).")


class TextRequest(BaseModel):
    text: str


def extract_text_from_upload(file: UploadFile, raw: bytes) -> str:
    filename = (file.filename or "").lower()

    if filename.endswith(".txt") or filename.endswith(".md"):
        return raw.decode("utf-8", errors="ignore")

    if filename.endswith(".pdf"):
        try:
            import pdfplumber
        except ImportError:
            raise HTTPException(500, "Falta pdfplumber: pip install pdfplumber")
        text_parts = []
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text_parts.append(t)
        return "\n".join(text_parts)

    if filename.endswith(".docx"):
        try:
            import docx
        except ImportError:
            raise HTTPException(500, "Falta python-docx: pip install python-docx")
        d = docx.Document(io.BytesIO(raw))
        return "\n".join(p.text for p in d.paragraphs)

    return raw.decode("utf-8", errors="ignore")


def predict_text(text: str) -> dict:
    if model is None or tokenizer is None:
        raise HTTPException(
            503,
            "El modelo no está cargado. Verifica que /model/beto-detector-final exista.",
        )
    if not text or len(text.strip()) < 50:
        raise HTTPException(400, "El texto es muy corto para analizar de forma confiable (mínimo ~50 caracteres).")

    n_words = len(text.split())

    inputs = tokenizer(
        text,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]

    prob_human = float(probs[0])
    prob_ai = float(probs[1])

    return {
        "label": "IA" if prob_ai >= 0.5 else "Humano",
        "prob_ai": round(prob_ai, 4),
        "prob_human": round(prob_human, 4),
        "n_words": n_words,
        "top_features": [],
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict/text")
def predict_from_text(req: TextRequest):
    return predict_text(req.text)


@app.post("/predict/file")
async def predict_from_file(file: UploadFile = File(...)):
    raw = await file.read()
    text = extract_text_from_upload(file, raw)
    result = predict_text(text)
    result["filename"] = file.filename
    return result