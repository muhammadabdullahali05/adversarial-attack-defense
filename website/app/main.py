"""FastAPI backend: serves the website and the /api endpoints. No API key is needed:
the .pt model files are loaded straight from disk by this server."""
import os
import re
import threading

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from . import ml
from .report import build_pdf

app = FastAPI(title="Adversarial ML Lab")
STATIC = os.path.join(os.path.dirname(__file__), "..", "static")
LOCK = threading.Lock()  # CPU-bound work: one request at a time keeps memory low on free hosting
MAX_BYTES = 8 * 1024 * 1024


@app.on_event("startup")
def _load():
    ml.get_models()


async def _read(image: UploadFile, attack: str, defense: str, eps: int):
    if attack not in ml.ATTACKS or defense not in ml.DEFENSES or not 0 <= eps <= 16:
        raise HTTPException(400, "Bad parameters")
    data = await image.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 8 MB")
    try:
        return ml.load_image(data)
    except Exception:
        raise HTTPException(400, "Could not read that file as an image")


@app.get("/api/health")
def health():
    return {"ok": True, "classes": ml.CLASSES}


@app.post("/api/analyze")
async def analyze(image: UploadFile = File(...), attack: str = Form("fgsm"),
                  eps: int = Form(8), defense: str = Form("none")):
    x = await _read(image, attack, defense, eps)
    with LOCK:
        res = ml.analyze(x, attack, eps, defense)
    res["images"] = {k: ml.pil_to_b64(v) for k, v in res["images"].items()}
    return res


@app.post("/api/sweep")
async def sweep(image: UploadFile = File(...), attack: str = Form("fgsm"),
                eps: int = Form(8), defense: str = Form("none")):
    x = await _read(image, attack, defense, eps)
    with LOCK:
        return ml.sweep(x, attack, defense)


@app.post("/api/report")
async def report(image: UploadFile = File(...), attack: str = Form("fgsm"),
                 eps: int = Form(8), defense: str = Form("none")):
    x = await _read(image, attack, defense, eps)
    with LOCK:
        res = ml.analyze(x, attack, eps, defense)
        sw = ml.sweep(x, attack, defense)
    name = re.sub(r"[^\w.\- ]", "", image.filename or "image")[:60] or "image"
    pdf = build_pdf(res, sw, name)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="adversarial-report.pdf"'})


@app.get("/learn")
def learn():
    return FileResponse(os.path.join(STATIC, "learn.html"))


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
