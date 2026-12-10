"""Food-101 classifier web app (FastAPI).
GET  /accuracy -> values from metrics.json (written by the training notebook, packaged in the image)
POST /predict  -> multipart field "image" -> {"label": ..., "confidence": ...}
"""
import io
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import transforms

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent / "model"))
FIELDS = ["accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"]

torch.set_num_threads(max(1, os.cpu_count() or 1))
METRICS = json.loads((MODEL_DIR / "metrics.json").read_text())
CLASSES = [c.strip() for c in (MODEL_DIR / "classes.txt").read_text().splitlines() if c.strip()]

NET = torchvision.models.resnet50(weights=None)
NET.fc = nn.Linear(NET.fc.in_features, len(CLASSES))
NET.load_state_dict(torch.load(MODEL_DIR / "model.pt", map_location="cpu"))
NET.eval()

# exactly the evaluation transform used in kaggle/train.py
TF = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

app = FastAPI(title="Food-101 classifier - FA23-BCS-113")


@app.get("/")
def root():
    return {"status": "ok", "endpoints": ["/accuracy", "/predict"]}


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in FIELDS}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await image.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="field 'image' must be an image file")
    with torch.inference_mode():
        probs = torch.softmax(NET(TF(img).unsqueeze(0)), dim=1)[0]
    conf, i = probs.max(0)
    return {"label": CLASSES[i.item()], "confidence": round(conf.item(), 4)}
