"""
backend/main.py — FastAPI Inference Server for Cat vs Dog Classifier
===================================================================

Replaces the legacy Streamlit runtime with a dedicated REST API serving:
  - GET  /api/health       : Liveness & model readiness check
  - GET  /api/model-info   : Architecture metadata, test metrics, training history
  - GET  /api/sample-image : Sample pet photo for one-click UI testing
  - POST /api/predict      : Multipart image upload + confidence threshold inference
"""

from contextlib import asynccontextmanager
from io import BytesIO
import json
import os
import sys
import threading
import time
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.model import CLASS_NAMES, IMG_CHANNELS, IMG_SIZE, build_cnn, compile_model
from src.predict import BEST_MODEL_PATH, load_model_for_inference, predict_image

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
SAMPLE_IMAGE_PATH = os.path.join(PROJECT_ROOT, "dataset", "sample_pet.jpg")
METRICS_PATH = os.path.join(MODELS_DIR, "test_metrics.json")
HISTORY_PATH = os.path.join(MODELS_DIR, "training_history.json")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

_model: Any = None
_model_error: str | None = None
_predict_lock = threading.Lock()


def _load_json_if_exists(path: str) -> dict[str, Any] | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _ensure_model_loaded() -> None:
    global _model, _model_error
    try:
        if not os.path.exists(BEST_MODEL_PATH):
            os.makedirs(MODELS_DIR, exist_ok=True)
            init_model = compile_model(build_cnn())
            init_model.save(BEST_MODEL_PATH)
        _model = load_model_for_inference(BEST_MODEL_PATH)
        _model_error = None
    except Exception as exc:
        _model = None
        _model_error = str(exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    _ensure_model_loaded()
    yield


app = FastAPI(
    title="Cat vs Dog Classifier API",
    description="Custom 5-Stage CNN Inference API for the React Frontend",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    if _model is None:
        return {
            "status": "degraded",
            "model_loaded": False,
            "error": _model_error or "Model is not loaded",
            "input_size": IMG_SIZE,
            "classes": [CLASS_NAMES[0], CLASS_NAMES[1]],
        }
    return {
        "status": "ok",
        "model_loaded": True,
        "model_name": getattr(_model, "name", "CatDogCNN_v2"),
        "input_size": IMG_SIZE,
        "channels": IMG_CHANNELS,
        "classes": [CLASS_NAMES[0], CLASS_NAMES[1]],
    }


@app.get("/api/model-info")
def model_info() -> dict[str, Any]:
    metrics = _load_json_if_exists(METRICS_PATH) or {}
    history = _load_json_if_exists(HISTORY_PATH) or {}
    total_params = int(_model.count_params()) if _model is not None else None

    val_acc_list = history.get("val_accuracy") or []
    acc_list = history.get("accuracy") or []
    best_val_acc = max(val_acc_list) if val_acc_list else None

    return {
        "architecture": {
            "name": "Custom CNN v2 (Built from Scratch)",
            "framework": "TensorFlow / Keras 2.17",
            "input_shape": [IMG_SIZE, IMG_SIZE, IMG_CHANNELS],
            "conv_blocks": [
                {"stage": "Block 1", "filters": 32, "kernel": "3x3", "extras": "BatchNorm + ReLU + MaxPool(2x2)"},
                {"stage": "Block 2", "filters": 64, "kernel": "3x3", "extras": "BatchNorm + ReLU + MaxPool(2x2)"},
                {"stage": "Block 3", "filters": 128, "kernel": "3x3", "extras": "BatchNorm + ReLU + MaxPool(2x2)"},
                {"stage": "Block 4", "filters": 256, "kernel": "3x3", "extras": "BatchNorm + ReLU + MaxPool(2x2)"},
                {"stage": "Block 5", "filters": 256, "kernel": "3x3", "extras": "BatchNorm + ReLU + MaxPool(2x2)"},
            ],
            "classifier_head": "Flatten -> Dense(512, ReLU) + BatchNorm + Dropout(0.5) -> Dense(1, Sigmoid)",
            "total_params": total_params,
            "transfer_learning": False,
        },
        "metrics": metrics,
        "training_summary": {
            "epochs_logged": len(acc_list),
            "best_val_accuracy": best_val_acc,
            "final_train_accuracy": acc_list[-1] if acc_list else None,
            "final_val_accuracy": val_acc_list[-1] if val_acc_list else None,
        },
        "history": history,
    }


@app.get("/api/sample-image")
def get_sample_image():
    if not os.path.exists(SAMPLE_IMAGE_PATH):
        raise HTTPException(status_code=404, detail="Sample image not found")
    return FileResponse(SAMPLE_IMAGE_PATH, media_type="image/jpeg", filename="sample_pet.jpg")


@app.post("/api/predict")
async def predict_endpoint(
    file: UploadFile = File(...),
    confidence_threshold: float = Form(0.51),
) -> dict[str, Any]:
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model not ready: {_model_error or 'Model not loaded'}",
        )

    threshold = max(0.50, min(0.95, float(confidence_threshold)))
    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 20 MB upload limit.")

    try:
        pil_preview = Image.open(BytesIO(image_bytes))
        try:
            pil_preview = ImageOps.exif_transpose(pil_preview)
        except Exception:
            pass
        orig_width, orig_height = pil_preview.size
        orig_mode = pil_preview.mode
    except (UnidentifiedImageError, Exception) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid image file. Please upload a valid JPG, JPEG, PNG, or WEBP image. ({exc})",
        )

    start = time.perf_counter()
    with _predict_lock:
        result = predict_image(_model, image_bytes, confidence_threshold=threshold)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    raw_prob = float(result["raw_probability"])

    return {
        "class_name": result["class_name"],
        "is_other": bool(result["is_other"]),
        "candidate_class": result["candidate_class"],
        "class_index": int(result["class_index"]),
        "confidence": float(result["confidence"]),
        "raw_probability": raw_prob,
        "cat_score": round(1.0 - raw_prob, 6),
        "dog_score": round(raw_prob, 6),
        "threshold": float(result["threshold"]),
        "inference_time_ms": round(elapsed_ms, 2),
        "image_info": {
            "filename": file.filename or "uploaded_image",
            "width": orig_width,
            "height": orig_height,
            "mode": orig_mode,
            "model_input": f"{IMG_SIZE}x{IMG_SIZE}x{IMG_CHANNELS}",
        },
    }
