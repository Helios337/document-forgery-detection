"""
FastAPI inference server for document forgery detection.
Supports individual predictions and batch analysis with ELA visualization.
"""

import base64
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import SpatialForgeryCNN, FrequencyForgeryCNN, CombinedForgeryModel
from utils import ErrorLevelAnalysis

app = FastAPI(
    title="Document Forgery Detection API",
    description="Detect tampered regions in ID-card/document images using "
                "spatial CNN, frequency-domain CNN, and Error Level Analysis.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CHECKPOINT_DIR = Path(__file__).parent.parent / 'checkpoints'

models = {}
ela = ErrorLevelAnalysis(quality=85)


def load_models():
    """Load all available trained models."""
    model_configs = {
        'spatial_cnn': (SpatialForgeryCNN(in_channels=3), 'spatial_cnn_best.pth'),
        'frequency_cnn': (FrequencyForgeryCNN(in_channels=3), 'frequency_cnn_best.pth'),
    }

    for name, (model, ckpt_name) in model_configs.items():
        ckpt_path = CHECKPOINT_DIR / ckpt_name
        if ckpt_path.exists():
            try:
                checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    model.load_state_dict(checkpoint)
                model.to(DEVICE)
                model.eval()
                models[name] = model
                print(f"  Loaded {name} from {ckpt_path}")
            except Exception as e:
                print(f"  Failed to load {name}: {e}")
        else:
            print(f"  No checkpoint found for {name} at {ckpt_path}")

    # Try loading combined model
    if 'spatial_cnn' in models and 'frequency_cnn' in models:
        combined = CombinedForgeryModel(models['spatial_cnn'], models['frequency_cnn'])
        combined.to(DEVICE)
        combined.eval()
        models['combined'] = combined
        print("  Created combined model from spatial + frequency")


# Try loading models at startup
print("Loading models...")
load_models()
print(f"Models loaded: {list(models.keys())}")
print(f"Device: {DEVICE}")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def preprocess_image(image: np.ndarray, target_size: int = 256) -> torch.Tensor:
    """Preprocess image for model input."""
    h, w = image.shape[:2]
    # Resize to target
    resized = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_AREA)
    # Normalize
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(DEVICE)


def numpy_to_base64(image: np.ndarray) -> str:
    """Convert numpy array to base64 PNG string."""
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8)
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    success, buffer = cv2.imencode('.png', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not success:
        raise ValueError("Failed to encode image")
    return base64.b64encode(buffer).decode('utf-8')


def read_image_from_bytes(data: bytes) -> np.ndarray:
    """Read image from bytes and return RGB numpy array."""
    nparr = np.frombuffer(data, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR) if len(nparr) else None
    if image is None:
        raise HTTPException(400, "The file is not an image that can be read")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def find_regions(heatmap: np.ndarray, threshold: float = 0.5) -> List[dict]:
    """
    Boxes around the areas that look edited, most suspicious first.
    Coordinates are pixels of the uploaded image, counted from its top left corner.
    """
    _, labels, stats, _ = cv2.connectedComponentsWithStats((heatmap > threshold).astype(np.uint8))
    smallest = heatmap.size / 1000  # skip specks of less than 0.1% of the image
    regions = [
        {
            "x": int(x), "y": int(y), "width": int(width), "height": int(height),
            "probability": round(float(heatmap[labels == number].max()), 4),
        }
        for number, (x, y, width, height, area) in enumerate(stats)
        if number > 0 and area >= smallest  # number 0 is the background
    ]
    return sorted(regions, key=lambda region: -region["probability"])


def pick_model(model_name: str) -> torch.nn.Module:
    """Return a loaded model, or explain to the caller why there is none."""
    if not models:
        raise HTTPException(503, "No models loaded. Train models first with `python training/train.py`")
    if model_name not in models:
        raise HTTPException(400, f"Model '{model_name}' not found. Available: {list(models.keys())}")
    return models[model_name]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def root():
    """A page for checking one card by hand."""
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(DEVICE),
        "models_loaded": list(models.keys()),
    }


@app.get("/models")
def list_models():
    return {
        "available_models": list(models.keys()),
        "device": str(DEVICE),
    }


class Region(BaseModel):
    x: int
    y: int
    width: int
    height: int
    probability: float


class PredictResponse(BaseModel):
    is_forged: bool
    forgery_probability: float
    suspicious_regions: List[Region]
    image_width: int
    image_height: int
    tamper_heatmap: str  # base64
    ela_heatmap: str  # base64
    ela_overlay: str  # base64
    original_image: str  # base64
    model_predictions: dict
    processing_time_ms: float


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Form("combined"),
):
    """
    Upload an image and get forgery detection results.
    Returns heatmaps, ELA analysis, and forgery probability.
    """
    start = cv2.getTickCount()

    model = pick_model(model_name)

    # Read image
    contents = await file.read()
    image = read_image_from_bytes(contents)

    # Preprocess
    input_tensor = preprocess_image(image)

    # Predict
    with torch.no_grad():
        pred = model(input_tensor)

    # Get heatmap
    heatmap = pred.squeeze().cpu().numpy()
    heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)

    # Compute ELA
    ela_colored = ela.compute_colored(image)
    ela_overlay = ela.compute_heatmap_overlay(image)

    # Create tamper heatmap visualization
    tamper_vis = (heatmap_resized * 255).astype(np.uint8)
    tamper_colored = cv2.applyColorMap(tamper_vis, cv2.COLORMAP_JET)
    tamper_colored = cv2.cvtColor(tamper_colored, cv2.COLOR_BGR2RGB)

    # Blend with original
    tamper_overlay = cv2.addWeighted(image, 0.6, tamper_colored, 0.4, 0)

    # Decision
    forgery_prob = float(heatmap_resized.max())
    is_forged = forgery_prob > 0.5

    # Individual model predictions
    model_preds = {}
    for mname, m in models.items():
        with torch.no_grad():
            p = m(input_tensor)
        model_preds[mname] = round(float(p.max()), 4)

    elapsed = (cv2.getTickCount() - start) / cv2.getTickFrequency() * 1000

    return PredictResponse(
        is_forged=is_forged,
        forgery_probability=round(forgery_prob, 4),
        suspicious_regions=find_regions(heatmap_resized),
        image_width=image.shape[1],
        image_height=image.shape[0],
        tamper_heatmap=numpy_to_base64(tamper_overlay),
        ela_heatmap=numpy_to_base64(ela_colored),
        ela_overlay=numpy_to_base64(ela_overlay),
        original_image=numpy_to_base64(image),
        model_predictions=model_preds,
        processing_time_ms=round(elapsed, 2),
    )


@app.post("/predict/batch")
async def predict_batch(
    files: List[UploadFile] = File(...),
    model_name: str = Form("combined"),
):
    """Batch prediction for up to 5 images."""
    if len(files) > 5:
        raise HTTPException(400, "Maximum 5 files per batch")
    model = pick_model(model_name)

    results = []
    for file in files:
        contents = await file.read()
        image = read_image_from_bytes(contents)
        input_tensor = preprocess_image(image)

        with torch.no_grad():
            pred = model(input_tensor)

        heatmap = pred.squeeze().cpu().numpy()
        heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))

        results.append({
            "filename": file.filename,
            "is_forged": bool(heatmap_resized.max() > 0.5),
            "forgery_probability": round(float(heatmap_resized.max()), 4),
            "suspicious_regions": find_regions(heatmap_resized),
        })

    return {"results": results, "model": model_name}


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import uvicorn
    print("Starting Document Forgery Detection API...")
    print(f"Models: {list(models.keys()) if models else 'NONE (train first)'}")
    print(f"Device: {DEVICE}")
    uvicorn.run(app, host='0.0.0.0', port=8000, log_level='info')
