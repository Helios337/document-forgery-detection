# Document Forgery / Tamper Detection

> [!WARNING]
> This project does not work from a fresh clone yet.
> Training cannot start because `data/generate_dataset.py` is missing.
> No trained model is included either, so `/predict` answers with error 503.

Maps directly to HyperVerge's Forgery Check product — detects Photoshopped, copy-move, spliced, and GenAI-manipulated ID-card images using **spatial CNNs**, **frequency-domain CNNs (FFT/DCT)**, and **Error Level Analysis (ELA)**.

## Architecture

```mermaid
flowchart TD
    card["Photo of an ID card"] --> spatial["Spatial CNN<br/>U-Net, looks at edges and light"]
    card --> freq["Frequency CNN<br/>FFT and DCT patterns"]
    card --> ela["Error Level Analysis<br/>JPEG re-compression"]
    spatial --> combined["Combined model<br/>average of both"]
    freq --> combined
    combined --> heat["Tamper heatmap and probability"]
    ela --> residual["ELA residual map"]
    heat --> answer["API answer"]
    residual --> answer
```

## Project Structure

```
document-forgery-detection/
├── data/
│   └── generate_dataset.py    # Synthetic ID-card + forgery generator (not in the repository yet)
├── models/
│   ├── cnn_model.py           # Spatial-domain CNN (U-Net)
│   └── frequency_cnn.py       # Frequency-domain CNN (FFT + DCT)
├── training/
│   └── train.py               # Training pipeline (BCE + Dice loss)
├── inference/
│   └── main.py                # FastAPI inference server
├── utils/
│   ├── ela.py                 # Error Level Analysis
│   └── forgery_generator.py   # Synthetic forgery engine
├── notebooks/
│   └── demo.ipynb             # Jupyter demo notebook
├── requirements.txt
└── README.md
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Training

Trains 3 models: spatial CNN, frequency CNN, and a combined ensemble:

```bash
cd training
python train.py --epochs 15 --batch-size 16 --image-size 256
```

Options:
- `--epochs` — number of epochs (default: 15)
- `--batch-size` — batch size (default: 16)
- `--image-size` — input image size (default: 256)
- `--lr` — learning rate (default: 1e-3)
- `--num-train` — training samples (default: 4000)
- `--num-val` — validation samples (default: 1000)
- `--models` — which models to train: `spatial`, `frequency`, `combined` (default: all)

> **Training does not work from a fresh clone yet.**
> `training/train.py` needs `data/generate_dataset.py`, and that file is missing because `.gitignore` leaves out the whole `data/` folder.

## Inference API

Start the FastAPI server:

```bash
cd inference
python main.py
# → http://localhost:8000
```

### Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Web UI |
| `/predict` | POST | Single image forgery detection |
| `/predict/batch` | POST | Batch prediction (up to 5) |
| `/models` | GET | List available models |
| `/health` | GET | Health check |
| `/docs` | GET | Swagger API docs |

### Example

```bash
curl -X POST -F "file=@id_card.jpg" -F "model_name=combined" \
  http://localhost:8000/predict
```

Response includes:
- `is_forged` — boolean decision
- `forgery_probability` — max tamper probability (0-1)
- `tamper_heatmap` — base64 PNG of CNN prediction overlay
- `ela_heatmap` — base64 PNG of Error Level Analysis
- `ela_overlay` — base64 PNG of ELA overlaid on original
- `model_predictions` — per-model scores

## Forgery Types

The synthetic generator creates 4 forgery types:

1. **Copy-Move** — copy a region and paste elsewhere with slight rotation/scale
2. **Splicing** — insert a region from a different image with photometric transforms
3. **Inpainting** — remove a region and fill with surrounding content (object removal)
4. **Text Insertion** — overlay synthetic text (simulates document manipulation)

## Models

### Spatial CNN (`SpatialForgeryCNN`)
U-Net architecture with skip connections. Encoder-decoder that learns spatial forgery artifacts (edge inconsistencies, lighting mismatches).

### Frequency CNN (`FrequencyForgeryCNN`)
Two parallel paths:
- **FFT path**: extracts magnitude spectrum features (periodic tampering artifacts)
- **DCT path**: block-wise DCT coefficients (JPEG blocking artifacts from splicing)
- Features fused and decoded to full-resolution heatmap

### Combined Model (`CombinedForgeryModel`)
Ensemble that averages spatial + frequency predictions for robust detection.

## Error Level Analysis (ELA)

JPEG re-compression at a known quality reveals tampered regions. The ELA module:
- Re-saves the image at quality=85
- Computes pixel-wise absolute difference
- Normalizes and colorizes the residual map
- Tampered regions show higher residual values

## Test it

There are no automated tests yet.
After training, start the server and check the two addresses below.
`/health` should answer, and `/models` should list the models that were loaded.

```bash
curl http://localhost:8000/health
curl http://localhost:8000/models
```

Without trained weights the server starts, but `/predict` answers with error 503 and asks you to train first.

## Jupyter Demo

```bash
jupyter notebook notebooks/demo.ipynb
```
