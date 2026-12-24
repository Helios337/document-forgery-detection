# Document Forgery / Tamper Detection

Finds edited areas in photos of ID cards: copied, pasted, removed and overwritten parts.
It combines a **spatial CNN**, a **frequency-domain CNN (FFT and DCT)** and **Error Level Analysis (ELA)**.
The idea follows HyperVerge's Forgery Check product.

![The upload page, with a red box around the edited part of a card](docs/page.png)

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
│   └── generate_dataset.py    # Synthetic ID-card + forgery generator
├── models/
│   ├── cnn_model.py           # Spatial-domain CNN (U-Net)
│   └── frequency_cnn.py       # Frequency-domain CNN (FFT + DCT)
├── training/
│   ├── train.py               # Training pipeline (BCE + Dice loss)
│   └── evaluate.py            # Measures the trained models on unseen cards
├── inference/
│   ├── main.py                # FastAPI inference server
│   └── index.html             # Upload page
├── utils/
│   ├── ela.py                 # Error Level Analysis
│   └── forgery_generator.py   # Synthetic forgery engine
├── notebooks/
│   └── demo.ipynb             # Jupyter demo notebook
├── tests/                     # Trains tiny models, serves them and checks the answers
├── requirements.txt
├── requirements-dev.txt       # The same, plus what the tests need
└── README.md
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Training

The training cards are drawn by the computer while training runs, so there is nothing to download.

```bash
python training/train.py --models spatial frequency
```

The models are saved in `checkpoints/`, where the server looks for them.
The server averages the two models itself, so you do not need to train `combined`.

| Option | Default | Meaning |
|---|---|---|
| `--epochs` | 15 | Number of epochs |
| `--batch-size` | 16 | Lower it if memory runs out |
| `--image-size` | 256 | Input image size |
| `--lr` | 1e-3 | Learning rate |
| `--num-train` | 4000 | Training cards |
| `--num-val` | 1000 | Validation cards |
| `--models` | all | `spatial`, `frequency`, `combined` |
| `--device` | auto | `cuda`, `mps` or `cpu` |

## Results

These are the results on 1,000 new cards that training never saw.
Measure your own models the same way with `python training/evaluate.py`.

| | Spatial CNN | Frequency CNN | Combined |
|---|---|---|---|
| Edited cards found | 74.9% | 95.0% | 83.8% |
| Untouched cards wrongly called edited | 0.0% | 33.9% | 0.9% |
| Balanced accuracy | 87.4% | 80.6% | **91.5%** |
| Overlap with the edited area (Dice) | 77.4% | 82.2% | **82.9%** |

The combined model finds each kind of edit this often:

| Text insertion | Splicing | Copy-move | Inpainting |
|---|---|---|---|
| 100.0% | 98.3% | 85.4% | 52.9% |

For these results, the spatial CNN learned from 1,500 cards for 6 epochs, and the frequency CNN from 3,000 cards for 8 epochs.
Both runs together took about 80 minutes on a MacBook with an M3 chip.

### Limits

- The models have only seen cards drawn by the computer. They were not tested on photos of real cards, so do not use an answer as proof.
- Removing something and filling the gap (inpainting) is missed about half of the time.
- Images made or changed by generative AI are not part of the training data.

## Inference API

Start the FastAPI server:

```bash
python inference/main.py
```

Then open http://localhost:8000, choose a picture and press **Check the card**.

### Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Upload page |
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
- `is_forged` - boolean decision
- `forgery_probability` - max tamper probability (0-1)
- `suspicious_regions` - a box around each area that looks edited: `x`, `y`, `width` and `height` in pixels, and its `probability`
- `image_width` and `image_height` - size of the uploaded image in pixels
- `tamper_heatmap` - base64 PNG of CNN prediction overlay
- `ela_heatmap` - base64 PNG of Error Level Analysis
- `ela_overlay` - base64 PNG of ELA overlaid on original
- `model_predictions` - per-model scores

## Forgery Types

The synthetic generator creates 4 forgery types:

1. **Copy-Move** - copy a region and paste elsewhere with slight rotation/scale
2. **Splicing** - insert a region from a different image with photometric transforms
3. **Inpainting** - remove a region and fill with surrounding content (object removal)
4. **Text Insertion** - overlay synthetic text (simulates document manipulation)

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

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests train two tiny models, start the server with them, and check its answers, the evaluation and the notebook.
They take a few minutes and need no download.

Without trained models the server still starts, but `/predict` answers with error 503 and asks you to train first.

## Jupyter Demo

```bash
jupyter notebook notebooks/demo.ipynb
```

## Licence

[MIT](LICENSE)
