"""Train, then serve: the path a new user follows."""

import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from data.generate_dataset import SyntheticIDCardGenerator
from models.frequency_cnn import DCTFeatureExtractor
from utils import ErrorLevelAnalysis

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    """Run the README's training command on a tiny dataset."""
    save_dir = tmp_path_factory.mktemp("run") / "nested" / "checkpoints"
    subprocess.run(
        [
            sys.executable, "train.py", "--epochs", "1", "--batch-size", "2",
            "--image-size", "64", "--num-train", "4", "--num-val", "2",
            "--num-workers", "0", "--device", "cpu",
            "--models", "spatial", "frequency", "--save-dir", str(save_dir),
        ],
        cwd=ROOT / "training", check=True, timeout=300,
    )
    return save_dir


@pytest.fixture
def server(monkeypatch):
    module = importlib.import_module("inference.main")
    monkeypatch.setattr(module, "models", {})
    return module


def card_bytes() -> bytes:
    card, _ = SyntheticIDCardGenerator(seed=5).generate_card()
    ok, buffer = cv2.imencode(".jpg", cv2.cvtColor(card, cv2.COLOR_RGB2BGR))
    assert ok
    return buffer.tobytes()


def test_training_saves_where_the_server_looks():
    from inference.main import CHECKPOINT_DIR
    from training.train import DEFAULT_SAVE_DIR

    assert Path(DEFAULT_SAVE_DIR).resolve() == CHECKPOINT_DIR.resolve()


def test_trained_models_answer_predict(checkpoints, server, monkeypatch):
    monkeypatch.setattr(server, "CHECKPOINT_DIR", checkpoints)
    server.load_models()
    client = TestClient(server.app)

    assert set(client.get("/models").json()["available_models"]) == {
        "spatial_cnn", "frequency_cnn", "combined"
    }
    answer = client.post("/predict", files={"file": ("card.jpg", card_bytes(), "image/jpeg")})
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert 0.0 <= body["forgery_probability"] <= 1.0
    assert set(body["model_predictions"]) == {"spatial_cnn", "frequency_cnn", "combined"}

    batch = client.post(
        "/predict/batch",
        files=[("files", (f"{i}.jpg", card_bytes(), "image/jpeg")) for i in range(2)],
    )
    assert batch.status_code == 200 and len(batch.json()["results"]) == 2


def test_regions_are_boxes_in_the_uploaded_image(server):
    heatmap = np.zeros((200, 400), dtype=np.float32)
    heatmap[20:60, 30:130] = 0.7
    heatmap[100:150, 300:380] = 0.95
    heatmap[190, 5] = 0.99  # a speck, not an area
    assert server.find_regions(heatmap) == [
        {"x": 300, "y": 100, "width": 80, "height": 50, "probability": 0.95},
        {"x": 30, "y": 20, "width": 100, "height": 40, "probability": 0.7},
    ]
    assert server.find_regions(np.zeros((200, 400), dtype=np.float32)) == []


def test_the_page_uses_fields_the_api_returns(server):
    page = TestClient(server.app).get("/").text
    fields = set(re.findall(r"answer\.(\w+)", page)) | set(re.findall(r"\['\w+', '(\w+)'\]", page))
    assert "suspicious_regions" in fields
    assert fields - {"detail"} <= set(server.PredictResponse.model_fields)


def test_evaluation_counts_cards_and_pixels():
    from training.evaluate import summarise

    kinds = ["splicing", "splicing", "inpainting", None, None]
    result = summarise(
        peaks=np.array([0.9, 0.2, 0.8, 0.1, 0.6]), overlap=np.array([50, 0, 30, 0, 0]),
        marked=np.array([60, 0, 40, 0, 20]), truth=np.array([80, 80, 40, 0, 0]), kinds=kinds,
    )
    assert result["forgeries found"] == pytest.approx(2 / 3)
    assert result["false alarms"] == pytest.approx(1 / 2)
    assert result["balanced accuracy"] == pytest.approx((2 / 3 + 1 / 2) / 2)
    assert result["pixel dice"] == pytest.approx(160 / 320)
    assert result["found: splicing"] == pytest.approx(1 / 2)
    assert result["found: inpainting"] == 1


def test_evaluation_runs_on_trained_models(checkpoints):
    from training.evaluate import evaluate, load_models

    device = torch.device("cpu")
    results = evaluate(load_models(checkpoints, device), device, num_cards=12, image_size=64)
    assert set(results) == {"spatial_cnn", "frequency_cnn", "combined"}
    for scores in results.values():
        assert all(0 <= value <= 1 for value in scores.values())


@pytest.mark.parametrize("path,field", [("/predict", "file"), ("/predict/batch", "files")])
def test_without_models_the_server_says_so(server, path, field):
    client = TestClient(server.app, raise_server_exceptions=False)
    answer = client.post(path, files={field: ("card.jpg", card_bytes(), "image/jpeg")})
    assert answer.status_code == 503


@pytest.mark.parametrize("path,field", [("/predict", "file"), ("/predict/batch", "files")])
def test_a_file_that_is_not_an_image_is_a_client_error(checkpoints, server, monkeypatch, path, field):
    monkeypatch.setattr(server, "CHECKPOINT_DIR", checkpoints)
    server.load_models()
    client = TestClient(server.app, raise_server_exceptions=False)
    answer = client.post(path, files={field: ("notes.jpg", b"not an image", "image/jpeg")})
    assert answer.status_code == 400


def test_ela_ignores_plain_colour():
    """Red and blue used to be swapped, so any coloured area looked edited."""
    red = np.zeros((64, 64, 3), dtype=np.uint8)
    red[..., 0] = 200
    red[20:40, 20:40] = np.random.RandomState(0).randint(0, 255, (20, 20, 3))
    residual = ErrorLevelAnalysis(quality=85).compute(red)
    assert residual[48:, 48:].mean() < 0.05
    assert residual[20:40, 20:40].mean() > 0.2


def test_dct_layer_computes_a_real_dct():
    block = np.random.RandomState(0).rand(8, 8).astype(np.float32)
    ours = DCTFeatureExtractor(8)(torch.from_numpy(block)[None, None])[0, :, 0, 0]
    assert np.allclose(ours.numpy().reshape(8, 8), cv2.dct(block), atol=1e-4)


def test_notebook_runs_against_trained_models(checkpoints, tmp_path):
    """Run every code cell the way Jupyter would, from the notebooks folder."""
    cells = json.loads((ROOT / "notebooks" / "demo.ipynb").read_text())["cells"]
    code = "\n\n".join(
        "".join(c["source"]).replace("%matplotlib inline", "") for c in cells if c["cell_type"] == "code"
    ).replace("Path('..') / 'checkpoints'", f"Path({str(checkpoints)!r})")
    script = tmp_path / "demo.py"
    script.write_text("import matplotlib; matplotlib.use('Agg')\n" + code)
    result = subprocess.run(
        [sys.executable, str(script)], cwd=ROOT / "notebooks", capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "Created combined model" in result.stdout
