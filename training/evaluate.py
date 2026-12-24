"""
Measure the trained models on cards that training never saw.

    python training/evaluate.py

It answers two questions for each model: how often is the yes/no answer right,
and how well does the heatmap cover the forged area?
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.generate_dataset import TEST_SEED_OFFSET, ForgeryDataset
from models import CombinedForgeryModel, FrequencyForgeryCNN, SpatialForgeryCNN
from training.train import DEFAULT_SAVE_DIR, pick_device

THRESHOLD = 0.5  # the server uses the same one


def load_models(folder: Path, device: torch.device) -> Dict[str, torch.nn.Module]:
    """The same three models as the server: two from files, and their average."""
    models = {}
    for name, model in (("spatial_cnn", SpatialForgeryCNN()), ("frequency_cnn", FrequencyForgeryCNN())):
        path = Path(folder) / f"{name}_best.pth"
        if not path.exists():
            raise SystemExit(f"{path} is missing. Train first with `python training/train.py`.")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved.get("model_state_dict", saved))
        models[name] = model.to(device).eval()
    models["combined"] = CombinedForgeryModel(models["spatial_cnn"], models["frequency_cnn"]).to(device).eval()
    return models


def summarise(peaks: np.ndarray, overlap: np.ndarray, marked: np.ndarray, truth: np.ndarray,
              kinds: List[Optional[str]], threshold: float = THRESHOLD) -> Dict[str, float]:
    """
    Args:
        peaks: highest heatmap value of each card
        overlap, marked, truth: per card, the number of pixels that are correctly marked, marked, and forged
        kinds: the kind of forgery, or None for an untouched card
    """
    forged = np.array([kind is not None for kind in kinds])
    called_forged = peaks > threshold
    found, false_alarms = called_forged[forged].mean(), called_forged[~forged].mean()
    result = {
        "forgeries found": found,
        "false alarms": false_alarms,
        # The average of both groups, so the share of forged cards does not change it.
        "balanced accuracy": (found + 1 - false_alarms) / 2,
        "pixel dice": 2 * overlap.sum() / (marked.sum() + truth.sum()),
    }
    for kind in sorted({k for k in kinds if k}):
        result[f"found: {kind}"] = called_forged[[k == kind for k in kinds]].mean()
    return result


@torch.no_grad()
def evaluate(models: Dict[str, torch.nn.Module], device: torch.device, num_cards: int = 1000,
             image_size: int = 256, batch_size: int = 8) -> Dict[str, Dict[str, float]]:
    cards = ForgeryDataset(num_cards, (image_size, image_size), seed=TEST_SEED_OFFSET)
    kinds = [cards.generate_sample(cards.seed + i)[2] for i in range(num_cards)]
    parts = {name: [] for name in models}
    for start in range(0, num_cards, batch_size):
        batch = [cards[i] for i in range(start, min(start + batch_size, num_cards))]
        images = torch.stack([card["image"] for card in batch]).to(device)
        truth = torch.stack([card["mask"] for card in batch]).flatten(1)
        for name, model in models.items():
            heatmap = model(images).float().cpu().flatten(1)
            marked = (heatmap > THRESHOLD).float()
            parts[name].append(torch.stack(
                [heatmap.amax(1), (marked * truth).sum(1), marked.sum(1), truth.sum(1)], dim=1))
    return {name: summarise(*torch.cat(rows).double().numpy().T, kinds) for name, rows in parts.items()}


def main():
    parser = argparse.ArgumentParser(description="Measure the trained models on unseen cards")
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_SAVE_DIR, help="Folder with the trained models")
    parser.add_argument("--num-cards", type=int, default=1000, help="Number of test cards")
    parser.add_argument("--image-size", type=int, default=256, help="The image size used for training")
    parser.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    args = parser.parse_args()

    device = pick_device() if args.device == "auto" else torch.device(args.device)
    results = evaluate(load_models(args.checkpoints, device), device, args.num_cards, args.image_size)
    names = list(results)
    print(f"{args.num_cards} unseen cards, on {device}\n")
    print("| | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for row in results[names[0]]:
        print(f"| {row} | " + " | ".join(f"{100 * results[name][row]:.1f}%" for name in names) + " |")


if __name__ == "__main__":
    main()
