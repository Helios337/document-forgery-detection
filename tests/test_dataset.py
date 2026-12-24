"""The synthetic ID-card dataset that training and the notebook depend on."""

import subprocess
from pathlib import Path

import numpy as np
import torch

from data.generate_dataset import ForgeryDataset, SyntheticIDCardGenerator, create_dataloaders

ROOT = Path(__file__).resolve().parent.parent


def test_generator_script_is_not_ignored_by_git():
    result = subprocess.run(
        ["git", "check-ignore", "-q", "data/generate_dataset.py"], cwd=ROOT, check=False
    )
    assert result.returncode == 1, "data/generate_dataset.py must be uploaded with the project"


def test_card_is_an_rgb_image_the_models_accept():
    card, details = SyntheticIDCardGenerator(seed=1).generate_card()
    height, width, channels = card.shape
    assert card.dtype == np.uint8 and channels == 3
    # The U-Net halves the image four times, and the notebook feeds cards in directly.
    assert height % 16 == 0 and width % 16 == 0
    assert details["name"] and details["id_number"]


def test_same_seed_gives_the_same_card():
    first, _ = SyntheticIDCardGenerator(seed=7).generate_card()
    second, _ = SyntheticIDCardGenerator(seed=7).generate_card()
    other, _ = SyntheticIDCardGenerator(seed=8).generate_card()
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_samples_have_the_shape_training_expects():
    dataset = ForgeryDataset(num_samples=6, image_size=(64, 96), seed=3)
    assert len(dataset) == 6
    for sample in (dataset[i] for i in range(len(dataset))):
        assert sample["image"].shape == (3, 64, 96)
        assert sample["mask"].shape == (1, 64, 96)
        assert sample["image"].dtype == torch.float32
        assert 0.0 <= float(sample["image"].min()) and float(sample["image"].max()) <= 1.0
        assert set(sample["mask"].unique().tolist()) <= {0.0, 1.0}


def test_dataset_mixes_real_and_forged_cards():
    dataset = ForgeryDataset(num_samples=40, image_size=(64, 64), forged_fraction=0.5, seed=0)
    forged = [bool(dataset[i]["mask"].any()) for i in range(len(dataset))]
    assert 10 <= sum(forged) <= 30


def test_samples_are_repeatable_and_validation_cards_are_new():
    train_loader, val_loader = create_dataloaders(
        batch_size=2, image_size=(64, 64), num_train=4, num_val=4, num_workers=0
    )
    train, val = train_loader.dataset, val_loader.dataset
    assert torch.equal(train[0]["image"], train[0]["image"])
    for i in range(4):
        for j in range(4):
            assert not torch.equal(train[i]["image"], val[j]["image"])
