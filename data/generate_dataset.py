"""
Synthetic ID cards, with and without forgeries, for training and the demo notebook.

Every card is invented: the names come from a short list and the photo is a drawing.
Samples are generated on demand from a seed, so nothing has to be downloaded or stored.
"""

import random
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from utils.forgery_generator import ForgeryGenerator

# Height and width are multiples of 16, which the U-Net needs.
CARD_SIZE = (256, 400)

# Validation seeds start here, so validation cards never repeat training cards.
VALIDATION_SEED_OFFSET = 10_000_000
# Test seeds start here. Neither training nor the choice of the best model ever sees these cards.
TEST_SEED_OFFSET = 20_000_000

FIRST_NAMES = ["Aarav", "Maya", "Liam", "Sofia", "Noah", "Amara", "Kenji", "Elena", "Omar", "Ines"]
LAST_NAMES = ["Sharma", "Okafor", "Garcia", "Novak", "Tanaka", "Haddad", "Silva", "Larsen", "Mehta", "Rossi"]
TITLES = ["NATIONAL IDENTITY CARD", "DRIVING LICENCE", "RESIDENT PERMIT", "EMPLOYEE CARD"]
FONT = cv2.FONT_HERSHEY_SIMPLEX


def jpeg_round_trip(image: np.ndarray, quality: int) -> np.ndarray:
    """Save and reopen an RGB image as JPEG, as a phone or an editor would."""
    ok, buffer = cv2.imencode(
        ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:
        raise ValueError("Failed to encode image")
    return cv2.cvtColor(cv2.imdecode(buffer, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


class SyntheticIDCardGenerator:
    """Draw invented ID cards. The same seed always gives the same cards."""

    def __init__(self, card_size: Tuple[int, int] = CARD_SIZE, seed: Optional[int] = None):
        self.height, self.width = card_size
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    def generate_card(self) -> Tuple[np.ndarray, Dict[str, str]]:
        """
        Returns:
            (RGB uint8 image of shape (H, W, 3), the details printed on the card)
        """
        details = self._random_details()
        card = self._background()
        self._draw_header(card, details["title"])
        self._draw_photo(card)
        self._draw_fields(card, details)

        noise = self.np_rng.normal(0, self.rng.uniform(1.0, 4.0), card.shape)
        card = np.clip(card.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        # A real photo of a card has been through JPEG once before anyone edits it.
        return jpeg_round_trip(card, self.rng.randint(70, 92)), details

    def _random_details(self) -> Dict[str, str]:
        rng = self.rng
        return {
            "title": rng.choice(TITLES),
            "name": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
            "date_of_birth": f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(1950, 2005)}",
            "id_number": "".join(rng.choice("0123456789") for _ in range(10)),
            "expires": f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(2027, 2036)}",
        }

    def _background(self) -> np.ndarray:
        """A pale gradient with fine wavy security lines."""
        top = np.array([self.rng.randint(195, 250) for _ in range(3)], dtype=np.float32)
        bottom = np.array([self.rng.randint(195, 250) for _ in range(3)], dtype=np.float32)
        blend = np.linspace(0, 1, self.height, dtype=np.float32)[:, None, None]
        card = np.repeat(top * (1 - blend) + bottom * blend, self.width, axis=1).astype(np.uint8)

        line_colour = tuple(int(c) - 22 for c in top)
        xs = np.arange(0, self.width, 4)
        phase, amplitude = self.rng.uniform(0, 6.28), self.rng.uniform(3, 9)
        for y in range(0, self.height, self.rng.randint(9, 15)):
            ys = y + amplitude * np.sin(xs / self.rng.uniform(18, 22) + phase)
            points = np.stack([xs, ys], axis=1).astype(np.int32)
            cv2.polylines(card, [points], False, line_colour, 1, cv2.LINE_AA)
        return card

    def _draw_header(self, card: np.ndarray, title: str) -> None:
        colour = tuple(self.rng.randint(15, 120) for _ in range(3))
        bar = int(self.height * 0.16)
        cv2.rectangle(card, (0, 0), (self.width, bar), colour, -1)
        cv2.putText(card, title, (14, int(bar * 0.68)), FONT, self.height / 480, (245, 245, 245), 1, cv2.LINE_AA)

    def _draw_photo(self, card: np.ndarray) -> None:
        """A simple drawn portrait: background, shoulders, head and hair."""
        x0, y0 = int(self.width * 0.05), int(self.height * 0.25)
        w, h = int(self.width * 0.25), int(self.height * 0.48)
        photo = np.full((h, w, 3), [self.rng.randint(150, 225) for _ in range(3)], dtype=np.uint8)
        skin = self.rng.choice([(236, 200, 172), (205, 160, 125), (160, 112, 80), (105, 70, 50)])
        hair = self.rng.choice([(30, 25, 22), (85, 55, 35), (150, 110, 60), (120, 120, 120)])
        shirt = tuple(self.rng.randint(20, 200) for _ in range(3))
        centre = (w // 2, int(h * 0.42))
        cv2.ellipse(photo, (w // 2, h), (int(w * 0.44), int(h * 0.30)), 0, 180, 360, shirt, -1, cv2.LINE_AA)
        cv2.ellipse(photo, (centre[0], centre[1] - 6), (int(w * 0.27), int(h * 0.27)), 0, 0, 360, hair, -1, cv2.LINE_AA)
        cv2.ellipse(photo, centre, (int(w * 0.21), int(h * 0.23)), 0, 0, 360, skin, -1, cv2.LINE_AA)
        for side in (-1, 1):
            cv2.circle(photo, (centre[0] + side * int(w * 0.08), centre[1] - 3), 2, (25, 25, 25), -1, cv2.LINE_AA)
        cv2.ellipse(photo, (centre[0], centre[1] + int(h * 0.10)), (int(w * 0.07), 3), 0, 0, 180, (130, 50, 50), 1, cv2.LINE_AA)
        card[y0:y0 + h, x0:x0 + w] = photo
        cv2.rectangle(card, (x0, y0), (x0 + w, y0 + h), (90, 90, 90), 1)

    def _draw_fields(self, card: np.ndarray, details: Dict[str, str]) -> None:
        x, y = int(self.width * 0.35), int(self.height * 0.30)
        ink = tuple([self.rng.randint(10, 60)] * 3)
        fields = [
            ("Name", details["name"]),
            ("Date of birth", details["date_of_birth"]),
            ("ID number", details["id_number"]),
            ("Expires", details["expires"]),
        ]
        for label, value in fields:
            cv2.putText(card, label, (x, y), FONT, self.height / 820, (105, 105, 105), 1, cv2.LINE_AA)
            cv2.putText(card, value, (x, y + int(self.height * 0.065)), FONT, self.height / 540, ink, 1, cv2.LINE_AA)
            y += int(self.height * 0.135)
        code = f"ID<{details['name'].upper().replace(' ', '<<')}<<{details['id_number']}".ljust(36, "<")
        cv2.putText(card, code, (14, int(self.height * 0.94)), FONT, self.height / 640, ink, 1, cv2.LINE_AA)


class ForgeryDataset(Dataset):
    """
    Pairs of a card image and the mask of its forged pixels.

    Each item is a dict with `image` (3, H, W) in 0-1 and `mask` (1, H, W) of 0 or 1.
    Untouched cards have an empty mask, so the models also learn what a real card looks like.
    Item `i` depends only on `seed + i`, so a dataset is the same every time.
    """

    def __init__(
        self,
        num_samples: int = 1000,
        image_size: Tuple[int, int] = (256, 256),
        forged_fraction: float = 0.7,
        seed: int = 0,
    ):
        self.num_samples = num_samples
        self.image_size = image_size
        self.forged_fraction = forged_fraction
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        if not 0 <= index < self.num_samples:
            raise IndexError(index)
        image, mask, _ = self.generate_sample(self.seed + index)

        height, width = self.image_size
        # The server resizes the same way, so the models see the same kind of input in both places.
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        return {
            "image": torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1),
            "mask": torch.from_numpy(mask.astype(np.float32)).unsqueeze(0),
        }

    def generate_sample(self, seed: int) -> Tuple[np.ndarray, np.ndarray, Optional[str]]:
        """One full-size card, its mask, and the kind of forgery (None for an untouched card)."""
        rng = random.Random(seed)
        cards = SyntheticIDCardGenerator(seed=seed)
        image, _ = cards.generate_card()
        mask, kind = np.zeros(image.shape[:2], dtype=np.uint8), None
        if rng.random() < self.forged_fraction:
            other_card, _ = cards.generate_card()
            kind, image, mask = ForgeryGenerator(seed=seed).apply_random_forgery(image, other_card)
        # Saved once more after editing, or just re-saved by a messaging app.
        return jpeg_round_trip(image, rng.randint(85, 98)), mask, kind


def create_dataloaders(
    batch_size: int = 16,
    image_size: Tuple[int, int] = (256, 256),
    num_train: int = 4000,
    num_val: int = 1000,
    num_workers: int = 4,
    seed: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """Training and validation loaders over cards that never overlap."""
    train = ForgeryDataset(num_train, image_size, seed=seed)
    val = ForgeryDataset(num_val, image_size, seed=seed + VALIDATION_SEED_OFFSET)
    options = {"batch_size": batch_size, "num_workers": num_workers, "persistent_workers": num_workers > 0}
    return DataLoader(train, shuffle=True, **options), DataLoader(val, shuffle=False, **options)
