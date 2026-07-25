"""
Synthetic forgery generator for document images.
Generates realistic tampered ID-card images with ground-truth masks.
Forgery types: copy-move, splicing, inpainting, text manipulation.
"""

import cv2
import numpy as np
import random
from typing import Tuple, Optional, Dict, List
from skimage import draw, transform


class ForgeryGenerator:
    """
    Apply synthetic forgeries to ID-card/document images.
    Each forgery produces a binary mask where 1 = tampered region.
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        np_rng = np.random.RandomState(seed)

    def _random_polygon(self, h: int, w: int, min_radius: int = 20) -> np.ndarray:
        """Generate a random polygon within image bounds."""
        cx, cy = self.rng.randint(w // 4, 3 * w // 4), self.rng.randint(h // 4, 3 * h // 4)
        radius = self.rng.randint(min_radius, min(h, w) // 4)
        n_vertices = self.rng.randint(4, 8)
        angles = sorted([self.rng.uniform(0, 2 * np.pi) for _ in range(n_vertices)])
        points = []
        for angle in angles:
            r = radius * self.rng.uniform(0.6, 1.0)
            x = int(cx + r * np.cos(angle))
            y = int(cy + r * np.sin(angle))
            points.append([x, y])
        return np.array(points, dtype=np.int32)

    def _random_rect(self, h: int, w: int, min_size: int = 30) -> Tuple[int, int, int, int]:
        """Random rectangle region."""
        rw = self.rng.randint(min_size, w // 3)
        rh = self.rng.randint(min_size, h // 3)
        x = self.rng.randint(10, w - rw - 10)
        y = self.rng.randint(10, h - rh - 10)
        return x, y, rw, rh

    def copy_move(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Copy a region and paste it elsewhere in the image.

        Returns:
            (forged_image, ground_truth_mask)
        """
        h, w = image.shape[:2]
        forged = image.copy()
        mask = np.zeros((h, w), dtype=np.uint8)

        # Source region
        x, y, rw, rh = self._random_rect(h, w, min_size=25)
        src_region = forged[y:y + rh, x:x + rw].copy()

        # Apply slight transform to evade naive detection
        angle = self.rng.uniform(-5, 5)
        scale = self.rng.uniform(0.95, 1.05)
        M = cv2.getRotationMatrix2D((rw / 2, rh / 2), angle, scale)
        src_region = cv2.warpAffine(src_region, M, (rw, rh), borderMode=cv2.BORDER_REPLICATE)

        # Target position (different from source)
        for _ in range(100):
            tx = self.rng.randint(10, w - rw - 10)
            ty = self.rng.randint(10, h - rh - 10)
            if abs(tx - x) > 15 or abs(ty - y) > 15:
                break

        # Blend edges for realism
        forged[ty:ty + rh, tx:tx + rw] = src_region
        mask[ty:ty + rh, tx:tx + rw] = 1

        return forged, mask

    def splicing(self, image: np.ndarray, source_image: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Splice a region from a different image (or a transformed self-region)
        into the target image.

        Returns:
            (forged_image, ground_truth_mask)
        """
        h, w = image.shape[:2]
        forged = image.copy()
        mask = np.zeros((h, w), dtype=np.uint8)

        if source_image is not None:
            src = source_image
        else:
            # Use a random region from the same image with heavy transforms
            src = image.copy()

        sh, sw = src.shape[:2]
        x, y, rw, rh = self._random_rect(h, w, min_size=20)

        # Extract source region from src image
        sx = self.rng.randint(0, max(1, sw - rw))
        sy = self.rng.randint(0, max(1, sh - rh))
        patch = src[sy:sy + rh, sx:sx + rw].copy()

        # Apply photometric transforms
        brightness = self.rng.uniform(0.8, 1.2)
        contrast = self.rng.uniform(0.8, 1.2)
        patch = np.clip(patch.astype(np.float32) * brightness, 0, 255)
        patch = np.clip(128 + (patch - 128) * contrast, 0, 255).astype(np.uint8)

        forged[y:y + rh, x:x + rw] = patch
        mask[y:y + rh, x:x + rw] = 1

        return forged, mask

    def inpainting(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove a region and fill with surrounding content (object removal).
        Uses OpenCV inpainting to simulate realistic removal.

        Returns:
            (forged_image, ground_truth_mask)
        """
        h, w = image.shape[:2]
        forged = image.copy()
        mask = np.zeros((h, w), dtype=np.uint8)

        # Create a polygonal region to remove
        poly = self._random_polygon(h, w, min_radius=15)
        cv2.fillPoly(mask, [poly], 1)

        # Inpaint the region
        inpaint_mask = (mask * 255).astype(np.uint8)
        forged = cv2.inpaint(forged, inpaint_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

        return forged, mask

    def text_insertion(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate text/document manipulation by inserting a synthetic text
        region overlaid on the image.

        Returns:
            (forged_image, ground_truth_mask)
        """
        h, w = image.shape[:2]
        forged = image.copy()
        mask = np.zeros((h, w), dtype=np.uint8)

        # Pick a region (typically a text area - mid-section of ID card)
        x, y, rw, rh = self._random_rect(h, w, min_size=30)
        # Make the region wider than tall (text-like)
        rh = max(rh, rw // 3)
        rw = rw * 2

        # Create a synthetic text block
        text_block = np.ones((rh, rw, 3), dtype=np.uint8) * 240  # near-white
        # Add some random text-like lines
        for i in range(rh // 8):
            ly = 10 + i * 12
            if ly > rh - 10:
                break
            line_color = self.rng.randint(0, 60)
            line_width = self.rng.randint(rw // 3, rw - 10)
            lx = self.rng.randint(5, rw - line_width - 5)
            text_block[ly:ly + 3, lx:lx + line_width] = line_color

        # Clamp position
        x = min(x, w - rw - 5)
        y = min(y, h - rh - 5)

        forged[y:y + rh, x:x + rw] = text_block
        mask[y:y + rh, x:x + rw] = 1

        return forged, mask

    def apply_random_forgery(self, image: np.ndarray,
                              source_image: Optional[np.ndarray] = None) -> Tuple[str, np.ndarray, np.ndarray]:
        """
        Apply a random forgery type to the image.

        Returns:
            (forgery_type, forged_image, ground_truth_mask)
        """
        forgery_types = ['copy_move', 'splicing', 'inpainting', 'text_insertion']
        ftype = self.rng.choice(forgery_types)

        if ftype == 'copy_move':
            forged, mask = self.copy_move(image)
        elif ftype == 'splicing':
            forged, mask = self.splicing(image, source_image)
        elif ftype == 'inpainting':
            forged, mask = self.inpainting(image)
        else:
            forged, mask = self.text_insertion(image)

        return ftype, forged, mask

    def apply_all_forgeries(self, image: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Apply all forgery types and return dict of results."""
        results = {}
        results['copy_move'] = self.copy_move(image)
        if image.shape[0] > 50:
            results['splicing'] = self.splicing(image)
        results['inpainting'] = self.inpainting(image)
        results['text_insertion'] = self.text_insertion(image)
        return results