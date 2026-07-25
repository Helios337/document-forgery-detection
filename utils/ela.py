"""
Error Level Analysis (ELA) for detecting tampered regions in images.
ELA exploits the fact that JPEG compression artifacts differ between original
and tampered regions. Re-saving at a known quality level reveals these differences.
"""

import cv2
import numpy as np
from PIL import Image
import io


class ErrorLevelAnalysis:
    """
    Perform Error Level Analysis on an image.
    Higher ELA residuals indicate regions more likely tampered.
    """

    def __init__(self, quality: int = 85):
        """
        Args:
            quality: JPEG quality level for re-compression (0-100).
                     Lower = more aggressive compression, higher = subtler differences.
                     85 is a good default for ID-card images.
        """
        self.quality = quality

    def compute(self, image: np.ndarray) -> np.ndarray:
        """
        Compute ELA residual map.

        Args:
            image: RGB image as uint8 numpy array (H, W, 3)

        Returns:
            ELA residual map as float32 numpy array (H, W) — normalized 0-1
        """
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)

        # Encode to JPEG and decode back at the specified quality
        pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.shape[-1] == 3 else image)

        buffer = io.BytesIO()
        pil_img.save(buffer, format='JPEG', quality=self.quality)
        buffer.seek(0)
        recompressed = np.array(Image.open(buffer))

        if len(recompressed.shape) == 2:
            recompressed = cv2.cvtColor(recompressed, cv2.COLOR_GRAY2RGB)

        # Calculate difference (residual)
        diff = cv2.absdiff(image, recompressed).astype(np.float32)

        # Average across channels -> single-channel residual map
        ela_map = np.mean(diff, axis=2)

        # Normalize to [0, 1]
        max_val = ela_map.max()
        if max_val > 0:
            ela_map = ela_map / max_val

        return ela_map

    def compute_colored(self, image: np.ndarray, scale: float = 15.0) -> np.ndarray:
        """
        Compute ELA and return a color-enhanced visualization.

        Args:
            image: RGB image as uint8 numpy array (H, W, 3)
            scale: Multiplication factor for residual visibility

        Returns:
            Color ELA visualization (H, W, 3) uint8
        """
        ela_map = self.compute(image)

        # Scale up residuals for visibility
        ela_scaled = np.clip(ela_map * scale * 255, 0, 255).astype(np.uint8)

        # Apply colormap for visual clarity
        ela_colored = cv2.applyColorMap(ela_scaled, cv2.COLORMAP_HOT)
        ela_colored = cv2.cvtColor(ela_colored, cv2.COLOR_BGR2RGB)

        return ela_colored

    def compute_heatmap_overlay(self, image: np.ndarray, alpha: float = 0.4) -> np.ndarray:
        """
        Overlay ELA heatmap on the original image.

        Args:
            image: RGB image as uint8 numpy array (H, W, 3)
            alpha: Opacity of the heatmap overlay

        Returns:
            Overlay image (H, W, 3) uint8
        """
        heatmap = self.compute_colored(image)
        overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
        return overlay