"""
Frequency-domain CNN for forgery detection.
Uses FFT and DCT features to detect tampering artifacts invisible in the spatial domain.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class FFTFeatureExtractor(nn.Module):
    """
    Extract frequency-domain features using FFT.
    Converts spatial patches to magnitude spectrum for CNN processing.
    """

    def __init__(self, normalize: bool = True):
        super().__init__()
        self.normalize = normalize

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W) float tensor
        Returns: (B, 2, H, W) — real and imag components after FFT shift
        """
        # Apply FFT
        fft = torch.fft.fft2(x, norm='ortho' if self.normalize else 'backward')
        fft_shifted = torch.fft.fftshift(fft)

        # Stack real and imaginary parts
        out = torch.cat([fft_shifted.real, fft_shifted.imag], dim=1)
        return out


class DCTFeatureExtractor(nn.Module):
    """
    Extract DCT features (block-wise) for forgery detection.
    DCT domain reveals JPEG block artifacts from splicing.
    """

    def __init__(self, block_size: int = 8):
        super().__init__()
        self.block_size = block_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute block-wise DCT using 2D convolution with DCT basis.
        x: (B, C, H, W)
        Returns: (B, C * block_size^2, H//block_size, W//block_size)
        """
        B, C, H, W = x.shape
        N = self.block_size

        # Pad to multiples of block_size
        pad_h = (N - H % N) % N
        pad_w = (N - W % N) % N
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

        _, _, Hp, Wp = x.shape

        # Create DCT basis as convolution filters — one set of N*N filters
        dct_filters = self._create_dct_basis(N, x.device, x.dtype)  # (N*N, 1, N, N)

        # Reshape input: (B, C, H, W) -> (B*C, 1, H, W) — each channel processed independently
        x_reshaped = x.view(B * C, 1, Hp, Wp)

        # Apply DCT via convolution: each input channel -> N*N coefficient maps
        dct_coeffs = F.conv2d(x_reshaped, dct_filters, stride=N)  # (B*C, N*N, Hp/N, Wp/N)

        # Reshape back: collect all C * N*N coefficient maps
        _, D, Hd, Wd = dct_coeffs.shape  # D = N*N
        dct_coeffs = dct_coeffs.view(B, C * D, Hd, Wd)  # (B, C*N*N, Hd, Wd)

        return dct_coeffs

    def _create_dct_basis(self, N: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Create DCT basis functions as convolution kernels."""
        basis = torch.zeros(N * N, 1, N, N, device=device, dtype=dtype)
        for i in range(N):
            for j in range(N):
                kernel = torch.zeros(N, N, device=device, dtype=dtype)
                for u in range(N):
                    for v in range(N):
                        cu = 1.0 / np.sqrt(N) if u == 0 else np.sqrt(2.0 / N)
                        cv = 1.0 / np.sqrt(N) if v == 0 else np.sqrt(2.0 / N)
                        kernel[u, v] = cu * cv * \
                            np.cos((2 * i + 1) * u * np.pi / (2 * N)) * \
                            np.cos((2 * j + 1) * v * np.pi / (2 * N))
                basis[i * N + j, 0] = kernel
        return basis


class FrequencyForgeryCNN(nn.Module):
    """
    Frequency-domain CNN that processes FFT and DCT features
    to detect tampered regions.
    """

    def __init__(self, in_channels: int = 3, base_filters: int = 32):
        super().__init__()

        # FFT path: transforms 3-channel RGB -> 6-channel (real+imag)
        self.fft_extractor = FFTFeatureExtractor()
        # DCT path: 3 * 64 = 192 channels for 8x8 blocks
        self.dct_extractor = DCTFeatureExtractor(block_size=8)

        # FFT encoder
        self.fft_enc = nn.Sequential(
            nn.Conv2d(6, base_filters, 3, padding=1),
            nn.BatchNorm2d(base_filters),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_filters, base_filters * 2, 3, padding=1),
            nn.BatchNorm2d(base_filters * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        # DCT encoder
        self.dct_enc = nn.Sequential(
            nn.Conv2d(3 * 64, base_filters * 4, 3, padding=1),
            nn.BatchNorm2d(base_filters * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_filters * 4, base_filters * 4, 3, padding=1),
            nn.BatchNorm2d(base_filters * 4),
            nn.ReLU(inplace=True),
        )

        # Fusion head
        self.fusion = nn.Sequential(
            nn.Conv2d(base_filters * 2 + base_filters * 4, base_filters * 4, 3, padding=1),
            nn.BatchNorm2d(base_filters * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_filters * 4, base_filters * 2, 3, padding=1),
            nn.BatchNorm2d(base_filters * 2),
            nn.ReLU(inplace=True),
        )

        # Decoder to full resolution
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(base_filters * 2, base_filters, 2, 2),
            nn.Conv2d(base_filters, base_filters, 3, padding=1),
            nn.BatchNorm2d(base_filters),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_filters, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # FFT path
        fft_feat = self.fft_extractor(x)
        fft_feat = self.fft_enc(fft_feat)

        # DCT path
        dct_feat = self.dct_extractor(x)

        # Handle size mismatch - interpolate DCT features to match FFT
        _, _, fH, fW = fft_feat.shape
        dct_feat = F.interpolate(dct_feat, size=(fH, fW), mode='bilinear', align_corners=False)
        dct_feat = self.dct_enc(dct_feat)

        # Fusion
        fused = torch.cat([fft_feat, dct_feat], dim=1)
        fused = self.fusion(fused)

        # Decode to original resolution
        out = self.decoder(fused)
        out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)

        return torch.sigmoid(out)


class CombinedForgeryModel(nn.Module):
    """
    Ensemble model combining spatial CNN + frequency CNN.
    Averages predictions from both domains.
    """

    def __init__(self, spatial_model: nn.Module, freq_model: nn.Module):
        super().__init__()
        self.spatial = spatial_model
        self.frequency = freq_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spatial_out = self.spatial(x)
        freq_out = self.frequency(x)
        # Average both predictions
        return (spatial_out + freq_out) / 2.0

    def get_individual_predictions(self, x: torch.Tensor) -> dict:
        """Return both predictions separately for analysis."""
        return {
            'spatial': self.spatial(x),
            'frequency': self.frequency(x),
        }