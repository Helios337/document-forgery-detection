"""
Training pipeline for forgery detection models.
Supports spatial CNN, frequency CNN, and combined model.
"""

import sys
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

# Add parent to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models import SpatialForgeryCNN, FrequencyForgeryCNN, CombinedForgeryModel
from data.generate_dataset import create_dataloaders

# The server loads models from this folder, wherever training was started from.
DEFAULT_SAVE_DIR = ROOT / 'checkpoints'


def pick_device() -> torch.device:
    """The fastest device this computer has."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


class DiceLoss(nn.Module):
    """Dice loss for binary segmentation."""

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        return 1 - dice


class CombinedLoss(nn.Module):
    """Combined BCE + Dice loss."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.bce_weight * self.bce(pred, target) + self.dice_weight * self.dice(pred, target)


class Trainer:
    """Training orchestrator for forgery detection models."""

    def __init__(self, model: nn.Module, device: str = 'auto',
                 learning_rate: float = 1e-3, model_name: str = 'model'):
        self.model_name = model_name

        if device == 'auto':
            self.device = pick_device()
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.criterion = CombinedLoss()
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )
        self.scaler = GradScaler() if self.device.type == 'cuda' else None
        self.history = {'train_loss': [], 'val_loss': [], 'val_dice': [], 'val_accuracy': []}

    def train_epoch(self, loader: DataLoader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0

        for batch in loader:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)

            self.optimizer.zero_grad()

            if self.scaler:
                with autocast():
                    preds = self.model(images)
                # BCELoss refuses to run in half precision, so the loss stays outside autocast.
                loss = self.criterion(preds.float(), masks)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                preds = self.model(images)
                loss = self.criterion(preds, masks)
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(loader)

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> dict:
        """Validate model and return metrics."""
        self.model.eval()
        val_loss = 0.0
        val_dice = 0.0
        val_accuracy = 0.0
        num_batches = 0

        for batch in loader:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)

            preds = self.model(images)
            loss = self.criterion(preds, masks)

            # Dice score
            pred_bin = (preds > 0.5).float()
            intersection = (pred_bin * masks).sum()
            dice = (2. * intersection + 1e-6) / (pred_bin.sum() + masks.sum() + 1e-6)

            # Pixel accuracy
            correct = (pred_bin == masks).float().sum()
            accuracy = correct / masks.numel()

            val_loss += loss.item()
            val_dice += dice.item()
            val_accuracy += accuracy.item()
            num_batches += 1

        return {
            'val_loss': val_loss / num_batches,
            'val_dice': val_dice / num_batches,
            'val_accuracy': val_accuracy / num_batches,
        }

    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              epochs: int = 30, save_dir: str = str(DEFAULT_SAVE_DIR)):
        """Full training loop."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        best_val_loss = float('inf')
        best_model_path = save_dir / f'{self.model_name}_best.pth'

        print(f"Training on {self.device}")
        print(f"Model: {self.model_name}")
        print(f"Train samples: {len(train_loader.dataset)}")
        print(f"Val samples: {len(val_loader.dataset)}")
        print(f"Epochs: {epochs}")
        print("-" * 60)

        for epoch in range(1, epochs + 1):
            start_time = time.time()

            train_loss = self.train_epoch(train_loader)
            metrics = self.validate(val_loader)

            self.scheduler.step(metrics['val_loss'])

            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(metrics['val_loss'])
            self.history['val_dice'].append(metrics['val_dice'])
            self.history['val_accuracy'].append(metrics['val_accuracy'])

            epoch_time = time.time() - start_time

            print(f"Epoch {epoch:3d}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {metrics['val_loss']:.4f} | "
                  f"Val Dice: {metrics['val_dice']:.4f} | "
                  f"Val Acc: {metrics['val_accuracy']:.4f} | "
                  f"Time: {epoch_time:.1f}s")

            # Save best model
            if metrics['val_loss'] < best_val_loss:
                best_val_loss = metrics['val_loss']
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': metrics['val_loss'],
                    'val_dice': metrics['val_dice'],
                }, best_model_path)
                print(f"  -> Saved best model (val_loss: {best_val_loss:.4f})")

        # Save final model
        final_path = save_dir / f'{self.model_name}_final.pth'
        torch.save(self.model.state_dict(), final_path)

        # Save training history
        history_path = save_dir / f'{self.model_name}_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

        print("-" * 60)
        print("Training complete!")
        print(f"Best model: {best_model_path}")
        print(f"Final model: {final_path}")
        print(f"History: {history_path}")

        return self.history


def main():
    """Run full training pipeline for all model variants."""
    import argparse
    parser = argparse.ArgumentParser(description='Train forgery detection models')
    parser.add_argument('--epochs', type=int, default=15, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--image-size', type=int, default=256, help='Image size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--num-train', type=int, default=4000, help='Train samples')
    parser.add_argument('--num-val', type=int, default=1000, help='Val samples')
    parser.add_argument('--num-workers', type=int, default=4, help='Processes that prepare images')
    parser.add_argument('--device', type=str, default='auto', help='auto, cuda, mps or cpu')
    parser.add_argument('--save-dir', type=str, default=str(DEFAULT_SAVE_DIR), help='Save directory')
    parser.add_argument('--models', nargs='+', default=['spatial', 'frequency', 'combined'],
                        help='Models to train')
    args = parser.parse_args()

    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        batch_size=args.batch_size,
        image_size=(args.image_size, args.image_size),
        num_train=args.num_train,
        num_val=args.num_val,
        num_workers=args.num_workers,
    )

    models_to_train = []

    if 'spatial' in args.models:
        print("\n=== Initializing Spatial CNN ===")
        spatial_model = SpatialForgeryCNN(in_channels=3)
        models_to_train.append(('spatial_cnn', spatial_model))

    if 'frequency' in args.models:
        print("\n=== Initializing Frequency CNN ===")
        freq_model = FrequencyForgeryCNN(in_channels=3)
        models_to_train.append(('frequency_cnn', freq_model))

    if 'combined' in args.models:
        print("\n=== Initializing Combined Model ===")
        spatial = SpatialForgeryCNN(in_channels=3)
        freq = FrequencyForgeryCNN(in_channels=3)
        combined = CombinedForgeryModel(spatial, freq)
        models_to_train.append(('combined_model', combined))

    for name, model in models_to_train:
        print(f"\n{'='*60}")
        print(f"Training {name}")
        print(f"{'='*60}")

        trainer = Trainer(
            model=model,
            device=args.device,
            learning_rate=args.lr,
            model_name=name,
        )
        trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.epochs,
            save_dir=args.save_dir,
        )


if __name__ == '__main__':
    main()
