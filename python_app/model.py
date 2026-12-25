"""
model.py — Custom Multi-Task Deep Learning Architecture for Long Hair Identification.

Backbone options:
  - "mobilenet_v2" (default): lightweight, fast CPU inference on Streamlit Cloud
  - "resnet50": higher-capacity backbone for GPU training & peak accuracy

Shared visual trunk branches into three task-specific heads:
  1. Age Estimation Head      -> continuous regression (years)
  2. Hair Length Head         -> binary logit (0 = Short, 1 = Long)
  3. Biological Gender Head   -> binary logit (0 = Male,  1 = Female)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torchvision import models


class HairLogicMultiTaskNet(nn.Module):
    """Custom multi-task CNN with shared backbone and three prediction heads."""

    def __init__(
        self,
        backbone_name: str = "mobilenet_v2",
        pretrained: bool = True,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name.lower()

        if self.backbone_name == "mobilenet_v2":
            weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
            base = models.mobilenet_v2(weights=weights)
            in_features = base.classifier[1].in_features
            base.classifier = nn.Identity()
            self.backbone = base
        elif self.backbone_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            base = models.resnet50(weights=weights)
            in_features = base.fc.in_features
            base.fc = nn.Identity()
            self.backbone = base
        else:
            raise ValueError(
                f"Unsupported backbone '{backbone_name}'. Choose 'mobilenet_v2' or 'resnet50'."
            )

        # Shared projection bottleneck
        self.shared_proj = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout_rate),
        )

        # Head 1: Age regression (continuous scalar in years)
        self.age_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(128, 1),
        )

        # Head 2: Hair length classification logit (Short=0, Long=1)
        self.hair_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(128, 1),
        )

        # Head 3: Biological gender classification logit (Male=0, Female=1)
        self.gender_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        shared = self.shared_proj(features)
        return {
            "age": self.age_head(shared).squeeze(-1),
            "hair_logit": self.hair_head(shared).squeeze(-1),
            "gender_logit": self.gender_head(shared).squeeze(-1),
        }

    def freeze_backbone(self, freeze: bool = True) -> None:
        """Freeze or unfreeze backbone weights for staged fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = not freeze


class MaskedMultiTaskLoss(nn.Module):
    """
    Joint multi-task loss that cleanly handles partially labeled samples
    (e.g., UTKFace provides age + gender; CelebA provides hair + gender).
    Missing targets should be encoded as -1.0.
    """

    def __init__(
        self,
        age_weight: float = 0.08,
        hair_weight: float = 1.0,
        gender_weight: float = 1.0,
        age_scale: float = 100.0,
    ) -> None:
        super().__init__()
        self.age_weight = age_weight
        self.hair_weight = hair_weight
        self.gender_weight = gender_weight
        self.age_scale = age_scale
        self.age_criterion = nn.SmoothL1Loss(reduction="mean", beta=4.0 / age_scale)
        self.bce_criterion = nn.BCEWithLogitsLoss(reduction="mean")

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        age_target: torch.Tensor,
        hair_target: torch.Tensor,
        gender_target: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total_loss = torch.tensor(0.0, device=outputs["age"].device)
        metrics: Dict[str, float] = {}

        # Age regression (mask >= 0)
        age_mask = age_target >= 0
        if age_mask.any():
            age_loss = self.age_criterion(
                outputs["age"][age_mask] / self.age_scale,
                age_target[age_mask] / self.age_scale,
            )
            total_loss = total_loss + self.age_weight * age_loss
            metrics["age_loss"] = float(age_loss.detach().cpu().item())

        # Hair length classification (mask >= 0)
        hair_mask = hair_target >= 0
        if hair_mask.any():
            hair_loss = self.bce_criterion(
                outputs["hair_logit"][hair_mask],
                hair_target[hair_mask].float(),
            )
            total_loss = total_loss + self.hair_weight * hair_loss
            metrics["hair_loss"] = float(hair_loss.detach().cpu().item())

        # Biological gender classification (mask >= 0)
        gender_mask = gender_target >= 0
        if gender_mask.any():
            gender_loss = self.bce_criterion(
                outputs["gender_logit"][gender_mask],
                gender_target[gender_mask].float(),
            )
            total_loss = total_loss + self.gender_weight * gender_loss
            metrics["gender_loss"] = float(gender_loss.detach().cpu().item())

        metrics["total_loss"] = float(total_loss.detach().cpu().item())
        return total_loss, metrics


def save_checkpoint(
    model: HairLogicMultiTaskNet,
    path: str | Path,
    epoch: int = 0,
    val_metrics: Optional[Dict[str, float]] = None,
    is_demo_weights: bool = False,
) -> Path:
    """Save model weights along with architecture metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "backbone_name": model.backbone_name,
        "state_dict": model.state_dict(),
        "epoch": epoch,
        "val_metrics": val_metrics or {},
        "is_demo_weights": is_demo_weights,
    }
    torch.save(payload, out_path)
    return out_path


def load_model_weights(
    checkpoint_path: str | Path,
    device: str = "cpu",
    fallback_backbone: str = "mobilenet_v2",
) -> Tuple[HairLogicMultiTaskNet, Dict]:
    """
    Gracefully load a saved .pth checkpoint.
    If no checkpoint exists on disk, initializes an ImageNet-pretrained backbone
    with randomly initialized heads (marked as demo mode) so deployment never crashes.
    """
    ckpt_path = Path(checkpoint_path)
    if ckpt_path.exists():
        checkpoint = torch.load(ckpt_path, map_location=device)
        backbone_name = checkpoint.get("backbone_name", fallback_backbone)
        model = HairLogicMultiTaskNet(backbone_name=backbone_name, pretrained=False)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.to(device).eval()
        meta = {
            "loaded": True,
            "checkpoint_path": str(ckpt_path),
            "backbone_name": backbone_name,
            "epoch": checkpoint.get("epoch", 0),
            "val_metrics": checkpoint.get("val_metrics", {}),
            "is_demo_weights": bool(checkpoint.get("is_demo_weights", False)),
        }
        return model, meta

    # Graceful fallback for immediate cloud boot before custom training
    try:
        model = HairLogicMultiTaskNet(backbone_name=fallback_backbone, pretrained=True)
    except Exception:
        model = HairLogicMultiTaskNet(backbone_name=fallback_backbone, pretrained=False)
    model.to(device).eval()
    meta = {
        "loaded": False,
        "checkpoint_path": str(ckpt_path),
        "backbone_name": fallback_backbone,
        "epoch": 0,
        "val_metrics": {},
        "is_demo_weights": True,
    }
    return model, meta
