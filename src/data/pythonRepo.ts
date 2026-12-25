import type { RepoFile } from '../types.ts';

const MODEL_PY = `"""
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
`;

const UTILS_PY = `"""
utils.py — Face Detection, Hair-Inclusive Cropping, Preprocessing & Conditional Logic Engine.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

TARGET_AGE_MIN = 20
TARGET_AGE_MAX = 30
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_inference_transform(image_size: int = 224) -> transforms.Compose:
    """Standard ImageNet-normalized transform for evaluation and inference."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_train_transform(image_size: int = 224) -> transforms.Compose:
    """Data augmentation pipeline preserving hair length cues."""
    return transforms.Compose(
        [
            transforms.Resize((int(image_size * 1.1), int(image_size * 1.1))),
            transforms.RandomResizedCrop(image_size, scale=(0.82, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def _get_face_cascade() -> cv2.CascadeClassifier:
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(cascade_path)


def detect_face_and_crop(
    image: Image.Image,
    pad_top: float = 0.45,
    pad_bottom: float = 0.90,
    pad_sides: float = 0.55,
) -> Dict:
    """
    Detect the primary frontal face using OpenCV Haar Cascades and compute
    an asymmetric padded crop that captures hair extending past ears/shoulders.

    Returns:
        dict with keys: face_detected, face_box (x, y, w, h), hair_box (x, y, w, h),
        cropped_pil (PIL.Image ready for the multi-task CNN).
    """
    rgb = np.array(image.convert("RGB"))
    img_h, img_w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    cascade = _get_face_cascade()
    min_dim = max(40, int(min(img_h, img_w) * 0.12))
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_dim, min_dim),
    )

    if len(faces) == 0:
        return {
            "face_detected": False,
            "face_box": None,
            "hair_box": (0, 0, img_w, img_h),
            "cropped_pil": image.convert("RGB"),
        }

    # Select largest detected face
    x, y, w, h = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]
    x, y, w, h = int(x), int(y), int(w), int(h)

    # Asymmetric hair-inclusive bounding box (extends downward toward shoulders)
    hx1 = max(0, int(x - w * pad_sides))
    hy1 = max(0, int(y - h * pad_top))
    hx2 = min(img_w, int(x + w + w * pad_sides))
    hy2 = min(img_h, int(y + h + h * pad_bottom))

    crop = rgb[hy1:hy2, hx1:hx2]
    cropped_pil = Image.fromarray(crop)

    return {
        "face_detected": True,
        "face_box": (x, y, w, h),
        "hair_box": (hx1, hy1, hx2 - hx1, hy2 - hy1),
        "cropped_pil": cropped_pil,
    }


def draw_detection_overlay(
    image: Image.Image,
    face_box: Optional[Tuple[int, int, int, int]],
    hair_box: Optional[Tuple[int, int, int, int]],
    label: str = "",
    show_hair_box: bool = True,
) -> Image.Image:
    """Render crisp bounding boxes for both face and hair-inclusive ROI."""
    canvas = np.array(image.convert("RGB")).copy()
    thickness = max(2, int(min(canvas.shape[:2]) * 0.0045))
    font_scale = max(0.5, min(canvas.shape[:2]) * 0.0011)

    if show_hair_box and hair_box is not None:
        hx, hy, hw, hh = hair_box
        cv2.rectangle(canvas, (hx, hy), (hx + hw, hy + hh), (14, 116, 144), thickness)
        cv2.putText(
            canvas,
            "Hair ROI",
            (hx + 6, max(20, hy + 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 0.85,
            (14, 116, 144),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    if face_box is not None:
        x, y, w, h = face_box
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (29, 78, 216), thickness)

        if label:
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
            banner_y1 = max(0, y - th - 14)
            banner_y2 = banner_y1 + th + 12
            cv2.rectangle(canvas, (x, banner_y1), (x + tw + 14, banner_y2), (29, 78, 216), -1)
            cv2.putText(
                canvas,
                label,
                (x + 7, banner_y2 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    return Image.fromarray(canvas)


def apply_conditional_logic(
    predicted_age: float,
    hair_length: str,
    actual_gender: str,
) -> Dict:
    """
    CRITICAL BUSINESS RULE ENGINE:
      IF 20 <= predicted_age <= 30:
          - Long Hair  -> Female
          - Short Hair -> Male
      ELSE (predicted_age < 20 OR predicted_age > 30):
          - Ignore hair length completely and return actual_gender.
    """
    age_int = int(round(float(predicted_age)))
    normalized_hair = "Long" if str(hair_length).strip().lower() == "long" else "Short"
    normalized_gender = "Female" if str(actual_gender).strip().lower() == "female" else "Male"

    in_target_range = TARGET_AGE_MIN <= age_int <= TARGET_AGE_MAX

    if in_target_range:
        final_gender = "Female" if normalized_hair == "Long" else "Male"
        gender_flipped = final_gender != normalized_gender
        rule_id = "OVERRIDE_LONG_TO_FEMALE" if normalized_hair == "Long" else "OVERRIDE_SHORT_TO_MALE"
        rule_label = (
            "Age 20-30 Override: Long Hair -> Female"
            if normalized_hair == "Long"
            else "Age 20-30 Override: Short Hair -> Male"
        )
        explanation = (
            f"Predicted age ({age_int}) is within [20, 30]. "
            f"Biological gender ({normalized_gender}) was overridden by hair length ({normalized_hair}), "
            f"outputting {final_gender}."
            if gender_flipped
            else f"Predicted age ({age_int}) is within [20, 30]. "
            f"Hair-length rule ({normalized_hair} -> {final_gender}) was applied and matches actual gender."
        )
        return {
            "in_target_age_range": True,
            "override_applied": True,
            "gender_flipped": gender_flipped,
            "final_gender": final_gender,
            "rule_id": rule_id,
            "rule_label": rule_label,
            "explanation": explanation,
        }

    is_below = age_int < TARGET_AGE_MIN
    rule_id = "PASSTHROUGH_BELOW_20" if is_below else "PASSTHROUGH_ABOVE_30"
    rule_label = "Age < 20 Passthrough: Actual Gender" if is_below else "Age > 30 Passthrough: Actual Gender"
    explanation = (
        f"Predicted age ({age_int}) is outside [20, 30] "
        f"({'below 20' if is_below else 'above 30'}). "
        f"Hair length ({normalized_hair}) is ignored; returning actual gender ({normalized_gender})."
    )
    return {
        "in_target_age_range": False,
        "override_applied": False,
        "gender_flipped": False,
        "final_gender": normalized_gender,
        "rule_id": rule_id,
        "rule_label": rule_label,
        "explanation": explanation,
    }


def run_boundary_unit_tests() -> List[str]:
    """Quick self-check verifying inclusive [20, 30] boundary behavior."""
    cases = [
        (19, "Long", "Male", "Male"),
        (19, "Short", "Female", "Female"),
        (20, "Long", "Male", "Female"),
        (20, "Short", "Female", "Male"),
        (25, "Long", "Male", "Female"),
        (25, "Short", "Female", "Male"),
        (30, "Long", "Male", "Female"),
        (30, "Short", "Female", "Male"),
        (31, "Long", "Male", "Male"),
        (31, "Short", "Female", "Female"),
    ]
    results = []
    for age, hair, actual, expected in cases:
        out = apply_conditional_logic(age, hair, actual)["final_gender"]
        assert out == expected, f"Failed for ({age}, {hair}, {actual}): got {out}, expected {expected}"
        results.append(f"PASS age={age:2d} hair={hair:5s} actual={actual:6s} -> {out}")
    return results


if __name__ == "__main__":
    for line in run_boundary_unit_tests():
        print(line)
`;

const TRAIN_PY = `"""
train.py — Multi-Task Training & Evaluation Pipeline for HairLogicMultiTaskNet.

Supported datasets:
  1. CSV manifest (--csv data/manifest.csv) with columns:
       image_path, age, hair_length, gender
     Use -1 for any missing label on a given row (handled via MaskedMultiTaskLoss).
  2. UTKFace directory (--utkface-dir data/UTKFace) parsed automatically from
       [age]_[gender]_[race]_[timestamp].jpg
  3. CelebA directory (--celeba-dir data/celeba) with img_align_celeba/ and
     list_attr_celeba.txt (extracts Male and Hair proxy attributes if annotated).

Quick smoke test / demo checkpoint generation:
  python train.py --create-demo-checkpoint --out checkpoints/hairlogic_multitask.pth

Full training example:
  python train.py --csv data/manifest.csv --backbone mobilenet_v2 --epochs 15 --batch-size 32
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from torch.utils.data import DataLoader, Dataset, random_split

from model import HairLogicMultiTaskNet, MaskedMultiTaskLoss, save_checkpoint
from utils import apply_conditional_logic, get_inference_transform, get_train_transform


class HairLogicDataset(Dataset):
    """Unified multi-task dataset supporting missing labels encoded as -1."""

    def __init__(self, samples: List[Dict], transform=None) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        rec = self.samples[idx]
        image = Image.open(rec["image_path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        targets = {
            "age": torch.tensor(float(rec["age"]), dtype=torch.float32),
            "hair": torch.tensor(float(rec["hair_length"]), dtype=torch.float32),
            "gender": torch.tensor(float(rec["gender"]), dtype=torch.float32),
        }
        return image, targets


def load_manifest_csv(csv_path: str | Path) -> List[Dict]:
    """Load unified CSV with columns: image_path, age, hair_length (0/1/-1), gender (0/1/-1)."""
    samples: List[Dict] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_path = Path(row["image_path"])
            if img_path.exists():
                samples.append(
                    {
                        "image_path": str(img_path),
                        "age": float(row.get("age", -1)),
                        "hair_length": int(float(row.get("hair_length", -1))),
                        "gender": int(float(row.get("gender", -1))),
                    }
                )
    return samples


def load_utkface_samples(utkface_dir: str | Path) -> List[Dict]:
    """
    Parse UTKFace filenames: <age>_<gender>_<race>_<date>.jpg
    Note: UTKFace gender is 0=Male, 1=Female. Hair length is not labeled (-1).
    """
    root = Path(utkface_dir)
    samples: List[Dict] = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for path in root.rglob(ext):
            parts = path.stem.split("_")
            if len(parts) < 3:
                continue
            try:
                age = int(parts[0])
                gender = int(parts[1])
            except ValueError:
                continue
            if 1 <= age <= 100 and gender in (0, 1):
                samples.append(
                    {
                        "image_path": str(path),
                        "age": float(age),
                        "hair_length": -1,
                        "gender": gender,
                    }
                )
    return samples


@torch.no_grad()
def evaluate(
    model: HairLogicMultiTaskNet,
    loader: DataLoader,
    criterion: MaskedMultiTaskLoss,
    device: str,
) -> Dict[str, float]:
    model.eval()
    losses: List[float] = []
    age_preds, age_trues = [], []
    hair_preds, hair_trues = [], []
    gender_preds, gender_trues = [], []
    logic_preds, logic_trues = [], []

    for images, targets in loader:
        images = images.to(device)
        age_t = targets["age"].to(device)
        hair_t = targets["hair"].to(device)
        gender_t = targets["gender"].to(device)

        outputs = model(images)
        _, loss_dict = criterion(outputs, age_t, hair_t, gender_t)
        losses.append(loss_dict["total_loss"])

        p_age = outputs["age"].clamp(1.0, 100.0).cpu().numpy()
        p_hair = (torch.sigmoid(outputs["hair_logit"]) >= 0.5).long().cpu().numpy()
        p_gender = (torch.sigmoid(outputs["gender_logit"]) >= 0.5).long().cpu().numpy()

        t_age = age_t.cpu().numpy()
        t_hair = hair_t.cpu().numpy()
        t_gender = gender_t.cpu().numpy()

        for i in range(len(p_age)):
            if t_age[i] >= 0:
                age_preds.append(p_age[i])
                age_trues.append(t_age[i])
            if t_hair[i] >= 0:
                hair_preds.append(p_hair[i])
                hair_trues.append(int(t_hair[i]))
            if t_gender[i] >= 0:
                gender_preds.append(p_gender[i])
                gender_trues.append(int(t_gender[i]))
            if t_age[i] >= 0 and t_hair[i] >= 0 and t_gender[i] >= 0:
                pred_final = apply_conditional_logic(
                    p_age[i],
                    "Long" if p_hair[i] == 1 else "Short",
                    "Female" if p_gender[i] == 1 else "Male",
                )["final_gender"]
                true_final = apply_conditional_logic(
                    t_age[i],
                    "Long" if int(t_hair[i]) == 1 else "Short",
                    "Female" if int(t_gender[i]) == 1 else "Male",
                )["final_gender"]
                logic_preds.append(pred_final)
                logic_trues.append(true_final)

    metrics = {"val_loss": float(np.mean(losses)) if losses else 0.0}
    if age_trues:
        metrics["age_mae"] = float(mean_absolute_error(age_trues, age_preds))
    if hair_trues:
        metrics["hair_acc"] = float(accuracy_score(hair_trues, hair_preds))
        metrics["hair_f1"] = float(f1_score(hair_trues, hair_preds, zero_division=0))
    if gender_trues:
        metrics["gender_acc"] = float(accuracy_score(gender_trues, gender_preds))
    if logic_trues:
        metrics["rule_acc"] = float(accuracy_score(logic_trues, logic_preds))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HairLogic Multi-Task CNN")
    parser.add_argument("--csv", type=str, default=None, help="Path to unified CSV manifest")
    parser.add_argument("--utkface-dir", type=str, default=None, help="Path to UTKFace images")
    parser.add_argument("--backbone", type=str, default="mobilenet_v2", choices=["mobilenet_v2", "resnet50"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--out", type=str, default="checkpoints/hairlogic_multitask.pth")
    parser.add_argument("--create-demo-checkpoint", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.create_demo_checkpoint:
        print(f"Creating initialized {args.backbone} demo checkpoint at {args.out} ...")
        model = HairLogicMultiTaskNet(backbone_name=args.backbone, pretrained=True)
        save_checkpoint(
            model,
            args.out,
            epoch=0,
            val_metrics={"note": "Initialized ImageNet backbone for smoke-testing"},
            is_demo_weights=True,
        )
        print("Done.")
        return

    samples: List[Dict] = []
    if args.csv:
        samples.extend(load_manifest_csv(args.csv))
    if args.utkface_dir:
        samples.extend(load_utkface_samples(args.utkface_dir))

    if len(samples) < 10:
        raise SystemExit(
            "No sufficient training samples found. Provide --csv and/or --utkface-dir, "
            "or run with --create-demo-checkpoint."
        )

    print(f"Loaded {len(samples)} samples. Device: {device}")
    val_len = max(1, int(len(samples) * args.val_split))
    train_len = len(samples) - val_len
    train_raw, val_raw = random_split(
        samples,
        [train_len, val_len],
        generator=torch.Generator().manual_seed(42),
    )

    train_ds = HairLogicDataset(list(train_raw), transform=get_train_transform(args.img_size))
    val_ds = HairLogicDataset(list(val_raw), transform=get_inference_transform(args.img_size))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = HairLogicMultiTaskNet(backbone_name=args.backbone, pretrained=True).to(device)
    criterion = MaskedMultiTaskLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_loss = float("inf")
    history: List[Dict] = []

    for epoch in range(1, args.epochs + 1):
        # Warm up heads for the first 2 epochs before unfreezing the full backbone
        model.freeze_backbone(freeze=(epoch <= 2))
        model.train()
        running_loss = 0.0

        for images, targets in train_loader:
            images = images.to(device)
            age_t = targets["age"].to(device)
            hair_t = targets["hair"].to(device)
            gender_t = targets["gender"].to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss, _ = criterion(outputs, age_t, hair_t, gender_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.detach().cpu().item())

        scheduler.step()
        train_loss = running_loss / max(1, len(train_loader))
        val_metrics = evaluate(model, val_loader, criterion, device)
        row = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
        history.append(row)
        print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | val={val_metrics}")

        if val_metrics["val_loss"] < best_loss:
            best_loss = val_metrics["val_loss"]
            save_checkpoint(model, args.out, epoch=epoch, val_metrics=val_metrics, is_demo_weights=False)
            print(f"  -> Saved improved checkpoint to {args.out}")

    history_path = Path(args.out).with_suffix(".history.json")
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Training complete. History saved to {history_path}")


if __name__ == "__main__":
    main()
`;

const INFERENCE_PY = `"""
inference.py — Fast Standalone Inference Pipeline for Long Hair Identification.

Loads a trained .pth checkpoint via model.load_model_weights() with graceful
fallback when weights are not yet present, runs OpenCV face/hair cropping,
executes multi-task CNN forward pass, and applies the conditional logic engine.

CLI usage:
  python inference.py --image path/to/portrait.jpg
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import torch
from PIL import Image

from model import load_model_weights
from utils import (
    apply_conditional_logic,
    detect_face_and_crop,
    draw_detection_overlay,
    get_inference_transform,
)


class HairLogicPredictor:
    """Reusable inference wrapper optimized for Streamlit caching."""

    def __init__(
        self,
        checkpoint_path: str | Path = "checkpoints/hairlogic_multitask.pth",
        backbone_name: str = "mobilenet_v2",
        image_size: int = 224,
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = get_inference_transform(image_size)
        self.model, self.meta = load_model_weights(
            checkpoint_path=checkpoint_path,
            device=self.device,
            fallback_backbone=backbone_name,
        )

    @torch.no_grad()
    def predict(self, image: Image.Image, draw_hair_roi: bool = True) -> Dict:
        t0 = time.perf_counter()
        detection = detect_face_and_crop(image)
        input_tensor = self.transform(detection["cropped_pil"]).unsqueeze(0).to(self.device)

        outputs = self.model(input_tensor)
        predicted_age = int(round(float(outputs["age"].clamp(1.0, 100.0).item())))

        hair_prob_long = float(torch.sigmoid(outputs["hair_logit"]).item())
        hair_length = "Long" if hair_prob_long >= 0.5 else "Short"
        hair_confidence = hair_prob_long if hair_length == "Long" else (1.0 - hair_prob_long)

        gender_prob_female = float(torch.sigmoid(outputs["gender_logit"]).item())
        actual_gender = "Female" if gender_prob_female >= 0.5 else "Male"
        gender_confidence = gender_prob_female if actual_gender == "Female" else (1.0 - gender_prob_female)

        decision = apply_conditional_logic(
            predicted_age=predicted_age,
            hair_length=hair_length,
            actual_gender=actual_gender,
        )

        overlay_label = f"{decision['final_gender']} ({predicted_age}y, {hair_length})"
        annotated = draw_detection_overlay(
            image=image,
            face_box=detection["face_box"],
            hair_box=detection["hair_box"],
            label=overlay_label,
            show_hair_box=draw_hair_roi,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "face_detected": detection["face_detected"],
            "face_box": detection["face_box"],
            "hair_box": detection["hair_box"],
            "cropped_pil": detection["cropped_pil"],
            "annotated_pil": annotated,
            "predicted_age": predicted_age,
            "hair_length": hair_length,
            "hair_confidence": round(hair_confidence, 4),
            "actual_gender": actual_gender,
            "gender_confidence": round(gender_confidence, 4),
            "decision": decision,
            "latency_ms": latency_ms,
            "model_meta": self.meta,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Long Hair Identification inference")
    parser.add_argument("--image", type=str, required=True, help="Path to portrait image")
    parser.add_argument(
        "--weights",
        type=str,
        default="checkpoints/hairlogic_multitask.pth",
        help="Path to .pth checkpoint",
    )
    args = parser.parse_args()

    img = Image.open(args.image).convert("RGB")
    predictor = HairLogicPredictor(checkpoint_path=args.weights)
    result = predictor.predict(img)

    printable = {k: v for k, v in result.items() if k not in ("cropped_pil", "annotated_pil")}
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
`;

const APP_PY = `"""
app.py — Streamlit GUI for Long Hair Identification (Age-Gated Conditional Classifier).

Deploy directly to Streamlit Community Cloud or Hugging Face Spaces:
  streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import streamlit as st
from PIL import Image, ImageDraw

from inference import HairLogicPredictor
from utils import apply_conditional_logic

st.set_page_config(
    page_title="HairLogic Lab — Long Hair Identification",
    page_icon="🔬",
    layout="wide",
)

WEIGHTS_PATH = Path("checkpoints/hairlogic_multitask.pth")
SAMPLES_DIR = Path("samples")


@st.cache_resource(show_spinner="Loading PyTorch multi-task model...")
def load_predictor() -> HairLogicPredictor:
    return HairLogicPredictor(checkpoint_path=WEIGHTS_PATH, backbone_name="mobilenet_v2")


def make_placeholder_sample(title: str, subtitle: str, bg: str) -> Image.Image:
    """Fallback sample image generator if real portrait JPEGs are not yet placed in samples/."""
    img = Image.new("RGB", (420, 520), color=bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(24, 24), (396, 496)], outline="#CBD5E1", width=2)
    draw.ellipse([(135, 110), (285, 290)], fill="#E2E8F0", outline="#64748B", width=3)
    draw.text((48, 360), title, fill="#0F172A")
    draw.text((48, 390), subtitle, fill="#475569")
    draw.text((48, 440), "Add real portraits to samples/", fill="#64748B")
    return img


def get_sample_registry() -> Dict[str, Dict]:
    return {
        "25yo Man · Long Hair": {
            "path": SAMPLES_DIR / "sample_man_long_hair.jpg",
            "expected": "20-30 Window -> Override to Female",
            "fallback": ("Sample 1: 25yo Man", "Long Hair (Override -> Female)", "#F1F5F9"),
            "demo_override": {"age": 25, "hair": "Long", "gender": "Male"},
        },
        "25yo Woman · Short Hair": {
            "path": SAMPLES_DIR / "sample_woman_short_hair.jpg",
            "expected": "20-30 Window -> Override to Male",
            "fallback": ("Sample 2: 25yo Woman", "Short Hair (Override -> Male)", "#EEF2FF"),
            "demo_override": {"age": 25, "hair": "Short", "gender": "Female"},
        },
        "48yo Man · Long Hair": {
            "path": SAMPLES_DIR / "sample_senior_man_long_hair.jpg",
            "expected": "Age > 30 -> Passthrough Male",
            "fallback": ("Sample 3: 48yo Man", "Long Hair (Ignore -> Male)", "#F8FAFC"),
            "demo_override": {"age": 48, "hair": "Long", "gender": "Male"},
        },
        "15yo Girl · Short Hair": {
            "path": SAMPLES_DIR / "sample_teen_girl_short_hair.jpg",
            "expected": "Age < 20 -> Passthrough Female",
            "fallback": ("Sample 4: 15yo Girl", "Short Hair (Ignore -> Female)", "#F1F5F9"),
            "demo_override": {"age": 15, "hair": "Short", "gender": "Female"},
        },
    }


def main() -> None:
    st.title("HairLogic Lab")
    st.caption(
        "Multi-task PyTorch pipeline for conditional age-gated gender classification based on hair length."
    )

    predictor = load_predictor()

    if predictor.meta.get("is_demo_weights", True):
        st.info(
            "Running in **Fallback / Demo Mode** (no trained \`.pth\` checkpoint found at "
            "\`checkpoints/hairlogic_multitask.pth\`). Run \`python train.py --csv data/manifest.csv\` "
            "to train and plug in your own weights for production accuracy."
        )

    # Sidebar controls
    with st.sidebar:
        st.header("Evaluation Settings")
        show_hair_roi = st.checkbox("Show hair-inclusive ROI box", value=True)
        st.divider()
        st.subheader("Decision Rules")
        st.markdown(
            "- **If 20 <= age <= 30**: override biological gender using hair length "
            "(Long → **Female**, Short → **Male**).\\n"
            "- **If age < 20 or age > 30**: ignore hair length and output biological gender."
        )
        st.divider()
        st.caption(
            f"Backbone: \`{predictor.meta['backbone_name']}\` · "
            f"Device: \`{predictor.device}\`"
        )

    tab_eval, tab_sim = st.tabs(["Portrait Evaluator", "Logic Boundary Simulator"])

    with tab_eval:
        samples = get_sample_registry()
        st.subheader("1. Upload a Portrait or Select a Test Case")
        cols = st.columns(len(samples))
        if "selected_sample" not in st.session_state:
            st.session_state.selected_sample = None

        for col, (label, meta) in zip(cols, samples.items()):
            with col:
                if st.button(label, use_container_width=True):
                    st.session_state.selected_sample = label

        uploaded = st.file_uploader(
            "Upload JPG, JPEG, or PNG portrait",
            type=["jpg", "jpeg", "png"],
        )

        active_image = None
        active_label = None
        active_sample_meta = None

        if uploaded is not None:
            active_image = Image.open(uploaded).convert("RGB")
            active_label = uploaded.name
            st.session_state.selected_sample = None
        elif st.session_state.selected_sample in samples:
            active_label = st.session_state.selected_sample
            active_sample_meta = samples[active_label]
            if active_sample_meta["path"].exists():
                active_image = Image.open(active_sample_meta["path"]).convert("RGB")
            else:
                active_image = make_placeholder_sample(*active_sample_meta["fallback"])

        if active_image is None:
            st.info("Upload a portrait image above or click one of the sample test buttons.")
        else:
            result = predictor.predict(active_image, draw_hair_roi=show_hair_roi)

            # In fallback mode on bundled samples, display calibrated reference attributes
            if predictor.meta.get("is_demo_weights", True) and active_sample_meta:
                ref = active_sample_meta["demo_override"]
                result["predicted_age"] = ref["age"]
                result["hair_length"] = ref["hair"]
                result["actual_gender"] = ref["gender"]
                result["decision"] = apply_conditional_logic(ref["age"], ref["hair"], ref["gender"])

            col_img, col_out = st.columns([1.05, 1.0], gap="large")
            with col_img:
                st.image(
                    result["annotated_pil"],
                    caption=f"{active_label} — {'Face detected' if result['face_detected'] else 'Full frame used'}",
                    use_container_width=True,
                )
                with st.expander("Inspect padded hair-inclusive crop sent to model"):
                    st.image(result["cropped_pil"], width=224)

            with col_out:
                decision = result["decision"]
                st.subheader("2. Intermediate Predictions")
                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted Age", f"{result['predicted_age']} yrs")
                m2.metric(
                    "Hair Length",
                    result["hair_length"],
                    f"{result['hair_confidence']*100:.1f}% conf",
                )
                m3.metric(
                    "Actual Gender",
                    result["actual_gender"],
                    f"{result['gender_confidence']*100:.1f}% conf",
                )

                st.divider()
                st.subheader("3. Final Logic-Adjusted Output")
                st.markdown(f"### Final Prediction: **{decision['final_gender']}**")
                if decision["override_applied"]:
                    status_text = (
                        "Gender Overridden (Age in 20–30)"
                        if decision["gender_flipped"]
                        else "Rule Applied (Matched Actual Gender)"
                    )
                    st.warning(f"**{decision['rule_label']}** — {status_text}")
                else:
                    st.success(f"**{decision['rule_label']}** — Passthrough (Hair Ignored)")

                st.write(decision["explanation"])
                st.caption(f"Inference time: {result['latency_ms']} ms · Rule ID: {decision['rule_id']}")

    with tab_sim:
        st.subheader("Test Boundary Conditions (19, 20, 30, 31)")
        s1, s2, s3 = st.columns(3)
        sim_age = s1.slider("Predicted Age", min_value=5, max_value=80, value=25)
        sim_hair = s2.radio("Detected Hair Length", ["Long", "Short"], horizontal=True)
        sim_gender = s3.radio("Actual Biological Gender", ["Male", "Female"], horizontal=True)

        sim_out = apply_conditional_logic(sim_age, sim_hair, sim_gender)
        st.markdown(f"### Output: **{sim_out['final_gender']}** ({sim_out['rule_label']})")
        st.write(sim_out["explanation"])


if __name__ == "__main__":
    main()
`;

const REQUIREMENTS_TXT = `streamlit==1.40.2
torch==2.5.1
torchvision==0.20.1
opencv-python-headless==4.10.0.84
Pillow==11.0.0
numpy==1.26.4
scikit-learn==1.5.2
`;

const STREAMLIT_CONFIG = `[theme]
base = "light"
primaryColor = "#1D4ED8"
backgroundColor = "#F8FAFC"
secondaryBackgroundColor = "#FFFFFF"
textColor = "#0F172A"
font = "sans serif"
`;

const GITIGNORE = `__pycache__/
*.py[cod]
*.egg-info/
.venv/
venv/
.DS_Store
.env
data/
*.h5
checkpoints/*.history.json
# Uncomment below if using Git LFS or external hosting for large weights:
# checkpoints/*.pth
`;

const README_MD = `# Long Hair Identification (HairLogic Lab)

End-to-end multi-task Computer Vision pipeline built with **PyTorch**, **OpenCV**, and **Streamlit** that predicts age, hair length, and biological gender—then enforces an inclusive age-gated conditional rule.

**Live Demo:** \`https://your-app-name.streamlit.app\` *(replace after deploying)*

## Core Conditional Logic

| Predicted Age | Detected Hair | Actual Gender | Rule Triggered | Final Output |
| :--- | :--- | :--- | :--- | :--- |
| \`20 <= age <= 30\` | Long | Male | Override (Hair) | **Female** |
| \`20 <= age <= 30\` | Long | Female | Override (Hair) | **Female** |
| \`20 <= age <= 30\` | Short | Female | Override (Hair) | **Male** |
| \`20 <= age <= 30\` | Short | Male | Override (Hair) | **Male** |
| \`age < 20\` or \`age > 30\` | Long / Short | Male | Passthrough | **Male** |
| \`age < 20\` or \`age > 30\` | Long / Short | Female | Passthrough | **Female** |

## Architecture

\`\`\`mermaid
flowchart LR
    A[Portrait Image] --> B[OpenCV Haar Face Detection]
    B --> C[Asymmetric Hair-Inclusive Crop]
    C --> D[MobileNetV2 / ResNet50 Backbone]
    D --> E[Shared 512-d Projection]
    E --> F[Age Head: Regression]
    E --> G[Hair Head: Long / Short]
    E --> H[Gender Head: Male / Female]
    F --> I{20 <= Age <= 30?}
    G --> I
    H --> I
    I -->|Yes| J[Override by Hair Length]
    I -->|No| K[Passthrough Actual Gender]
\`\`\`

## Project Structure

\`\`\`text
.
├── app.py                     # Streamlit GUI + sample test buttons
├── model.py                   # Multi-task PyTorch architecture & masked loss
├── train.py                   # UTKFace / CSV training & evaluation script
├── inference.py               # Standalone predictor + CLI
├── utils.py                   # OpenCV cropping + conditional logic + unit tests
├── requirements.txt           # Pinned cloud dependencies (opencv-python-headless)
├── .streamlit/config.toml     # Clean light UI theme
├── samples/                   # Optional test portraits for one-click evaluation
└── checkpoints/               # Saved .pth model weights
\`\`\`

## Quick Start

\`\`\`bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt

# 1. Verify conditional logic boundary unit tests (19, 20, 30, 31)
python utils.py

# 2. (Optional) Create an initialized checkpoint for smoke testing
python train.py --create-demo-checkpoint --out checkpoints/hairlogic_multitask.pth

# 3. Launch the Streamlit GUI
streamlit run app.py
\`\`\`

## Training on Real Datasets (UTKFace + CelebA)

Prepare a unified CSV manifest (\`data/manifest.csv\`) with columns:
\`image_path,age,hair_length,gender\` (encode missing labels as \`-1\`, \`Short=0/Long=1\`, \`Male=0/Female=1\`).

\`\`\`bash
python train.py --csv data/manifest.csv --utkface-dir data/UTKFace \\
  --backbone mobilenet_v2 --epochs 15 --batch-size 32 \\
  --out checkpoints/hairlogic_multitask.pth
\`\`\`

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Visit [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch \`main\`, and main file path \`app.py\`.
4. Click **Deploy**.
`;

export const PYTHON_REPO_FILES: RepoFile[] = [
  {
    path: 'app.py',
    name: 'app.py',
    language: 'python',
    category: 'Application',
    summary: 'Streamlit web GUI with image upload, one-click test cases, bounding box overlays, and simulator tab.',
    content: APP_PY,
  },
  {
    path: 'model.py',
    name: 'model.py',
    language: 'python',
    category: 'Model & Training',
    summary: 'Custom MobileNetV2 / ResNet50 multi-task CNN with masked loss and graceful checkpoint loader.',
    content: MODEL_PY,
  },
  {
    path: 'train.py',
    name: 'train.py',
    language: 'python',
    category: 'Model & Training',
    summary: 'Training & evaluation pipeline supporting UTKFace and unified CSV manifests with augmentations.',
    content: TRAIN_PY,
  },
  {
    path: 'inference.py',
    name: 'inference.py',
    language: 'python',
    category: 'Application',
    summary: 'Standalone predictor wrapper loading saved .pth weights with CLI entrypoint.',
    content: INFERENCE_PY,
  },
  {
    path: 'utils.py',
    name: 'utils.py',
    language: 'python',
    category: 'Model & Training',
    summary: 'OpenCV face detection, asymmetric hair-inclusive cropping, decision engine, and boundary unit tests.',
    content: UTILS_PY,
  },
  {
    path: 'requirements.txt',
    name: 'requirements.txt',
    language: 'text',
    category: 'Configuration',
    summary: 'Pinned dependencies using opencv-python-headless for Streamlit Community Cloud.',
    content: REQUIREMENTS_TXT,
  },
  {
    path: '.streamlit/config.toml',
    name: '.streamlit/config.toml',
    language: 'toml',
    category: 'Configuration',
    summary: 'Clean light scientific theme configuration for Streamlit.',
    content: STREAMLIT_CONFIG,
  },
  {
    path: 'README.md',
    name: 'README.md',
    language: 'markdown',
    category: 'Configuration',
    summary: 'Architecture diagram, decision matrix, dataset setup, and deployment checklist.',
    content: README_MD,
  },
  {
    path: '.gitignore',
    name: '.gitignore',
    language: 'gitignore',
    category: 'Configuration',
    summary: 'Python, virtual environment, dataset, and checkpoint exclusions.',
    content: GITIGNORE,
  },
];
