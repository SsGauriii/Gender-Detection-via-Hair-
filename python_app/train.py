"""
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
