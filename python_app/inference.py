"""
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
