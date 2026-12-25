"""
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


def _get_face_cascade() -> Optional[object]:
    """Return an OpenCV Haar cascade classifier if available on this OpenCV build."""
    classifier_cls = getattr(cv2, "CascadeClassifier", None)
    cv2_data = getattr(cv2, "data", None)
    haarcascades_dir = getattr(cv2_data, "haarcascades", None)
    if classifier_cls is None or not haarcascades_dir:
        return None
    try:
        cascade_path = haarcascades_dir + "haarcascade_frontalface_default.xml"
        cascade = classifier_cls(cascade_path)
        if hasattr(cascade, "empty") and cascade.empty():
            return None
        return cascade
    except Exception:
        return None


def detect_face_and_crop(
    image: Image.Image,
    pad_top: float = 0.45,
    pad_bottom: float = 0.90,
    pad_sides: float = 0.55,
) -> Dict:
    """
    Detect the primary frontal face using OpenCV Haar Cascades (when supported by
    the installed OpenCV build) and compute an asymmetric padded crop that captures
    hair extending past ears/shoulders. Gracefully falls back to a centered portrait
    ROI if OpenCV 5.x omits CascadeClassifier or no frontal face is found.
    """
    rgb = np.array(image.convert("RGB"))
    img_h, img_w = rgb.shape[:2]

    cascade = _get_face_cascade()
    faces = []
    if cascade is not None:
        try:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            min_dim = max(40, int(min(img_h, img_w) * 0.12))
            faces = cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(min_dim, min_dim),
            )
        except Exception:
            faces = []

    if len(faces) == 0:
        # Clean centered portrait fallback so ROI & crop preview never crash
        fx = int(img_w * 0.24)
        fy = int(img_h * 0.16)
        fw = max(1, int(img_w * 0.52))
        fh = max(1, int(img_h * 0.48))
        hx1 = max(0, int(fx - fw * 0.35))
        hy1 = max(0, int(fy - fh * 0.28))
        hx2 = min(img_w, int(fx + fw + fw * 0.35))
        hy2 = min(img_h, int(fy + fh + fh * 0.45))
        crop = rgb[hy1:hy2, hx1:hx2]
        return {
            "face_detected": False,
            "detector_note": (
                "Portrait ROI fallback (no frontal cascade match)"
                if cascade is not None
                else "Portrait ROI fallback (OpenCV build omits CascadeClassifier)"
            ),
            "face_box": (fx, fy, fw, fh),
            "hair_box": (hx1, hy1, hx2 - hx1, hy2 - hy1),
            "cropped_pil": Image.fromarray(crop) if crop.size else image.convert("RGB"),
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
        "detector_note": "OpenCV Haar cascade face detection",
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
        cv2.rectangle(canvas, (hx, hy), (hx + hw, hy + hh), (82, 109, 122), thickness)
        cv2.putText(
            canvas,
            "Hair ROI",
            (hx + 6, max(20, hy + 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 0.85,
            (82, 109, 122),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    if face_box is not None:
        x, y, w, h = face_box
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (39, 39, 42), thickness)

        if label:
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
            banner_y1 = max(0, y - th - 14)
            banner_y2 = banner_y1 + th + 12
            cv2.rectangle(canvas, (x, banner_y1), (x + tw + 14, banner_y2), (39, 39, 42), -1)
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
