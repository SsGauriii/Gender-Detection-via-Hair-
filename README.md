# HairLogic Lab — Long Hair Identification

An interactive **Long Hair Identification** web application with on-device ML for GitHub Pages (`FairFace ViT ONNX (q8)` + `@vladmandic/face-api` + pixel-level hair and facial-hair detection) and an Express + Gemini Vision backend (`/api/analyze`) for full-stack runs.

**Live Website (GitHub Pages):** https://ssgauriii.github.io/Gender-Detection-via-Hair-/

---

## Core Decision Logic

The system uses **two separate `224 × 224` crops**: a **tight `face_crop`** (strictly for **Predicted Gender** and **Age Range**) and a **wide `hair_crop`** (strictly for **Hair Length**), keeping hairstyle out of the gender classifier.

1. **Facial Hair Check:** If a beard, mustache, goatee, or visible stubble is detected → **`Male`**.
2. **High-Confidence Threshold (`p_female >= 0.80` or `<= 0.20`):** Output **`Female`** or **`Male`** strictly from the tight face crop.
3. **Low Confidence (`0.20 < p_female < 0.80`):** Return **`Uncertain`** instead of forcing a guess on side profiles or ambiguous angles.

| Facial Hair | `p_female` (Tight Face Crop) | Rule Triggered | Final Output |
| :--- | :--- | :--- | :--- |
| **Detected** | Any | `FACIAL_HAIR_MALE` | **Male** |
| None | `>= 0.80` | `ACTUAL_GENDER_PASSTHROUGH` | **Female** |
| None | `<= 0.20` | `ACTUAL_GENDER_PASSTHROUGH` | **Male** |
| None | `0.20 < p_female < 0.80` | `LOW_CONFIDENCE_UNCERTAIN` | **Uncertain** |

> **Note:** The previous `20–30` age-gated hair-length override has been removed so age and gender stay strictly independent and long-haired men are no longer flipped to `Female`.

---

## Features

- **Dual `224 × 224` Crop Pipeline**: Displays side-by-side live previews of the tight **`Face Crop (224×224)`** (gender & age only, excluding ponytails/background) and the wide **`Hair ROI (224×224)`** (hair length only), along with toggleable face and dashed hair-region bounding boxes.
- **FairFace ViT Gender Model + On-Device ML (GitHub Pages)**: Uses `onnx-community/fairface_gender_image_detection-ONNX` (`q8`) via `@huggingface/transformers` on the tight face crop for stronger accuracy on side profiles, B&W portraits, and long-haired men (cached in browser after first load, with automatic fallback to `@vladmandic/face-api` `ageGenderNet`).
- **Transparent Active Model Display**: Shows the exact model used for every evaluation right beneath the crop previews (`FairFace ViT ONNX (q8 · tight face crop)`, `face-api ageGenderNet (tight face crop)`, or `Gemini Vision (server /api/analyze)`).
- **80% / 20% Confidence Gate (`Uncertain` Output)**: Highlights low-confidence predictions in the UI and marks the `80%` threshold directly on the gender confidence bar instead of forcing a `Male`/`Female` guess below 80%.
- **Facial Hair Detection (Beard / Mustache / Stubble Filter)**: Scans the upper lip, chin, and lower jawline using 68-point facial landmarks compared against a hair-free inner-cheek skin baseline, with lip-red exclusion and high-pass micro-texture scoring to detect dark beards, light stubble, and graying beards reliably.
- **Age Range & Group Display**: Shows estimated age as a realistic range (e.g., `22–28 yrs`) alongside its UTKFace-style age group (`0–12`, `13–19`, `20–30`, `31–45`, `46–60`, `60+`), kept strictly independent from gender.
- **Interactive Portrait Evaluator & Samples**: Upload any JPG, PNG, or WebP portrait or test four built-in sample portraits (`25M · Long` with stubble, `25F · Short`, `48M · Long` with beard, `15F · Short`).
- **Intermediate Breakdown & History Log**: Shows predicted age range, hair length, facial hair status, **Predicted Gender**, confidence values, lower-face scan summary, and the exact rule triggered—with every session run saved in a clickable history log.
- **TensorFlow/Keras EfficientNetB0 + UTKFace Trainer (`python_app/train_utkface_tf.py`)**: Includes a Colab/Python script using a single `EfficientNetB0` CNN backbone with two independent heads (`gender` sigmoid + `age` regression `age/100` or 6-class age-group softmax) plus `final_gender(p_female, has_beard)` implementing the same `0.80` / `0.20` `Uncertain` gate.

---

## Architecture Overview

```mermaid
flowchart LR
    A[Portrait Image] --> B[Face Detection & 68 Landmarks]
    B --> C[Tight Face Crop 224×224]
    B --> D[Wide Hair ROI 224×224]
    B --> E[Facial Hair Scan]
    C --> F[Age Range & Group]
    C --> G[Predicted Gender: FairFace ViT ONNX]
    D --> H[Hair Length: Long / Short]
    E --> I{Facial Hair Detected?}
    I -->|Yes| J[Output: Male]
    I -->|No| K{p_female ≥ 0.80 or ≤ 0.20?}
    K -->|≥ 0.80| L[Output: Female]
    K -->|≤ 0.20| J
    K -->|0.20–0.80| M[Output: Uncertain]
    G --> K
```

---

## Testing & Fine-Tuning Tips

- **Hair-bias ablation test:** Run both a frontal photo and a tightly hair-cropped version of the same long-haired subject. If removing hair flips the prediction, the model is leaning on hairstyle cues.
- **Side profiles & custom weights:** Extreme 90° profiles are harder for models trained mostly on frontal faces. When fine-tuning `python_app/train_utkface_tf.py`, include varied head angles and long-haired male portraits (e.g., a CelebA subset) before unfreezing the top layers.

---

## Project Structure

```text
.
├── public/models/               # Compact @vladmandic/face-api weights for face/landmarks/fallback
├── server.ts                    # Express server + /api/analyze Gemini Vision endpoint
├── src/
│   ├── App.tsx                  # Evaluator shell, static/server inference routing & state
│   ├── types.ts                 # Shared TypeScript interfaces
│   ├── lib/
│   │   ├── ageRange.ts          # Age range & UTKFace age-group formatting helpers
│   │   ├── browserVision.ts     # Dual crops, FairFace ViT gender, hair & facial-hair analyzer
│   │   └── logicEngine.ts       # Facial-hair check & 80%/20% Uncertain decision engine
│   ├── data/
│   │   └── samples.ts           # Built-in sample portrait registry with facial-hair previews
│   └── components/
│       ├── EvaluatorView.tsx    # Uploader, samples, 4-head predictions, and history log
│       └── PortraitCanvas.tsx   # SVG bounding boxes, dual 224×224 crops & active model label
├── python_app/
│   └── train_utkface_tf.py      # EfficientNetB0 + UTKFace multi-task trainer & Uncertain gate
└── package.json
```

---

## License

Apache-2.0
