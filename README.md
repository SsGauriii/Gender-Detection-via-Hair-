# HairLogic Lab — Long Hair Identification

An interactive **Long Hair Identification** web application with on-device facial analysis for GitHub Pages (`@vladmandic/face-api` + pixel-level hair and facial-hair detection) and an Express + Gemini Vision backend (`/api/analyze`) for full-stack runs.

**Live Website (GitHub Pages):** https://ssgauriii.github.io/Gender-Detection-via-Hair-/

---

## Core Decision Logic

The system uses **two separate `224 × 224` crops**: a **tight `face_crop`** (for **Predicted Gender** and **Age Range** only) and a **wide `hair_crop`** (for **Hair Length** only), keeping hairstyle out of the gender classifier.

1. **Facial Hair Check:** If a beard, mustache, goatee, or visible stubble is detected → **`Male`**.
2. **High-Confidence Threshold (`p_female >= 0.80` or `<= 0.20`):** Output **`Female`** or **`Male`** strictly from the tight face crop.
3. **Low Confidence (`0.20 < p_female < 0.80`):** Return **`Uncertain`** instead of forcing a guess on side profiles or ambiguous angles.

| Facial Hair | `p_female` (Tight Face Crop) | Rule Triggered | Final Output |
| :--- | :--- | :--- | :--- |
| **Detected** | Any | `FACIAL_HAIR_MALE` | **Male** |
| None | `>= 0.80` | `ACTUAL_GENDER_PASSTHROUGH` | **Female** |
| None | `<= 0.20` | `ACTUAL_GENDER_PASSTHROUGH` | **Male** |
| None | `0.20 < p_female < 0.80` | `LOW_CONFIDENCE_UNCERTAIN` | **Uncertain** |

---

## Features

- **Interactive Portrait Evaluator**: Upload any JPG, PNG, or WebP portrait or test four built-in sample portraits (`25M · Long` with stubble, `25F · Short`, `48M · Long` with beard, `15F · Short`).
- **Facial Hair Detection (Beard / Mustache / Stubble Filter)**: Scans the upper lip, chin, and lower jawline using 68-point facial landmarks compared against a hair-free inner-cheek skin baseline, with lip-red exclusion and high-pass micro-texture scoring to detect dark beards, light stubble, and graying beards reliably.
- **FairFace ViT Gender Model + On-Device ML (GitHub Pages)**: Uses `onnx-community/fairface_gender_image_detection-ONNX` (`q8`, ~93% accuracy on FairFace) via `@huggingface/transformers` on the tight detected face crop for much stronger accuracy on side profiles, B&W photos, and long-haired men (cached in browser after first load, with automatic fallback to `@vladmandic/face-api`).
- **Age Range & Group Display**: Shows estimated age as a realistic range (e.g., `22–28 yrs`) alongside its UTKFace-style age group (`0–12`, `13–19`, `20–30`, `31–45`, `46–60`, `60+`), kept strictly independent from gender.
- **Face & Hair-Inclusive Bounding Boxes**: Displays toggleable tight face bounding boxes, dashed hair-region ROI boxes, and a live `224 × 224` crop preview showing the region analyzed for hair length.
- **Intermediate Breakdown & Confidence Bar**: Shows predicted age range, hair length, facial hair status, actual biological gender, confidence values, a gender confidence indicator (with a low-confidence tip for strict side-profile shots), a lower-face scan summary, and the exact decision rule.
- **Evaluation History Log**: Records every run during the session (including `Facial Hair` status and rule triggered) so you can compare results and click any row to inspect it again.
- **TensorFlow/Keras EfficientNetB0 + UTKFace Trainer (`python_app/train_utkface_tf.py`)**: Includes a ready-to-run Colab/Python script implementing a single `EfficientNetB0` CNN backbone with two independent heads (`gender` sigmoid + `age` regression `age/100` or 6-class age-group softmax).

---

## Architecture Overview

```mermaid
flowchart LR
    A[Portrait Image] --> B[Face Detection & 68 Landmarks]
    B --> C[Age Range & Group]
    B --> D[Hair Length: Long / Short]
    B --> E[Facial Hair: Detected / None]
    B --> F[Actual Gender via FairFace ViT ONNX]
    E --> G{Facial Hair Detected?}
    G -->|Yes| H[Output Male]
    G -->|No| I[Output Actual Gender - Hair Ignored]
    F --> I
```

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
│   │   ├── browserVision.ts     # Face, FairFace ViT gender, hair & facial-hair analyzer
│   │   └── logicEngine.ts       # Facial-hair confirmation & actual-gender decision engine
│   ├── data/
│   │   └── samples.ts           # Built-in sample portrait registry with facial-hair previews
│   └── components/
│       ├── EvaluatorView.tsx    # Uploader, samples, 4-head predictions, and history log
│       └── PortraitCanvas.tsx   # SVG bounding box overlay & 224x224 crop preview
├── python_app/
│   └── train_utkface_tf.py      # EfficientNetB0 + UTKFace multi-task Keras training script
└── package.json
```

---

## License

Apache-2.0
