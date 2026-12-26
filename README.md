# HairLogic Lab — Long Hair Identification

An interactive **Long Hair Identification** web application with on-device facial analysis for GitHub Pages (`@vladmandic/face-api` + pixel-level hair and facial-hair detection) and an Express + Gemini Vision backend (`/api/analyze`) for full-stack runs.

**Live Website (GitHub Pages):** https://ssgauriii.github.io/Gender-Detection-via-Hair-/

---

## Core Decision Logic

The system estimates four independent attributes from a portrait image (**Age**, **Hair Length**, **Facial Hair**, and **Actual Gender**) and classifies gender strictly from facial evidence:

1. **Facial Hair Check:** If a beard, mustache, goatee, or visible stubble is detected, the subject is confirmed as **Male** regardless of hair length or age.
2. **Facial-Feature Prediction:** Otherwise, the model outputs the subject's **Actual Gender** based on facial structure (jawline, brow, eyes, face proportions). **Hair length and age never override gender.**

| Facial Hair | Hair Length | Age | Rule Triggered | Final Output |
| :--- | :--- | :--- | :--- | :--- |
| **Detected** | Long / Short | Any | `FACIAL_HAIR_MALE` | **Male** |
| None | Long / Short | Any | `ACTUAL_GENDER_PASSTHROUGH` | **Actual Gender** |

---

## Features

- **Interactive Portrait Evaluator**: Upload any JPG, PNG, or WebP portrait or test four built-in sample portraits (`25M · Long` with stubble, `25F · Short`, `48M · Long` with beard, `15F · Short`).
- **Facial Hair Detection (Beard / Mustache / Stubble Filter)**: Scans the upper lip, chin, and lower jawline using 68-point facial landmarks compared against a hair-free inner-cheek skin baseline, with lip-red exclusion and high-pass micro-texture scoring to detect dark beards, light stubble, and graying beards reliably.
- **Multi-Pass On-Device Browser ML (GitHub Pages)**: Runs `tinyFaceDetector`, `faceLandmark68TinyNet`, and `ageGenderNet` directly in the browser from `public/models/` with test-time augmentation (original, padded crop, and horizontally mirrored crop) so uploaded portraits work on static GitHub Pages with no backend required.
- **Face & Hair-Inclusive Bounding Boxes**: Displays toggleable tight face bounding boxes, dashed hair-region ROI boxes, and a live `224 × 224` crop preview showing the region analyzed for hair length.
- **Intermediate Breakdown & Confidence Bar**: Shows predicted age, hair length, facial hair status, actual biological gender, confidence values, a gender confidence indicator (with a low-confidence tip for strict side-profile shots), a lower-face scan summary, and the exact decision rule.
- **Evaluation History Log**: Records every run during the session (including `Facial Hair` status and rule triggered) so you can compare results and click any row to inspect it again.

---

## Architecture Overview

```mermaid
flowchart LR
    A[Portrait Image] --> B[Face Detection & 68 Landmarks]
    B --> C[Age Estimation]
    B --> D[Hair Length: Long / Short]
    B --> E[Facial Hair: Detected / None]
    B --> F[Actual Gender via Multi-Pass CNN]
    E --> G{Facial Hair Detected?}
    G -->|Yes| H[Output Male]
    G -->|No| I[Output Actual Gender - Hair Ignored]
    F --> I
```

---

## Project Structure

```text
.
├── public/models/               # Compact @vladmandic/face-api weights for GitHub Pages
├── server.ts                    # Express server + /api/analyze Gemini Vision endpoint
├── src/
│   ├── App.tsx                  # Evaluator shell, static/server inference routing & state
│   ├── types.ts                 # Shared TypeScript interfaces
│   ├── lib/
│   │   ├── browserVision.ts     # On-device face, multi-pass gender, hair & facial-hair analyzer
│   │   └── logicEngine.ts       # Facial-hair confirmation & actual-gender decision engine
│   ├── data/
│   │   └── samples.ts           # Built-in sample portrait registry with facial-hair previews
│   └── components/
│       ├── EvaluatorView.tsx    # Uploader, samples, 4-head predictions, and history log
│       └── PortraitCanvas.tsx   # SVG bounding box overlay & 224x224 crop preview
├── python_app/                  # Companion PyTorch + OpenCV + Streamlit project
└── package.json
```

---

## License

Apache-2.0
