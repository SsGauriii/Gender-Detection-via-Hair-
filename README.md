# HairLogic Lab — Long Hair Identification

An end-to-end **Long Hair Identification** application combining a live interactive web workbench (React, Vite, Express, Gemini Vision) with a complete, downloadable **PyTorch + OpenCV + Streamlit** repository ready for Streamlit Community Cloud or Hugging Face Spaces.

**Live Website (GitHub Pages):** `https://<your-username>.github.io/<your-repo-name>/` *(replace after enabling GitHub Pages)*

---
---

## Core Conditional Logic

The system estimates three independent attributes from a portrait image and then applies a strict age-gated decision rule:

| Predicted Age | Detected Hair | Actual Gender | Rule Triggered | Final Output |
| :--- | :--- | :--- | :--- | :--- |
| `20 <= age <= 30` | Long | Male | Override by hair length (flipped) | **Female** |
| `20 <= age <= 30` | Long | Female | Override by hair length (matched) | **Female** |
| `20 <= age <= 30` | Short | Female | Override by hair length (flipped) | **Male** |
| `20 <= age <= 30` | Short | Male | Override by hair length (matched) | **Male** |
| `age < 20` | Long / Short | Male / Female | Passthrough (hair ignored) | **Actual Gender** |
| `age > 30` | Long / Short | Male / Female | Passthrough (hair ignored) | **Actual Gender** |

---

## Features

- **Interactive Portrait Evaluator**: Upload any JPG, PNG, or WebP portrait or test four built-in sample portraits covering every branch of the rule (`25M · Long`, `25F · Short`, `48M · Long`, `15F · Short`).
- **Face & Hair-Inclusive Bounding Boxes**: Displays toggleable tight face bounding boxes, dashed hair-region ROI boxes, and a live `224 × 224` crop preview showing the region passed to the CNN.
- **Intermediate Breakdown & Age Window Scale**: Shows predicted age, hair length, biological gender, confidence values, an interactive `[20, 30]` age-gate scale, and the exact boolean rule explanation.
- **Evaluation History Log**: Records every run during the session so you can compare results and click any row to inspect it again.
- **Rule Engine Simulator**: Adjust age (`5–75`), hair length, and biological gender with boundary presets (`19`, `20`, `25`, `30`, `31`) alongside a live execution flow diagram and truth table.
- **One-Click Python ML Repository Export (`Download ZIP`)**: Exports a complete 9-file PyTorch, OpenCV, and Streamlit codebase (`app.py`, `model.py`, `train.py`, `inference.py`, `utils.py`, `requirements.txt`, `.streamlit/config.toml`, `README.md`, `.gitignore`).

---

## Architecture Overview

```mermaid
flowchart LR
    A[Portrait Image] --> B[Face Detection & Asymmetric Hair Crop]
    B --> C[Age Estimation]
    B --> D[Hair Length: Long / Short]
    B --> E[Actual Gender: Male / Female]
    C --> F{20 <= Age <= 30?}
    D --> F
    E --> F
    F -->|Yes| G[Override Strictly by Hair Length]
    F -->|No| H[Passthrough Actual Gender]
```

---

## Project Structure

```text
.
├── server.ts                    # Express server + /api/analyze vision endpoint
├── src/
│   ├── App.tsx                  # Top navigation shell and app state
│   ├── types.ts                 # Shared TypeScript interfaces
│   ├── lib/
│   │   ├── logicEngine.ts       # Deterministic [20, 30] conditional rule engine
│   │   └── exportBundle.ts      # Client-side ZIP & file download utilities
│   ├── data/
│   │   ├── samples.ts           # Built-in sample portrait registry
│   │   └── pythonRepo.ts        # Embedded PyTorch + Streamlit project files
│   └── components/
│       ├── EvaluatorView.tsx    # Uploader, samples, predictions, and history log
│       ├── PortraitCanvas.tsx   # SVG bounding box overlay & 224x224 crop preview
│       ├── RuleEngineView.tsx   # Boundary simulator, SVG flow tree, truth table
│       ├── RepoView.tsx         # Code viewer with copy & single-file download
│       └── DeployGuideView.tsx  # Step-by-step GitHub & Streamlit deploy commands
└── package.json
```

---



## License

Apache-2.0
