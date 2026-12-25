# Long Hair Identification (HairLogic Lab)

End-to-end multi-task Computer Vision pipeline built with **PyTorch**, **OpenCV**, and **Streamlit** that predicts age, hair length, and biological gender—then enforces an inclusive age-gated conditional rule.

**Live Demo:** `https://your-app-name.streamlit.app` *(replace after deploying)*

## Core Conditional Logic

| Predicted Age | Detected Hair | Actual Gender | Rule Triggered | Final Output |
| :--- | :--- | :--- | :--- | :--- |
| `20 <= age <= 30` | Long | Male | Override (Hair) | **Female** |
| `20 <= age <= 30` | Long | Female | Override (Hair) | **Female** |
| `20 <= age <= 30` | Short | Female | Override (Hair) | **Male** |
| `20 <= age <= 30` | Short | Male | Override (Hair) | **Male** |
| `age < 20` or `age > 30` | Long / Short | Male | Passthrough | **Male** |
| `age < 20` or `age > 30` | Long / Short | Female | Passthrough | **Female** |

## Architecture

```mermaid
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
```

## Project Structure

```text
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
```

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Verify conditional logic boundary unit tests (19, 20, 30, 31)
python utils.py

# 2. (Optional) Create an initialized checkpoint for smoke testing
python train.py --create-demo-checkpoint --out checkpoints/hairlogic_multitask.pth

# 3. Launch the Streamlit GUI
streamlit run app.py
```

## Training on Real Datasets (UTKFace + CelebA)

Prepare a unified CSV manifest (`data/manifest.csv`) with columns:
`image_path,age,hair_length,gender` (encode missing labels as `-1`, `Short=0/Long=1`, `Male=0/Female=1`).

```bash
python train.py --csv data/manifest.csv --utkface-dir data/UTKFace \
  --backbone mobilenet_v2 --epochs 15 --batch-size 32 \
  --out checkpoints/hairlogic_multitask.pth
```

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Visit [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch `main`, and main file path `app.py`.
4. Click **Deploy**.
