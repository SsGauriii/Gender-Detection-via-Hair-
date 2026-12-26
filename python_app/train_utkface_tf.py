"""
Multi-Task Gender & Age Training Script (TensorFlow / Keras + EfficientNetB0 + UTKFace)

Architecture:
- Single shared CNN backbone: EfficientNetB0 (ImageNet weights, frozen initially)
- Two strictly independent output heads:
    1. gender: Dense(1, activation="sigmoid")  -> 0 = Male, 1 = Female
    2. age:
         - regression mode (default): Dense(1, activation="relu") predicting age / 100 (MAE loss)
         - group mode (--age-mode group): Dense(6, activation="softmax") predicting
           age brackets [0-12, 13-19, 20-30, 31-45, 46-60, 60+]

Age NEVER overrides gender (both heads stay strictly independent).

UTKFace filename format:
    <age>_<gender>_<race>_<timestamp>.jpg
    Example: 25_0_2_20170116174525125.jpg  -> age=25, gender=0 (Male)

Usage (Google Colab / local Python with GPU):
    pip install tensorflow pillow numpy
    python train_utkface_tf.py --data_dir /path/to/UTKFace --epochs 10 --age_mode regression
    python train_utkface_tf.py --data_dir /path/to/UTKFace --epochs 10 --age_mode group
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

IMG_SIZE = (224, 224)
AGE_GROUPS = ["0-12", "13-19", "20-30", "31-45", "46-60", "60+"]


def age_to_group_index(age: int) -> int:
    if age <= 12:
        return 0
    if age <= 19:
        return 1
    if age <= 30:
        return 2
    if age <= 45:
        return 3
    if age <= 60:
        return 4
    return 5


def load_utkface_index(data_dir: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Parse UTKFace image paths, ages, and genders directly from filenames."""
    paths: list[str] = []
    ages: list[int] = []
    genders: list[int] = []

    for entry in Path(data_dir).rglob("*.jpg"):
        parts = entry.name.split("_")
        if len(parts) < 3:
            continue
        try:
            age = int(parts[0])
            gender = int(parts[1])
        except ValueError:
            continue
        if not (0 <= age <= 116) or gender not in (0, 1):
            continue
        paths.append(str(entry))
        ages.append(age)
        genders.append(gender)

    if not paths:
        raise FileNotFoundError(
            f"No valid UTKFace images found in '{data_dir}'. "
            "Expected filenames like '25_0_2_20170116174525125.jpg'."
        )

    return paths, np.array(ages, dtype=np.float32), np.array(genders, dtype=np.float32)


def make_dataset(
    paths: list[str],
    ages: np.ndarray,
    genders: np.ndarray,
    age_mode: str,
    batch_size: int,
    shuffle: bool,
) -> tf.data.Dataset:
    if age_mode == "group":
        age_targets = np.array([age_to_group_index(int(a)) for a in ages], dtype=np.int32)
    else:
        age_targets = ages / 100.0  # Scale age to [0, ~1.16]

    ds = tf.data.Dataset.from_tensor_slices((paths, genders, age_targets))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(paths), 4096), seed=42)

    def _load(path: tf.Tensor, gender: tf.Tensor, age_target: tf.Tensor):
        raw = tf.io.read_file(path)
        img = tf.image.decode_jpeg(raw, channels=3)
        img = tf.image.resize(img, IMG_SIZE)
        # EfficientNetB0 expects float32 [0, 255] when using built-in rescaling
        img = tf.cast(img, tf.float32)
        if shuffle:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_brightness(img, max_delta=18.0)
        return img, {"gender": gender, "age": age_target}

    return ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_multitask_model(age_mode: str = "regression") -> tf.keras.Model:
    """Build single-backbone EfficientNetB0 with independent gender and age heads."""
    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
        pooling="avg",
    )
    base.trainable = False

    x = layers.Dropout(0.3)(base.output)

    # Independent Head 1: Gender (0 = Male, 1 = Female)
    gender_out = layers.Dense(1, activation="sigmoid", name="gender")(x)

    # Independent Head 2: Age (regression age/100 OR 6-class age bracket)
    if age_mode == "group":
        age_out = layers.Dense(len(AGE_GROUPS), activation="softmax", name="age")(x)
        age_loss = "sparse_categorical_crossentropy"
        age_metric = "accuracy"
        age_weight = 1.0
    else:
        age_out = layers.Dense(1, activation="relu", name="age")(x)
        age_loss = "mae"
        age_metric = "mae"
        age_weight = 5.0

    model = tf.keras.Model(inputs=base.input, outputs=[gender_out, age_out], name="efficientnet_gender_age")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss={"gender": "binary_crossentropy", "age": age_loss},
        loss_weights={"gender": 1.0, "age": age_weight},
        metrics={"gender": "accuracy", "age": age_metric},
    )
    return model


def final_gender(p_female: float, has_beard: bool) -> str:
    """Apply beard check and 80%/20% confidence gate; return Uncertain in the middle."""
    if has_beard:
        return "Male"
    if p_female >= 0.8:
        return "Female"
    if p_female <= 0.2:
        return "Male"
    return "Uncertain"


def predict_portrait(
    model: tf.keras.Model,
    image_path: str,
    age_mode: str = "regression",
    has_beard: bool = False,
) -> dict:
    """Run inference on a tightly cropped face image (NOT a hair-inclusive ROI) and format age as a range."""
    raw = tf.io.read_file(image_path)
    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    batch = tf.expand_dims(tf.cast(img, tf.float32), axis=0)

    gender_pred, age_pred = model.predict(batch, verbose=0)
    p_female = float(gender_pred[0][0])
    raw_label = "Female" if p_female >= 0.5 else "Male"
    predicted_label = final_gender(p_female, has_beard)

    if age_mode == "group":
        idx = int(np.argmax(age_pred[0]))
        return {
            "predicted_gender": raw_label,
            "final_gender": predicted_label,
            "p_female": round(p_female, 3),
            "age_group": AGE_GROUPS[idx],
            "age_group_confidence": round(float(age_pred[0][idx]), 3),
        }

    est_age = float(age_pred[0][0]) * 100.0
    low = max(1, int(round(est_age - 3)))
    high = min(100, int(round(est_age + 3)))
    return {
        "predicted_gender": raw_label,
        "final_gender": predicted_label,
        "p_female": round(p_female, 3),
        "predicted_age": int(round(est_age)),
        "age_range": f"{low}-{high}",
        "age_group": AGE_GROUPS[age_to_group_index(int(round(est_age)))],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EfficientNetB0 multi-task gender + age model on UTKFace.")
    parser.add_argument("--data_dir", required=True, help="Directory containing UTKFace .jpg face crops")
    parser.add_argument("--epochs", type=int, default=10, help="Epochs for frozen-backbone training")
    parser.add_argument("--fine_tune_epochs", type=int, default=5, help="Optional unfrozen fine-tuning epochs")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--age_mode", choices=["regression", "group"], default="regression")
    parser.add_argument("--out", default="utkface_multitask.keras")
    args = parser.parse_args()

    paths, ages, genders = load_utkface_index(args.data_dir)
    print(f"Loaded {len(paths)} UTKFace images (age_mode={args.age_mode}).")

    # Deterministic 80/20 train/validation split
    rng = np.random.default_rng(42)
    order = rng.permutation(len(paths))
    split = int(len(paths) * 0.8)
    train_idx, val_idx = order[:split], order[split:]

    train_ds = make_dataset(
        [paths[i] for i in train_idx],
        ages[train_idx],
        genders[train_idx],
        age_mode=args.age_mode,
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_ds = make_dataset(
        [paths[i] for i in val_idx],
        ages[val_idx],
        genders[val_idx],
        age_mode=args.age_mode,
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = build_multitask_model(age_mode=args.age_mode)
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)

    # Optional light fine-tuning of top EfficientNetB0 layers for higher accuracy
    if args.fine_tune_epochs > 0:
        base_model = model.layers[0]
        if hasattr(base_model, "trainable"):
            base_model.trainable = True
        for layer in model.layers[:-20]:
            layer.trainable = False
        age_loss = "sparse_categorical_crossentropy" if args.age_mode == "group" else "mae"
        age_metric = "accuracy" if args.age_mode == "group" else "mae"
        age_weight = 1.0 if args.age_mode == "group" else 5.0
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss={"gender": "binary_crossentropy", "age": age_loss},
            loss_weights={"gender": 1.0, "age": age_weight},
            metrics={"gender": "accuracy", "age": age_metric},
        )
        model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs)

    out_path = os.path.abspath(args.out)
    model.save(out_path)
    print(f"Saved trained multi-task model to {out_path}")


if __name__ == "__main__":
    main()
