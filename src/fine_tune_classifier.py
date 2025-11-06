# ==========================================================
# fine_tune_classifier.py
# ----------------------------------------------------------
# Training a lightweight classifier to predict "label_group"
# on the Shopee subset, using EfficientNetB0 backbone.
# After training, we save the tuned backbone for later use
# in embedding extraction (Step 3 re-run).
# ==========================================================

import argparse, random
from pathlib import Path
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import efficientnet
from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy("mixed_float16")  # speeds up on Apple Silicon


# enable data pipeline optimization
AUTOTUNE = tf.data.AUTOTUNE


# ----------------------------------------------------------
# 1. LOAD LABELS AND MAP label_group -> numeric class id
# ----------------------------------------------------------
def load_labels(labels_csv):
    df = pd.read_csv(labels_csv)
    # Each product (label_group) becomes a class id: 0..C-1
    groups = sorted(df["label_group"].unique().tolist())
    gid2id = {g: i for i, g in enumerate(groups)}          # Mapping group ids to integer ids
    df["class_id"] = df["label_group"].map(gid2id)
    return df, gid2id


# ----------------------------------------------------------
# 2. SPLIT DATASET by label_group (so groups don't leak)
# ----------------------------------------------------------


def stratified_group_split(df , val_frac=0.2 , seed = 42):
    rng = np.random.default_rng(seed)
    groups = df["label_group"].unique().tolist()          # Taking unique labels of the data frame
    rng.shuffle(groups)

    n_val = max ( 1 , int(len(groups) * val_frac ))       # Number of groups in the validation set
    val_groups = set(groups[:n_val])
    
    # Validation groups are completely unseen during training
    train_df = df[~df["label_group"].isin(val_groups)].reset_index(drop=True)  

    val_df = df[df["label_group"].isin(val_groups)].reset_index(drop=True)

    return train_df , val_df

# ----------------------------------------------------------
# 3. BUILD TensorFlow datasets with light augmentations
# ----------------------------------------------------------

def build_datasets(train_df, val_df, images_dir, batch=32, img_size=224):
    def _parse(path, label, augment=False):
        # read + decode + resize image
        img = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, (img_size, img_size))
        # optional augmentations (horizontal flip, brightness)
        if augment:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_brightness(img, 0.15)
        # preprocess for EfficientNet (scaling/normalization)
        img = efficientnet.preprocess_input(img)
        label = tf.cast(label, tf.int32)

        return img, label

    def df_to_ds(df, aug):
        # build list of paths and numeric labels
        paths = (Path(images_dir).as_posix() + "/" + df["image"]).values
        labels = df["class_id"].values
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        ds = ds.shuffle(len(df), reshuffle_each_iteration=True)
        ds = ds.map(lambda p, l: _parse(p, l, augment=aug),
                    num_parallel_calls=AUTOTUNE)
        ds = ds.batch(batch).prefetch(AUTOTUNE)
        return ds

    train_ds = df_to_ds(train_df, aug=True)
    val_ds   = df_to_ds(val_df, aug=False)
    return train_ds, val_ds


# ----------------------------------------------------------
# 4. BUILD MODEL — EfficientNetB0 + small softmax head
# ----------------------------------------------------------
def build_model(num_classes, train_base=False):
    # Load EfficientNetB0 pretrained on ImageNet
    base = tf.keras.applications.EfficientNetB0(
        weights="imagenet", include_top=False, pooling="avg"
    )
    # Freeze backbone initially (only train new head)
    base.trainable = train_base

    inputs = layers.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = layers.Dropout(0.2)(x)                # regularization
    outputs = layers.Dense(num_classes, activation="softmax" , dtype = "float32")(x)
    clf = models.Model(inputs, outputs)
    return clf, base

# ----------------------------------------------------------
# 5. MAIN TRAINING LOGIC
# ----------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_csv", required=True,
                    help="Path to subset labels.csv")
    ap.add_argument("--images_dir", required=True,
                    help="Path to subset image folder")
    ap.add_argument("--out_backbone", default="models/ft_backbone.keras",
                    help="Output path for tuned backbone")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    # Load data and split into train/val by groups
    df, gid2id = load_labels(args.labels_csv)
    train_df, val_df = stratified_group_split(df, val_frac=0.2, seed=42)
    num_classes = len(gid2id)

    # Build tf.data pipelines
    train_ds, val_ds = build_datasets(train_df, val_df, args.images_dir, batch=args.batch)

    # Build model
    clf, base = build_model(num_classes, train_base=False)

    # Compile for initial training (frozen backbone)
    clf.compile(
        optimizer=tf.keras.optimizers.Adam(args.lr),
        loss="sparse_categorical_crossentropy",
        metrics=["sparse_categorical_accuracy",
             tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5)],
    )

    # Callbacks: early stop + learning rate decay
    monitor_metric = "val_sparse_categorical_accuracy"

    cbs = [
        callbacks.EarlyStopping(
            monitor=monitor_metric,
            patience=5,            # was 2 → wait longer
            restore_best_weights=True,
            mode="max",
            min_delta=1e-4,        # require small positive improvement
        ),
        callbacks.ReduceLROnPlateau(
            monitor=monitor_metric,
            patience=2,
            factor=0.2,
            verbose=1,
            mode="max",
        ),
    ]



    print("Stage 1: train classification head (frozen backbone)")
    clf.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
            callbacks=cbs, verbose=1)

    # ------------------------------------------------------
    # Optional fine-tuning stage — unfreeze last ~40 layers
    # ------------------------------------------------------
    print("Stage 2: unfreeze last 40 layers for fine-tuning")
    base.trainable = True
    for layer in base.layers[:-40]:
        layer.trainable = False

    clf.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["sparse_categorical_accuracy",
             tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5)],
    )
    clf.fit(train_ds, validation_data=val_ds, epochs=args.epochs , callbacks=cbs, verbose=1)

    # ------------------------------------------------------
    # Save only tuned backbone (we'll use it to re-extract embeddings)
    # ------------------------------------------------------
    base.save(args.out_backbone)
    print(f"[OK] Saved tuned backbone to: {args.out_backbone}")


if __name__ == "__main__":
    main()
    

























