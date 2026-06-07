"""
PIML-MTL training script for coupled tunnel-face geological feature recognition.

This script implements:
1. A ResNet50-based task-decoupled dual-tower multi-task model.
2. A physics-inspired cross-task regularization term.
3. Five-fold cross-validation training.
4. A demo mode using synthetic images for quick testing.

Label convention:
- joints:
    0 = moderately developed
    1 = developed
- groundwater:
    0 = dry
    1 = dripping

Physics-inspired prior:
The prior-inconsistent event is:
    dripping groundwater + moderately developed joints

Therefore:
    L_physics = mean(P_groundwater(dripping) * P_joint(moderately developed))
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import KFold


# =========================================================
# Reproducibility
# =========================================================

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# =========================================================
# Physics-inspired constraint layer
# =========================================================

@tf.keras.utils.register_keras_serializable()
class PhysicsConstraintLayer(tf.keras.layers.Layer):
    """
    Physics-inspired cross-task regularization layer.

    Penalized prior-inconsistent event:
        groundwater = dripping AND joints = moderately developed

    Label convention:
        joints_pred[:, 0] = P(moderately developed)
        joints_pred[:, 1] = P(developed)
        groundwater_pred[:, 0] = P(dry)
        groundwater_pred[:, 1] = P(dripping)
    """

    def __init__(self, lambda_phys=0.05, **kwargs):
        super().__init__(**kwargs)
        self.lambda_phys = float(lambda_phys)

    def call(self, inputs):
        joints_pred, groundwater_pred = inputs

        p_joint_moderate = joints_pred[:, 0]
        p_groundwater_dripping = groundwater_pred[:, 1]

        physics_penalty = tf.reduce_mean(
            p_joint_moderate * p_groundwater_dripping
        )

        self.add_loss(self.lambda_phys * physics_penalty)
        self.add_metric(
            physics_penalty,
            name="physics_penalty",
            aggregation="mean"
        )

        return joints_pred, groundwater_pred

    def get_config(self):
        config = super().get_config()
        config.update({"lambda_phys": self.lambda_phys})
        return config


# =========================================================
# Model construction
# =========================================================

def build_piml_mtl_model(
    input_shape=(224, 224, 3),
    lambda_phys=0.05,
    dropout_rate=0.3,
    l2_coeff=0.001,
    learning_rate=1e-5,
):
    """
    Build the physics-inspired task-decoupled dual-tower model.

    Architecture:
        Input image
        -> ResNet50 shared backbone
        -> Global Average Pooling
        -> Joint branch
        -> Groundwater branch
        -> PhysicsConstraintLayer
    """

    inputs = tf.keras.Input(shape=input_shape, name="input_image")

    # Use ImageNet-pretrained ResNet50 as shared backbone
    x = tf.keras.applications.resnet50.preprocess_input(inputs)
    backbone = tf.keras.applications.ResNet50(
        weights="imagenet",
        include_top=False,
        input_tensor=x
    )
    backbone.trainable = False

    shared_features = tf.keras.layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    )(backbone.output)

    regularizer = tf.keras.regularizers.l2(l2_coeff)

    # Task branch 1: structural joints
    joints_x = tf.keras.layers.Dense(
        32,
        activation="relu",
        kernel_regularizer=regularizer,
        name="joints_dense"
    )(shared_features)
    joints_x = tf.keras.layers.Dropout(
        dropout_rate,
        name="joints_dropout"
    )(joints_x)
    joints_pred = tf.keras.layers.Dense(
        2,
        activation="softmax",
        name="joints_pred"
    )(joints_x)

    # Task branch 2: groundwater condition
    groundwater_x = tf.keras.layers.Dense(
        32,
        activation="relu",
        kernel_regularizer=regularizer,
        name="groundwater_dense"
    )(shared_features)
    groundwater_x = tf.keras.layers.Dropout(
        dropout_rate,
        name="groundwater_dropout"
    )(groundwater_x)
    groundwater_pred = tf.keras.layers.Dense(
        2,
        activation="softmax",
        name="groundwater_pred"
    )(groundwater_x)

    # Add physics-inspired cross-task regularization
    joints_constrained, groundwater_constrained = PhysicsConstraintLayer(
        lambda_phys=lambda_phys,
        name="physics_constraint"
    )([joints_pred, groundwater_pred])

    # Output layers
    joints_out = tf.keras.layers.Activation(
        "linear",
        name="joints_out"
    )(joints_constrained)
    groundwater_out = tf.keras.layers.Activation(
        "linear",
        name="groundwater_out"
    )(groundwater_constrained)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=[joints_out, groundwater_out],
        name="PIML_MTL"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-7
        ),
        loss={
            "joints_out": "sparse_categorical_crossentropy",
            "groundwater_out": "sparse_categorical_crossentropy",
        },
        metrics={
            "joints_out": ["accuracy"],
            "groundwater_out": ["accuracy"],
        }
    )

    return model


# =========================================================
# Data loading
# =========================================================

def load_and_preprocess_image(image_path, label_j, label_g):
    """
    Load and preprocess one image.

    Expected image_path:
        full path or relative path to image file.
    """

    img = tf.io.read_file(image_path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, [224, 224])
    img = tf.cast(img, tf.float32)

    labels = {
        "joints_out": label_j,
        "groundwater_out": label_g
    }

    return img, labels


def create_tf_dataset(df, batch_size=16, shuffle=False):
    """
    Create tf.data.Dataset from dataframe.

    Required dataframe columns:
        image_path, joints, groundwater
    """

    image_paths = df["image_path"].astype(str).values
    joints = df["joints"].astype(np.int32).values
    groundwater = df["groundwater"].astype(np.int32).values

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, joints, groundwater)
    )

    dataset = dataset.map(
        load_and_preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(df), seed=SEED)

    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return dataset


def load_metadata(csv_path, image_dir):
    """
    Load metadata CSV and convert image names to full paths.

    Required CSV columns:
        image_name, joints, groundwater

    Label convention:
        joints:
            0 = moderately developed
            1 = developed
        groundwater:
            0 = dry
            1 = dripping
    """

    df = pd.read_csv(csv_path)

    required_columns = {"image_name", "joints", "groundwater"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    image_dir = Path(image_dir)
    df["image_path"] = df["image_name"].apply(
        lambda x: str(image_dir / str(x))
    )

    return df


# =========================================================
# Synthetic demo data
# =========================================================

def create_synthetic_dataset(output_dir, n_samples=12):
    """
    Create synthetic RGB images and metadata for quick testing.

    This does not reproduce the real engineering dataset.
    It only verifies that the model, loss function, and training pipeline run.
    """

    output_dir = Path(output_dir)
    image_dir = output_dir / "synthetic_images"
    image_dir.mkdir(parents=True, exist_ok=True)

    records = []

    for i in range(n_samples):
        img = np.random.randint(
            0, 256, size=(224, 224, 3), dtype=np.uint8
        )

        image_name = f"synthetic_{i:03d}.jpg"
        image_path = image_dir / image_name

        tf.keras.utils.save_img(str(image_path), img)

        records.append({
            "image_name": image_name,
            "joints": np.random.randint(0, 2),
            "groundwater": np.random.randint(0, 2)
        })

    metadata = pd.DataFrame(records)
    csv_path = output_dir / "synthetic_metadata.csv"
    metadata.to_csv(csv_path, index=False)

    return str(csv_path), str(image_dir)


# =========================================================
# Five-fold cross-validation
# =========================================================

def run_cross_validation(
    df,
    output_dir,
    n_splits=5,
    epochs=100,
    batch_size=16,
    lambda_phys=0.05,
    learning_rate=1e-5,
):
    """
    Run five-fold cross-validation.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    kf = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=SEED
    )

    acc_per_fold_j = []
    acc_per_fold_g = []

    for fold_no, (train_index, val_index) in enumerate(kf.split(df), start=1):
        print("\n" + "=" * 60)
        print(f"Training fold {fold_no}/{n_splits}")
        print("=" * 60)

        tf.keras.backend.clear_session()

        train_df = df.iloc[train_index].reset_index(drop=True)
        val_df = df.iloc[val_index].reset_index(drop=True)

        train_dataset = create_tf_dataset(
            train_df,
            batch_size=batch_size,
            shuffle=True
        )
        val_dataset = create_tf_dataset(
            val_df,
            batch_size=batch_size,
            shuffle=False
        )

        model = build_piml_mtl_model(
            lambda_phys=lambda_phys,
            learning_rate=learning_rate
        )

        callbacks = [
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=8,
                min_lr=1e-7,
                verbose=1
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=20,
                restore_best_weights=True,
                verbose=1
            )
        ]

        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )

        val_acc_j = history.history["val_joints_out_accuracy"][-1]
        val_acc_g = history.history["val_groundwater_out_accuracy"][-1]

        acc_per_fold_j.append(val_acc_j)
        acc_per_fold_g.append(val_acc_g)

        model_path = output_dir / f"piml_mtl_fold_{fold_no}.keras"
        model.save(model_path)

        print(
            f"Fold {fold_no}: "
            f"joints accuracy = {val_acc_j * 100:.2f}%, "
            f"groundwater accuracy = {val_acc_g * 100:.2f}%"
        )

    mean_j = np.mean(acc_per_fold_j) * 100
    std_j = np.std(acc_per_fold_j) * 100
    mean_g = np.mean(acc_per_fold_g) * 100
    std_g = np.std(acc_per_fold_g) * 100

    print("\n" + "=" * 60)
    print("Five-fold cross-validation summary")
    print("=" * 60)
    print(f"Structural joints: {mean_j:.2f}% ± {std_j:.2f}%")
    print(f"Groundwater: {mean_g:.2f}% ± {std_g:.2f}%")

    summary = pd.DataFrame({
        "branch": ["joints", "groundwater"],
        "mean_accuracy_percent": [mean_j, mean_g],
        "std_accuracy_percent": [std_j, std_g]
    })

    summary.to_csv(output_dir / "cross_validation_summary.csv", index=False)

    return summary


# =========================================================
# Main
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train PIML-MTL with five-fold cross-validation."
    )

    parser.add_argument(
        "--csv_path",
        type=str,
        default=None,
        help="Path to metadata CSV with columns: image_name, joints, groundwater."
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        default=None,
        help="Directory containing images."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Directory for trained models and summaries."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Maximum number of training epochs."
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size."
    )
    parser.add_argument(
        "--n_splits",
        type=int,
        default=5,
        help="Number of cross-validation folds."
    )
    parser.add_argument(
        "--lambda_phys",
        type=float,
        default=0.05,
        help="Weight of physics-inspired penalty."
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5,
        help="Initial learning rate."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run quick demo with synthetic images."
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.demo:
        print("Running demo mode with synthetic data.")
        demo_dir = Path(args.output_dir) / "demo_data"
        csv_path, image_dir = create_synthetic_dataset(
            demo_dir,
            n_samples=12
        )
        df = load_metadata(csv_path, image_dir)

        # For quick testing, use fewer folds and epochs
        run_cross_validation(
            df=df,
            output_dir=args.output_dir,
            n_splits=3,
            epochs=2,
            batch_size=4,
            lambda_phys=args.lambda_phys,
            learning_rate=args.learning_rate
        )

    else:
        if args.csv_path is None or args.image_dir is None:
            raise ValueError(
                "Please provide --csv_path and --image_dir, "
                "or use --demo for synthetic quick testing."
            )

        df = load_metadata(args.csv_path, args.image_dir)

        run_cross_validation(
            df=df,
            output_dir=args.output_dir,
            n_splits=args.n_splits,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lambda_phys=args.lambda_phys,
            learning_rate=args.learning_rate
        )


if __name__ == "__main__":
    main()