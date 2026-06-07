"""
Grad-CAM demo for the PIML-MTL model.

This script loads a trained PIML-MTL model and generates Grad-CAM
visualizations for both task branches:
1. Structural joint recognition branch
2. Groundwater condition recognition branch

Label convention:
- joints:
    0 = moderately developed
    1 = developed
- groundwater:
    0 = dry
    1 = dripping
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


@tf.keras.utils.register_keras_serializable()
class PhysicsConstraintLayer(tf.keras.layers.Layer):
    """
    Physics-inspired cross-task regularization.

    Penalized prior-inconsistent event:
        moderately developed joints + dripping groundwater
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

        return joints_pred, groundwater_pred

    def get_config(self):
        config = super().get_config()
        config.update({"lambda_phys": self.lambda_phys})
        return config


JOINTS_MAP = {
    0: "Moderately developed",
    1: "Developed"
}

GROUNDWATER_MAP = {
    0: "Dry",
    1: "Dripping"
}


def preprocess_image(image_path):
    img = tf.io.read_file(str(image_path))
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, [224, 224])
    img = tf.cast(img, tf.float32)
    img_tensor = tf.expand_dims(img, axis=0)
    return img_tensor


def get_branch_predictions(model, img_tensor):
    predictions = model.predict(img_tensor, verbose=0)

    if isinstance(predictions, dict):
        joints_preds = predictions["joints_out"][0]
        groundwater_preds = predictions["groundwater_out"][0]
    else:
        joints_preds = predictions[0][0]
        groundwater_preds = predictions[1][0]

    joints_idx = int(np.argmax(joints_preds))
    groundwater_idx = int(np.argmax(groundwater_preds))

    results = {
        "joints_idx": joints_idx,
        "joints_label": JOINTS_MAP.get(joints_idx, "Unknown"),
        "joints_confidence": float(joints_preds[joints_idx]),
        "groundwater_idx": groundwater_idx,
        "groundwater_label": GROUNDWATER_MAP.get(groundwater_idx, "Unknown"),
        "groundwater_confidence": float(groundwater_preds[groundwater_idx]),
    }

    return results


def find_last_conv_layer_name(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name

    # ResNet50 default final convolutional layer
    if "conv5_block3_out" in [layer.name for layer in model.layers]:
        return "conv5_block3_out"

    raise ValueError("No Conv2D layer was found in the model.")


def make_gradcam_heatmap(img_tensor, model, last_conv_layer_name, output_index):
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[
            model.get_layer(last_conv_layer_name).output,
            model.outputs[output_index]
        ]
    )

    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_tensor, training=False)
        pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()


def overlay_heatmap(image_array, heatmap, alpha=0.55):
    if np.max(heatmap) == 0 or np.isnan(heatmap).any():
        return tf.keras.utils.array_to_img(image_array)

    heatmap = cv2.resize(heatmap, (224, 224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    superimposed_img = heatmap * alpha + image_array
    superimposed_img = np.clip(superimposed_img, 0, 255)

    return tf.keras.utils.array_to_img(superimposed_img)


def save_gradcam_figure(
    image_path,
    heatmap_joints,
    heatmap_groundwater,
    prediction_results,
    output_path,
    alpha=0.55
):
    original_img = tf.keras.utils.load_img(
        str(image_path),
        target_size=(224, 224)
    )
    image_array = tf.keras.utils.img_to_array(original_img)

    cam_joints = overlay_heatmap(
        image_array,
        heatmap_joints,
        alpha=alpha
    )
    cam_groundwater = overlay_heatmap(
        image_array,
        heatmap_groundwater,
        alpha=alpha
    )

    plt.rcParams["font.family"] = "serif"

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

    axes[0].imshow(original_img)
    axes[0].set_title("Original Tunnel Face\n(Input Image)", fontsize=14)
    axes[0].axis("off")

    axes[1].imshow(cam_joints)
    axes[1].set_title(
        "Joints Attention\n"
        f"Pred: {prediction_results['joints_label']} "
        f"({prediction_results['joints_confidence'] * 100:.1f}%)",
        fontsize=14
    )
    axes[1].axis("off")

    axes[2].imshow(cam_groundwater)
    axes[2].set_title(
        "Groundwater Attention\n"
        f"Pred: {prediction_results['groundwater_label']} "
        f"({prediction_results['groundwater_confidence'] * 100:.1f}%)",
        fontsize=14
    )
    axes[2].axis("off")

    plt.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Grad-CAM figure saved to: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate Grad-CAM visualizations for PIML-MTL."
    )

    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to trained PIML-MTL .keras model."
    )
    parser.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="Path to input tunnel-face image."
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="outputs/gradcam_demo.png",
        help="Path to save Grad-CAM figure."
    )
    parser.add_argument(
        "--last_conv_layer_name",
        type=str,
        default="conv5_block3_out",
        help="Name of the last convolutional layer."
    )

    return parser.parse_args()


def main():
    args = parse_args()

    model = tf.keras.models.load_model(
        args.model_path,
        custom_objects={"PhysicsConstraintLayer": PhysicsConstraintLayer},
        compile=False
    )

    img_tensor = preprocess_image(args.image_path)

    prediction_results = get_branch_predictions(model, img_tensor)

    print("PIML-MTL prediction results")
    print("-" * 50)
    print(
        f"Joints: {prediction_results['joints_label']} "
        f"({prediction_results['joints_confidence'] * 100:.2f}%)"
    )
    print(
        f"Groundwater: {prediction_results['groundwater_label']} "
        f"({prediction_results['groundwater_confidence'] * 100:.2f}%)"
    )
    print("-" * 50)

    heatmap_joints = make_gradcam_heatmap(
        img_tensor,
        model,
        args.last_conv_layer_name,
        output_index=0
    )

    heatmap_groundwater = make_gradcam_heatmap(
        img_tensor,
        model,
        args.last_conv_layer_name,
        output_index=1
    )

    save_gradcam_figure(
        image_path=args.image_path,
        heatmap_joints=heatmap_joints,
        heatmap_groundwater=heatmap_groundwater,
        prediction_results=prediction_results,
        output_path=args.output_path
    )


if __name__ == "__main__":
    main()