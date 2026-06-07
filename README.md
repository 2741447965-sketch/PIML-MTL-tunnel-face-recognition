# PIML-MTL-tunnel-face-recognition

This repository provides the core implementation of the PIML-MTL framework for coupled geological feature recognition from tunnel-face images.

## Main files

- `train_cross_validation.py`: Implements the ResNet50-based task-decoupled dual-tower multi-task model, physics-inspired cross-task regularization, five-fold cross-validation, and a synthetic-data demo mode.
- `gradcam_demo.py`: Generates Grad-CAM visualizations for the structural-joint branch and groundwater-condition branch.

## Label convention

Structural joints:

- 0 = moderately developed
- 1 = developed

Groundwater condition:

- 0 = dry
- 1 = dripping

The physics-inspired prior-inconsistent event is:

- dripping groundwater + moderately developed joints

## Installation

```bash
pip install -r requirements.txt
