# Posture Recognition

This research prototype combines video pose landmarks and wearable IMU sequences to classify sports movements. Separate temporal encoders learn from pose and IMU data, and cross-modal attention fuses their representations.

## Stack and layout

- Python 3.10 and PyTorch for modeling and training.
- `data_utils/` for preprocessing and segmentation.
- `training/train.py` and `config/` for training and configuration.
- `inference/` for prediction and input/output processing.

## Run locally

1. Create a Python 3.10 environment and install a PyTorch build for your operating system and compute device. The repository’s `requirements.txt` records a Linux Conda environment and includes pip-installed packages. Use it as an environment reference.
2. Prepare paired video and IMU inputs and set input and checkpoint paths for the files on your machine.
3. Review `config/training_config.yaml` and `training/train.py` for the training entry point. Use `inference/custom_infer.py` for custom input and `verify_segmentation.py` to inspect segmentation.

## Outcome and contribution

The team built the preprocessing, training, and inference pipeline. Hanyao Zhang led the broader project, contributed to the multimodal model design, and built the wearable data flow. See the [MySport wearable app](https://github.com/BlackDuomu/MySport).

## Portfolio

[Project case study](https://blackduomu.github.io/portfolio/projects/mysport/)
