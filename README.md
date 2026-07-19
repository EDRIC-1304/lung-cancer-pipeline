# Lung Cancer Detection from CT Scans with YOLOv5 and CNN/Transformer Classifiers

![Python](https://img.shields.io/badge/Python-3.x-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C) ![YOLOv5](https://img.shields.io/badge/YOLOv5-Enabled-00FFFF) ![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green) ![NumPy](https://img.shields.io/badge/NumPy-1.x-013243) ![Torchvision](https://img.shields.io/badge/Torchvision-0.17.x-ff6b6b) ![Scikit-learn](https://img.shields.io/badge/scikit-learn-1.x-f7931e) ![Streamlit](https://img.shields.io/badge/Streamlit-Enabled-FF4B4B)

## Overview

This repository implements an end-to-end lung cancer screening pipeline for CT-derived imaging data. The workflow is organized in two connected stages:

1. Nodule detection using YOLOv5
2. Benign versus malignant classification using deep learning classifiers

The detection stage is used first because it isolates suspicious lung nodules before classification, reducing noise and focusing the classifier on meaningful regions rather than the entire scan.

## Features

- CT-based preprocessing and lung-region preparation
- Multiple radiologist mask processing
- Automatic bounding box generation from merged masks
- YOLO dataset generation for object detection
- YOLOv5-based nodule detection
- Nodule cropping for classifier input
- Benign versus malignant classification
- Multiple classifier baselines: ResNet18, DenseNet121, and Swin Transformer
- Evaluation with confusion matrices, ROC curves, and classification reports
- An interactive Streamlit demo for end-to-end inference

## Pipeline Overview

```text
CT images
  ↓
Radiologist masks / annotations
  ↓
Mask merging and nodule localization
  ↓
Bounding box generation
  ↓
YOLO label generation
  ↓
YOLOv5 training and inference
  ↓
Detected nodule crop
  ↓
Benign / malignant classification
  ↓
Evaluation and prediction output
```

## Repository Structure

```text
.
├── CT SCAN/                  # Older CT preprocessing utilities
├── evaluation/              # Metrics, predictions, plots, and YOLO evaluation outputs
├── pipeline_evaluation/     # Additional evaluation-related workspace
├── scripts/                 # Main dataset prep, training, evaluation, and inference scripts
├── trained_models/          # Trained classifier checkpoints
├── dataset_split/           # Classification dataset split folders
├── unified_dataset/         # Unified normal/benign/malignant image folders
├── yolov5/                  # YOLOv5 project checkout used for training/inference
├── requirements.txt         # Python dependencies
├── metadata.csv             # Extracted nodule metadata
├── all_classification_labels.csv
├── filtered_classification_labels.csv
└── identify-lung-cancer-from-ct-scan-images.ipynb
```

### Important folders

- CT SCAN: contains a separate, older preprocessing pipeline for CT data and basic training utilities.
- scripts: the main workflow entry points for data preparation, training, evaluation, and Streamlit inference.
- evaluation: stores all evaluation artifacts such as metrics files, predictions, ROC plots, and confusion matrices.
- trained_models: contains the trained classifier weights used by evaluation and the demo app.
- dataset_split: holds the prepared train/validation/internal-test/external-test classification splits.
- unified_dataset: stores consolidated images from multiple source datasets.
- yolov5: contains the YOLOv5 code used for training and inference.

## File-by-File Explanation

| File | Purpose | Input | Output | Pipeline Stage |
|---|---|---|---|---|
| scripts/generate_yolo_labels.py | Converts merged nodule masks into YOLO-format labels | LIDC-style slice images and masks | YOLO-compatible image/label files | Detection dataset prep |
| scripts/split_dataset.py | Splits YOLO images and labels into train/validation sets | Generated YOLO dataset | Train/val folders | Detection dataset prep |
| scripts/train_yolov5.py | Launches YOLOv5 training | YOLO dataset and YAML config | Trained YOLO weights | Detection training |
| scripts/yolo_eval.py | Evaluates the YOLO detector as a nodule/no-nodule classifier | Trained YOLO model and evaluation image folders | Metrics and confusion matrix | Detection evaluation |
| scripts/extract_xml_metadata.py | Parses XML annotations and extracts nodule ROI metadata | XML annotation files | metadata.csv | Metadata extraction |
| scripts/generate_classification_labels.py | Converts malignancy scores into benign/malignant labels | metadata.csv | CSV label files | Classification label generation |
| scripts/generate_nodule_crops.py | Crops nodules from images using merged masks | Nodule images and masks | Cropped nodule images | Nodule cropping |
| scripts/prepare_classification_dataset.py | Creates the classification dataset folder structure | Cropped nodules | Classification dataset folders | Dataset setup |
| class_dataset_split.py | Splits the classification dataset into train/val/test partitions | Classification dataset folders | dataset_split/ structure | Classification data split |
| scripts/train_classfiier_unified.py | Trains a ResNet18 model | Classification splits | ResNet18 weights | Classification training |
| scripts/densenet_classifier_split.py | Trains a DenseNet121 model | Classification splits | DenseNet121 weights | Classification training |
| scripts/swin_classifier_split.py | Trains a Swin Transformer model | Classification splits | Swin Transformer weights | Classification training |
| scripts/resnet_eval.py | Evaluates ResNet18 | Trained model and test set | Metrics, plots, predictions | Evaluation |
| scripts/densenet_eval.py | Evaluates DenseNet121 | Trained model and test set | Metrics, plots, predictions | Evaluation |
| scripts/swin_eval.py | Evaluates Swin Transformer | Trained model and test set | Metrics, plots, predictions | Evaluation |
| scripts/testing_pipeline_lungcancer.py | Runs the interactive Streamlit inference pipeline | Uploaded CT image | Detection + classification prediction | Inference demo |
| preprocessing.py | Implements a 3D CT preprocessing workflow with normalization and lung masking | CT volumes | Preprocessed numpy arrays | Experimental preprocessing |
| model.py / train.py / dataset.py | Define an experimental 3D U-Net pipeline | 3D CT patches | Segmentation-style outputs | Experimental/legacy |

## Dataset

The repository uses several datasets and dataset conversions:

- LIDC-IDRI: the primary source for radiologist annotations, nodule masks, and XML metadata. It is used to build the detection dataset and to generate nodule crops.
- IQ-OTH/NCCD: used by the unification scripts to create a consolidated normal/benign/malignant image collection.
- Kaggle lung cancer image data: also unified into the same normal/benign/malignant structure.
- Classification splits: generated from the prepared benign/malignant dataset and stored in dataset_split/.

The dataset preparation logic is important because the original source data is not directly in the format needed for YOLO or image classifiers. The repository therefore converts masks, file layouts, and labels into task-specific structures.

## Detection Dataset Preparation

The detection pipeline begins with the LIDC-style slice dataset and multiple radiologist masks.

Why this stage exists:
- The source data contains multiple expert annotations for each nodule.
- A single detection model needs one consistent box per object.
- The repository therefore merges the available masks and derives a single bounding box for the nodule.

The workflow is:
1. Load each image and its associated mask files.
2. Merge masks from multiple annotators using bitwise OR.
3. Extract the bounding box coordinates from the merged mask.
4. Convert the box to YOLO format with normalized center coordinates and size.
5. Split the generated images and labels into train and validation sets.

## YOLOv5 Nodule Detection

The detection stage uses YOLOv5 to identify nodules in 2D images derived from the source dataset. The repository calls the YOLOv5 training script with:

- image size: 640
- batch size: 16
- epochs: 50
- pretrained weights: yolov5s.pt

The training configuration is defined through a YOLO dataset YAML with a single object class, `nodule`. Inference uses a confidence threshold of 0.20, and the evaluation script treats each image as either `nodule` or `no_nodule` based on whether at least one detection is produced.

This stage exists to localize suspicious nodules before classification, which makes the downstream classifier more focused and interpretable.

## Nodule Cropping

Once YOLOv5 detects a nodule, the bounding box is used to crop the region of interest. The repo also adds padding around the detected mask region to preserve context.

Why this step exists:
- A cropped region highlights the nodule and removes irrelevant background.
- The classifier then learns from the suspicious structure itself instead of the full scan.
- This improves input quality for benign/malignant prediction.

The cropped images are then used as classifier inputs after resizing and normalization.

## Classification

The repository implements three classifier baselines for the binary task of benign versus malignant prediction.

### ResNet18

- Architecture: standard ResNet18 backbone with a two-class output head
- Purpose: lightweight and widely used baseline for image classification
- Input: resized grayscale-to-RGB nodule crops
- Output: benign/malignant probability scores
- Training: implemented in scripts/train_classfiier_unified.py
- Evaluation: implemented in scripts/resnet_eval.py

### DenseNet121

- Architecture: DenseNet121 with a two-class output layer
- Purpose: deeper feature reuse and strong transfer learning performance
- Input: same cropped image format as ResNet18
- Output: benign/malignant prediction probabilities
- Training: implemented in scripts/densenet_classifier_split.py
- Evaluation: implemented in scripts/densenet_eval.py

### Swin Transformer

- Architecture: Swin Transformer Tiny with a two-class output head
- Purpose: transformer-based baseline for visual classification
- Input: resized images in the same classification pipeline
- Output: benign/malignant prediction probabilities
- Training: implemented in scripts/swin_classifier_split.py
- Evaluation: implemented in scripts/swin_eval.py

## Training Workflow

The training workflow is consistent across the classifier scripts:

- Images are converted to grayscale and then to three-channel input.
- Images are resized to 224×224.
- Standard augmentations include random horizontal flips and random rotations.
- Adam is used as the optimizer.
- Cross-entropy loss is used for the binary classification task.
- Validation is performed each epoch.
- The best model is saved based on validation performance.
- Early stopping with a patience of 15 epochs is used in the classifier training scripts.

The YOLO training workflow uses YOLOv5 with the prepared dataset and pretrained `yolov5s.pt` weights.

## Evaluation

The repository evaluates both the detection and classification stages.

### Detection metrics

- Accuracy
- Precision
- Recall
- Specificity
- F1 score
- Confusion matrix
- Classification report

### Classification metrics

- Accuracy
- Precision
- Recall
- Specificity
- F1 score
- ROC-AUC
- Confusion matrix
- ROC curve
- Classification report

These metrics are saved under the evaluation/ directory.

## Experimental Results

### Detection results

| Model | Accuracy | Precision | Recall | Specificity | F1 |
|---|---:|---:|---:|---:|---:|
| YOLOv5 detector | 0.8150 | 0.7647 | 0.9100 | 0.7200 | 0.8311 |

### Classification results

| Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| ResNet18 | 0.7053 | 0.8095 | 0.5368 | 0.8737 | 0.6456 | 0.7693 |
| DenseNet121 | 0.7684 | 0.7742 | 0.7579 | 0.7789 | 0.7660 | 0.8203 |
| Swin Transformer | 0.7579 | 0.7475 | 0.7789 | 0.7368 | 0.7629 | 0.8257 |

## Sample Outputs

The repository does not appear to contain standalone sample prediction images for the full pipeline. Instead, it saves evaluation artifacts such as:

- confusion matrices
- ROC curves
- prediction CSV files
- metrics text files

These are located in the evaluation/ directory.

## Installation

```bash
git clone <repository-url>
cd lung-cancer-pipeline
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

You may need to adapt local paths in the scripts to match your environment because several scripts use absolute dataset paths.

## Usage

### 1. Prepare the YOLO detection dataset

```bash
python scripts/generate_yolo_labels.py
python scripts/split_dataset.py
```

### 2. Train YOLOv5

```bash
python scripts/train_yolov5.py
```

### 3. Evaluate YOLOv5

```bash
python scripts/yolo_eval.py
```

### 4. Prepare classification labels and crops

```bash
python scripts/generate_classification_labels.py
python scripts/generate_nodule_crops.py
python class_dataset_split.py
```

### 5. Train classifiers

```bash
python scripts/train_classfiier_unified.py
python scripts/densenet_classifier_split.py
python scripts/swin_classifier_split.py
```

### 6. Evaluate classifiers

```bash
python scripts/resnet_eval.py
python scripts/densenet_eval.py
python scripts/swin_eval.py
```

### 7. Run the Streamlit demo

```bash
streamlit run scripts/testing_pipeline_lungcancer.py
```

## Dependencies

| Dependency | Purpose |
|---|---|
| PyTorch | Deep learning training and inference |
| Torchvision | CNN backbones and image transforms |
| timm | Swin Transformer model support |
| ultralytics / YOLOv5 | Object detection |
| OpenCV | Image reading, mask handling, and visualization |
| NumPy | Numerical processing |
| pandas | Metadata and label handling |
| scikit-learn | Metrics and evaluation |
| matplotlib / seaborn | Plot generation |
| Streamlit | Interactive demo application |
| SimpleITK / pylidc | CT processing and annotation handling |

## Future Improvements

- Add full 3D CT-based detection and classification support
- Support multiple nodules per scan rather than a single best crop
- Build a fully end-to-end detection-classification pipeline with shared training
- Explore attention-based and transformer-heavy architectures
- Add deployment support for clinical or web environments
- Validate the approach on larger and more diverse datasets

## Acknowledgements

This project builds on several open-source and research resources, including:

- LIDC-IDRI for lung nodule annotations and CT imaging data
- IQ-OTH/NCCD and Kaggle lung image datasets for classification-style image data
- PyTorch and Torchvision
- YOLOv5
- OpenCV
- scikit-learn
- Streamlit

## License

This repository is currently documented with an MIT-style placeholder license. Replace the license text with the appropriate project owner details before public release.

---

This repository provides a complete research-oriented workflow from CT image input to suspicious nodule detection, nodule cropping, and final benign or malignant prediction.
