# =========================================================
# ADVANCED LUNG CANCER DETECTION SYSTEM
# =========================================================
#
# PIPELINE:
# 1. IMAGE PREPROCESSING
# 2. YOLOv5 NODULE DETECTION
# 3. NODULE CROPPING
# 4. MALIGNANT vs BENIGN CLASSIFICATION
#
# FEATURES:
# - YOLOv5 NODULE DETECTION
# - AUTOMATIC NORMAL DETECTION
# - MULTI-MODEL CLASSIFICATION
# - PIPELINE VISUALIZATION
# - LIVE MODEL SWITCHING
#
# =========================================================

import os
import cv2
import torch
import torch.nn as nn
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from PIL import Image

from torchvision import models
from torchvision import transforms

# =========================================================
# OPTIONAL SWIN IMPORT
# =========================================================

# pip install timm
import timm

# =========================================================
# CONFIG
# =========================================================

IMG_SIZE_CLASSIFIER = 224

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = [
    "benign",
    "malignant"
]

# =========================================================
# MODEL PATHS
# =========================================================

YOLO_MODEL_PATH = (
    r"D:\FY Project\lung-cancer-pipeline\yolov5\yolov5\runs\train\exp4\weights\best.pt"
)

MODEL_PATHS = {

    "ResNet18":
    r"D:\FY Project\lung-cancer-pipeline\trained_models\resnet18_split_classifier_final.pth",

    # Uncomment when available

    "DenseNet121":
    r"D:\FY Project\lung-cancer-pipeline\trained_models\densenet121_split_classifier_final.pth",

    "Swin Transformer":
    r"D:\FY Project\lung-cancer-pipeline\trained_models\swin_transformer_split_classifier_final.pth"
}

# =========================================================
# STREAMLIT CONFIG
# =========================================================

st.set_page_config(
    page_title="Lung Cancer Detection System",
    layout="wide"
)

st.title("🫁 Lung Cancer Detection System")

st.markdown("""
Upload a CT/X-ray scan for:

- Nodule Detection using YOLOv5
- Benign vs Malignant Classification
- Multi-Model Comparison
""")

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("⚙️ Model Settings")

selected_model = st.sidebar.selectbox(

    "Select Classification Model",

    [
        "ResNet18",
        "DenseNet121",
        "Swin Transformer"
    ]
)

st.sidebar.write(
    f"Using Model: {selected_model}"
)

# =========================================================
# PREPROCESSING
# =========================================================

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

def preprocess_image(img):

    if len(img.shape) == 3:

        img = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

    img = clahe.apply(img)

    return img

# =========================================================
# LOAD YOLOv5
# =========================================================

@st.cache_resource
def load_yolo_model():

    model = torch.hub.load(
        'ultralytics/yolov5',
        'custom',
        path=YOLO_MODEL_PATH,
        force_reload=False
    )

    model.conf = 0.2

    return model

yolo_model = load_yolo_model()

# =========================================================
# LOAD RESNET18
# =========================================================

@st.cache_resource
def load_resnet18(path):

    model = models.resnet18(
        weights=None
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        2
    )

    model.load_state_dict(
        torch.load(
            path,
            map_location=DEVICE
        )
    )

    model = model.to(DEVICE)

    model.eval()

    return model

# =========================================================
# LOAD DENSENET121
# =========================================================

@st.cache_resource
def load_densenet121(path):

    model = models.densenet121(
        weights=None
    )

    model.classifier = nn.Linear(
        model.classifier.in_features,
        2
    )

    model.load_state_dict(
        torch.load(
            path,
            map_location=DEVICE
        )
    )

    model = model.to(DEVICE)

    model.eval()

    return model

# =========================================================
# LOAD SWIN TRANSFORMER
# =========================================================

@st.cache_resource
def load_swin(path):

    model = timm.create_model(
        'swin_tiny_patch4_window7_224',
        pretrained=False,
        num_classes=2
    )

    model.load_state_dict(
        torch.load(
            path,
            map_location=DEVICE
        )
    )

    model = model.to(DEVICE)

    model.eval()

    return model

# =========================================================
# GET MODEL
# =========================================================

def get_classifier(model_name):

    if model_name == "ResNet18":

        return load_resnet18(
            MODEL_PATHS[model_name]
        )

    elif model_name == "DenseNet121":

        return load_densenet121(
            MODEL_PATHS[model_name]
        )

    else:

        return load_swin(
            MODEL_PATHS[model_name]
        )

# =========================================================
# TRANSFORM
# =========================================================

classification_transform = transforms.Compose([

    transforms.ToPILImage(),

    transforms.Grayscale(
        num_output_channels=3
    ),

    transforms.Resize(
        (
            IMG_SIZE_CLASSIFIER,
            IMG_SIZE_CLASSIFIER
        )
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================================================
# FILE UPLOAD
# =========================================================

uploaded_file = st.file_uploader(

    "Upload Lung Scan",

    type=["png", "jpg", "jpeg"]
)

# =========================================================
# MAIN PIPELINE
# =========================================================

if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    )

    image_np = np.array(image)

    original_image = image_np.copy()

    # =====================================================
    # PREPROCESSING
    # =====================================================

    preprocessed = preprocess_image(
        image_np
    )

    # =====================================================
    # YOLO DETECTION
    # =====================================================

    results = yolo_model(
        original_image
    )

    detections = results.xyxy[0].cpu().numpy()

    detection_image = original_image.copy()

    nodule_detected = False

    best_conf = 0

    cropped_nodule = None

    for det in detections:

        x1, y1, x2, y2, conf, cls = det

        if conf > best_conf:

            best_conf = conf

            nodule_detected = True

            x1 = int(x1)
            y1 = int(y1)
            x2 = int(x2)
            y2 = int(y2)

            cv2.rectangle(
                detection_image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            cv2.putText(
                detection_image,
                f"Nodule {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cropped_nodule = original_image[
                y1:y2,
                x1:x2
            ]

    # =====================================================
    # NORMAL CASE
    # =====================================================

    if not nodule_detected:

        st.success(
            "✅ No Nodule Detected"
        )

        left_col, right_col = st.columns([1.4, 1])

        with left_col:

            st.header("🔬 Pipeline Visualization")

            st.write("### 1. Original Scan")
            st.image(
                original_image,
                use_container_width=True
            )

            st.write("### 2. Preprocessed Scan")
            st.image(
                preprocessed,
                use_container_width=True
            )

            st.write("### 3. YOLOv5 Detection")
            st.image(
                detection_image,
                use_container_width=True
            )

        with right_col:

            st.header("📊 Results Panel")

            st.success("NO NODULE DETECTED")
            st.write(
                "No pulmonary nodule was detected."
            )

            st.info(
                f"Detection Confidence: {best_conf:.2f}"
            )

    # =====================================================
    # NODULE DETECTED
    # =====================================================

    else:

        if cropped_nodule is None or cropped_nodule.size == 0:
         st.error("Unable to crop detected nodule.")
         st.stop()

        classifier_model = get_classifier(
            selected_model
        )

        input_tensor = classification_transform(
            cropped_nodule
        ).unsqueeze(0).to(DEVICE)

        with torch.no_grad():

            outputs = classifier_model(
                input_tensor
            )

            probs = torch.softmax(
                outputs,
                dim=1
            )

            pred_class = torch.argmax(
                probs,
                dim=1
            ).item()

        prediction = CLASS_NAMES[pred_class]

        confidence_scores = (
            probs.cpu().numpy()[0]
        )

        # =================================================
        # RESIZE CROPPED NODULE
        # =================================================

        enlarged_nodule = cv2.resize(
            cropped_nodule,
            (450, 450),
            interpolation=cv2.INTER_CUBIC
        )

        # =================================================
        # MAIN LAYOUT
        # =================================================

        left_col, right_col = st.columns([1.5, 1])

        # ================================================
        # LEFT PANEL
        # ================================================

        with left_col:

            st.header("🔬 Pipeline Visualization")

            st.write("### 1. Original Scan")
            st.image(
                original_image,
                use_container_width=True
            )

            st.write("### 2. Preprocessed Scan")
            st.image(
                preprocessed,
                use_container_width=True
            )

            st.write("### 3. YOLOv5 Nodule Detection")
            st.image(
                detection_image,
                use_container_width=True
            )

            st.write("### 4. Cropped Nodule (Expanded)")
            st.image(
                enlarged_nodule,
                use_container_width=False,
                width=450
            )

        # ================================================
        # RIGHT PANEL
        # ================================================

        with right_col:

            st.header("📊 Results Panel")

            st.write("---")

            st.subheader("Final Prediction")

            if prediction == "malignant":

                st.error(
                    prediction.upper()
                )

            else:

                st.success(
                    prediction.upper()
                )

            st.write("---")

            st.subheader("Nodule Detection")

            st.info(
                f"Detection Confidence: {best_conf:.2f}"
            )

            st.write("---")

            st.subheader("Classification Model")

            st.info(selected_model)

            st.write("---")

            st.subheader("Confidence Scores")

            fig, ax = plt.subplots(
                figsize=(6, 4)
            )

            bars = ax.bar(
                CLASS_NAMES,
                confidence_scores
            )

            ax.set_ylim([0, 1])

            ax.set_ylabel("Probability")

            ax.set_xlabel("Classes")

            ax.set_title(
                "Classification Confidence"
            )

            # Add values above bars

            for bar in bars:

                height = bar.get_height()

                ax.text(
                    bar.get_x() + bar.get_width()/2,
                    height + 0.02,
                    f"{height:.2f}",
                    ha='center'
                )

            st.pyplot(
                fig,
                clear_figure=True
            )

            st.write("---")

            st.subheader("Prediction Confidence")

            for idx, cls in enumerate(CLASS_NAMES):

                st.write(
                    f"{cls}: "
                    f"{confidence_scores[idx]*100:.2f}%"
                )