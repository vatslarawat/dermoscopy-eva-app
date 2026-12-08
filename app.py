import io
from pathlib import Path

import streamlit as st
import torch
import timm
import numpy as np
import cv2

from PIL import Image
from torchvision import transforms

# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Dermoscopic Image Classifier",
    page_icon="🔬",
    layout="wide"
)

# --------------------------------------------------
# Model configuration
# --------------------------------------------------

BACKBONE = "eva02_tiny_patch14_224"
IMG_SIZE = 224
DEVICE = torch.device("cpu")

CHECKPOINT = Path(__file__).parent / "best.pt"

CLASSES = [
    "AKIEC", "BCC", "BKL",
    "DF", "MEL", "NV", "VASC"
]

CLASS_NAMES = {
    "AKIEC": "Actinic keratoses",
    "BCC": "Basal cell carcinoma",
    "BKL": "Benign keratosis-like lesions",
    "DF": "Dermatofibroma",
    "MEL": "Melanoma",
    "NV": "Melanocytic nevi",
    "VASC": "Vascular lesions"
}

# --------------------------------------------------
# Load trained model
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not CHECKPOINT.is_file():
        raise FileNotFoundError("best.pt was not found.")

    model = timm.create_model(
        BACKBONE,
        pretrained=False,
        num_classes=len(CLASSES)
    )

    state_dict = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    # Require every trained weight to match
    model.load_state_dict(
        state_dict,
        strict=True
    )

    model = model.to(DEVICE)
    model.eval()

    return model

# --------------------------------------------------
# Image preprocessing
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

def preprocess(image):

    image = image.convert("RGB")

    return transform(image).unsqueeze(0).to(DEVICE)

# --------------------------------------------------
# Prediction
# --------------------------------------------------

@torch.no_grad()
def predict(model, image):

    x = preprocess(image)

    logits = model(x)

    probabilities = torch.softmax(
        logits, dim=1
    )[0].cpu().numpy()

    predicted_index = int(
        np.argmax(probabilities)
    )

    return probabilities, predicted_index

# --------------------------------------------------
# Saliency heatmap
# --------------------------------------------------

def generate_saliency(model, image, class_index):

    x = preprocess(image)
    x.requires_grad_(True)

    model.zero_grad(set_to_none=True)

    output = model(x)

    score = output[0, class_index]

    score.backward()

    gradients = x.grad.detach().abs()

    saliency = gradients.max(dim=1)[0]

    saliency = saliency[0].cpu().numpy()

    saliency = (
        saliency - saliency.min()
    ) / (
        saliency.max() - saliency.min() + 1e-8
    )

    saliency = np.uint8(saliency * 255)

    saliency = cv2.resize(
        saliency,
        image.size
    )

    heatmap = cv2.applyColorMap(
        saliency,
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    original = np.array(image.convert("RGB"))

    overlay = cv2.addWeighted(
        original, 0.6,
        heatmap, 0.4,
        0
    )

    return overlay

# --------------------------------------------------
# Application interface
# --------------------------------------------------

st.title("Dermoscopic Image Classifier")

st.markdown(
    "### Multi-Class Skin Lesion Classification "
    "using Vision Transformers"
)

st.write(
    "MSc Computer Vision, Robotics and Machine Learning"
)

st.caption(
    "Developed by Vatsla Rawat | University of Surrey"
)

st.warning(
    "Educational research prototype only. "
    "Not intended for clinical diagnosis "
    "or medical decision-making."
)

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.header("Model Information")

    st.write("**Architecture:** EVA02-Tiny")
    st.write("**Framework:** PyTorch")
    st.write("**Dataset:** HAM10000")
    st.write("**Input size:** 224 × 224")
    st.write("**Classes:** 7")
    st.write("**Model type:** Image-only")

    st.divider()

    st.header("About the Project")

    st.write(
        "A deep learning research application "
        "for seven-class dermoscopic image "
        "classification using a Vision Transformer."
    )

# --------------------------------------------------
# Initialise model
# --------------------------------------------------

try:

    with st.spinner("Loading trained model..."):

        model = load_model()

    st.success(
        "Trained checkpoint loaded successfully."
    )

    with st.expander("Checkpoint load report"):

        st.write("Checkpoint: best.pt")
        st.write("Strict loading: Enabled")
        st.write("Missing keys: 0")
        st.write("Unexpected keys: 0")
        st.write("Metadata: Not used")

except Exception as e:

    st.error("Unable to load the trained model.")
    st.exception(e)
    st.stop()

# --------------------------------------------------
# Upload image
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a dermoscopic test image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(
        io.BytesIO(uploaded_file.read())
    ).convert("RGB")

    left, right = st.columns(2)

    with left:

        st.subheader("Uploaded Image")

        st.image(
            image,
            use_column_width=True
        )

    with right:

        st.subheader("Model Prediction")

        with st.spinner("Analysing image..."):

            probabilities, idx = predict(
                model, image
            )

        predicted_class = CLASSES[idx]

        st.metric(
            label="Predicted class",
            value=predicted_class
        )

        st.write(
            CLASS_NAMES[predicted_class]
        )

        st.metric(
            label="Model confidence",
            value=f"{probabilities[idx] * 100:.2f}%"
        )

        st.caption(
            "Model scores are not calibrated "
            "clinical probabilities."
        )

    st.divider()

    # ----------------------------------------------
    # Classification probabilities
    # ----------------------------------------------

    st.subheader("Classification Scores")

    sorted_indices = np.argsort(
        probabilities
    )[::-1]

    for i in sorted_indices:

        st.write(
            f"**{CLASSES[i]}** — "
            f"{CLASS_NAMES[CLASSES[i]]} — "
            f"{probabilities[i] * 100:.2f}%"
        )

        st.progress(
            float(probabilities[i])
        )

    st.divider()

    # ----------------------------------------------
    # Explainability
    # ----------------------------------------------

    st.subheader("Model Explainability")

    st.write(
        "Input-gradient saliency highlights "
        "pixels to which the predicted class "
        "score is sensitive."
    )

    if st.checkbox("Show saliency heatmap"):

        with st.spinner("Generating heatmap..."):

            heatmap = generate_saliency(
                model, image, idx
            )

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                image,
                caption="Original image",
                use_column_width=True
            )

        with col2:

            st.image(
                heatmap,
                caption="Input-gradient saliency overlay",
                use_column_width=True
            )

        st.caption(
            "Saliency is an experimental "
            "interpretability technique, "
            "not a clinical lesion localisation tool."
        )

st.divider()

st.caption(
    "Vatsla Rawat | Computer Vision & Machine Learning "
    "| MSc Research Project"
)
