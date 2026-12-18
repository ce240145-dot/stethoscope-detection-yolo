import streamlit as st
from ultralytics import YOLO
from PIL import Image, ImageDraw
import torch
from transformers import CLIPProcessor, CLIPModel

st.set_page_config(page_title="Stethoscope Detection", page_icon="🩺", layout="centered")

@st.cache_resource
def load_models():
    yolo_model = YOLO("best.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return yolo_model, clip_model, clip_processor, device

model, clip_model, clip_processor, device = load_models()

LABELS = [
    "a medical stethoscope",
    "earphones or wired earbuds",
    "a charging cable or wire",
    "a digital thermometer",
    "another random object"
]

def is_real_stethoscope(crop_img):
    inputs = clip_processor(text=LABELS, images=crop_img, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = clip_model(**inputs)
    probs = outputs.logits_per_image.softmax(dim=1)[0]
    return probs[0].item() > 0.5, probs[0].item()

st.title("🩺 Stethoscope Object Detection (Verified Pipeline)")
st.write("Menggunakan model **YOLOv8** bersama penapis kedua (**CLIP**) untuk mengurangkan *false positives* seperti *earphone*, kabel, dan termometer.")

conf_threshold = st.slider(
    "YOLO Confidence Threshold",
    min_value=0.10,
    max_value=0.95,
    value=0.50,
    step=0.05
)

uploaded_file = st.file_uploader("Muat naik gambar (JPG / PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Gambar Asal")
        st.image(image, use_container_width=True)

    with st.spinner("Sedang mengesan & mengesahkan objek..."):
        results = model.predict(source=image, conf=conf_threshold, iou=0.45)
        img_draw = image.copy()
        draw = ImageDraw.Draw(img_draw)
        detected_count = 0

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            yolo_conf = float(box.conf[0])
            crop = image.crop((x1, y1, x2, y2))

            is_steth, clip_score = is_real_stethoscope(crop)
            if is_steth:
                detected_count += 1
                draw.rectangle([x1, y1, x2, y2], outline="blue", width=4)
                draw.text(
                    (x1, max(0, y1 - 18)),
                    f"stethoscope {yolo_conf:.2f} (CLIP {clip_score:.2f})",
                    fill="blue"
                )

    with col2:
        st.subheader("Hasil Pengesanan")
        st.image(img_draw, use_container_width=True)

    if detected_count > 0:
        st.success(f"Dikesan {detected_count} stetoskop yang disahkan oleh CLIP.")
    else:
        st.info("Tiada stetoskop dikesan (objek bukan stetoskop telah ditapis keluar).")