import streamlit as st
import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np
from scipy import ndimage
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
import time
import cv2
import tempfile

st.set_page_config(page_title="Drone Safe Landing Zone Detector", layout="wide", page_icon="🚁")

# --- Custom CSS for polish ---
st.markdown("""
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        padding-bottom: 0;
    }
    .sub-header {
        color: #888;
        font-size: 1rem;
        margin-top: -10px;
    }
    .metric-card {
        background-color: #1e1e2f;
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        border: 1px solid #333;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #4ade80;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #aaa;
    }
    .safe-badge {
        background-color: #16a34a;
        color: white;
        padding: 10px 20px;
        border-radius: 8px;
        font-weight: 600;
        text-align: center;
    }
    .danger-badge {
        background-color: #dc2626;
        color: white;
        padding: 10px 20px;
        border-radius: 8px;
        font-weight: 600;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# --- Model metrics (your actual validated results) ---
MODEL_METRICS = {
    "Test IoU": "91.20%",
    "Test Accuracy": "94.06%",
    "Safe Class F1": "95.88%",
    "Unsafe Class F1": "89.33%",
}

# --- Load model (cached) ---
@st.cache_resource
def load_model(model_path, device):
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = r"C:\Users\Manoj Tiwari\Downloads\archive\best_model.pth"  # update to your actual path
model = load_model(MODEL_PATH, device)

# --- Pipeline function ---
def predict_safe_landing_zone(image, model, device,
                                 target_size=(512, 512),
                                 min_component_pct=0.005,
                                 hole_fill_threshold=30,
                                 margin_pixels=15):
    img_resized = image.resize(target_size, Image.BILINEAR)
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    img_tensor = T.ToTensor()(img_resized)
    img_tensor = normalize(img_tensor).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.softmax(output, dim=1)
        pred_mask = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()
        confidence = probs.max(dim=1)[0].mean().item()

    labeled, num_components = ndimage.label(pred_mask)
    total_pixels = pred_mask.shape[0] * pred_mask.shape[1]
    min_size = int(min_component_pct * total_pixels)
    sizes = ndimage.sum(np.ones_like(labeled), labeled, range(1, num_components + 1))
    component_sizes = {i + 1: int(sizes[i]) for i in range(num_components)}

    filtered_mask = np.zeros_like(labeled)
    for comp_id, size in component_sizes.items():
        if size >= min_size:
            filtered_mask[labeled == comp_id] = 1

    inverted = 1 - filtered_mask
    labeled_holes, num_holes = ndimage.label(inverted)
    filled_mask = filtered_mask.copy()
    for hole_id in range(1, num_holes + 1):
        hole_size = (labeled_holes == hole_id).sum()
        if hole_size < hole_fill_threshold:
            filled_mask[labeled_holes == hole_id] = 1

    structure = np.ones((3, 3))
    safe_mask = ndimage.binary_erosion(filled_mask, structure=structure, iterations=margin_pixels).astype(np.uint8)

    safe_pct = (safe_mask.sum() / total_pixels) * 100

    labeled_final, num_final = ndimage.label(safe_mask)
    landing_point, safety_distance = None, 0.0
    if num_final > 0:
        final_sizes = ndimage.sum(np.ones_like(labeled_final), labeled_final, range(1, num_final + 1))
        largest_id = np.argmax(final_sizes) + 1
        largest_region = (labeled_final == largest_id)
        distance_map = ndimage.distance_transform_edt(largest_region)
        max_idx = np.unravel_index(np.argmax(distance_map), distance_map.shape)
        landing_point = max_idx
        safety_distance = distance_map[max_idx]

    return img_resized, pred_mask, landing_point, safety_distance, confidence, safe_pct

def overlay_mask(image, mask, alpha=0.45):
    image_arr = np.array(image).astype(np.float32) / 255.0
    green = np.zeros_like(image_arr); green[..., 1] = 1
    red = np.zeros_like(image_arr); red[..., 0] = 1
    mask_3d = np.stack([mask]*3, axis=-1)
    color_mask = np.where(mask_3d == 1, green, red)
    blended = image_arr * (1 - alpha) + color_mask * alpha
    return np.clip(blended, 0, 1)

# --- Sidebar: model info/metrics ---
with st.sidebar:
    st.markdown("## 📊 Model Performance")
    st.caption("U-Net (ResNet34 encoder) — Semantic Drone Dataset")
    for label, value in MODEL_METRICS.items():
        st.markdown(f"""
            <div class="metric-card" style="margin-bottom:10px;">
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## ⚙️ Pipeline Parameters")
    st.caption("Post-processing configuration")
    margin = st.slider("Safety Margin (pixels)", 5, 40, 15)
    min_pct = st.slider("Min Zone Size (% of image)", 0.1, 2.0, 0.5) / 100
    hole_thresh = st.slider("Hole-Fill Threshold (pixels)", 5, 100, 30)

    st.markdown("---")
    st.caption(f"Running on: **{device.type.upper()}**" + (f" ({torch.cuda.get_device_name(0)})" if device.type == 'cuda' else ""))

# --- Main header ---
st.markdown('<p class="main-header">🚁 Drone Safe Landing Zone Detector</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Semantic segmentation-based safe landing zone identification for autonomous drones</p>', unsafe_allow_html=True)
st.markdown("---")

# --- Image upload section ---
uploaded_file = st.file_uploader("📤 Upload an aerial/top-down image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')

    with st.spinner("🔍 Analyzing terrain..."):
        start = time.time()
        img_resized, pred_mask, landing_point, safety_distance, confidence, safe_pct = predict_safe_landing_zone(
            image, model, device, min_component_pct=min_pct, hole_fill_threshold=hole_thresh, margin_pixels=margin
        )
        inference_time = time.time() - start

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Safe Terrain", f"{safe_pct:.1f}%")
    m2.metric("Model Confidence", f"{confidence*100:.1f}%")
    m3.metric("Landing Clearance", f"{safety_distance:.0f} px" if landing_point else "N/A")
    m4.metric("Inference Time", f"{inference_time*1000:.0f} ms")

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 📷 Original Image")
        st.image(img_resized, use_column_width=True)

    with col2:
        st.markdown("#### 🗺️ Segmentation Overlay")
        overlaid = overlay_mask(img_resized, pred_mask)
        st.image(overlaid, use_column_width=True)

    with col3:
        st.markdown("#### 🎯 Recommended Landing Point")
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.imshow(img_resized)
        if landing_point:
            row, col = landing_point
            ax.plot(col, row, marker='X', color='cyan', markersize=18, markeredgecolor='black', markeredgewidth=2)
            circle = plt.Circle((col, row), safety_distance, color='cyan', fill=False, linewidth=1.5, linestyle='--', alpha=0.6)
            ax.add_patch(circle)
        ax.axis('off')
        fig.patch.set_alpha(0)
        st.pyplot(fig, use_container_width=True)

    st.markdown("---")

    if landing_point and safety_distance > 20:
        st.markdown(f'<div class="safe-badge">✅ SAFE LANDING ZONE IDENTIFIED — {safety_distance:.0f}px clearance from nearest obstacle</div>', unsafe_allow_html=True)
    elif landing_point:
        st.markdown(f'<div class="danger-badge">⚠️ LANDING ZONE FOUND BUT CLEARANCE IS TIGHT — {safety_distance:.0f}px only</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="danger-badge">❌ NO SAFE LANDING ZONE DETECTED</div>', unsafe_allow_html=True)

else:
    st.info("👆 Upload an image to get started, or try one from your test dataset.")

# --- Video section ---
def extract_frames(video_path, frames_per_sec=2):
    """Extracts frames from a video at a fixed sampling rate."""
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = max(1, int(video_fps / frames_per_sec))

    frames = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
        frame_idx += 1
    cap.release()
    return frames

st.markdown("---")
st.markdown("## 🎥 Test on an Aerial Video")

uploaded_video = st.file_uploader("Upload a short aerial video clip", type=["mp4", "mov", "avi"])

if uploaded_video is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
        tmp_file.write(uploaded_video.read())
        tmp_path = tmp_file.name

    with st.spinner("Extracting frames..."):
        frames = extract_frames(tmp_path, frames_per_sec=2)

    st.success(f"Extracted {len(frames)} frames from the video")

    if "processed_frames" not in st.session_state or st.session_state.get("video_name") != uploaded_video.name:
        results_list = []
        progress_bar = st.progress(0, text="Processing frames...")

        for i, frame in enumerate(frames):
            img_resized, pred_mask, landing_point, safety_distance, confidence, safe_pct = predict_safe_landing_zone(
                frame, model, device
            )
            results_list.append({
                "image": img_resized,
                "mask": pred_mask,
                "landing_point": landing_point,
                "safety_distance": safety_distance,
                "confidence": confidence,
                "safe_pct": safe_pct
            })
            progress_bar.progress((i + 1) / len(frames), text=f"Processing frame {i+1}/{len(frames)}")

        progress_bar.empty()
        st.session_state["processed_frames"] = results_list
        st.session_state["video_name"] = uploaded_video.name

    results_list = st.session_state["processed_frames"]

    frame_idx = st.slider("Frame", 0, len(results_list) - 1, 0)
    r = results_list[frame_idx]

    m1, m2, m3 = st.columns(3)
    m1.metric("Safe Terrain", f"{r['safe_pct']:.1f}%")
    m2.metric("Model Confidence", f"{r['confidence']*100:.1f}%")
    m3.metric("Landing Clearance", f"{r['safety_distance']:.0f} px" if r['landing_point'] else "N/A")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 📷 Frame")
        st.image(r["image"], use_column_width=True)

    with col2:
        st.markdown("#### 🗺️ Segmentation Overlay")
        overlaid = overlay_mask(r["image"], r["mask"])
        st.image(overlaid, use_column_width=True)

    with col3:
        st.markdown("#### 🎯 Landing Point")
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.imshow(r["image"])
        if r["landing_point"]:
            row, col = r["landing_point"]
            ax.plot(col, row, marker='X', color='cyan', markersize=18, markeredgecolor='black', markeredgewidth=2)
        ax.axis('off')
        fig.patch.set_alpha(0)
        st.pyplot(fig, use_container_width=True)