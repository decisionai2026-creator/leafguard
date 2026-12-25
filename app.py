"""LeafGuard web app.

Usage:  streamlit run app.py
"""
from PIL import Image
import streamlit as st

from gradcam import make_heatmap, overlay
from predict import load, prepare, predict
from treatments import get_treatment, pretty_name

LOW_CONFIDENCE = 0.60

st.set_page_config(page_title="LeafGuard", page_icon="🌿", layout="centered")


@st.cache_resource
def get_model():
    return load()


st.title("🌿 LeafGuard")
st.caption("Plant disease detection from a leaf photo, using transfer learning (EfficientNetB0).")

model, class_names = get_model()

file = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])
if file is None:
    st.info("Take a clear photo of a single leaf on a plain background, then upload it here.")
    st.stop()

image = Image.open(file)
array = prepare(image)

with st.spinner("Analyzing the leaf..."):
    results = predict(model, class_names, array)
    best, conf = results[0]
    heatmap, _ = make_heatmap(model, array, class_names.index(best))
    cam = overlay(array, heatmap)

col1, col2 = st.columns(2)
col1.image(array.astype("uint8"), caption="Your leaf", width="stretch")
col2.image(cam, caption="Grad-CAM: where the model looked", width="stretch")

is_healthy = "healthy" in best.lower()
if is_healthy:
    st.success(f"**{pretty_name(best)}** — {conf:.1%} confidence")
else:
    st.error(f"**{pretty_name(best)}** — {conf:.1%} confidence")

if conf < LOW_CONFIDENCE:
    st.warning("Low confidence. Try a clearer photo, or check with an agronomist.")

st.subheader("Recommended action")
st.write(get_treatment(best))

st.subheader("Top 3 predictions")
for name, p in results:
    st.write(f"{pretty_name(name)}")
    st.progress(p, text=f"{p:.1%}")

st.caption("Educational tool only. Confirm serious cases with an agricultural expert.")
