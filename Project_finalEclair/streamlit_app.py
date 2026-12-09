import base64
import binascii
import io
import logging
import re
import time
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
HTML_PATH = BASE_DIR / "app" / "static" / "index.html"

html = HTML_PATH.read_text(encoding="utf-8-sig")
title_match = re.search(r"<title>(.*?)</title>", html, flags=re.IGNORECASE | re.DOTALL)
page_title = title_match.group(1).strip() if title_match else "Cat Classifier"
st.set_page_config(page_title=page_title, layout="wide")

# The original HTML owns the interface. Remove spacing around its component.
st.markdown(
    """<style>
    .stApp { background: #ff4b00; }
    header[data-testid="stHeader"] { display: none; }
    .stMainBlockContainer, .block-container {
        max-width: 100%; padding: 0;
    }
    </style>""",
    unsafe_allow_html=True,
)

cat_classifier = components.declare_component(
    "cat_classifier", path=str(HTML_PATH.parent)
)


@st.cache_resource
def load_model():
    from app import model

    return model


response = st.session_state.get("prediction_response")
request = cat_classifier(
    response=response,
    max_upload_bytes=st.get_option("server.maxUploadSize") * 1024 * 1024,
    key="cat_classifier",
    default=None,
)

if request and request.get("id") != (response or {}).get("id"):
    response = {"id": request["id"]}
    try:
        image_bytes = base64.b64decode(request["image"], validate=True)
        if len(image_bytes) > st.get_option("server.maxUploadSize") * 1024 * 1024:
            raise ValueError("Image exceeds the upload limit")
        with Image.open(io.BytesIO(image_bytes)) as source:
            image = source.convert("RGB")
        model = load_model()
        start = time.perf_counter()
        top3 = model.predict_image(image)
        response["result"] = {
            "top3": top3,
            "filename": request["filename"],
            "time_ms": round((time.perf_counter() - start) * 1000),
        }
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            binascii.Error, ValueError):
        response["error"] = "ไม่สามารถอ่านภาพได้ กรุณาเลือกไฟล์ภาพอื่นหรือลดขนาดไฟล์"
    except Exception:
        logging.exception("Cat breed prediction failed")
        response["error"] = "ทำนายไม่สำเร็จ กรุณาตรวจสอบไฟล์โมเดลใน models/Cat_Breed_CNN/1"
    st.session_state.prediction_response = response
    st.rerun()
