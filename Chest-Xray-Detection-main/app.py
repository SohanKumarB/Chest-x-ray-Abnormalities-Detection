"""Chest X-ray AI Analysis — EfficientNet-B0 + Grad-CAM (research demo)."""

import base64
import hashlib
import io
import os
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from PIL import Image

from cxr import load_model, preprocess, denormalize, predict_with_gradcam, IMAGE_SIZE, overlay_heatmap
from history import save_analysis, load_analyses, export_csv_bytes, clear_analyses, count_analyses
from pdf_report import create_pdf_report

APP_DIR = Path(__file__).parent.resolve()
MODEL_FILE = APP_DIR / "models" / "efficientnet_b0_best.pth"
SAMPLE_DIR = APP_DIR / "sample_images"
BANNER = APP_DIR / "assets" / "banner.jpg"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="Chest X-ray AI Analysis",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================= STYLES =================

st.markdown("""
<style>
.hero { position:relative; border-radius:18px; overflow:hidden; border:1px solid rgba(45,212,191,.25);
        box-shadow:0 10px 40px rgba(0,0,0,.5); margin-bottom:1.2rem; }
.hero img { width:100%; height:190px; object-fit:cover; filter:brightness(.62); }
.hero-overlay { position:absolute; inset:0; display:flex; flex-direction:column; justify-content:center;
                padding:0 2.2rem; background:linear-gradient(90deg, rgba(7,13,26,.88) 0%, rgba(7,13,26,.45) 55%, transparent 100%); }
.hero-overlay h1 { font-size:2.15rem; margin:0; color:#f0fdfa; letter-spacing:.2px; }
.hero-overlay p { margin:.35rem 0 0; color:#99f6e4; font-size:1.02rem; }
.card { background:linear-gradient(160deg,#101c33 0%,#0d1626 100%); border:1px solid rgba(148,184,220,.14);
        border-radius:16px; padding:1rem 1.2rem; box-shadow:0 6px 24px rgba(0,0,0,.35); }
.kpi-label { color:#7dd3fc; font-size:.78rem; text-transform:uppercase; letter-spacing:.12em; }
.kpi-value { font-size:1.7rem; font-weight:700; color:#f0fdfa; line-height:1.2; margin-top:.15rem; }
.kpi-sub { color:#8aa3bd; font-size:.82rem; margin-top:.25rem; }
.prob-row { display:flex; align-items:center; gap:.6rem; margin:.35rem 0; }
.prob-name { width:130px; color:#cbd5e1; font-size:.9rem; }
.prob-track { flex:1; background:#1b2942; border-radius:99px; height:14px; overflow:hidden; }
.prob-fill { height:100%; border-radius:99px; }
.prob-pct { width:64px; text-align:right; color:#e2e8f0; font-variant-numeric:tabular-nums; font-size:.9rem; }
.badge { display:inline-block; padding:.12rem .65rem; border-radius:99px; font-size:.72rem; border:1px solid; }
.badge-demo { color:#fcd34d; border-color:#a16207; background:rgba(250,204,21,.08); }
.badge-ok { color:#5eead4; border-color:#0f766e; background:rgba(45,212,191,.08); }
.badge-warn { color:#fda4af; border-color:#9f1239; background:rgba(244,63,94,.08); }
.section-title { font-size:1.05rem; font-weight:600; color:#e2e8f0; margin:1.1rem 0 .5rem;
                 border-left:3px solid #2dd4bf; padding-left:.6rem; }
footer, .stDeployButton { display:none; }
</style>
""", unsafe_allow_html=True)

# ================= DISEASE INFO =================

disease_info = {
    "Normal": {
        "color": "#2dd4bf",
        "description": ("The model classified this image as Normal. This does not guarantee "
                       "that the lungs are healthy or exclude every possible abnormality."),
        "symptoms": ["No symptoms may be present.",
                      "Symptoms can still occur even when an X-ray appears normal."],
        "precautions": ["Avoid smoking and second-hand smoke.",
                        "Maintain a healthy lifestyle.",
                        "Seek medical advice if symptoms continue."],
        "medical_info": ("A clinician should interpret the X-ray together with symptoms, "
                         "examination, and other relevant tests."),
    },
    "Pneumonia": {
        "color": "#fbbf24",
        "description": ("Pneumonia is an infection that inflames the air sacs in one or both "
                       "lungs. The air sacs may fill with fluid."),
        "symptoms": ["Cough", "Fever or chills", "Shortness of breath",
                     "Chest pain while breathing or coughing", "Fatigue"],
        "precautions": ["Avoid smoking and indoor air pollution.",
                        "Maintain hand hygiene.",
                        "Follow appropriate vaccination advice.",
                        "Seek medical assessment for symptoms."],
        "medical_info": ("Treatment depends on the cause and severity. A doctor determines "
                         "whether antibiotics or other treatment is appropriate."),
    },
    "Tuberculosis": {
        "color": "#fb7185",
        "description": ("Tuberculosis (TB) is a bacterial infection that commonly affects the "
                        "lungs and can spread through the air."),
        "symptoms": ["Persistent cough", "Chest pain", "Coughing up blood or sputum",
                     "Fever", "Night sweats", "Unexplained weight loss"],
        "precautions": ["Seek medical testing if TB is suspected.",
                        "Follow healthcare advice about ventilation and masks.",
                        "Cover coughs and sneezes.",
                        "Complete prescribed TB treatment.",
                        "Follow public health advice about close contacts."],
        "medical_info": ("TB is curable with appropriate medical treatment. A healthcare "
                         "professional must confirm diagnosis and prescribe the correct treatment."),
    },
}

# ================= MODEL =================

@st.cache_resource(show_spinner=False)
def get_model(model_mtime: float, model_size: int):
    return load_model(str(MODEL_FILE), device)

model_state = "ok" if MODEL_FILE.is_file() else "missing"
model_blurb = ""
checkpoint_meta = {}
if model_state == "ok":
    try:
        _m, class_names, checkpoint_meta = get_model(MODEL_FILE.stat().st_mtime, MODEL_FILE.stat().st_size)
        model_blurb = f"Loaded · {len(class_names)} classes · {MODEL_FILE.stat().st_size / 1e6:.1f} MB · {device}"
    except Exception as exc:  # corrupted file etc.
        model_state = "error"
        model_blurb = str(exc)

# ================= INFERENCE (cached on bytes) =================

@st.cache_data(show_spinner=False, max_entries=16)
def analyze(file_bytes: bytes, model_mtime: float, model_size: int):
    model, class_names, _ = get_model(model_mtime, model_size)
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    tensor = preprocess(image)
    t0 = time.time()
    cam, probs, predicted_class = predict_with_gradcam(model, tensor.to(device))
    elapsed = time.time() - t0
    return {
        "cam": cam,
        "probs": probs.tolist(),
        "predicted_class": predicted_class,
        "class_names": list(class_names),
        "elapsed": elapsed,
        "preprocessed": denormalize(tensor[0]),
    }

# ================= SIDEBAR =================

with st.sidebar:
    st.markdown("""
<div style="display:flex;align-items:center;gap:.65rem;margin-bottom:.1rem">
  <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#2dd4bf"
       stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
    <path d="M12 4v8"/>
    <path d="M12 8c-1.5 0-2.5.8-3 1.8"/>
    <path d="M12 8c1.5 0 2.5.8 3 1.8"/>
    <path d="M9 6.5C6.2 7.2 4 10.5 4 15.2c0 2.8 1.4 4.3 3.4 4.3 1.7 0 2.6-1.1 2.6-2.9V9.8"/>
    <path d="M15 6.5c2.8.7 5 4 5 8.7 0 2.8-1.4 4.3-3.4 4.3-1.7 0-2.6-1.1-2.6-2.9V9.8"/>
  </svg>
  <div>
    <div style="font-weight:700;font-size:1.15rem;color:#f0fdfa;line-height:1">Chest X-ray AI</div>
    <div style="color:#5eead4;font-size:.68rem;letter-spacing:.12em;margin-top:.2rem">RESEARCH WORKSPACE</div>
  </div>
</div>""", unsafe_allow_html=True)
    st.caption("EfficientNet-B0 · Grad-CAM explainability")
    st.radio("Workspace", ["Analysis", "History"], key="page",
             horizontal=True, label_visibility="collapsed")

    st.markdown('<div class="section-title">Model status</div>', unsafe_allow_html=True)
    if model_state == "ok":
        st.markdown(f'<span class="badge badge-ok">MODEL READY</span><div class="kpi-sub" style="margin-top:.4rem">{model_blurb}</div>', unsafe_allow_html=True)
        if checkpoint_meta.get("trained_on"):
            st.markdown(f'<div style="margin-top:.5rem"><span class="badge badge-demo">DEMO CHECKPOINT</span></div>'
                        f'<div class="kpi-sub" style="margin-top:.35rem">{checkpoint_meta["trained_on"]}</div>', unsafe_allow_html=True)
    elif model_state == "missing":
        st.markdown('<span class="badge badge-warn">MODEL MISSING</span>', unsafe_allow_html=True)
        st.caption(f"Expected at `{MODEL_FILE.relative_to(APP_DIR)}`. Train with `python train_model.py` or download the weights.")
    else:
        st.markdown('<span class="badge badge-warn">MODEL ERROR</span>', unsafe_allow_html=True)
        st.caption(model_blurb)

    st.markdown('<div class="section-title">Try a sample (synthetic)</div>', unsafe_allow_html=True)
    if SAMPLE_DIR.is_dir() and list(SAMPLE_DIR.glob("*.png")):
        for sample in sorted(SAMPLE_DIR.glob("*.png")):
            if st.button(sample.stem.replace("synthetic_", "").replace("_sample", "").title(),
                         use_container_width=True, key=f"sample_{sample.name}"):
                st.session_state["sample_path"] = str(sample)
        st.caption("Synthetic demo images generated for pipeline testing — not real patients.")
    else:
        st.caption("No sample images found.")

    st.markdown('<div class="section-title">Disclaimer</div>', unsafe_allow_html=True)
    st.caption("Research and educational use only. Not a diagnostic tool. "
               "Never use predictions to make medical decisions — consult a qualified doctor.")

    st.markdown('<div class="section-title">Stack</div>', unsafe_allow_html=True)
    st.caption("PyTorch · EfficientNet-B0 · Streamlit · Grad-CAM")

# ================= HISTORY PAGE =================

if st.session_state.get("page") == "History":
    st.header("🕒 Analysis history")
    st.caption("Stored locally in `outputs/history.db` — nothing leaves this machine.")
    rows = load_analyses(limit=500)
    if not rows:
        st.info("No analyses yet. Run an X-ray analysis first.")
    else:
        st.caption(f"{count_analyses()} recorded analyses (showing latest {len(rows)})")
        st.dataframe(
            [{"ID": r["id"], "Time (UTC)": r["timestamp"], "File": r["filename"],
               "Prediction": r["prediction"], "Confidence %": round(r["confidence"], 2)}
             for r in rows],
            use_container_width=True, hide_index=True)
        col_a, col_b = st.columns(2)
        with col_a:
            st.download_button("⬇️ Export CSV", export_csv_bytes(),
                               file_name="analysis_history.csv", mime="text/csv")
        with col_b:
            if st.checkbox("Confirm clear history"):
                if st.button("🗑️ Clear history", type="primary"):
                    deleted = clear_analyses()
                    st.success(f"Deleted {deleted} record(s).")
                    st.rerun()
    st.stop()

# ================= HERO =================

if BANNER.is_file():
    banner_b64 = base64.b64encode(BANNER.read_bytes()).decode()
    st.markdown(f"""
<div class="hero"><img src="data:image/jpeg;base64,{banner_b64}" alt="Chest X-ray AI banner"/>
  <div class="hero-overlay">
    <h1>Chest X-ray AI Analysis</h1>
    <p>EfficientNet-B0 classification with Grad-CAM visual explanations</p>
  </div>
</div>""", unsafe_allow_html=True)
else:
    st.title("🩻 Chest X-ray AI Analysis")

st.warning("⚠️ Research and educational use only — not a medical diagnostic tool. "
           "Predictions and heatmaps must not guide treatment. Consult a qualified doctor.", icon="⚠️")

# ================= INPUT SELECTION =================

uploaded_file = st.file_uploader(
    "Upload a chest X-ray image",
    type=["png", "jpg", "jpeg"],
    help="PNG/JPG/JPEG, max 16 MB. The image is processed locally in this app.",
)

sample_path = st.session_state.get("sample_path")
if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    source_name = uploaded_file.name
    st.session_state.pop("sample_path", None)
elif sample_path and Path(sample_path).is_file():
    image_bytes = Path(sample_path).read_bytes()
    source_name = Path(sample_path).name
else:
    image_bytes = None

# ================= ANALYSIS =================

if image_bytes:
    if model_state != "ok":
        st.error("Model is not available. See the sidebar for details.")
        st.stop()

    original_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    digest = hashlib.sha256(image_bytes).hexdigest()[:12]

    with st.spinner("Analyzing image…"):
        result = analyze(image_bytes, MODEL_FILE.stat().st_mtime, MODEL_FILE.stat().st_size)

    class_names = result["class_names"]
    probs = np.array(result["probs"])
    pred = result["predicted_class"]
    pred_name = class_names[pred]
    pred_color = disease_info.get(pred_name, disease_info["Normal"])["color"]
    cam = result["cam"]
    info = disease_info.get(pred_name, disease_info["Normal"])

    # ---- KPI row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f'<div class="card"><div class="kpi-label">Prediction</div>'
                    f'<div class="kpi-value" style="color:{pred_color}">{pred_name}</div>'
                    f'<div class="kpi-sub">source: {source_name}</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="card"><div class="kpi-label">Confidence</div>'
                    f'<div class="kpi-value">{probs[pred] * 100:.1f}<span style="font-size:1rem;color:#8aa3bd">%</span></div>'
                    f'<div class="kpi-sub">softmax over {len(class_names)} classes</div></div>', unsafe_allow_html=True)
    with k3:
        runner_up = int(np.argsort(probs)[::-1][1])
        st.markdown(f'<div class="card"><div class="kpi-label">Runner-up</div>'
                    f'<div class="kpi-value" style="font-size:1.25rem;padding-top:.25rem">{class_names[runner_up]}</div>'
                    f'<div class="kpi-sub">{probs[runner_up] * 100:.1f}% probability</div></div>', unsafe_allow_html=True)
    with k4:
        st.markdown(f'<div class="card"><div class="kpi-label">Inference time</div>'
                    f'<div class="kpi-value">{result["elapsed"]:.2f}<span style="font-size:1rem;color:#8aa3bd">s</span></div>'
                    f'<div class="kpi-sub">single pass · {device}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">1 · Input &amp; preprocessing</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.image(original_image, caption=f"Original — {original_image.size[0]}×{original_image.size[1]} px · RGB", use_container_width=True)
    with c2:
        st.image(result["preprocessed"], caption=f"Preprocessed — {IMAGE_SIZE}×{IMAGE_SIZE}, ImageNet-normalized (denormalized for display)", use_container_width=True)

    # ---- Probability bars
    st.markdown('<div class="section-title">2 · Class probabilities</div>', unsafe_allow_html=True)
    order = np.argsort(probs)[::-1]
    bar_colors = {name: disease_info.get(name, {}).get("color", "#2dd4bf") for name in class_names}
    bars_html = []
    for idx in order:
        name = class_names[idx]
        pct = probs[idx] * 100
        color = bar_colors[name]
        bars_html.append(
            f'<div class="prob-row"><div class="prob-name">{name}</div>'
            f'<div class="prob-track"><div class="prob-fill" style="width:{pct:.2f}%;background:linear-gradient(90deg,{color}55,{color});"></div></div>'
            f'<div class="prob-pct">{pct:.2f}%</div></div>')
    st.markdown(f'<div class="card">{"".join(bars_html)}</div>', unsafe_allow_html=True)

    # ---- Grad-CAM
    st.markdown('<div class="section-title">3 · Explainability — Grad-CAM</div>', unsafe_allow_html=True)
    sha_full = hashlib.sha256(image_bytes).hexdigest()
    if st.session_state.get("saved_digest") != sha_full:
        try:
            save_analysis(
                filename=source_name, sha256=sha_full,
                prediction=pred_name, confidence=float(probs[pred] * 100),
                probabilities={n: float(p * 100) for n, p in zip(class_names, probs)},
                elapsed_sec=result["elapsed"], device=str(device))
            st.session_state["saved_digest"] = sha_full
        except Exception as exc:
            st.caption(f"⚠️ Could not persist analysis to history: {exc}")

    original_array = np.asarray(original_image.resize((IMAGE_SIZE, IMAGE_SIZE)))
    overlay = overlay_heatmap(original_image, cam, alpha=0.4)

    tab_overlay, tab_side, tab_cam = st.tabs(["Overlay", "Side-by-side", "Raw heatmap"])
    with tab_overlay:
        st.image(overlay, caption=f"Grad-CAM overlay for class ‘{pred_name}’ (α=0.4)", use_container_width=True)
    with tab_side:
        col_a, col_b, col_c = st.columns(3)
        with col_a: st.image(original_array, caption="Original", use_container_width=True)
        with col_b: st.image(cam, caption="Heatmap", clamp=True, use_container_width=True)
        with col_c: st.image(overlay, caption="Overlay", use_container_width=True)
    with tab_cam:
        st.image(cam, caption="Grad-CAM activation map (0–1, jet colormap applied in other tabs)", clamp=True, use_container_width=True)

    buf = io.BytesIO()
    plt.imsave(buf, overlay)
    st.download_button("⬇️ Download Grad-CAM overlay (PNG)", buf.getvalue(),
                       file_name=f"gradcam_{digest}.png", mime="image/png")

    st.info("Grad-CAM highlights regions that influenced the prediction. "
            "It is not a measure of disease severity or of the percentage of lung affected.")

    # ---- Disease info
    st.markdown('<div class="section-title">4 · About this finding</div>', unsafe_allow_html=True)
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown(f'<div class="card"><div class="kpi-label">Overview</div><p style="color:#cbd5e1">{info["description"]}</p></div>', unsafe_allow_html=True)
    with col_b:
        bullets = "".join(f"<li>{s}</li>" for s in info["symptoms"])
        st.markdown(f'<div class="card"><div class="kpi-label">Possible symptoms</div><ul style="color:#cbd5e1">{bullets}</ul></div>', unsafe_allow_html=True)
    with col_c:
        bullets = "".join(f"<li>{s}</li>" for s in info["precautions"])
        st.markdown(f'<div class="card"><div class="kpi-label">Precautions</div><ul style="color:#cbd5e1">{bullets}</ul></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="card" style="margin-top:.6rem"><span class="kpi-label">Medical context</span><p style="color:#cbd5e1;margin:.35rem 0 0">{info["medical_info"]}</p></div>', unsafe_allow_html=True)

    # ---- Report download
    report = f"""Chest X-ray AI Analysis — report
==================================
Image            : {source_name} (sha256 {digest})
Prediction       : {pred_name}
Confidence       : {probs[pred] * 100:.2f}%
Runner-up        : {class_names[runner_up]} ({probs[runner_up] * 100:.2f}%)

Class probabilities
{chr(10).join(f"  {n}: {p * 100:.2f}%" for n, p in zip(class_names, probs))}

Device           : {device}
Inference time   : {result['elapsed']:.2f}s
Model            : EfficientNet-B0 (checkpoint: models/efficientnet_b0_best.pth)

DISCLAIMER: Research/educational use only. Not a diagnostic tool.
Consult a qualified healthcare professional.
"""
    st.download_button("⬇️ Download analysis report (TXT)", report.encode(),
                       file_name=f"report_{digest}.txt", mime="text/plain")

    pdf_bytes = create_pdf_report(
        {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
         "filename": source_name,
         "digest": hashlib.sha256(image_bytes).hexdigest(),
         "prediction": pred_name,
         "confidence": float(probs[pred] * 100),
         "probabilities": list(zip(class_names, probs)),
         "elapsed": result["elapsed"],
         "device": str(device)},
        cam, original_image, info)
    st.download_button("🧾 Download PDF report", pdf_bytes,
                       file_name=f"report_{digest}.pdf", mime="application/pdf")

    # ---- Severity + disclaimer
    with st.expander("Why is severity not shown?"):
        st.write("A 3-class classifier cannot grade disease severity, and the Grad-CAM "
                 "heatmap is not an area-of-involvement measurement. Confidence reflects the "
                 "model’s class separation, not clinical certainty.")
    st.warning("This application is a student research project. It cannot confirm or exclude "
               "pneumonia, tuberculosis, or other lung diseases. Please consult a qualified "
               "healthcare professional for diagnosis and treatment.")
else:
    st.markdown("""
<div class="card" style="text-align:center;padding:2.4rem 1.5rem">
  <div style="font-size:3.2rem">🩻</div>
  <h3 style="margin:.4rem 0 .2rem;color:#f0fdfa">Upload a chest X-ray to begin</h3>
  <p style="color:#8aa3bd;max-width:46ch;margin:0.2rem auto 0">Drag &amp; drop a PNG/JPG above — or pick one of the synthetic samples in the sidebar — and the app will run the EfficientNet-B0 model with a Grad-CAM explanation.</p>
</div>""", unsafe_allow_html=True)

st.markdown('<div style="text-align:center;color:#3f5875;font-size:.78rem;margin-top:2rem">'
            'Chest X-ray AI Analysis · research demo · not for clinical use</div>', unsafe_allow_html=True)
