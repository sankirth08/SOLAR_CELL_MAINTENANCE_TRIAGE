from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from src.solarguard.data import make_transform
from src.solarguard.gradcam import GradCAM
from src.solarguard.model import build_model, predict_tta
from src.solarguard.ranking import rank_cells


CHECKPOINT = ROOT / "models" / "solarguard_efficientnet_b0.pth"
METRICS_PATH = ROOT / "reports" / "metrics.json"
HISTORY_PATH = ROOT / "reports" / "inspection_history.csv"
DATASET_SUMMARY_PATH = ROOT / "reports" / "dataset_summary.json"
PAGES = [
    "Home",
    "Image Inspection",
    "Defect Analysis",
    "Grad-CAM Visualization",
    "Maintenance Triage",
    "Model Performance",
    "Inspection History",
]

st.set_page_config(
    page_title="SolarGuard-AI",
    page_icon="\u2600\ufe0f",
    layout="wide",
)
st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    .stApp { background: #0B1120; color: #F8FAFC; }
    [data-testid="stHeader"] { background: rgba(11,17,32,.96); }
    [data-testid="stSidebar"] { background: #080D18; border-right: 1px solid #263449; }
    [data-testid="stMetric"], [data-testid="stForm"],
    [data-testid="stFileUploader"] section {
        background: #151F32; border: 1px solid #263449;
        border-radius: 14px; padding: 1rem;
    }
    [data-testid="stMetricLabel"], [data-testid="stCaptionContainer"] { color: #94A3B8; }
    [data-testid="stMetricValue"] { color: #F8FAFC; }
    h1, h2, h3, p, label, [data-testid="stMarkdownContainer"] { color: #F8FAFC; }
    [data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid #263449; }
    [data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button {
        background: #22C55E; color: #08111D; border: 0; border-radius: 9px; font-weight: 700;
    }
    [data-testid="stButton"] button:hover, [data-testid="stFormSubmitButton"] button:hover {
        background: #38BDF8; color: #08111D;
    }
    input, textarea, [data-baseweb="select"] > div { background: #151F32 !important; color: #F8FAFC !important; border-color: #263449 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifact(checkpoint_path):
    if not Path(checkpoint_path).is_file():
        return None, None, None, "Trained model checkpoint is missing."
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )
        model = build_model(pretrained=False)
        model.load_state_dict(checkpoint["model_state"])
        model.to(device).eval()
        return model, device, int(checkpoint.get("image_size", 224)), None
    except (KeyError, OSError, RuntimeError, ValueError):
        return None, None, None, "The trained model checkpoint could not be loaded."


def _append_history(records):
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    if HISTORY_PATH.exists():
        frame.to_csv(HISTORY_PATH, mode="a", header=False, index=False)
    else:
        frame.to_csv(HISTORY_PATH, index=False)


def _load_json(path):
    if not path.is_file():
        return {}
    import json

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _show_record_table(records):
    frame = pd.DataFrame(records)
    columns = [
        column
        for column in (
            "rank",
            "cell_id",
            "defect_probability",
            "prediction_confidence",
            "uncertainty",
            "estimated_severity",
            "recommended_action",
            "selected_today",
        )
        if column in frame
    ]
    st.dataframe(
        frame[columns].style.format(
            {
                "defect_probability": "{:.3f}",
                "prediction_confidence": "{:.3f}",
                "uncertainty": "{:.3f}",
            },
            na_rep="-",
        ),
        use_container_width=True,
        hide_index=True,
    )


def _run_inspection(uploads, model, device, image_size, uncertainty_threshold, budget):
    transform = make_transform(image_size, train=False)
    records, image_data, tensors = [], {}, {}
    for index, uploaded in enumerate(uploads, start=1):
        try:
            raw_bytes = uploaded.getvalue()
            with Image.open(uploaded) as image:
                original = image.convert("L").copy()
        except (OSError, UnidentifiedImageError) as error:
            st.error(f"Could not read {uploaded.name}: {error}")
            continue

        tensor = transform(original).unsqueeze(0).to(device)
        mean_probability, tta_uncertainty = predict_tta(model, tensor)
        probability = float(mean_probability.item())
        uncertainty = float(tta_uncertainty.item())
        cell_id = uploaded.name
        if cell_id in image_data:
            cell_id = f"{uploaded.name} ({index})"
        record = {
            "inspection_time_utc": datetime.now(timezone.utc).isoformat(),
            "cell_id": cell_id,
            "defect_probability": probability,
            "uncertainty": uncertainty,
            "prediction_confidence": max(0.0, 1.0 - min(2.0 * uncertainty, 1.0)),
            "module_type": "not provided for uploaded images",
        }
        records.append(record)
        image_data[cell_id] = raw_bytes
        tensors[cell_id] = tensor.detach().cpu()

    if not records:
        return
    ranked = rank_cells(records, budget, uncertainty_threshold)
    ranked["inspection_time_utc"] = records[0]["inspection_time_utc"]
    stored = ranked.to_dict("records")
    _append_history(stored)
    st.session_state["current_inspections"] = stored
    st.session_state["inspection_images"] = image_data
    st.session_state["inspection_tensors"] = tensors


def _render_home(model, metrics, dataset_summary):
    st.title("SolarGuard-AI")
    st.subheader("Electroluminescence inspection and maintenance triage")
    st.caption(
        "Research decision-support prototype. Outputs require qualified human review; "
        "this is not certified defect diagnosis."
    )
    count = dataset_summary.get("valid_labeled_images", 0)
    columns = st.columns(4)
    columns[0].metric("Dataset images indexed", count or "Not inspected")
    columns[1].metric("Model", "Ready" if model is not None else "Not trained")
    columns[2].metric("Evaluated test samples", metrics.get("test_samples", "Not evaluated"))
    columns[3].metric(
        "Measured test F1",
        f"{metrics['f1']:.3f}" if isinstance(metrics.get("f1"), (int, float)) else "Not available",
    )
    st.markdown(
        """
        **What this system estimates**
        - A continuous ELPV defect-probability score (not a named defect type).
        - Test-time augmentation variability as an uncertainty/instability signal.
        - A transparent maintenance triage band and Grad-CAM visualization.

        **Important dataset facts:** ELPV contains mono/poly module-type labels and
        expert-assigned probability scores. It does not provide named defect categories,
        severity ground truth, or module IDs for a group-safe train/test split. Any
        severity shown here is a predicted heuristic, not an observed label.
        """
    )
    if model is None:
        st.warning(
            "No trained checkpoint is installed. Inspect the dataset, then train a model "
            "before using image prediction."
        )
        st.code(
            "python -m src.solarguard.cli inspect --data-root data/raw\n"
            "python -m src.solarguard.cli train --data-root data/raw --epochs 8"
        )
    if dataset_summary.get("defect_probability_counts"):
        st.markdown("#### Indexed ELPV annotation distribution")
        distribution = pd.Series(
            dataset_summary["defect_probability_counts"], name="Image count"
        )
        st.bar_chart(distribution)


def _render_inspection(model, device, image_size):
    st.title("Image Inspection")
    if model is None:
        st.warning("Train a model before submitting images for prediction.")
        return
    with st.form("inspection_form"):
        uploads = st.file_uploader(
            "Upload one or more electroluminescence cell images",
            type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
            accept_multiple_files=True,
        )
        left, right = st.columns(2)
        budget = left.number_input(
            "Daily inspection budget (cells)", min_value=1, max_value=10000, value=20
        )
        threshold = right.slider(
            "TTA uncertainty review threshold", 0.0, 0.5, 0.08, 0.01
        )
        submitted = st.form_submit_button("Inspect uploaded images")
    st.caption(
        "Confidence is shown as a heuristic stability proxy derived from TTA standard "
        "deviation; it is not calibrated confidence."
    )
    if submitted:
        if not uploads:
            st.error("Choose at least one image before starting an inspection.")
        else:
            _run_inspection(uploads, model, device, image_size, threshold, int(budget))

    records = st.session_state.get("current_inspections", [])
    if records:
        st.markdown("#### Latest inspection results")
        _show_record_table(records)
        st.download_button(
            "Download latest worklist (CSV)",
            pd.DataFrame(records).to_csv(index=False).encode("utf-8"),
            file_name="solarguard_inspection_worklist.csv",
            mime="text/csv",
        )


def _render_defect_analysis():
    st.title("Defect Analysis")
    records = st.session_state.get("current_inspections", [])
    if not records:
        st.info("Inspect images first to view their predictions here.")
        return
    st.warning(
        "The ELPV labels are soft defect-probability scores. The project does not "
        "classify named defect types; the categories below are triage bands."
    )
    selected = st.selectbox("Cell image", [row["cell_id"] for row in records], key="analysis_cell")
    row = next(item for item in records if item["cell_id"] == selected)
    a, b, c = st.columns(3)
    a.metric("Estimated defect probability", f"{row['defect_probability']:.3f}")
    b.metric("TTA uncertainty (standard deviation)", f"{row['uncertainty']:.3f}")
    c.metric("Heuristic stability proxy", f"{row['prediction_confidence']:.3f}")
    st.write(f"**Triage band:** {row['recommended_action']}")
    st.write(f"**Estimated severity:** {row['estimated_severity']} (heuristic; not a dataset label)")
    st.write(f"**Module type:** {row['module_type']}")
    st.progress(float(np.clip(row["defect_probability"], 0, 1)))


def _render_gradcam():
    st.title("Grad-CAM Visualization")
    model = st.session_state.get("loaded_model")
    records = st.session_state.get("current_inspections", [])
    images = st.session_state.get("inspection_images", {})
    tensors = st.session_state.get("inspection_tensors", {})
    if model is None:
        st.warning("A trained model is required to generate Grad-CAM.")
        return
    available = [record["cell_id"] for record in records if record["cell_id"] in images]
    if not available:
        st.info("Inspect an image first, then select it here.")
        return
    selected = st.selectbox("Cell image", available, key="gradcam_cell")
    with Image.open(BytesIO(images[selected])) as image:
        original = image.convert("L")
    a, b = st.columns(2)
    a.image(original, caption=f"{selected} | original EL image", use_container_width=True)
    cam = GradCAM(model)
    try:
        heatmap = cam(tensors[selected].to(next(model.parameters()).device))
    finally:
        cam.close()
    figure, axis = plt.subplots(figsize=(5, 5))
    axis.imshow(original, cmap="gray")
    axis.imshow(heatmap, cmap="jet", alpha=0.4)
    axis.axis("off")
    b.pyplot(figure)
    plt.close(figure)
    st.caption(
        "Grad-CAM highlights regions influencing the model score; it is not a verified "
        "defect segmentation mask."
    )


def _render_triage():
    st.title("Maintenance Triage")
    records = st.session_state.get("current_inspections", [])
    if not records:
        st.info("Inspect images first to create a maintenance worklist.")
        return
    budget = st.number_input(
        "Inspection budget", min_value=1, max_value=10000, value=min(20, len(records))
    )
    threshold = st.slider(
        "Manual-review uncertainty threshold", 0.0, 0.5, 0.08, 0.01, key="triage_threshold"
    )
    ranked = rank_cells(records, int(budget), threshold)
    columns = st.columns(5)
    for column, category in zip(
        columns,
        ["Critical", "High Priority", "Medium Priority", "Healthy", "Needs Manual Inspection"],
    ):
        column.metric(category, int((ranked["recommended_action"] == category).sum()))
    st.caption(
        "Severity bands are based on predicted defect probability and are heuristic. "
        "Uncertain results are routed to manual review; uncertainty never reduces the risk score."
    )
    _show_record_table(ranked.to_dict("records"))
    st.download_button(
        "Download triage worklist (CSV)",
        ranked.to_csv(index=False).encode("utf-8"),
        file_name="solarguard_triage_worklist.csv",
        mime="text/csv",
    )


def _render_performance(metrics):
    st.title("Model Performance")
    if not metrics:
        st.info("No measured evaluation report exists yet. Train or evaluate the model first.")
        return
    st.caption(
        "Metrics are calculated on the held-out image-level test split. Thresholded "
        "classification treats ELPV scores >= the configured threshold as defects."
    )
    columns = st.columns(5)
    for column, key, label in zip(
        columns,
        ["accuracy", "precision", "recall", "f1", "roc_auc"],
        ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
    ):
        value = metrics.get(key)
        column.metric(label, f"{value:.3f}" if isinstance(value, (float, int)) else "N/A")
    st.metric("Soft-label MAE", f"{metrics['mae']:.3f}" if "mae" in metrics else "N/A")
    st.write(f"Test images: {metrics.get('test_samples', metrics.get('n_samples', 'unknown'))}")
    st.write(f"Split note: {metrics.get('split_note', 'Not recorded')}")
    confusion_path = ROOT / "reports" / "confusion_matrix.png"
    roc_path = ROOT / "reports" / "roc_curve.png"
    if confusion_path.exists():
        st.image(str(confusion_path), caption="Measured test-set confusion matrix", width=560)
    if roc_path.exists():
        st.image(str(roc_path), caption="Measured test-set ROC curve", width=560)
    st.json(metrics)


def _render_history():
    st.title("Inspection History")
    if not HISTORY_PATH.exists():
        st.info("Inspection history is empty. Submitted inspections will be saved locally.")
        return
    history = pd.read_csv(HISTORY_PATH)
    if history.empty:
        st.info("Inspection history is empty.")
        return
    if "recommended_action" in history:
        categories = ["All"] + sorted(history["recommended_action"].dropna().unique().tolist())
        selected = st.selectbox("Filter by triage band", categories)
        if selected != "All":
            history = history[history["recommended_action"] == selected]
    st.dataframe(history, use_container_width=True, hide_index=True)
    st.download_button(
        "Download inspection history (CSV)",
        history.to_csv(index=False).encode("utf-8"),
        file_name="solarguard_inspection_history.csv",
        mime="text/csv",
    )


with st.spinner("Loading SolarGuard-AI model and reports..."):
    model, device, image_size, model_error = load_artifact(str(CHECKPOINT))
st.session_state["loaded_model"] = model
metrics = _load_json(METRICS_PATH)
dataset_summary = _load_json(DATASET_SUMMARY_PATH)
st.sidebar.markdown("## SolarGuard-AI")
st.sidebar.caption("Intelligent solar cell inspection")
st.sidebar.success("Model ready") if model is not None else st.sidebar.warning(model_error)
page = st.sidebar.radio("Dashboard", PAGES)
st.sidebar.caption("ELPV scores are probabilities, not defect-category labels.")

if page == "Home":
    _render_home(model, metrics, dataset_summary)
elif page == "Image Inspection":
    _render_inspection(model, device, image_size)
elif page == "Defect Analysis":
    _render_defect_analysis()
elif page == "Grad-CAM Visualization":
    _render_gradcam()
elif page == "Maintenance Triage":
    _render_triage()
elif page == "Model Performance":
    _render_performance(metrics)
elif page == "Inspection History":
    _render_history()


