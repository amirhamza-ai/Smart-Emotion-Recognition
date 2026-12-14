import json
import numpy as np
import pandas as pd
import cv2
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import CLASSES, OUTPUT_DIR, MODEL_DIR
from src.predict import load_cnn, predict_pil, load_classical, predict_classical_bgr
from src.dip import detect_largest_face
from src.preprocessing.pipeline import preprocess_external_image, PREPROCESS_MODES

st.set_page_config(page_title="Smart Facial Expression Recognition", page_icon="🙂", layout="wide")
st.title(" Smart Facial Expression Recognition")
st.caption("Digital Image Processing • Pattern Recognition • Neural Networks")
st.info("This educational system classifies visible facial-expression patterns. It does not determine a person's actual internal emotional state.")

SUPPORTED_IMAGE_TYPES = ["jpg", "jpeg", "png", "webp"]
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_PIXELS = 20_000_000


def show_prediction_dip_stages(rgb, stages, box, mode):
    """Display the exact preprocessing stages used for the current prediction."""
    st.markdown("### Digital Image Processing — applied to this image")
    st.caption(f"These are the actual stages passed to the selected model ({mode}), not a separate demo image.")

    if box is not None:
        annotated = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
        x, y, w, h = map(int, box)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 220, 100), 3)
        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        st.image(annotated, caption="Face detection — Haar Cascade bounding box", use_container_width=True)

    items = [
        ("Grayscale", stages["gray"]),
        ("Face crop / ROI", stages["face_crop"]),
        ("Resize (48 × 48)", stages.get("resized", stages["face_crop"])),
    ]
    if mode == "gaussian_clahe" and "gaussian" in stages:
        items.append(("Gaussian Blur (3 × 3)", stages["gaussian"]))
    if mode in ("clahe", "gaussian_clahe"):
        items.append(("CLAHE enhancement", stages["enhanced"]))
    else:
        items.append(("Baseline (no enhancement)", stages["enhanced"]))

    if "model_input" in stages:
        model_input = np.clip((stages["model_input"] + 1.0) * 127.5, 0, 255).astype(np.uint8)
        items.append(("Final model input (48 × 48)", model_input))

    for start in range(0, len(items), 3):
        group = items[start:start + 3]
        cols = st.columns(len(group))
        for col, (caption, image) in zip(cols, group):
            with col:
                st.image(image, caption=caption, clamp=True, use_container_width=True)

    st.info("Processing sequence: RGB input → Grayscale → Face ROI (when detected) → 48×48 resize → selected enhancement → normalization to [-1, 1] → model.")


def load_uploaded_image(uploaded_file):
    if uploaded_file is None:
        raise ValueError("No image was uploaded.")

    if uploaded_file.size > MAX_FILE_SIZE:
        raise ValueError("Image size must not exceed 10 MB.")

    try:
        uploaded_file.seek(0)

        with Image.open(uploaded_file) as image:
            actual_format = image.format

            if actual_format not in ("JPEG", "PNG", "WEBP"):
                raise ValueError(
                    "Unsupported image format. "
                    "Use JPG, JPEG, PNG, or WEBP."
                )

            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions are too large.")

            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")
            image.load()

            return image.copy()

    except UnidentifiedImageError:
        raise ValueError("The uploaded file is not a valid image.")

    except OSError:
        raise ValueError("The image is damaged or cannot be opened.")


@st.cache_resource
def get_cnn(mode):
    return load_cnn(f"emotion_cnn_{mode}.pth")


@st.cache_resource
def get_classical(name, mode):
    return load_classical(name, mode)


def read_json(path):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def selected_mode(model_key, result_key):
    candidates = []

    for mode in PREPROCESS_MODES:
        result_path = OUTPUT_DIR / f"{result_key}_{mode}.json"
        d = read_json(result_path)

        if not d:
            continue

        if model_key == "CNN":
            if "best_validation_macro_f1" not in d:
                continue

            checkpoint = MODEL_DIR / f"emotion_cnn_{mode}.pth"

            if not checkpoint.exists():
                continue

            score = d["best_validation_macro_f1"]

        else:
            if model_key not in d:
                continue

            model_path = MODEL_DIR / f"{model_key}_{mode}.joblib"

            if not model_path.exists():
                continue

            score = d[model_key]["validation_macro_f1"]

        candidates.append((float(score), mode))

    if not candidates:
        return None

    return max(candidates, key=lambda item: item[0])[1]


modes = {
    "CNN": selected_mode("CNN", "cnn_results"),
    "SVM + HOG": selected_mode("svm_hog", "classical_validation_results"),
    "KNN + HOG": selected_mode("knn_hog", "classical_validation_results"),
}

st.sidebar.header("Prediction settings")
model_choice = st.sidebar.selectbox("Choose model", list(modes.keys()))
mode = modes[model_choice]
if mode is None:
    st.sidebar.warning("No validation-selected model is available yet. Train the required model first.")
else:
    st.sidebar.caption(f"Selected preprocessing: {mode}")

tab1, tab2, tab3 = st.tabs(["Image prediction", "DIP pipeline", "Model comparison"])

with tab1:
    st.subheader("Predict visible facial expression")
    uploaded = st.file_uploader(
        "Upload an image",
        type=SUPPORTED_IMAGE_TYPES,
        help="Supported formats: JPG, JPEG, PNG, WEBP. Maximum size: 10 MB."
    )
    camera = st.camera_input("Or take a photo")
    source = uploaded if uploaded is not None else camera
    if source is not None:
        try:
            pil = load_uploaded_image(source)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

        arr = np.asarray(pil)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        left, right = st.columns([1, 1])
        with left:
            st.image(pil, caption="Input image", use_container_width=True)
        with right:
            if mode is None:
                st.error("No trained model/validation result found for this model.")
            else:
                try:
                    if model_choice == "CNN":
                        model, device = get_cnn(mode)
                        label, score, scores, stages, box = predict_pil(pil, model, device)
                        st.metric("Predicted expression", label.upper())
                        st.metric("CNN output score", f"{score * 100:.1f}%")
                        st.caption("Softmax score is a model output, not a calibrated probability.")
                        st.bar_chart(pd.DataFrame({"Expression": CLASSES, "Score": scores}).set_index("Expression"))
                    else:
                        model_key = "svm_hog" if model_choice.startswith("SVM") else "knn_hog"
                        bundle = get_classical(model_key, mode)
                        label, stages, box, raw_scores = predict_classical_bgr(bgr, bundle)
                        st.metric("Predicted expression", label.upper())
                        st.caption("Classical model output; no calibrated confidence is reported.")
                        if raw_scores is not None and len(raw_scores) == len(CLASSES):
                            st.bar_chart(pd.DataFrame({"Expression": CLASSES, "Raw model score": raw_scores}).set_index("Expression"))
                    if box is None:
                        st.warning("No face was detected. The full image was processed; use a close, front-facing face image.")
                    else:
                        st.success("A face was localized using Haar Cascade.")

                    # Show the real preprocessing output for the same uploaded/captured image.
                    show_prediction_dip_stages(arr, stages, box, mode)
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

with tab2:
    st.subheader("Digital Image Processing Stages")
    st.caption("Inspect step-by-step face detection, grayscale conversion, Gaussian filtering, and contrast enhancement.")

    col_up, col_mode = st.columns([1.4, 1])
    with col_up:
        dip_file = st.file_uploader(
            "Choose an image for DIP visualization",
            type=SUPPORTED_IMAGE_TYPES,
            key="dip_upload",
            help="Supported formats: JPG, JPEG, PNG, WEBP. Maximum size: 10 MB."
        )
    with col_mode:
        dip_mode = st.selectbox("Preprocessing mode", PREPROCESS_MODES, index=PREPROCESS_MODES.index(mode) if mode else 0)

    if dip_file is not None:
        try:
            pil = load_uploaded_image(dip_file)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

        rgb = np.asarray(pil)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        try:
            box = detect_largest_face(bgr)
            stages = preprocess_external_image(bgr, box, 48, dip_mode)

            st.divider()
            if box is not None:
                x, y, w, h = map(int, box)
                preview = bgr.copy()
                cv2.rectangle(preview, (x, y), (x + w, y + h), (0, 220, 100), 3)
                det_col, summary_col = st.columns([1, 1.2])
                with det_col:
                    st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), caption="Detected face", use_container_width=True)
                with summary_col:
                    st.markdown("#### HAAR CASCADE ROI SUMMARY")
                    st.markdown(f"**Bounding Box:** x={x}, y={y}, width={w}px, height={h}px")
                    st.markdown(f"**Selected Pipeline:** `{dip_mode}`")
                    st.markdown("**Final Tensor Input:** `48 × 48` grayscale pixels, normalized to `[-1, 1]`.")
                    st.caption(f"Original image size: {rgb.shape[1]} × {rgb.shape[0]} px | Face ROI ratio: {(w * h) / max(rgb.shape[0] * rgb.shape[1], 1) * 100:.1f}%")
            else:
                st.warning("No face detected; DIP stages use the full image.")
                st.markdown("#### PIPELINE SUMMARY (FALLBACK FULL IMAGE)")
                st.markdown(f"**Selected Pipeline:** `{dip_mode}`")
                st.markdown("**Final Tensor Input:** `48 × 48` grayscale pixels, normalized to `[-1, 1]`.")

            st.markdown("#### Step-by-step DIP stages")
            cols = st.columns(5)
            cols[0].image(rgb, caption="1. Original", use_container_width=True)
            cols[1].image(stages["gray"], caption="2. Grayscale", clamp=True, use_container_width=True)
            cols[2].image(stages["face_crop"], caption="3. Face crop / ROI", clamp=True, use_container_width=True)
            cols[3].image(stages["gaussian"], caption="4. Gaussian stage", clamp=True, use_container_width=True)
            cols[4].image(stages["enhanced"], caption=f"5. Enhanced: {dip_mode}", clamp=True, use_container_width=True)

            if "resized" in stages or "model_input" in stages:
                extra_cols = st.columns(2)
                if "resized" in stages:
                    extra_cols[0].image(stages["resized"], caption="Resized ROI (48 × 48)", clamp=True, use_container_width=True)
                if "model_input" in stages:
                    vis_input = np.clip((stages["model_input"] + 1.0) * 127.5, 0, 255).astype(np.uint8)
                    extra_cols[1].image(vis_input, caption="Normalized Model Input (48 × 48)", clamp=True, use_container_width=True)

            st.info("Processing sequence: RGB input → Grayscale → Haar Cascade Face ROI (when detected) → Gaussian / Enhancement → 48×48 resolution → normalization to [-1, 1].")
            st.write("Model input: 48 × 48 grayscale pixels, normalized to [-1, 1].")
        except Exception as exc:
            st.error(f"DIP processing failed: {exc}")

with tab3:
    st.subheader("Validation and final test comparison")
    rows = []
    cnn_rows = []
    
    for prep in PREPROCESS_MODES:
        d = read_json(OUTPUT_DIR / f"cnn_results_{prep}.json")
        if d and "best_validation_macro_f1" in d:
            cnn_rows.append({"Model": "CNN", "Preprocessing": prep,
                             "Validation Accuracy": d.get("validation_accuracy_at_best_f1", np.nan),
                             "Validation Macro-F1": d["best_validation_macro_f1"]})
        c = read_json(OUTPUT_DIR / f"classical_validation_results_{prep}.json")
        if c:
            for key, name in (("svm_hog", "SVM + HOG"), ("knn_hog", "KNN + HOG")):
                if key in c:
                    rows.append({"Model": name, "Preprocessing": prep,
                                 "Validation Accuracy": c[key]["validation_accuracy"],
                                 "Validation Macro-F1": c[key]["validation_macro_f1"]})
    rows.extend(cnn_rows)
    if rows:
        val_df = pd.DataFrame(rows).sort_values("Validation Macro-F1", ascending=False)
        st.markdown("**Validation results — used for model selection**")
        st.dataframe(val_df, use_container_width=True)
        st.bar_chart(val_df.pivot(index="Model", columns="Preprocessing", values="Validation Macro-F1").fillna(0))
    else:
        st.warning("No validation result files found in outputs/.")

    final = read_json(OUTPUT_DIR / "final_metrics.json")
    st.markdown("**Held-out test results — final evaluation**")
    if final and "models" in final:
        test_rows = []
        for name, metric in final["models"].items():
            test_rows.append({"Model": name, "Preprocessing": metric["preprocess_mode"],
                              "Test Accuracy": metric["test_accuracy"],
                              "Test Macro-F1": metric["test_macro_f1"],
                              "Test images": metric["test_images"]})
        st.dataframe(pd.DataFrame(test_rows).sort_values("Test Macro-F1", ascending=False), use_container_width=True)
        st.caption("The test set is held out and must not be used to tune or select models.")
    else:
        st.info("Final test report is not available yet. Run: python -m src.evaluate")

    st.markdown("**Model checkpoint availability**")
    files = ["emotion_cnn_baseline.pth", "svm_hog_baseline.joblib", "knn_hog_clahe.joblib"]
    st.write({name: (MODEL_DIR / name).exists() for name in files})