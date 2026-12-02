"""Launch from the project root with python -m streamlit run demo/app.py."""
from pathlib import Path
import sys

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo.detection import UploadError, annotate, detect, load_artifacts, read_photo


NOTICE = ("Experimental model trained on a small set of Japanese road-surface photographs. "
          "It may miss or misclassify damage. Confidence calibration was fitted on Japanese "
          "data and may not remain reliable on unfamiliar images.")
EMPTY = "No detections above the operating threshold. The model may still miss damage."


@st.cache_resource(scope="session", show_spinner=False)
def session_model():
    return load_artifacts()


def main():
    st.set_page_config(page_title="RoadShift-Cal", page_icon=":material/add_road:", layout="centered")
    st.title("RoadShift-Cal")
    st.markdown("*Road Damage Detection & Confidence Reliability*")
    st.info(NOTICE, icon=":material/info:")
    st.caption("Illustrative research demo. This model has not been validated for road-safety assessment.")

    upload = st.file_uploader("Road photograph", type=["jpg", "jpeg", "png"], key="photo",
                              help="Up to 4000 pixels per side. Your photograph is processed locally in memory.")
    if upload is not None:
        try:
            photo = read_photo(upload.getvalue())
            with st.spinner("Checking the photograph…"):
                detector, fit = session_model()
                detections = detect(photo, detector, fit)
        except UploadError as exc:
            st.error(str(exc))
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            st.error(f"Detection is unavailable. Check the research artifacts and CUDA device 0. {exc}")
        else:
            original, annotated = st.columns(2)
            original.image(photo, caption="Original photograph", alt="Original uploaded road photograph",
                           width="stretch")
            annotated.image(annotate(photo, detections), caption="Predicted damage",
                            alt=f"Road photograph with {len(detections)} numbered damage boxes", width="stretch")
            if detections:
                count = len(detections)
                st.subheader(f"{count} retained detection{'s' if count != 1 else ''}")
                rows = [{"Box": i, "Damage class": d.label, "Raw YOLO": d.raw,
                         "Platt-calibrated": d.calibrated} for i, d in enumerate(detections, 1)]
                score = st.column_config.NumberColumn(format="%.4f")
                st.dataframe(rows, hide_index=True, column_config={"Raw YOLO": score, "Platt-calibrated": score},
                             alt="Numbered boxes with class names and both confidence scores")
                st.caption(f"Boxes meet a raw YOLO confidence cutoff of {fit['threshold']:.2f}. "
                           "Both scores range from 0 to 1.")
            else:
                st.info(EMPTY)
    with st.expander("How confidence is calculated"):
        st.write("YOLOv8n locates possible damage. A cutoff selected on Japanese validation images "
                 "determines which boxes appear. For each retained box, Platt scaling converts its raw "
                 "score into an estimate of how often a prediction like it matches labeled damage. "
                 "The calibration fit used a separate set of Japanese photographs.")


if __name__ == "__main__":
    main()
