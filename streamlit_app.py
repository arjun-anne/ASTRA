from pathlib import Path
import tempfile

import streamlit as st
from streamlit.components.v1 import declare_component

from model import Predictor, decide, STARTER, display_word, required_score
from vision import extract_clip, extract_webcam

st.set_page_config(page_title="ASL word recognizer", page_icon="👋", layout="wide")


@st.cache_resource
def load_predictor():
    return Predictor()


webcam = declare_component("sign_webcam", path=str(Path(__file__).parent / "webcam"))


def render_result(ranked, threshold, margin, capture_id, speak, quality):
    if not ranked:
        return
    threshold = required_score(threshold, quality)
    word = decide(ranked, threshold, margin)
    if word == "Not recognized":
        if ranked[0]["word"] not in STARTER:
            st.warning("The top prediction was outside the ten practice signs. Try again.")
        elif ranked[0].get("votes", 3) < 2:
            st.warning("Different parts of the capture suggested different signs. Perform the sign once after the cue.")
        elif ranked[0]["score"] < threshold:
            st.warning("Model score below threshold. Repeat the sign with your hands in view.")
        else:
            st.warning("Two signs scored too closely. Try signing once more.")
    else:
        st.success(f"Predicted English word: **{word}**")
        audio_path = Path(__file__).parent / "speech" / (ranked[0]["word"] + ".wav")
        autoplay = speak and st.session_state.get("spoken_capture") != capture_id
        if autoplay:
            st.session_state.spoken_capture = capture_id
        st.audio(audio_path.read_bytes(), format="audio/wav", autoplay=autoplay)
        st.caption("Press play to hear the word again or if automatic sound is blocked.")
    with st.expander("What did the model see?"):
        for item in ranked[:3]:
            st.write(f"{display_word(item['word'])} · {item['score']:.1%}")
    st.caption(f"Top score {ranked[0]['score']:.1%} · Required {threshold:.1%} · Frames tracked {quality:.0%}")


st.title("👋 ASL word recognizer")
with st.spinner("Loading pretrained model…"):
    try:
        predictor = load_predictor()
    except Exception as exc:
        st.error(f"Could not load pretrained model: {exc}")
        st.stop()

with st.sidebar:
    st.header("Recognition settings")
    speak = st.toggle("Read recognized signs aloud", value=True)
    threshold = st.slider("Minimum score with full tracking", 0.0, 1.0, 0.45, 0.05)
    margin = st.slider("Minimum gap between first and second choice", 0.0, 0.9, 0.15, 0.05)
    st.caption("Partial tracking raises the required score by up to 10 percentage points. Scores are uncalibrated.")
    with st.expander("10 practice signs", expanded=True):
        st.write(", ".join(map(display_word, STARTER)))
    st.markdown("[Pretrained model and source](https://huggingface.co/sign/kaggle-asl-signs-1st-place)")

mode = st.radio("Input", ["Webcam", "Upload video"], horizontal=True)
preview_col, result_col = st.columns([1.25, 1])
preview_col.subheader("Preview")
result_col.subheader("Recognition result")
if mode == "Webcam":
    with preview_col:
        clip = webcam(key="asl-camera", default=None)
        st.caption("Click Capture one sign, then sign after the countdown.")
        flip = st.checkbox("Flip camera pixels before recognition", value=False)
    with result_col:
        if clip:
            capture_id = clip["id"]
            if st.session_state.get("webcam_id") != capture_id:
                st.session_state.webcam_id = capture_id
                st.session_state.pop("webcam_result", None)
                st.session_state.pop("webcam_error", None)
                with st.spinner("Tracking hands and recognizing sign…"):
                    try:
                        sequence, preview, quality = extract_webcam(clip["frames"], flip)
                        st.session_state.webcam_result = (predictor.predict(sequence), preview, quality)
                    except Exception as exc:
                        st.session_state.webcam_error = str(exc)
            if "webcam_error" in st.session_state:
                st.warning(st.session_state.webcam_error)
            elif "webcam_result" in st.session_state:
                ranked, preview, quality = st.session_state.webcam_result
                render_result(ranked, threshold, margin, capture_id, speak, quality)
                with st.expander("View captured tracking frame"):
                    st.image(preview, channels="BGR")
        else:
            st.info("Capture a sign to see the English word here.")
else:
    with preview_col:
        image_slot = st.empty()
        st.write("Upload a clip of one sign. Pick the time where the sign begins; the model uses the next "
                 "2.4 seconds, sampling up to 30 frames.")
        upload = st.file_uploader("Video (up to 25 MB)", type=["mp4", "webm", "mov"])
        start = st.number_input("Sign start time in seconds", min_value=0.0, max_value=60.0,
                                value=0.0, step=0.1)
        flip_upload = st.checkbox("Flip uploaded video pixels", value=False)
    if preview_col.button("Recognize uploaded sign", type="primary", disabled=upload is None):
        st.session_state.pop("upload_result", None)
        if upload.size > 25 * 1024 * 1024:
            result_col.error("Choose a file smaller than 25 MB.")
        else:
            with st.spinner("Tracking hands and recognizing sign…"):
                try:
                    with tempfile.TemporaryDirectory() as folder:
                        path = Path(folder) / ("clip" + Path(upload.name).suffix.lower())
                        path.write_bytes(upload.getvalue())
                        sequence, preview, quality = extract_clip(path, start, flip_upload)
                        ranked = predictor.predict(sequence)
                        st.session_state.capture_id = st.session_state.get("capture_id", 0) + 1
                        st.session_state.upload_result = (ranked, preview, quality)
                except Exception as exc:
                    result_col.error(str(exc))
    if "upload_result" in st.session_state:
        ranked, preview, quality = st.session_state.upload_result
        with result_col:
            render_result(ranked, threshold, margin, st.session_state.get("capture_id", 0), speak, quality)
        image_slot.image(preview, channels="BGR", caption=f"Tracking preview ({quality:.0%} of frames tracked)")

    elif upload is None:
        result_col.info("Upload a clip to recognize a sign.")

with st.expander("Watch a sign demonstration"):
    example = st.selectbox("Sign to watch", STARTER, format_func=display_word)
    video_ids = {
        "hello": "FVjpLa8GqeM", "bye": "4e14uNAn2Ao", "yes": "0usayvOXzHo",
        "no": "QJXKaOSyl4o", "please": "rnb9FxPO7is", "thankyou": "2W0BDFUjsG0",
        "water": "-SdOfxGhb0A", "drink": "LqJM7wcUixQ", "hungry": "8ZOUoDZkAoQ",
        "food": "3DLEb7h23jU",
    }
    url = "https://www.youtube.com/watch?v=" + video_ids[example]
    start_time = 304 if example == "food" else 0
    source = "Learn How to Sign" if example == "food" else "Signs / ASL University"
    st.video(url, start_time=start_time, width=320)
    st.caption(f"{source} · [Watch {display_word(example)} on YouTube]({url}&t={start_time}s)")

st.caption("Model: Kaggle ASL Signs, 250 classes, revision d831c2f. "
           "No live accuracy claim has been independently verified. Uploaded clips are processed in "
           "temporary server files, removed after processing; no training data is collected.")
