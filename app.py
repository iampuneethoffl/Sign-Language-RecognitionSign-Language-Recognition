import streamlit as st
import cv2
import numpy as np
import json
import mediapipe as mp
import tensorflow as tf
import tempfile
import os
import base64

st.set_page_config(
    page_title="Indian Sign Language Recognition",
    page_icon="🤟",
    layout="wide"
)

# -----------------------------------------------------------------------------
# VISUAL DESIGN ONLY — the trained model and prediction pipeline below remain
# unchanged from the currently deployed app.
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

    :root {
        --bg: #050719;
        --panel: rgba(14, 17, 58, 0.88);
        --panel-border: rgba(130, 80, 255, 0.72);
        --purple: #9d31ff;
        --blue: #17bfff;
        --text: #f7f5ff;
        --muted: #c3c4e7;
    }

    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: 'Inter', sans-serif;
    }
    [data-testid="stAppViewContainer"] {
        color: var(--text);
        background:
            radial-gradient(ellipse at 2% 6%, rgba(92, 26, 222, .32), transparent 28%),
            radial-gradient(ellipse at 94% 12%, rgba(0, 105, 255, .24), transparent 30%),
            radial-gradient(ellipse at 50% 58%, rgba(74, 20, 170, .13), transparent 45%),
            linear-gradient(135deg, #050615 0%, #080b2a 48%, #050615 100%);
    }
    [data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; }
    .block-container {
        max-width: 1580px;
        padding: 1.1rem 2.2rem 1.2rem 2.2rem;
    }
    p, label, span, div { color: inherit; }

    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 18px;
        padding: 10px 4px 18px 4px;
        margin-bottom: 20px;
        border-bottom: 1px solid rgba(117, 93, 255, .38);
        box-shadow: 0 12px 32px -26px #198cff;
    }
    .brand { display: flex; align-items: center; gap: 13px; min-width: 260px; }
    .brand-mark {
        width: 54px; height: 54px; border-radius: 17px;
        display: grid; place-items: center;
        font-size: 34px;
        color: #c45bff;
        background: linear-gradient(145deg, rgba(162, 48, 255, .22), rgba(0, 173, 255, .12));
        border: 1px solid rgba(173, 91, 255, .55);
        box-shadow: 0 0 24px rgba(146, 41, 255, .25);
    }
    .brand-name { font-size: 18px; line-height: 1.18; font-weight: 800; letter-spacing: -.45px; }
    .brand-name span { display: block; color: #b45cff; }
    .brand-tagline { color: #c7c9ed; font-size: 12px; line-height: 1.4; border-left: 1px solid rgba(155, 133, 255, .5); padding-left: 18px; }
    .nav { display: flex; align-items: center; gap: 22px; font-size: 13px; color: #e5e2ff; }
    .nav .active {
        padding: 10px 20px; border-radius: 24px;
        background: linear-gradient(100deg, #8a16ef, #245cff);
        box-shadow: 0 0 22px rgba(132, 42, 255, .55);
        font-weight: 700;
    }
    .nav a { color: #e5e2ff; text-decoration: none; }
    .nav a:hover { color: #6be5ff; }

    .hero {
        position: relative;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 24px;
        min-height: 220px;
        padding: 20px 4% 22px 4%;
        margin-bottom: 14px;
        overflow: hidden;
        border-radius: 24px;
        background: linear-gradient(100deg, rgba(8, 10, 42, .25), rgba(18, 13, 82, .22));
    }
    .hero::before {
        content: '';
        position: absolute; width: 380px; height: 220px; right: 14%; top: 10px;
        border: 2px solid rgba(0, 167, 255, .28); border-radius: 50%;
        transform: rotate(-18deg); filter: drop-shadow(0 0 13px #3c68ff);
    }
    .hero-copy { position: relative; z-index: 2; max-width: 670px; }
    .hero h1 {
        margin: 0 0 10px 0; font-size: clamp(32px, 4vw, 56px); line-height: 1.08;
        font-weight: 900; letter-spacing: -2px; color: #fff;
    }
    .hero h1 span {
        background: linear-gradient(90deg, #cb37ff 0%, #7956ff 50%, #17c9ff 100%);
        -webkit-background-clip: text; background-clip: text; color: transparent;
    }
    .hero p { color: #e0ddff; font-size: 16px; line-height: 1.6; margin: 0 0 15px 0; }
    .feature-pills { display: flex; flex-wrap: wrap; gap: 9px; }
    .feature-pill {
        border: 1px solid rgba(161, 78, 255, .7); border-radius: 25px;
        background: rgba(24, 17, 75, .82); padding: 7px 13px;
        color: #f4eaff; font-size: 11px; font-weight: 700;
        box-shadow: 0 0 15px rgba(128, 49, 255, .12);
    }
    .hero-art { position: relative; z-index: 1; width: 36%; min-width: 230px; height: 205px; display: grid; place-items: center; }
    .hero-art img {
        position: relative; z-index: 2; width: 100%; max-width: 430px; height: auto;
        object-fit: contain; filter: drop-shadow(0 0 17px rgba(44, 111, 255, .3));
    }
    .hero-art .motto {
        position: absolute; right: -5%; top: 25%; color: #d8cbff;
        font-size: 21px; font-weight: 700; font-style: italic; line-height: 1.28;
        text-shadow: 0 0 14px #9d4cff; transform: rotate(-7deg);
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(145deg, rgba(18, 21, 70, .94), rgba(8, 11, 42, .96));
        border: 1px solid var(--panel-border) !important;
        border-radius: 20px !important;
        box-shadow: 0 0 22px rgba(104, 37, 255, .18), inset 0 0 24px rgba(36, 105, 255, .06);
        padding: 18px 20px !important;
    }
    .panel-title {
        display: flex; align-items: center; gap: 12px;
        font-size: 19px; font-weight: 800; color: #fff;
        margin: 0 0 14px 0;
    }
    .panel-icon {
        width: 39px; height: 39px; display: grid; place-items: center;
        border-radius: 50%; font-size: 21px;
        background: linear-gradient(135deg, #a51cff, #315dff);
        box-shadow: 0 0 19px rgba(149, 37, 255, .5);
    }
    [data-testid="stFileUploader"] {
        background: rgba(9, 13, 54, .66);
        border: 1px dashed rgba(182, 155, 255, .9);
        border-radius: 16px; padding: 9px 12px;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: transparent !important; border: 0 !important;
    }
    [data-testid="stFileUploaderDropzoneInstructions"] { color: #e4ddff !important; }
    [data-testid="stFileUploaderDropzone"] button {
        border: 0 !important; border-radius: 22px !important;
        color: white !important; font-weight: 700 !important;
        background: linear-gradient(100deg, #a21aff, #087fff) !important;
    }
    [data-testid="stFileUploader"] section { color: #ddd8ff !important; }
    [data-testid="stVideo"] { border-radius: 13px; overflow: hidden; border: 1px solid rgba(119, 89, 255, .5); }
    div.stButton > button {
        border: 1px solid rgba(175, 100, 255, .9) !important;
        border-radius: 25px !important; min-height: 44px;
        color: white !important; font-weight: 800 !important;
        background: linear-gradient(100deg, #a313f4, #176eff) !important;
        box-shadow: 0 0 20px rgba(125, 49, 255, .34);
        transition: transform .18s ease, box-shadow .18s ease;
    }
    div.stButton > button:hover { transform: translateY(-1px); box-shadow: 0 0 26px rgba(45, 142, 255, .55); }
    div.stButton > button:disabled { opacity: .45; }
    .upload-note { color: #bfc4e9; font-size: 12px; text-align: center; margin: 8px 0 2px 0; }
    .result-placeholder {
        min-height: 178px; display: flex; flex-direction: column; align-items: center;
        justify-content: center; text-align: center;
        border: 1px solid rgba(117, 84, 255, .3); border-radius: 16px;
        background: radial-gradient(circle at 50% 40%, rgba(113, 31, 255, .18), rgba(9, 12, 49, .35));
        padding: 22px;
    }
    .result-placeholder .spark { font-size: 42px; filter: drop-shadow(0 0 12px #9b35ff); }
    .result-placeholder strong { font-size: 18px; margin: 7px 0; color: #fff; }
    .result-placeholder span { color: #bfc2e8; font-size: 13px; }
    .result-word {
        margin: 8px 0 12px 0; padding: 18px 12px; text-align: center;
        border: 1px solid #7f5cff; border-radius: 17px;
        background: linear-gradient(105deg, rgba(81, 0, 173, .92), rgba(13, 49, 155, .94));
        box-shadow: 0 0 25px rgba(139, 40, 255, .38), inset 0 0 22px rgba(47, 140, 255, .16);
    }
    .result-word .word { font-size: clamp(32px, 4vw, 54px); line-height: 1.05; font-weight: 900; letter-spacing: 1px; color: #fff; }
    .result-word .confidence { color: #ece8ff; font-size: 16px; font-weight: 700; margin-top: 7px; }
    .confidence-label { display: flex; justify-content: space-between; font-size: 13px; font-weight: 700; color: #eeeaff; margin: 8px 0 3px 0; }
    [data-testid="stProgress"] > div > div { background: linear-gradient(90deg, #851cff, #d12eff, #16c7ff) !important; }
    .section-heading { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin: 7px 0 12px 0; }
    .section-heading h3 { margin: 0; font-size: 18px; font-weight: 800; color: #fff; }
    .section-heading span { color: #cac7ee; font-size: 12px; }
    .word-card {
        text-align: center; border: 1px solid rgba(148, 77, 255, .7);
        border-radius: 13px; padding: 13px 5px 11px 5px;
        background: linear-gradient(145deg, rgba(44, 28, 99, .85), rgba(10, 17, 63, .95));
        box-shadow: inset 0 0 18px rgba(122, 56, 255, .1);
    }
    .word-card .symbol { font-size: 25px; margin-bottom: 5px; }
    .word-card .label { font-size: 13px; font-weight: 800; color: #fff; }
    .footer-line {
        text-align: center; color: #cfb8ff; font-size: 12px; font-weight: 600;
        margin: 23px 0 2px 0; padding: 15px 8px 5px 8px;
        border-top: 1px solid rgba(122, 84, 255, .45);
        text-shadow: 0 0 12px rgba(173, 68, 255, .45);
    }
    .stCaption, [data-testid="stCaptionContainer"] { color: #bdc1e8 !important; }

    @media (max-width: 850px) {
        .block-container { padding: .8rem 1rem 1rem 1rem; }
        .topbar { flex-wrap: wrap; }
        .brand-tagline, .nav { display: none; }
        .hero { padding: 18px 12px; min-height: 185px; }
        .hero-art { min-width: 105px; width: 28%; height: 150px; }
        .hero-art .motto { display: none; }
        .hero p { font-size: 13px; }
        .feature-pill { font-size: 10px; }
    }
    </style>
    """,
    unsafe_allow_html=True
)

with open("hero_hand.png", "rb") as hero_image_file:
    hero_hand_base64 = base64.b64encode(hero_image_file.read()).decode("utf-8")

st.markdown(
    f"""
    <div class="topbar">
      <div class="brand">
        <div class="brand-mark">🧠</div>
        <div class="brand-name">ISL Sign Language<span>Recognition</span></div>
      </div>
      <div class="brand-tagline">Bridging Communication<br>with AI <span style="color:#c34aff">♡</span></div>
      <div class="nav">
        <span class="active">⌂ &nbsp;Home</span>
        <a href="#about">ⓘ &nbsp;About</a>
        <a href="https://github.com/iampuneethoffl/Sign-Language-RecognitionSign-Language-Recognition" target="_blank">◉ &nbsp;GitHub</a>
      </div>
    </div>
    <div class="hero">
      <div class="hero-copy">
        <h1>Indian Sign Language<br><span>Recognition with AI</span></h1>
        <p>Upload a video and let AI understand the language<br>of hands. Making communication more inclusive! 💙</p>
        <div class="feature-pills">
          <span class="feature-pill">✦ &nbsp;AI-Powered</span>
          <span class="feature-pill">♧ &nbsp;7 Supported Words</span>
          <span class="feature-pill">♡ &nbsp;Built for Inclusion</span>
        </div>
      </div>
      <div class="hero-art">
        <img src="data:image/png;base64,{hero_hand_base64}" alt="Neon wireframe hand illustration">
        <div class="motto">Sign<br>Speak<br>Include</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True
)

MODEL_PATH = "best_model/isl_gru_model.keras"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)
model = load_model()

with open("best_model/labels.json") as f:
    labels = json.load(f)

@st.cache_resource
def load_detectors():
    base = mp.tasks.BaseOptions

    pose_options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=base(
            model_asset_path="pose_landmarker_lite.task"
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE
    )
    hand_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base(
            model_asset_path="hand_landmarker.task"
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3
    )

    return (
        mp.tasks.vision.PoseLandmarker.create_from_options(pose_options),
        mp.tasks.vision.HandLandmarker.create_from_options(hand_options)
    )
pose, hands = load_detectors()

def predict(video_path):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        cap.release()
        raise ValueError("Invalid video.")

    sequence = []

    for frame_no in np.linspace(0, total-1, 32, dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()

        if not ok:
            sequence.append(np.zeros(184))
            continue
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        pose_result = pose.detect(image)

        body = np.zeros(14)
        hand_features = np.zeros((2, 85))

        if pose_result.pose_landmarks:
            pts = np.array([
                [p.x*w, p.y*h]
                for p in pose_result.pose_landmarks[0]
            ])
            center = (pts[11] + pts[12]) / 2
            width = np.linalg.norm(pts[11]-pts[12]) + 1e-6

            body = (
                (pts[[0,11,12,13,14,15,16]]-center)/width
            ).ravel()

            hand_result = hands.detect(image)

            for hand in hand_result.hand_landmarks:
                xy = np.array([[p.x*w, p.y*h] for p in hand])
                distances = [
                    np.linalg.norm(xy[0]-pts[15]),
                    np.linalg.norm(xy[0]-pts[16])
                ]

                slot = int(np.argmin(distances))

                if distances[slot] < 0.6*width:
                    position = (xy-center)/width
                    shape = (
                        (xy-xy[0]) /
                        (np.linalg.norm(xy[9]-xy[0])+1e-6)
                    )
                    hand_features[slot] = np.concatenate([
                        position.ravel(),
                        shape.ravel(),
                        [1]
                    ])

        sequence.append(
            np.concatenate([body, hand_features.ravel()])
        )

    cap.release()

    X = np.array(sequence, dtype=np.float32).reshape(1,32,184)
    probabilities = model.predict(X, verbose=0)[0]
    return {
        labels[i]: float(probabilities[i])
        for i in range(len(labels))
    }

# -----------------------------------------------------------------------------
# MAIN INTERFACE — same uploader and prediction call, redesigned presentation.
# -----------------------------------------------------------------------------
left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    with st.container(border=True):
        st.markdown(
            '<div class="panel-title"><span class="panel-icon">▶</span>Upload Your Video</div>',
            unsafe_allow_html=True
        )
        uploaded = st.file_uploader(
            "Choose an ISL video",
            type=["mp4", "avi", "mov"],
            label_visibility="collapsed"
        )
        st.markdown(
            '<div class="upload-note">Supports MP4, MOV, AVI · Upload a clear video showing one sign</div>',
            unsafe_allow_html=True
        )
        if uploaded:
            st.video(uploaded)
        predict_clicked = st.button(
            "✦  Predict Sign",
            type="primary",
            use_container_width=True,
            disabled=uploaded is None
        )

result = None
if predict_clicked and uploaded:
    with tempfile.NamedTemporaryFile(
        delete=False, suffix=".mp4"
    ) as temp:
        temp.write(uploaded.getbuffer())
        video_path = temp.name
    try:
        with st.spinner("Recognizing sign..."):
            result = predict(video_path)
    except Exception as e:
        st.error(str(e))
    finally:
        os.remove(video_path)

with right_col:
    with st.container(border=True):
        st.markdown(
            '<div class="panel-title"><span style="font-size:27px">✧</span>Prediction Result</div>',
            unsafe_allow_html=True
        )
        if result:
            best = max(result, key=result.get)
            confidence = result[best]
            st.markdown(
                f'<div class="result-word"><div class="word">{best.upper()}</div>'
                f'<div class="confidence">Confidence: {confidence:.1%} &nbsp; ✓</div></div>',
                unsafe_allow_html=True
            )
            st.markdown(
                f'<div class="confidence-label"><span>Confidence</span><span>{confidence:.1%}</span></div>',
                unsafe_allow_html=True
            )
            st.progress(max(0.0, min(1.0, confidence)))
            st.caption("Model confidence scores")
            st.bar_chart(result)
        else:
            st.markdown(
                '<div class="result-placeholder"><div class="spark">✧</div>'
                '<strong>Waiting for your video</strong>'
                '<span>Upload an ISL video and select Predict Sign.<br>Your recognized word will appear here.</span></div>',
                unsafe_allow_html=True
            )

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    '<div class="section-heading"><h3>🏆 &nbsp;Supported ISL Words</h3>'
    '<span>These are the 7 classes available in this model</span></div>',
    unsafe_allow_html=True
)

word_items = [
    ("🍽️", "EAT"),
    ("➡️", "GO"),
    ("🤝", "HELP"),
    ("✋", "NO"),
    ("🙏", "PLEASE"),
    ("💧", "WATER"),
    ("👍", "YES"),
]
word_columns = st.columns(7, gap="small")
for column, (symbol, word) in zip(word_columns, word_items):
    with column:
        st.markdown(
            f'<div class="word-card"><div class="symbol">{symbol}</div>'
            f'<div class="label">{word}</div></div>',
            unsafe_allow_html=True
        )

st.markdown(
    '<div class="footer-line" id="about">✦ &nbsp; AI for a More Inclusive Tomorrow &nbsp; ♡ '
    '<br><span style="font-size:10px;color:#9ea5d9">Indian Sign Language Recognition · Video-based word prediction</span></div>',
    unsafe_allow_html=True
)
