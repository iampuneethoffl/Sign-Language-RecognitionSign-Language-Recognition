
import streamlit as st
import cv2
import numpy as np
import json
import mediapipe as mp
import tensorflow as tf
import tempfile
import os

st.set_page_config(
    page_title="Indian Sign Language Recognition",
    page_icon="🤟",
    layout="centered"
)

st.title("🤟 Indian Sign Language Recognition")
st.write("Upload a sign language video to predict its meaning.")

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

uploaded = st.file_uploader(
    "Choose an ISL video",
    type=["mp4", "avi", "mov"]
)

if uploaded:
    st.video(uploaded)

    if st.button("Predict Sign", type="primary"):
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=".mp4"
        ) as temp:
            temp.write(uploaded.getbuffer())
            video_path = temp.name

        try:
            with st.spinner("Recognizing sign..."):
                result = predict(video_path)

            best = max(result, key=result.get)

            st.success("Predicted Sign: " + best.upper())
            st.write("Confidence scores")
            st.bar_chart(result)

        except Exception as e:
            st.error(str(e))

        finally:
            os.remove(video_path)
