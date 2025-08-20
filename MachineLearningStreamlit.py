import streamlit as st
import cv2
from ultralytics import YOLO
from gtts import gTTS
import numpy as np
import tempfile
import time

# Konfigurasi halaman
st.set_page_config(page_title="Deteksi Objek Real-Time", layout="centered")

st.title("📷 Deteksi Objek Real-Time dengan YOLOv8")
run = st.checkbox('Nyalakan Kamera')
model = YOLO("yolov8n.pt")

FRAME_WINDOW = st.image([])
audio_placeholder = st.empty()

# Simpan waktu dan deteksi terakhir
last_spoken = ""
last_time_spoken = 0

# Fungsi untuk menghasilkan audio deteksi
def generate_audio(text):
    tts = gTTS(text=f"Terdeteksi {text}", lang='id')
    temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tts.save(temp_audio.name)
    return temp_audio.name

if run:
    cap = cv2.VideoCapture(0)

    while run:
        ret, frame = cap.read()
        if not ret:
            st.warning("Tidak dapat mengakses kamera.")
            break

        results = model(frame)[0]
        annotated_frame = results.plot()

        names = results.names
        classes = results.boxes.cls.cpu().numpy().astype(int)
        detected = sorted(set([names[c] for c in classes]))
        spoken_text = ', '.join(detected)

        current_time = time.time()

        # Jika ada deteksi baru atau sudah lebih dari 10 detik
        if spoken_text and (spoken_text != last_spoken or current_time - last_time_spoken > 10):
            last_spoken = spoken_text
            last_time_spoken = current_time

            audio_file = generate_audio(spoken_text)
            audio_placeholder.audio(audio_file)

        # Tampilkan frame ke Streamlit
        annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        FRAME_WINDOW.image(annotated_frame)

    cap.release()
else:
    st.w
