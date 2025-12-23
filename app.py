import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa
import numpy as np
import tempfile
import matplotlib.pyplot as plt

# ---------------- Model ----------------
class HeartSoundCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(64 * 5 * 37, 128)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)

# ---------------- Audio ----------------
N_MFCC = 40
TARGET_SR = 2000
MAX_LEN = 300

def extract_mfcc(path):
    audio, _ = librosa.load(path, sr=TARGET_SR)
    audio = audio / (np.max(np.abs(audio)) + 1e-8)
    mfcc = librosa.feature.mfcc(y=audio, sr=TARGET_SR, n_mfcc=N_MFCC)
    if mfcc.shape[1] < MAX_LEN:
        mfcc = np.pad(mfcc, ((0,0),(0, MAX_LEN-mfcc.shape[1])))
    else:
        mfcc = mfcc[:, :MAX_LEN]
    return mfcc

# ---------------- Streamlit ----------------
st.set_page_config(page_title="Heart Sound AI Demo")

st.title("🫀 Heart Valve Disease Detection")
st.warning("⚠️ Demo only. Not a medical diagnostic tool.")

@st.cache_resource
def load_model():
    model = HeartSoundCNN()
    model.load_state_dict(torch.load("models/heart_sound_cnn.pt", map_location="cpu"))
    model.eval()
    return model

model = load_model()

uploaded = st.file_uploader("Upload heart sound (.wav)", type=["wav"])

if uploaded:
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded.read())
        path = tmp.name

    mfcc = extract_mfcc(path)
    X = torch.tensor(mfcc).unsqueeze(0).unsqueeze(0).float()

    with torch.no_grad():
        out = model(X)
        prob = torch.softmax(out, dim=1)[0]
        pred = prob.argmax().item()

    label = "Abnormal" if pred else "Normal"

    st.subheader("Result")
    st.write(f"Prediction: **{label}**")
    st.write(f"Confidence: **{prob[pred]*100:.2f}%**")

    fig, ax = plt.subplots()
    ax.imshow(mfcc, aspect="auto", origin="lower")
    st.pyplot(fig)
