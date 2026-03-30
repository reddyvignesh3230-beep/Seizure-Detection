import streamlit as st
import torch
import numpy as np
import mne
import tempfile
import os
from model import SeizureCNN

st.set_page_config(page_title="EEG Seizure Detector", page_icon="🧠")

st.title("🧠 Early Seizure Onset Detector")
st.markdown("Built using the CHB-MIT Scalp EEG Database — Children's Hospital Boston & MIT")
st.divider()

# Load model
@st.cache_resource
def load_model():
    model = SeizureCNN()
    model.load_state_dict(torch.load('seizure_model.pth', 
                          map_location=torch.device('cpu')))
    model.eval()
    return model

model = load_model()

st.subheader("Upload an EEG File")
uploaded = st.file_uploader("Upload a .edf EEG file", type=["edf"])

if uploaded:
    with st.spinner("Analyzing brainwave patterns..."):
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.edf') as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        # Load and process
        raw = mne.io.read_raw_edf(tmp_path, preload=True, verbose=False)
        raw.filter(0.5, 40.0, fir_window='hamming', verbose=False)
        data, times = raw[:]

        # Make windows
        sfreq = raw.info['sfreq']
        window_size = int(5 * sfreq)
        stride = int(1 * sfreq)
        windows = []
        for start in range(0, data.shape[1] - window_size, stride):
            windows.append(data[:, start:start + window_size])
        windows = np.array(windows)

        # Run predictions
        X = torch.FloatTensor(windows)
        with torch.no_grad():
            probs = model(X).squeeze().numpy()

        seizure_windows = (probs > 0.5).sum()
        total_windows = len(probs)
        max_prob = probs.max()

        os.unlink(tmp_path)

    st.divider()
    st.subheader("Results")

    col1, col2, col3 = st.columns(3)
    col1.metric("Risk Score", f"{max_prob:.1%}")
    col2.metric("Seizure Windows", f"{seizure_windows}")
    col3.metric("Total Windows", f"{total_windows}")

    if seizure_windows > 0:
        st.error("⚠️ Potential seizure activity detected!")
    else:
        st.success("✅ No seizure activity detected")

    st.divider()
    st.caption("⚕️ This tool is a research prototype only. Always consult a neurologist.")