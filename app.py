import streamlit as st
import numpy as np
import tensorflow as tf
import mne
import joblib
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Sleep Pattern Analysis",
    page_icon="🌙",
    layout="wide"
)

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("sleep_pattern_bilstm.keras")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

st.title("🌙 Sleep Pattern Analysis")
st.subheader("Sleep Stage Classification Using BiLSTM")

st.info(
    "This is an educational demonstration, not a medical diagnostic tool."
)

try:
    model, scaler = load_model()
    st.success("BiLSTM model loaded successfully!")
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload an EEG recording (.edf)",
    type=["edf"]
)

if uploaded_file is not None:

    with open("uploaded_recording.edf", "wb") as f:
        f.write(uploaded_file.getbuffer())

    try:
        raw = mne.io.read_raw_edf(
            "uploaded_recording.edf",
            preload=True,
            verbose=False
        )

        channel = "EEG Fpz-Cz"

        if channel not in raw.ch_names:
            st.error(f"Required EEG channel '{channel}' was not found.")
            st.write("Available channels:", raw.ch_names)
            st.stop()

        signal = raw.get_data(picks=[channel])[0]

        sampling_rate = raw.info["sfreq"]

        if sampling_rate != 100:
            st.error("This demo currently expects a 100 Hz EEG signal.")
            st.stop()

        epoch_size = 30 * 100

        signal = scaler.transform(
            signal.reshape(-1, 1)
        ).flatten()

        number_of_epochs = len(signal) // epoch_size

        if number_of_epochs == 0:
            st.error("Recording is too short for a 30-second epoch.")
            st.stop()

        signal = signal[:number_of_epochs * epoch_size]

        X = signal.reshape(number_of_epochs, 3000, 1)

        predictions = model.predict(X, verbose=0)

        predicted_classes = np.argmax(predictions, axis=1)

        labels = ["Wake", "N1", "N2", "N3", "REM"]

        results = [labels[i] for i in predicted_classes]

        st.success("Sleep stage prediction completed!")

        st.subheader("Prediction Results")

        import pandas as pd

        df = pd.DataFrame({
            "Epoch": np.arange(1, number_of_epochs + 1),
            "Predicted Sleep Stage": results
        })

        st.dataframe(df, use_container_width=True)

        st.subheader("Sleep Stage Distribution")

        counts = df["Predicted Sleep Stage"].value_counts()
        counts = counts.reindex(labels, fill_value=0)

        fig, ax = plt.subplots()
        counts.plot(kind="bar", ax=ax)
        ax.set_xlabel("Sleep Stage")
        ax.set_ylabel("Number of Epochs")
        ax.set_title("Predicted Sleep Stage Distribution")

        st.pyplot(fig)

    except Exception as e:
        st.error(f"Unable to process the EEG recording: {e}")