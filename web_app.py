import streamlit as st
import tempfile
import os
import io
from contextlib import redirect_stdout

from predict import predict_emotion

# Website title
st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎤",
    layout="centered"
)

st.title("🎤 Speech Emotion Recognition")
st.write("Upload your audio file and detect the emotion.")

# Audio upload
audio_file = st.file_uploader(
    "Choose an audio file",
    type=["wav", "mp3", "ogg"]
)

if audio_file is not None:

    st.audio(audio_file)

    if st.button("Predict Emotion"):

        temp_path = None

        try:
            # Save uploaded audio temporarily
            suffix = os.path.splitext(audio_file.name)[1]

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_audio:

                temp_audio.write(audio_file.getvalue())
                temp_path = temp_audio.name

            # Capture output from predict.py
            output = io.StringIO()

            with st.spinner("Predicting emotion..."):
                with redirect_stdout(output):
                    result = predict_emotion(temp_path)

            st.success("Prediction completed!")

            # Display returned result if available
            if result is not None:
                st.subheader("Predicted Emotion")
                st.write(str(result))

            # Display printed prediction
            printed_result = output.getvalue()

            if printed_result.strip():
                st.subheader("Prediction Details")
                st.text(printed_result)

        except Exception as e:
            st.error("Prediction failed.")
            st.exception(e)

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)