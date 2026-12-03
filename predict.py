import argparse
import json
import numpy as np
from tensorflow.keras.models import load_model

from audio_utils import extract_mfcc
from config import MODEL_PATH, LABELS_PATH


def predict_emotion(audio_file):

    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run python train.py first."
        )

    # Load trained model
    model = load_model(MODEL_PATH)

    # Load emotion labels
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    # Read the exact input dimensions expected by the model
    expected_shape = model.input_shape

    n_mfcc = expected_shape[1]
    max_len = expected_shape[2]

    print("Model input shape:", expected_shape)

    # Extract audio features using the model's dimensions
    features = extract_mfcc(
        audio_file,
        n_mfcc=n_mfcc,
        max_len=max_len
    )

    # Add batch and channel dimensions
    features = features[np.newaxis, ..., np.newaxis]

    print("Prediction input shape:", features.shape)

    # Predict emotion
    probabilities = model.predict(features, verbose=0)[0]

    best_index = int(np.argmax(probabilities))

    print("\nPredicted Emotion:", labels[best_index].upper())

    print("\nEmotion Probabilities:")

    for label, probability in sorted(
        zip(labels, probabilities),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"{label:12s}: {probability * 100:.2f}%")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "audio_file",
        help="Path to audio file"
    )

    args = parser.parse_args()

    predict_emotion(args.audio_file)