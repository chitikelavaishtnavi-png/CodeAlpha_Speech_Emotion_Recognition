from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "speech_emotion_cnn.keras"
LABELS_PATH = MODEL_DIR / "labels.json"

OUTPUT_DIR = BASE_DIR / "outputs"

TEST_SIZE = 0.2
RANDOM_STATE = 42