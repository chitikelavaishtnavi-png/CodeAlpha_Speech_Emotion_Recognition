
from pathlib import Path

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}

RAVDESS_LABELS = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"
}
EMODB_LABELS = {
    "W": "angry", "L": "boredom", "E": "disgust", "A": "fearful",
    "F": "happy", "T": "sad", "N": "neutral"
}
KNOWN_LABELS = {
    "angry", "boredom", "calm", "disgust", "fearful",
    "happy", "neutral", "sad", "surprised"
}

def get_emotion_from_filename(path):
    """Identify labels from common RAVDESS, TESS and Berlin EMO-DB names."""
    name = path.stem
    parts = name.split("-")

    # RAVDESS: 03-01-05-01-02-01-12.wav (emotion is field 3)
    if len(parts) >= 3 and parts[2] in RAVDESS_LABELS:
        return RAVDESS_LABELS[parts[2]]

    # TESS: OAF_back_angry.wav or YAF_angry
    lower_parts = [p.lower() for p in name.replace(".", "_").split("_")]
    for part in reversed(lower_parts):
        if part in KNOWN_LABELS:
            return part

    # Berlin EMO-DB: 03a01Fa.wav (emotion letter is the second-last character)
    if len(name) >= 2 and name[-2].upper() in EMODB_LABELS:
        return EMODB_LABELS[name[-2].upper()]

    # Some datasets place the emotion in a parent folder.
    for parent in path.parents:
        if parent.name.lower() in KNOWN_LABELS:
            return parent.name.lower()

    return None

def collect_audio_files(data_dir):
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {data_dir}\n"
            "Put your extracted dataset inside data/raw/."
        )

    records = []
    for path in data_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            emotion = get_emotion_from_filename(path)
            if emotion:
                records.append((path, emotion))

    if not records:
        raise RuntimeError(
            "No labelled audio files were found. Check that data/raw contains "
            "RAVDESS, TESS or EMO-DB audio files with their original filenames."
        )
    return records
