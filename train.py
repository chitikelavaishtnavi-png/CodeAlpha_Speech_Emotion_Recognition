
import json
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from audio_utils import extract_mfcc
from dataset import collect_audio_files
from model import build_model
from config import DATA_DIR, MODEL_DIR, OUTPUT_DIR, MODEL_PATH, LABELS_PATH
from config import TEST_SIZE, RANDOM_STATE, EPOCHS, BATCH_SIZE

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = collect_audio_files(DATA_DIR)
    print(f"Found {len(records)} labelled audio files.")

    features, labels = [], []
    for index, (audio_path, emotion) in enumerate(records, start=1):
        try:
            features.append(extract_mfcc(audio_path))
            labels.append(emotion)
        except Exception as error:
            print(f"Skipping {audio_path.name}: {error}")
        if index % 100 == 0:
            print(f"Processed {index}/{len(records)} files...")

    if len(features) < 10:
        raise RuntimeError("Not enough usable audio files. Please check your dataset.")

    X = np.asarray(features, dtype=np.float32)[..., np.newaxis]
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)

    # Stratification keeps class proportions similar in train and test sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print("Classes:", list(encoder.classes_))
    print("Training samples:", len(X_train), "| Testing samples:", len(X_test))

    model = build_model(X_train.shape[1:], len(encoder.classes_))
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=7, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(MODEL_PATH), monitor="val_accuracy", save_best_only=True
        )
    ]

    history = model.fit(
        X_train, y_train,
        validation_split=0.15,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    predictions = np.argmax(model.predict(X_test, verbose=0), axis=1)

    print(f"\nTest accuracy: {accuracy:.4f}")
    print("\nClassification report:")
    print(classification_report(
        y_test, predictions, labels=np.arange(len(encoder.classes_)),
        target_names=encoder.classes_, zero_division=0
    ))

    report = classification_report(
        y_test, predictions, labels=np.arange(len(encoder.classes_)),
        target_names=encoder.classes_, zero_division=0, output_dict=True
    )
    with open(OUTPUT_DIR / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    matrix = confusion_matrix(y_test, predictions, labels=np.arange(len(encoder.classes_)))
    np.savetxt(OUTPUT_DIR / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")

    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(encoder.classes_.tolist(), f, indent=4)

    # Save training history for later plotting if needed.
    with open(OUTPUT_DIR / "training_history.json", "w", encoding="utf-8") as f:
        json.dump({k: [float(v) for v in values] for k, values in history.history.items()}, f, indent=4)

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Class labels saved to: {LABELS_PATH}")
    print(f"Reports saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
