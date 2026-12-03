
# CodeAlpha Task 2: Emotion Recognition from Speech

A Python deep-learning project that predicts an emotion label from speech audio.
It extracts MFCC features with Librosa and trains a Convolutional Neural Network (CNN)
using TensorFlow/Keras.

## Supported dataset filename formats

- **RAVDESS**: standard filenames such as `03-01-05-01-02-01-12.wav`
- **TESS**: filenames such as `OAF_back_angry.wav` or `YAF_angry.wav`
- **Berlin EMO-DB**: filenames such as `03a01Fa.wav`

Use one dataset at a time for the cleanest experiment. Keep original filenames.

## 1. Project structure

```text
CodeAlpha_Task2_Speech_Emotion_Recognition/
│
├── data/
│   └── raw/                 # Put extracted dataset audio files here
├── models/                  # Trained model and label list are saved here
├── outputs/                 # Evaluation reports are saved here
├── config.py
├── audio_utils.py
├── dataset.py
├── model.py
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

## 2. Open in VS Code

1. Extract the project ZIP.
2. Open VS Code.
3. Select **File -> Open Folder** and choose this project folder.
4. Open Terminal -> New Terminal.

## 3. Create a virtual environment (Windows PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt and run:

```bat
.venv\Scripts\activate.bat
```

## 4. Install libraries

Use a supported Python version for the TensorFlow release you install. Python 3.10 or 3.11 is a practical choice for this project.

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If TensorFlow installation fails, check the TensorFlow installation page for the supported Python version and operating system.

## 5. Add your dataset

Download and extract one of the datasets:

- RAVDESS (speech audio)
- TESS
- Berlin EMO-DB

Copy the extracted audio folders/files into `data/raw/`. For example:

```text
data/
└── raw/
    ├── Actor_01/
    │   ├── 03-01-01-01-01-01-01.wav
    │   └── ...
    ├── Actor_02/
    └── ...
```

Do not rename the original audio files. The program reads emotion labels from the filenames (and, where applicable, parent folder names).

## 6. Train the model

From the project root folder, run:

```powershell
python train.py
```

The program will:
1. Find labelled audio files.
2. Load and standardize the audio.
3. Extract 40 MFCC coefficients.
4. Train a CNN.
5. Evaluate the model on a held-out test set.
6. Save the trained model and evaluation reports.

Outputs:
- `models/speech_emotion_cnn.keras`
- `models/labels.json`
- `outputs/classification_report.json`
- `outputs/confusion_matrix.csv`
- `outputs/training_history.json`

## 7. Predict emotion from a new audio file

After training, run:

```powershell
python predict.py "C:\path\to\your\speech.wav"
```

Use a short speech recording with a clear voice. The script prints the predicted class and class probability scores.

## 8. Important notes

- This is an educational prototype, not a reliable way to determine a person's actual feelings.
- Model accuracy depends on dataset quality, class balance, speaker variation, and recording conditions.
- The displayed probabilities are model scores, not proof of a person's emotion.
- The project does not include a dataset or a pretrained model. You must add the dataset and run training on your computer.
- Do not mix datasets with different label conventions without checking the labels and class balance.

## Troubleshooting

**No labelled audio files found:** Confirm that the extracted audio files are inside `data/raw/` and that original filenames are preserved.

**Model file not found during prediction:** Run `python train.py` successfully before running `predict.py`.

**Audio decoding error:** Try a WAV file and confirm that the audio file plays normally.

**TensorFlow install error:** Check your Python version and install instructions for your operating system on the official TensorFlow website.
