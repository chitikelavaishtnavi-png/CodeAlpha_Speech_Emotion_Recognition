import numpy as np
import librosa


def extract_mfcc(audio_file, n_mfcc=40, max_len=174):
    """
    Extract MFCC features from an audio file.
    Used by train.py and predict.py.
    """

    # Load audio file
    audio, sample_rate = librosa.load(
        audio_file,
        sr=22050,
        mono=True
    )

    # Extract MFCC features
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=n_mfcc
    )

    # Convert to fixed length
    if mfcc.shape[1] < max_len:
        pad_width = max_len - mfcc.shape[1]
        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, pad_width)),
            mode="constant"
        )
    else:
        mfcc = mfcc[:, :max_len]

    return mfcc.astype(np.float32)