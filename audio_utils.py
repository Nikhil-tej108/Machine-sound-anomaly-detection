import numpy as np
import librosa


# Core audio feature pipeline — fast + robust for hackathons
# Produces a compact feature vector per clip


def extract_features(y: np.ndarray, sr: int) -> np.ndarray:
    """Extract a stable set of features from raw audio.
    Returns a 1D feature vector.
    """
    # Ensure mono
    if y.ndim > 1:
        y = librosa.to_mono(y)


    # Trim silence
    y, _ = librosa.effects.trim(y, top_db=30)


    # MFCCs
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_mean = mfcc.mean(axis=1)
    mfcc_std = mfcc.std(axis=1)


    # Spectral features
    spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr).mean()
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr).mean()
    zcr = librosa.feature.zero_crossing_rate(y).mean()


    # Chroma for tonal changes (useful for motors)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr).mean(axis=1)


    # Aggregate
    features = np.hstack([
        mfcc_mean, mfcc_std,
        [spec_cent, spec_bw, rolloff, zcr],
        chroma
    ])
    # Replace NaNs
    features = np.nan_to_num(features)
    return features.astype(np.float32)