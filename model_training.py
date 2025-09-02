import os
import glob
import numpy as np
import soundfile as sf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from joblib import dump
from audio_utils import extract_features


NORMAL_DIR = "data/normal"
FAULTY_DIR = "data/faulty"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")


os.makedirs(MODEL_DIR, exist_ok=True)




def load_dataset():
    X, y = [], []

    for label, d in [(0, NORMAL_DIR), (1, FAULTY_DIR)]:
        for f in glob.glob(os.path.join(d, "*.wav")):
            try:
                y_audio, sr = sf.read(f)
                feat = extract_features(y_audio, sr)
                X.append(feat)
                y.append(label)
            except Exception as e:
                print(f"[WARN] Skipping {f}: {e}")

    return np.array(X), np.array(y)




def main():
    X, y = load_dataset()
    if len(X) < 10:
        raise RuntimeError("Not enough samples. Add at least ~10 wav files per class in data/normal and data/faulty.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")
    clf.fit(X_train_scaled, y_train)

    y_pred = clf.predict(X_test_scaled)
    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Faulty"]))

    dump({"scaler": scaler, "clf": clf}, MODEL_PATH)
    print(f"\n[SAVED] {MODEL_PATH}")




if __name__ == "__main__":
    main()