import os
import io
import sqlite3
from datetime import datetime

import numpy as np
import soundfile as sf
from flask import Flask, jsonify, render_template, request, redirect, url_for, session
from joblib import load
from werkzeug.security import generate_password_hash, check_password_hash

from audio_utils import extract_features


app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-change-me")


DB_PATH = os.path.join(os.path.dirname(__file__), "predictions.db")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODELS_DIR, "model.joblib")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            label TEXT NOT NULL,
            score REAL NOT NULL,
            filename TEXT,
            notes TEXT
        )
        """
    )
    # Users table for simple auth
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    return conn


def load_model():
    if os.path.exists(MODEL_PATH):
        try:
            return load(MODEL_PATH)
        except Exception:
            return None
    return None


MODEL = load_model()


def login_required(fn):
    def wrapper(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("login", next=request.path))
        return fn(*args, **kwargs)
    wrapper.__name__ = fn.__name__
    return wrapper


@app.route("/")
@login_required
def index():
    return render_template("index.html")

@app.route("/recent")
@login_required
def recent():
    return render_template("history.html")

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        if not username or not password:
            return render_template("signup.html", error="Username and password are required"), 400

        conn = get_db()
        try:
            conn.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?,?,?)",
                (username, generate_password_hash(password), datetime.utcnow().isoformat()),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            conn.close()
            return render_template("signup.html", error="Username already exists"), 400
        conn.close()
        return redirect(url_for("login"))
    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        conn = get_db()
        cur = conn.execute("SELECT id, password_hash FROM users WHERE username=?", (username,))
        row = cur.fetchone()
        conn.close()
        if not row or not check_password_hash(row[1], password):
            return render_template("login.html", error="Invalid credentials"), 400
        session["user_id"] = row[0]
        session["username"] = username
        next_url = request.args.get("next") or url_for("index")
        return redirect(next_url)
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if not session.get("user_id"):
        return jsonify({"error": "Unauthorized"}), 401
    if MODEL is None:
        return jsonify({"error": "Model not loaded. Train first."}), 500

    if "audio" not in request.files:
        return jsonify({"error": "No audio uploaded with field name 'audio'"}), 400

    file = request.files["audio"]
    raw = file.read()

    try:
        y, sr = sf.read(io.BytesIO(raw))
        features = extract_features(y, sr).reshape(1, -1)
        scaler, clf = MODEL["scaler"], MODEL["clf"]
        X = scaler.transform(features)
        proba = clf.predict_proba(X)[0]
        label_idx = int(np.argmax(proba))
        label = "Faulty" if label_idx == 1 else "Normal"
        score = float(proba[label_idx])
    except Exception as e:
        return jsonify({"error": f"Failed to read/process audio: {e}"}), 400

    conn = get_db()
    ts = datetime.utcnow().isoformat()
    conn.execute(
        "INSERT INTO predictions (ts, label, score, filename, notes) VALUES (?,?,?,?,?)",
        (ts, label, score, file.filename, None),
    )
    conn.commit()
    conn.close()

    return jsonify({"label": label, "score": round(score, 4), "ts": ts})


@app.route("/api/history", methods=["GET"])
def api_history():
    if not session.get("user_id"):
        return jsonify([]), 401
    limit = int(request.args.get("limit", 100))
    conn = get_db()
    cur = conn.execute(
        "SELECT id, ts, label, score, filename FROM predictions ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    rows = cur.fetchall()
    conn.close()
    data = [
        {"id": r[0], "ts": r[1], "label": r[2], "score": r[3], "filename": r[4]}
        for r in rows
    ]
    return jsonify(data)


@app.route("/api/stats", methods=["GET"])
def api_stats():
    if not session.get("user_id"):
        return jsonify({}), 401
    conn = get_db()
    cur = conn.execute("SELECT label, COUNT(*) FROM predictions GROUP BY label")
    counts = {row[0]: row[1] for row in cur.fetchall()}
    conn.close()
    return jsonify(counts)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)


