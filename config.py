"""
config.py — Central configuration for the BCI system.
Edit this file to customize all system parameters.
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "saved_models"
LOG_DIR   = BASE_DIR / "logs"

for d in [DATA_DIR, MODEL_DIR, LOG_DIR]:
    d.mkdir(exist_ok=True)

# ─────────────────────────────────────────────
# EEG SIGNAL PARAMETERS
# ─────────────────────────────────────────────
EEG = {
    "sfreq":        160,          # Sampling frequency (Hz) — EEGMMIDB default
    "n_channels":   64,           # EEG channels
    "epoch_tmin":  -0.2,          # Epoch start (s relative to event)
    "epoch_tmax":   0.8,          # Epoch end   (s relative to event)
    "bandpass_lo":  1.0,          # High-pass filter (Hz)
    "bandpass_hi":  40.0,         # Low-pass  filter (Hz)
    "notch_freq":   60.0,         # Notch filter (US power line)
    "ica_n_components": 20,       # ICA components for artifact removal
    "baseline":    (-0.2, 0.0),   # Baseline correction window
    "event_id":    {"blink_yes": 1, "rest_no": 2},
}

# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────
DATASET = {
    "name":     "EEGMMIDB",
    "subjects": list(range(1, 11)),   # Subjects 1-10 (use more for better accuracy)
    "runs":     [3, 7, 11],           # Motor imagery runs (fist = proxy for blink intent)
    "cache_dir": str(DATA_DIR),
}

# ─────────────────────────────────────────────
# MODEL HYPERPARAMETERS
# ─────────────────────────────────────────────
MODEL = {
    "input_time_steps": 160,     # Time points per epoch (1 second at 160Hz)
    "n_channels":       64,
    "n_classes":        2,       # YES / NO
    "batch_size":       32,
    "epochs":           50,
    "lr":               1e-3,
    "dropout":          0.5,
    "weight_decay":     1e-4,

    # EEGNet specific
    "eegnet": {
        "F1": 8, "D": 2, "F2": 16,
        "kern_length": 64,
    },

    # LSTM / BiLSTM specific
    "lstm": {
        "hidden_size":  128,
        "num_layers":   2,
        "bidirectional": False,
    },
    "bilstm": {
        "hidden_size":  128,
        "num_layers":   2,
        "bidirectional": True,
    },
}

# ─────────────────────────────────────────────
# COMPUTER VISION
# ─────────────────────────────────────────────
CV = {
    "camera_index":         0,        # Webcam index (0 = default)
    "gaze_threshold":       0.3,      # EAR threshold for eye closure
    "blink_consec_frames":  2,        # Frames eye must be closed for a blink
    "double_blink_window":  0.8,      # Max seconds between two blinks
    "attention_check_fps":  10,       # How often to check gaze (Hz)
    "face_detection_conf":  0.7,
}

# ─────────────────────────────────────────────
# HOME AUTOMATION
# ─────────────────────────────────────────────
HOME = {
    "mqtt_broker":   "localhost",    # MQTT broker address
    "mqtt_port":     1883,
    "mqtt_username": "",
    "mqtt_password": "",

    # Appliances — add as many as needed
    # topic: MQTT topic to publish YES command to
    "devices": [
        {"name": "Bedroom Light",    "topic": "home/bedroom/light",    "icon": "💡"},
        {"name": "Living Room Fan",  "topic": "home/livingroom/fan",   "icon": "🌀"},
        {"name": "TV",               "topic": "home/livingroom/tv",    "icon": "📺"},
        {"name": "Air Conditioner",  "topic": "home/bedroom/ac",       "icon": "❄️"},
        {"name": "Emergency Alert",  "topic": "home/emergency/alert",  "icon": "🚨"},
    ],
}

# ─────────────────────────────────────────────
# EMERGENCY ALERT SYSTEM
# ─────────────────────────────────────────────
ALERT = {
    "email": {
        "enabled":   False,           # Set True and fill credentials to enable
        "smtp_host": "smtp.gmail.com",
        "smtp_port": 587,
        "sender":    os.getenv("ALERT_EMAIL_SENDER", ""),
        "password":  os.getenv("ALERT_EMAIL_PASSWORD", ""),
        "recipient": os.getenv("ALERT_EMAIL_RECIPIENT", "caregiver@example.com"),
    },
    "sms": {
        "enabled":        False,      # Requires Twilio account
        "account_sid":    os.getenv("TWILIO_SID", ""),
        "auth_token":     os.getenv("TWILIO_TOKEN", ""),
        "from_number":    os.getenv("TWILIO_FROM", ""),
        "to_number":      os.getenv("TWILIO_TO", ""),
    },
}

# ─────────────────────────────────────────────
# VOICE PROMPTER
# ─────────────────────────────────────────────
VOICE = {
    "engine":   "pyttsx3",   # "pyttsx3" (offline) or "gtts" (online)
    "rate":     150,          # Words per minute
    "volume":   0.9,
    "language": "en",
}

# ─────────────────────────────────────────────
# REAL-TIME INFERENCE
# ─────────────────────────────────────────────
INFERENCE = {
    "model_type":         "bilstm",   # "eegnet" | "lstm" | "bilstm"
    "confidence_threshold": 0.75,    # Min probability to accept as YES
    "eeg_buffer_seconds": 1.0,       # EEG window to classify
    "false_positive_guard": 2,        # Require N consecutive YES before acting
}
