# Blink Input Effect — Hybrid CV-EEG BCI for Home Automation

## Project Structure

```
bci_system/
├── main.py                    # Main entry point — runs the full pipeline
├── config.py                  # All configuration parameters
├── requirements.txt           # Python dependencies
│
├── cv_module/
│   ├── blink_detector.py      # Webcam gaze + double-blink detection
│   └── attention_tracker.py   # Monitor-facing gaze logic
│
├── eeg_module/
│   ├── data_loader.py         # EEGMMIDB dataset downloader & loader
│   ├── preprocessor.py        # MNE-based EEG preprocessing pipeline
│   └── simulator.py           # Real-time EEG signal simulator (no hardware)
│
├── models/
│   ├── eegnet.py              # EEGNet architecture
│   ├── lstm_model.py          # LSTM architecture
│   ├── bilstm_model.py        # BiLSTM architecture (best performer)
│   ├── trainer.py             # Training loop, evaluation, confusion matrix
│   └── inference.py           # Real-time inference engine
│
├── home_automation/
│   ├── device_controller.py   # Smart home appliance control
│   ├── voice_prompter.py      # Text-to-speech query engine
│   └── alert_system.py        # Emergency SMS/email alerts
│
├── utils/
│   ├── logger.py              # Logging utilities
│   └── visualizer.py          # EEG signal + accuracy visualization
│
├── data/                      # Downloaded EEG datasets go here
└── notebooks/
    └── training_demo.ipynb    # Jupyter notebook walkthrough
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset & train models
python main.py --mode train

# 3. Run full BCI system (simulation mode)
python main.py --mode run

# 4. Run only CV blink detection test
python main.py --mode cv_test
```

## Modes

| Mode | Description |
|------|-------------|
| `train` | Download EEGMMIDB, preprocess, train EEGNet/LSTM/BiLSTM |
| `run` | Full pipeline: CV → EEG → Classification → Home Automation |
| `cv_test` | Test webcam blink detection only |
| `eeg_test` | Test EEG preprocessing and classification only |

## Hardware Requirements (Simulation Mode)
- Webcam (built-in or USB)
- Python 3.9+
- 8GB RAM recommended for model training
- GPU optional (speeds up training 5–10x)
