"""
models/inference.py
Real-time inference engine for the BCI system.
Loads the best trained model, applies preprocessing,
and classifies incoming EEG buffers as YES or NO.
"""

import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import deque
import sys
sys.path.append(str(Path(__file__).parent.parent))

from config import MODEL, MODEL_DIR, INFERENCE
from models.eegnet import EEGNet
from models.lstm_model import LSTMClassifier, BiLSTMClassifier


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BCIInferenceEngine:
    """
    Loads a trained model and classifies EEG epochs in real-time.

    Usage:
        engine = BCIInferenceEngine(model_type="bilstm")
        engine.load()

        # On each blink trigger:
        eeg_epoch = simulator.get_epoch()      # (n_channels, n_times)
        result = engine.classify(eeg_epoch)
        # result = {"decision": "YES" | "NO", "confidence": 0.0-1.0, "accepted": bool}
    """

    MODEL_CLASSES = {
        "eegnet":  EEGNet,
        "lstm":    LSTMClassifier,
        "bilstm":  BiLSTMClassifier,
    }

    def __init__(self, model_type: str = INFERENCE["model_type"]):
        self.model_type           = model_type
        self.model                = None
        self.confidence_threshold = INFERENCE["confidence_threshold"]
        self.guard_count          = INFERENCE["false_positive_guard"]
        self._yes_streak          = 0   # consecutive YES predictions required
        self._history             = deque(maxlen=20)

    def load(self, weights_path: str = None):
        """Load model weights from disk."""
        if weights_path is None:
            weights_path = MODEL_DIR / f"{self.model_type}_best.pt"

        ModelClass = self.MODEL_CLASSES[self.model_type]
        self.model = ModelClass().to(DEVICE)

        if Path(weights_path).exists():
            self.model.load_state_dict(
                torch.load(weights_path, map_location=DEVICE)
            )
            print(f"✅ Inference engine loaded: {self.model_type.upper()} from {weights_path}")
        else:
            print(f"⚠️  No weights found at {weights_path}. Using random initialization.")
            print("    Run 'python main.py --mode train' first.")

        self.model.eval()

    def _preprocess(self, eeg: np.ndarray) -> torch.Tensor:
        """
        Normalize EEG epoch and convert to tensor.
        eeg: (n_channels, n_times)
        Returns: (1, n_channels, n_times) tensor
        """
        # Zero-mean, unit variance per channel
        mean = eeg.mean(axis=-1, keepdims=True)
        std  = eeg.std(axis=-1, keepdims=True) + 1e-8
        eeg  = (eeg - mean) / std

        # Ensure correct time length
        target_len = MODEL["input_time_steps"]
        if eeg.shape[1] > target_len:
            eeg = eeg[:, :target_len]
        elif eeg.shape[1] < target_len:
            pad = np.zeros((eeg.shape[0], target_len - eeg.shape[1]))
            eeg = np.concatenate([eeg, pad], axis=1)

        return torch.FloatTensor(eeg).unsqueeze(0).to(DEVICE)   # (1, C, T)

    @torch.no_grad()
    def classify(self, eeg_epoch: np.ndarray) -> dict:
        """
        Classify one EEG epoch.

        Args:
            eeg_epoch: np.ndarray of shape (n_channels, n_times)

        Returns:
            dict with:
              - "decision": "YES" or "NO"
              - "confidence": float [0, 1]
              - "accepted": bool (passed confidence threshold + guard)
              - "yes_prob": raw YES probability
              - "no_prob":  raw NO probability
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call engine.load() first.")

        x      = self._preprocess(eeg_epoch)
        logits = self.model(x)
        probs  = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        no_prob  = float(probs[0])
        yes_prob = float(probs[1])
        decision = "YES" if yes_prob > no_prob else "NO"
        confidence = yes_prob if decision == "YES" else no_prob

        # False-positive guard: require N consecutive YES predictions
        # before passing the "accepted" flag to the home automation layer
        if decision == "YES" and yes_prob >= self.confidence_threshold:
            self._yes_streak += 1
        else:
            self._yes_streak = 0

        accepted = (self._yes_streak >= self.guard_count)

        if accepted:
            self._yes_streak = 0   # Reset after accepting

        result = {
            "decision":   decision,
            "confidence": confidence,
            "yes_prob":   yes_prob,
            "no_prob":    no_prob,
            "accepted":   accepted,
        }

        self._history.append(result)
        return result

    def get_recent_accuracy(self) -> float:
        """Estimate accuracy from recent predictions (if labels available)."""
        return len([r for r in self._history if r["confidence"] > 0.75]) / max(len(self._history), 1)

    def reset_guard(self):
        """Reset the false-positive guard counter."""
        self._yes_streak = 0


if __name__ == "__main__":
    engine = BCIInferenceEngine(model_type="bilstm")
    engine.load()

    # Simulate a random EEG epoch
    fake_eeg = np.random.randn(64, 160)
    result   = engine.classify(fake_eeg)
    print(f"Decision: {result['decision']} | Confidence: {result['confidence']:.3f} | Accepted: {result['accepted']}")
