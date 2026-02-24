"""
eeg_module/simulator.py
Simulates real-time EEG streaming when no hardware is connected.
Generates realistic blink-like ERP (Event-Related Potential) patterns
by adding P300-like components + physiological noise to base signal.
"""

import numpy as np
import time
import threading
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import EEG


class EEGSimulator:
    """
    Simulates a real-time EEG stream with configurable event triggers.

    Usage:
        sim = EEGSimulator()
        sim.start()
        buffer = sim.get_buffer(seconds=1.0)   # shape: (n_channels, n_samples)
        sim.trigger_blink()                     # inject a blink event
        sim.stop()
    """

    def __init__(self):
        self.sfreq      = EEG["sfreq"]
        self.n_channels = EEG["n_channels"]
        self._buffer    = []
        self._lock      = threading.Lock()
        self._running   = False
        self._blink_pending = False
        self._thread    = None

    # ──────────────────────────────────────────
    # SIGNAL GENERATION
    # ──────────────────────────────────────────

    def _generate_base_eeg(self, n_samples: int) -> np.ndarray:
        """Alpha (8-13Hz) + Theta (4-8Hz) background + 1/f pink noise."""
        t = np.linspace(0, n_samples / self.sfreq, n_samples)
        signal = np.zeros((self.n_channels, n_samples))

        for ch in range(self.n_channels):
            # Alpha rhythm (8-13 Hz)
            alpha_freq = np.random.uniform(8, 13)
            alpha_amp  = np.random.uniform(5, 15)  # µV
            signal[ch] += alpha_amp * np.sin(2 * np.pi * alpha_freq * t + np.random.rand() * 2 * np.pi)

            # Theta rhythm (4-8 Hz)
            theta_freq = np.random.uniform(4, 8)
            theta_amp  = np.random.uniform(2, 8)
            signal[ch] += theta_amp * np.sin(2 * np.pi * theta_freq * t + np.random.rand() * 2 * np.pi)

            # Pink noise (1/f)
            white = np.random.randn(n_samples)
            freqs = np.fft.rfftfreq(n_samples, 1 / self.sfreq)
            freqs[0] = 1  # avoid divide by zero
            pink_filter = 1 / np.sqrt(freqs)
            pink_filter[0] = 0
            pink = np.fft.irfft(np.fft.rfft(white) * pink_filter, n=n_samples)
            signal[ch] += 3.0 * pink / (pink.std() + 1e-8)

        return signal  # µV scale

    def _generate_blink_erp(self, n_samples: int) -> np.ndarray:
        """
        Generate a P300-like ERP for blink confirmation.
        P300: positive deflection ~300ms post-stimulus over central/parietal channels.
        N200: negative deflection ~200ms over frontal channels.
        """
        t = np.linspace(0, n_samples / self.sfreq, n_samples)
        erp = np.zeros((self.n_channels, n_samples))

        # P300 component (posterior channels)
        p300_peak_time = 0.30   # 300 ms
        p300_width     = 0.08
        p300_channels  = range(40, 64)   # posterior channel indices
        p300_amp       = 12.0  # µV

        gaussian_p300 = p300_amp * np.exp(
            -0.5 * ((t - p300_peak_time) / p300_width) ** 2
        )
        for ch in p300_channels:
            scale = np.random.uniform(0.6, 1.4)
            erp[ch] += scale * gaussian_p300

        # N200 component (frontal channels)
        n200_peak_time = 0.20
        n200_width     = 0.05
        n200_channels  = range(0, 20)
        n200_amp       = -6.0  # µV (negative)

        gaussian_n200 = n200_amp * np.exp(
            -0.5 * ((t - n200_peak_time) / n200_width) ** 2
        )
        for ch in n200_channels:
            scale = np.random.uniform(0.6, 1.4)
            erp[ch] += scale * gaussian_n200

        return erp

    # ──────────────────────────────────────────
    # STREAMING THREAD
    # ──────────────────────────────────────────

    def _stream_loop(self):
        """Background thread: push ~10ms chunks of EEG at real-time pace."""
        chunk_samples = int(self.sfreq * 0.01)  # 10ms chunks
        blink_injected = False

        while self._running:
            chunk = self._generate_base_eeg(chunk_samples)

            with self._lock:
                if self._blink_pending and not blink_injected:
                    # Inject blink ERP into this chunk
                    erp_total = int(self.sfreq * 1.0)  # 1-second ERP window
                    erp = self._generate_blink_erp(erp_total)
                    # Embed beginning of ERP into chunk
                    overlap = min(chunk_samples, erp_total)
                    chunk[:, :overlap] += erp[:, :overlap]
                    self._blink_pending = False
                    blink_injected = True

                self._buffer.append(chunk)

                # Keep rolling buffer to max 10 seconds
                max_chunks = int(10.0 / 0.01)
                if len(self._buffer) > max_chunks:
                    self._buffer.pop(0)

            time.sleep(0.01)

    # ──────────────────────────────────────────
    # PUBLIC API
    # ──────────────────────────────────────────

    def start(self):
        """Start real-time EEG simulation."""
        self._running = True
        self._thread = threading.Thread(target=self._stream_loop, daemon=True)
        self._thread.start()
        print("🧠 EEG Simulator started (simulation mode)")

    def stop(self):
        """Stop simulation."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        print("🧠 EEG Simulator stopped")

    def trigger_blink(self):
        """Inject a blink-related ERP into the next chunk."""
        with self._lock:
            self._blink_pending = True

    def get_buffer(self, seconds: float = 1.0) -> np.ndarray:
        """
        Return the last `seconds` of EEG data.
        Returns: np.ndarray of shape (n_channels, n_samples)
        """
        n_samples_needed = int(self.sfreq * seconds)

        with self._lock:
            if not self._buffer:
                return np.zeros((self.n_channels, n_samples_needed))

            all_data = np.concatenate(self._buffer, axis=1)

        if all_data.shape[1] >= n_samples_needed:
            return all_data[:, -n_samples_needed:]
        else:
            # Pad with zeros if not enough data yet
            pad = np.zeros((self.n_channels, n_samples_needed - all_data.shape[1]))
            return np.concatenate([pad, all_data], axis=1)

    def get_epoch(self) -> np.ndarray:
        """Convenience: get exactly one epoch worth of data."""
        n_times = int(
            (EEG["epoch_tmax"] - EEG["epoch_tmin"]) * self.sfreq
        )
        return self.get_buffer(seconds=(EEG["epoch_tmax"] - EEG["epoch_tmin"]))


if __name__ == "__main__":
    sim = EEGSimulator()
    sim.start()
    time.sleep(0.5)

    print("Triggering simulated blink...")
    sim.trigger_blink()
    time.sleep(1.2)

    buf = sim.get_buffer(seconds=1.0)
    print(f"Buffer shape: {buf.shape}")  # (64, 160)
    print(f"Signal range: [{buf.min():.2f}, {buf.max():.2f}] µV")

    sim.stop()
