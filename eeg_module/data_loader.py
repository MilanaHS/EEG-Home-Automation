"""
eeg_module/data_loader.py
Downloads and loads the EEGMMIDB (PhysioNet EEG Motor Imagery) dataset via MNE.
Uses motor imagery (fist open/close) as a proxy for YES/NO blink intent.

MNE API NOTE:
  MNE < 1.6:  eegbci.load_data(subject=int, runs=list, ...)    <- singular keyword
  MNE >= 1.6: eegbci.load_data(subjects=[int], runs=list, ...) <- plural positional list
  This file handles both versions automatically via signature inspection.
"""

import numpy as np
import mne
from mne.datasets import eegbci
from mne.io import concatenate_raws, read_raw_edf
from pathlib import Path
from tqdm import tqdm
import inspect
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import EEG, DATASET


def _get_raw_fnames(subject: int, runs: list, verbose: bool = False):
    """
    Version-safe wrapper for eegbci.load_data().
    Inspects the function signature at runtime to pick the right argument style.
    """
    cache_dir   = str(DATASET["cache_dir"])
    sig         = inspect.signature(eegbci.load_data)
    first_param = list(sig.parameters.keys())[0]

    kwargs = dict(path=cache_dir, update_path=False, verbose=verbose)

    if first_param == "subjects":
        # MNE >= 1.6: expects a list
        return eegbci.load_data([subject], runs, **kwargs)
    else:
        # MNE < 1.6: expects a single int
        return eegbci.load_data(subject, runs, **kwargs)


def download_and_load_raw(subject: int, runs: list, verbose: bool = False) -> mne.io.Raw:
    """
    Download (if needed) and load EEG raw data for one subject.

    EEGMMIDB runs:
      3, 7, 11  = Motor imagery: LEFT fist (T1) vs RIGHT fist (T2)  <- used here
    """
    mne.set_log_level("WARNING" if not verbose else "INFO")

    raw_fnames = _get_raw_fnames(subject, runs, verbose=verbose)

    raws = [read_raw_edf(str(f), preload=True, verbose=verbose) for f in raw_fnames]
    raw  = concatenate_raws(raws)

    eegbci.standardize(raw)
    montage = mne.channels.make_standard_montage("standard_1005")
    raw.set_montage(montage, on_missing="warn", verbose=verbose)

    return raw


def preprocess_raw(raw: mne.io.Raw) -> mne.io.Raw:
    """Band-pass + notch filter + average re-reference."""
    raw = raw.copy()
    raw.filter(l_freq=EEG["bandpass_lo"], h_freq=EEG["bandpass_hi"],
               method="fir", verbose=False)
    raw.notch_filter(freqs=EEG["notch_freq"], verbose=False)
    raw.set_eeg_reference("average", projection=True, verbose=False)
    raw.apply_proj()
    return raw


def extract_epochs(raw: mne.io.Raw):
    """
    Extract epochs and binary YES/NO labels.
      T1 annotation -> YES (left fist = blink confirmed)
      T2 annotation -> NO  (right fist = rest)
    Returns X: (n_epochs, C, T), y: (n_epochs,)
    """
    events, event_id = mne.events_from_annotations(raw, verbose=False)

    if not event_id:
        return np.array([]), np.array([])

    binary_event_id = {}
    for key, val in event_id.items():
        k = key.lower()
        if "t1" in k or "left" in k:
            binary_event_id["yes"] = val
        elif "t2" in k or "right" in k:
            binary_event_id["no"] = val

    if len(binary_event_id) < 2:
        keys = list(event_id.keys())
        if len(keys) >= 2:
            binary_event_id = {"yes": event_id[keys[0]], "no": event_id[keys[1]]}
        else:
            return np.array([]), np.array([])

    picks = mne.pick_types(raw.info, eeg=True, exclude="bads")

    try:
        epochs = mne.Epochs(
            raw, events,
            event_id=binary_event_id,
            tmin=EEG["epoch_tmin"],
            tmax=EEG["epoch_tmax"],
            picks=picks,
            baseline=EEG["baseline"],
            preload=True,
            verbose=False,
        )
    except Exception as e:
        print(f"    Epochs error: {e}")
        return np.array([]), np.array([])

    X = epochs.get_data()
    y = (epochs.events[:, 2] == binary_event_id.get("yes", -1)).astype(int)
    return X, y


def load_dataset(subjects: list = None, verbose: bool = True):
    """
    Full pipeline for all subjects.
    Returns X: (N, C, T), y: (N,)
    """
    if subjects is None:
        subjects = DATASET["subjects"]

    all_X, all_y = [], []
    iterator = tqdm(subjects, desc="Loading subjects") if verbose else subjects

    for subj in iterator:
        try:
            raw = download_and_load_raw(subj, runs=DATASET["runs"])
            raw = preprocess_raw(raw)
            X, y = extract_epochs(raw)
            if len(X) > 0:
                all_X.append(X)
                all_y.append(y)
                if verbose:
                    tqdm.write(f"  Subject {subj:3d}: {len(X)} epochs")
        except Exception as e:
            if verbose:
                tqdm.write(f"  Subject {subj:3d} FAILED: {e}")
            continue

    if not all_X:
        raise RuntimeError(
            "\n No data loaded. Possible causes:\n"
            "  1. No internet — dataset streams from PhysioNet\n"
            "  2. MNE version issue — run: pip install --upgrade mne\n"
            "  3. PhysioNet server down — try again later\n"
        )

    X_all = np.concatenate(all_X, axis=0)
    y_all = np.concatenate(all_y, axis=0)

    print(f"\nDataset ready: {X_all.shape[0]} epochs | "
          f"{X_all.shape[1]} ch | {X_all.shape[2]} time pts")
    print(f"Classes -> YES: {y_all.sum()} | NO: {(y_all==0).sum()}")
    return X_all, y_all


def normalize_epochs(X: np.ndarray) -> np.ndarray:
    """Zero-mean unit-variance per epoch per channel."""
    mean = X.mean(axis=-1, keepdims=True)
    std  = X.std(axis=-1,  keepdims=True) + 1e-8
    return (X - mean) / std


if __name__ == "__main__":
    X, y = load_dataset(subjects=[1])
    X = normalize_epochs(X)
    print(f"Shape: {X.shape}")
