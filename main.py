"""
main.py — BCI System Entry Point

Modes:
  train    : Download EEGMMIDB → preprocess → train all models → compare
  run      : Full real-time BCI pipeline (CV + EEG simulation + Home Automation)
  cv_test  : Test blink detection only
  eeg_test : Test EEG simulation + classification only

Usage:
  python main.py --mode train
  python main.py --mode run
  python main.py --mode run --no-camera    (skip webcam, use simulated blinks)
  python main.py --mode cv_test
"""

import argparse
import time
import sys
import threading
from pathlib import Path

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

from config import HOME, INFERENCE, MODEL_DIR
from utils.logger import get_logger

logger = get_logger("main")


# ═══════════════════════════════════════════════
#  MODE: TRAIN
# ═══════════════════════════════════════════════

def run_train(subjects: int = 5):
    """Download dataset, preprocess, train and compare all models."""
    logger.info("=" * 60)
    logger.info("  BCI SYSTEM — TRAINING MODE")
    logger.info("=" * 60)

    from eeg_module.data_loader import load_dataset, normalize_epochs
    from models.trainer import train_all, plot_training_curves, plot_confusion_matrix

    logger.info(f"Loading EEGMMIDB — {subjects} subjects...")
    X, y = load_dataset(subjects=list(range(1, subjects + 1)))
    X    = normalize_epochs(X)

    results = train_all(X, y)

    logger.info("\nGenerating plots...")
    plot_training_curves(results,    save_path=str(BASE_DIR / "logs" / "training_curves.png"))
    plot_confusion_matrix(results,   save_path=str(BASE_DIR / "logs" / "confusion_matrices.png"))

    logger.info("\n✅ Training complete! Models saved in: saved_models/")
    logger.info("   Run 'python main.py --mode run' to start the BCI system.")

    return results


# ═══════════════════════════════════════════════
#  MODE: RUN (Full Pipeline)
# ═══════════════════════════════════════════════

def run_pipeline(use_camera: bool = True, patient_name: str = "Patient"):
    """
    Full end-to-end BCI pipeline:
    CV (blink detection) → EEG acquisition → Classification → Home Automation
    """
    logger.info("=" * 60)
    logger.info("  BCI HOME AUTOMATION SYSTEM — STARTING")
    logger.info("=" * 60)

    # ── Initialize all subsystems ─────────────────────
    from eeg_module.simulator import EEGSimulator
    from models.inference import BCIInferenceEngine
    from home_automation.voice_prompter import VoicePrompter, QUERY_TEMPLATES
    from home_automation.device_controller import DeviceController
    from home_automation.alert_system import AlertSystem

    simulator  = EEGSimulator()
    engine     = BCIInferenceEngine(model_type=INFERENCE["model_type"])
    prompter   = VoicePrompter()
    controller = DeviceController()
    alerts     = AlertSystem()

    # Load trained model
    engine.load()

    # Start EEG simulation stream
    simulator.start()

    # Connect to home automation
    controller.connect()

    # ── State machine ────────────────────────────────
    session_active = threading.Event()
    blink_event    = threading.Event()
    current_device_idx = [0]

    devices = HOME["devices"]

    def on_double_blink():
        """Called by CV module when double-blink is confirmed."""
        logger.info("👁️  Double-blink detected → injecting EEG trigger")
        simulator.trigger_blink()    # Simulate EEG blink artifact
        blink_event.set()

    # ── Setup CV ─────────────────────────────────────
    if use_camera:
        from cv_module.blink_detector import BlinkDetector
        import cv2

        detector = BlinkDetector(callback=on_double_blink, show_window=True)
        logger.info("📷 Camera-based blink detection active.")
    else:
        from cv_module.blink_detector import SimulatedBlinkDetector
        detector = SimulatedBlinkDetector(callback=on_double_blink, interval_seconds=6.0)
        detector.start()
        logger.info("👁️  Simulated blink detection active.")

    # ── Announce session start ────────────────────────
    time.sleep(1.0)
    prompter.speak(QUERY_TEMPLATES["attention_check"])
    time.sleep(3.0)

    # Wait for attention confirmation (first double blink)
    logger.info("⏳ Waiting for patient attention confirmation...")
    blink_event.wait(timeout=30.0)
    blink_event.clear()

    # Classify the EEG
    eeg = simulator.get_epoch()
    result = engine.classify(eeg)
    logger.info(f"   Attention check → {result['decision']} (conf: {result['confidence']:.3f})")

    if result["decision"] != "YES":
        prompter.speak("I didn't catch that. Please double blink to start.")

    prompter.speak(QUERY_TEMPLATES["start_session"])

    # ── Main device cycling loop ─────────────────────
    logger.info("\n🏠 Starting device control session...")

    for device_idx, device in enumerate(devices):
        icon = device.get("icon", "")
        name = device["name"]

        logger.info(f"\n─── Device {device_idx+1}/{len(devices)}: {icon} {name} ───")

        # Ask about device
        prompter.ask_device_query(device)

        # Wait for blink response (timeout = 8 seconds)
        blink_event.clear()
        got_response = blink_event.wait(timeout=8.0)

        if not got_response:
            logger.info(f"   ⏱️  Timeout — no response for {name}")
            prompter.speak(QUERY_TEMPLATES["timeout"])
            continue

        # Short delay for ERP to develop
        time.sleep(0.5)

        # Classify EEG
        eeg    = simulator.get_epoch()
        result = engine.classify(eeg)

        logger.info(f"   EEG → {result['decision']} | "
                    f"YES prob: {result['yes_prob']:.3f} | "
                    f"Accepted: {result['accepted']}")

        if result["decision"] == "YES" and result["accepted"]:
            # Check for emergency
            if name == "Emergency Alert":
                prompter.speak(QUERY_TEMPLATES["emergency"])
                blink_event.clear()
                confirmed = blink_event.wait(timeout=6.0)
                if confirmed:
                    eeg2    = simulator.get_epoch()
                    result2 = engine.classify(eeg2)
                    if result2["decision"] == "YES":
                        prompter.speak("Emergency alert confirmed. Notifying your caregiver now.")
                        alerts.send_emergency(patient_name=patient_name)
                        continue

            # Regular device control
            success = controller.turn_on(device)
            if success:
                prompter.speak(f"Yes confirmed. Turning on the {name}.")
            else:
                prompter.speak(f"Sorry, I couldn't connect to the {name}.")

        else:
            prompter.speak(QUERY_TEMPLATES["no_detected"])

        time.sleep(1.0)

    # ── Session end ───────────────────────────────────
    prompter.speak(QUERY_TEMPLATES["end_session"])
    controller.print_session_summary()

    simulator.stop()
    if use_camera:
        detector.release()
    else:
        detector.stop()

    logger.info("\n✅ BCI Session complete.")


# ═══════════════════════════════════════════════
#  MODE: CV TEST
# ═══════════════════════════════════════════════

def run_cv_test():
    """Test blink detection only."""
    logger.info("📷 CV Test Mode — Press Q to quit")
    from cv_module.blink_detector import BlinkDetector

    blink_count = [0]

    def on_trigger():
        blink_count[0] += 1
        print(f"   🎯 Double-blink #{blink_count[0]} confirmed!")

    detector = BlinkDetector(callback=on_trigger, show_window=True)
    detector.start()


# ═══════════════════════════════════════════════
#  MODE: EEG TEST
# ═══════════════════════════════════════════════

def run_eeg_test():
    """Test EEG simulation + classification."""
    from eeg_module.simulator import EEGSimulator
    from models.inference import BCIInferenceEngine

    logger.info("🧠 EEG Test Mode")
    sim    = EEGSimulator()
    engine = BCIInferenceEngine()
    engine.load()
    sim.start()

    for i in range(5):
        logger.info(f"\nTest {i+1}/5:")
        time.sleep(1.0)

        if i % 2 == 0:
            logger.info("  Simulating blink...")
            sim.trigger_blink()
            time.sleep(0.5)

        eeg    = sim.get_epoch()
        result = engine.classify(eeg)
        logger.info(f"  → {result['decision']} | "
                    f"YES: {result['yes_prob']:.3f} | "
                    f"NO: {result['no_prob']:.3f} | "
                    f"Accepted: {result['accepted']}")

    sim.stop()
    logger.info("\n✅ EEG test complete.")


# ═══════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="BCI Home Automation System for Paralyzed Patients",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode train              # Train all models
  python main.py --mode run                # Full pipeline with webcam
  python main.py --mode run --no-camera   # Full pipeline, simulated blinks
  python main.py --mode cv_test            # Test blink detection
  python main.py --mode eeg_test           # Test EEG classification
        """
    )
    parser.add_argument("--mode", choices=["train", "run", "cv_test", "eeg_test"],
                        default="run", help="System mode")
    parser.add_argument("--no-camera", action="store_true",
                        help="Skip webcam, use simulated blinks")
    parser.add_argument("--subjects", type=int, default=5,
                        help="Number of subjects to use for training (default 5)")
    parser.add_argument("--patient", type=str, default="Patient",
                        help="Patient name for alerts")

    args = parser.parse_args()

    print("""
╔════════════════════════════════════════════╗
║   Blink Input Effect — BCI Home System     ║
║   Hybrid CV-EEG Brain-Computer Interface   ║
╚════════════════════════════════════════════╝
    """)

    if args.mode == "train":
        run_train(subjects=args.subjects)

    elif args.mode == "run":
        use_camera = not args.no_camera
        run_pipeline(use_camera=use_camera, patient_name=args.patient)

    elif args.mode == "cv_test":
        run_cv_test()

    elif args.mode == "eeg_test":
        run_eeg_test()


if __name__ == "__main__":
    main()
