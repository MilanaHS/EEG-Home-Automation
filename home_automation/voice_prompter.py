"""
home_automation/voice_prompter.py
Text-to-speech engine for asking the patient YES/NO questions.
Supports pyttsx3 (offline) and gTTS (online, better voice quality).
"""

import time
import threading
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import VOICE, HOME


class VoicePrompter:
    """
    Speaks queries aloud and manages the question queue.

    Usage:
        prompter = VoicePrompter()
        prompter.ask("Would you like to turn on the bedroom light?")
        # Patient then double-blinks within timeout to confirm
    """

    def __init__(self):
        self.engine_type = VOICE["engine"]
        self._engine     = None
        self._lock       = threading.Lock()
        self._init_engine()

    def _init_engine(self):
        if self.engine_type == "pyttsx3":
            try:
                import pyttsx3
                self._engine = pyttsx3.init()
                self._engine.setProperty("rate",   VOICE["rate"])
                self._engine.setProperty("volume", VOICE["volume"])
                # Prefer female voice if available
                voices = self._engine.getProperty("voices")
                for v in voices:
                    if "female" in v.name.lower() or "zira" in v.id.lower():
                        self._engine.setProperty("voice", v.id)
                        break
                print("🔊 Voice engine: pyttsx3 (offline)")
            except ImportError:
                print("⚠️  pyttsx3 not available. Install: pip install pyttsx3")
                self._engine = None

        elif self.engine_type == "gtts":
            try:
                from gtts import gTTS
                print("🔊 Voice engine: gTTS (online)")
            except ImportError:
                print("⚠️  gTTS not available. Install: pip install gTTS")

    def speak(self, text: str, block: bool = True):
        """
        Speak `text` aloud.

        Args:
            text:  The text to synthesize.
            block: If True, wait until speech completes.
        """
        print(f"🔊 Speaking: \"{text}\"")

        if self.engine_type == "pyttsx3" and self._engine:
            with self._lock:
                self._engine.say(text)
                self._engine.runAndWait()

        elif self.engine_type == "gtts":
            self._speak_gtts(text)

        else:
            # Fallback: just print to console
            print(f"[VOICE FALLBACK] {text}")
            if block:
                # Estimate speech duration
                time.sleep(len(text.split()) * 0.4)

    def _speak_gtts(self, text: str):
        """gTTS: synthesize → save temp file → play."""
        try:
            from gtts import gTTS
            import tempfile, os
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as fp:
                tmpfile = fp.name
            tts = gTTS(text=text, lang=VOICE["language"], slow=False)
            tts.save(tmpfile)
            try:
                import playsound
                playsound.playsound(tmpfile)
            except Exception:
                os.system(f"mpg123 -q {tmpfile} 2>/dev/null || afplay {tmpfile} 2>/dev/null")
            os.unlink(tmpfile)
        except Exception as e:
            print(f"[gTTS error] {e}")

    def ask_device_query(self, device: dict) -> str:
        """
        Ask the patient whether they want to control a specific device.
        Returns the question string (for logging).
        """
        icon = device.get("icon", "")
        name = device["name"]
        question = f"{icon} {name}. Would you like to control the {name}? Double blink for Yes."
        self.speak(question)
        return question

    def announce(self, text: str):
        """Make a system announcement (confirmation, error, etc.)."""
        self.speak(text, block=False)

    def cycle_devices(self, devices: list, on_yes_callback, timeout: float = 8.0):
        """
        Cycle through all devices, asking the patient one by one.
        Calls on_yes_callback(device) when a YES is detected.

        This is driven externally by the main loop — this function
        just handles the speaking side and returns the current question.
        The BCI system's main loop monitors EEG between prompts.
        """
        for device in devices:
            self.ask_device_query(device)
            # Main loop polls EEG during `timeout` seconds
            # Return control to caller after each prompt
            yield device


# ─────────────────────────────────────────────
# BUILT-IN QUERY TEMPLATES
# ─────────────────────────────────────────────

QUERY_TEMPLATES = {
    "attention_check": "I see you. Are you ready to begin? Double blink for yes.",
    "confirm_action":  "Are you sure? Double blink to confirm.",
    "emergency":       "Is this an emergency? Double blink immediately to call for help.",
    "start_session":   "Session started. I will now read through your devices one by one.",
    "end_session":     "End of device list. Session complete. Rest well.",
    "yes_confirmed":   "Yes confirmed.",
    "no_detected":     "Moving to next option.",
    "timeout":         "No response detected. Moving on.",
    "error":           "I didn't catch that. Please try again.",
}


if __name__ == "__main__":
    p = VoicePrompter()
    p.speak(QUERY_TEMPLATES["attention_check"])
    time.sleep(1)
    p.speak("Bedroom Light. Would you like to control the Bedroom Light? Double blink for yes.")
