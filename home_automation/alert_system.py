"""
home_automation/alert_system.py
Emergency alert system — notifies caregivers via email and/or SMS
when the patient triggers an emergency signal.

Setup:
  1. Set ALERT credentials in config.py (or .env file)
  2. For email: use a Gmail App Password (not your main password)
  3. For SMS: create a free Twilio trial account
"""

import smtplib
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import ALERT


class AlertSystem:
    """
    Sends emergency notifications via email and/or SMS.

    Usage:
        alerts = AlertSystem()
        alerts.send_emergency(patient_name="John", location="Bedroom")
    """

    def __init__(self):
        self.email_cfg = ALERT["email"]
        self.sms_cfg   = ALERT["sms"]
        self._sent_log: list = []

    def send_emergency(self, patient_name: str = "Patient", location: str = "Home") -> dict:
        """
        Send emergency alerts through all configured channels.

        Returns:
            dict with "email" and "sms" send status.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        subject   = f"🚨 EMERGENCY ALERT — {patient_name} needs help!"
        message   = (
            f"EMERGENCY ALERT\n"
            f"{'='*40}\n"
            f"Patient: {patient_name}\n"
            f"Location: {location}\n"
            f"Time: {timestamp}\n"
            f"{'='*40}\n"
            f"{patient_name} has triggered an emergency signal via their BCI system.\n"
            f"Please check on them immediately.\n\n"
            f"— BCI Home Automation System"
        )

        print(f"\n🚨 EMERGENCY ALERT TRIGGERED — {timestamp}")
        print(f"   Patient: {patient_name} | Location: {location}")

        results = {"email": False, "sms": False, "console": True}

        if self.email_cfg["enabled"]:
            results["email"] = self._send_email(subject, message)

        if self.sms_cfg["enabled"]:
            results["sms"] = self._send_sms(
                f"EMERGENCY: {patient_name} needs help at {location}! [{timestamp}]"
            )

        if not self.email_cfg["enabled"] and not self.sms_cfg["enabled"]:
            print("   ⚠️  No alert channels configured. Enable email/SMS in config.py or .env")
            print(f"   📢 [CONSOLE ALERT] {message}")

        self._sent_log.append({
            "timestamp":    timestamp,
            "patient":      patient_name,
            "location":     location,
            "email_sent":   results["email"],
            "sms_sent":     results["sms"],
        })

        return results

    def _send_email(self, subject: str, body: str) -> bool:
        """Send alert via SMTP email."""
        cfg = self.email_cfg
        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"]    = cfg["sender"]
            msg["To"]      = cfg["recipient"]
            msg.attach(MIMEText(body, "plain"))

            context = ssl.create_default_context()
            with smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"]) as server:
                server.ehlo()
                server.starttls(context=context)
                server.login(cfg["sender"], cfg["password"])
                server.sendmail(cfg["sender"], cfg["recipient"], msg.as_string())

            print(f"   ✅ Email sent to {cfg['recipient']}")
            return True

        except Exception as e:
            print(f"   ❌ Email failed: {e}")
            return False

    def _send_sms(self, message: str) -> bool:
        """Send alert via Twilio SMS."""
        cfg = self.sms_cfg
        try:
            from twilio.rest import Client
            client = Client(cfg["account_sid"], cfg["auth_token"])
            client.messages.create(
                body=message,
                from_=cfg["from_number"],
                to=cfg["to_number"],
            )
            print(f"   ✅ SMS sent to {cfg['to_number']}")
            return True

        except ImportError:
            print("   ⚠️  Twilio not installed: pip install twilio")
            return False
        except Exception as e:
            print(f"   ❌ SMS failed: {e}")
            return False

    def send_session_start(self, patient_name: str = "Patient"):
        """Notify caregiver that a BCI session has started."""
        if self.email_cfg["enabled"]:
            self._send_email(
                subject=f"BCI Session Started — {patient_name}",
                body=f"{patient_name}'s BCI home automation session started at "
                     f"{datetime.now().strftime('%H:%M:%S')}."
            )

    def get_log(self) -> list:
        return self._sent_log


if __name__ == "__main__":
    alert = AlertSystem()
    alert.send_emergency(patient_name="Test Patient", location="Living Room")
