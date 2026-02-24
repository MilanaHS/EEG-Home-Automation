"""
home_automation/device_controller.py
Controls smart home appliances via MQTT.
Falls back to console simulation when no MQTT broker is available.
"""

import json
import time
from datetime import datetime
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import HOME


class DeviceController:
    """
    Sends ON/OFF commands to smart home devices via MQTT.

    Falls back to simulated console output if MQTT is unavailable.
    Compatible with Home Assistant, openHAB, Tasmota, etc.

    Usage:
        ctrl = DeviceController()
        ctrl.connect()
        ctrl.toggle(device)
    """

    def __init__(self):
        self._client    = None
        self._connected = False
        self._simulation_mode = False
        self._action_log: list = []

    def connect(self):
        """Connect to MQTT broker. Falls back to simulation if unavailable."""
        try:
            import paho.mqtt.client as mqtt
            cfg = HOME

            self._client = mqtt.Client(client_id="bci_controller")
            self._client.on_connect    = self._on_connect
            self._client.on_disconnect = self._on_disconnect

            if cfg.get("mqtt_username"):
                self._client.username_pw_set(cfg["mqtt_username"], cfg["mqtt_password"])

            self._client.connect(cfg["mqtt_broker"], cfg["mqtt_port"], keepalive=60)
            self._client.loop_start()
            time.sleep(1.0)

            if self._connected:
                print(f"🏠 MQTT connected: {cfg['mqtt_broker']}:{cfg['mqtt_port']}")
            else:
                raise ConnectionRefusedError("MQTT broker not responding")

        except Exception as e:
            print(f"⚠️  MQTT unavailable ({e}). Running in simulation mode.")
            self._simulation_mode = True

    def _on_connect(self, client, userdata, flags, rc):
        self._connected = (rc == 0)

    def _on_disconnect(self, client, userdata, rc):
        self._connected = False

    def toggle(self, device: dict, state: str = "ON") -> bool:
        """
        Send command to a device.

        Args:
            device: Device dict from HOME["devices"]
            state:  "ON" | "OFF" | "TOGGLE"

        Returns:
            True if command sent successfully.
        """
        topic   = device["topic"]
        name    = device["name"]
        icon    = device.get("icon", "")
        payload = json.dumps({"state": state, "timestamp": datetime.now().isoformat()})

        print(f"\n  🏠 Device Command: {icon} {name} → {state}")

        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "device":    name,
            "topic":     topic,
            "state":     state,
        }

        if self._simulation_mode:
            print(f"     [SIM] MQTT Publish → topic: {topic} | payload: {payload}")
            log_entry["mode"] = "simulation"
            self._action_log.append(log_entry)
            return True

        try:
            result = self._client.publish(topic, payload, qos=1)
            result.wait_for_publish(timeout=2.0)
            print(f"     ✅ Published to {topic}")
            log_entry["mode"] = "mqtt"
            self._action_log.append(log_entry)
            return True
        except Exception as e:
            print(f"     ❌ Publish failed: {e}")
            return False

    def turn_on(self, device: dict) -> bool:
        return self.toggle(device, state="ON")

    def turn_off(self, device: dict) -> bool:
        return self.toggle(device, state="OFF")

    def get_action_log(self) -> list:
        """Return the list of all actions taken in this session."""
        return self._action_log

    def print_session_summary(self):
        """Print a summary of all device actions in this session."""
        if not self._action_log:
            print("📋 No device actions in this session.")
            return

        print("\n" + "="*50)
        print("  SESSION SUMMARY")
        print("="*50)
        for entry in self._action_log:
            ts = entry["timestamp"].split("T")[1][:8]
            print(f"  [{ts}] {entry['device']:<25} → {entry['state']}")
        print("="*50)

    def disconnect(self):
        """Gracefully disconnect from MQTT broker."""
        if self._client and self._connected:
            self._client.loop_stop()
            self._client.disconnect()
            print("🏠 MQTT disconnected.")


if __name__ == "__main__":
    ctrl = DeviceController()
    ctrl.connect()

    for device in HOME["devices"][:2]:
        ctrl.turn_on(device)
        time.sleep(0.5)

    ctrl.print_session_summary()
    ctrl.disconnect()
