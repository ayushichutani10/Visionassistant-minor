"""Hardware-independent Smart Glasses & Wearable Adapter Interface (Phase L16).

Defines a clean, privacy-first contract between future eye-level wearable cameras / smart
glasses / Bluetooth companions and the existing VisionAssistant backend pipeline:

- No raw wearable camera frames are persisted to disk by default (in-memory bounded queue).
- Privacy LED enforcement: when a device declares `has_privacy_led=True`, frames are only
  accepted while the visible privacy LED is confirmed active.
- Battery-aware scheduling automatically reduces passive awareness sampling under low battery
  and falls back to explicit voice/button-on-demand queries below critical thresholds.
- Clean connect, disconnect, reconnect, and in-flight cancellation lifecycle.
- `MockWearableAdapter` explicitly declares `is_simulated = True` so automated tests never
  misrepresent simulated hardware as physical smart-glasses testing.
"""

from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Literal, Protocol

WearableKind = Literal["smart_glasses", "clip_camera", "bluetooth_audio", "mobile_companion"]
WearableTransport = Literal["wifi_local", "ble_control_wifi_frame", "usb", "mock"]
WearableState = Literal["disconnected", "connecting", "connected", "reconnecting", "paused", "stopped"]
FrameTrigger = Literal["voice_query", "button_press", "periodic_awareness"]

MAX_WEARABLE_FRAME_BYTES = 10 * 1024 * 1024  # Match existing 10 MB backend upload cap


@dataclass(frozen=True)
class WearableDeviceCapabilities:
    device_id: str
    device_kind: WearableKind
    display_name: str
    camera_fov_deg: float
    max_resolution: tuple[int, int]
    has_microphone: bool = True
    has_open_ear_audio: bool = True
    has_privacy_led: bool = True
    has_hardware_button: bool = True
    transport: WearableTransport = "ble_control_wifi_frame"
    is_simulated: bool = False


@dataclass(frozen=True)
class WearableFramePacket:
    frame_id: str
    device_id: str
    captured_at: str
    image_bytes: bytes
    width: int
    height: int
    mime_type: str = "image/jpeg"
    privacy_led_active: bool = True
    trigger: FrameTrigger = "voice_query"


@dataclass(frozen=True)
class WearableAudioReply:
    reply_id: str
    text: str
    language: str
    frame_id: str | None
    interrupt_previous: bool = True
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass(frozen=True)
class SamplingPolicy:
    awareness_enabled: bool
    interval_seconds: float | None
    mode_label: Literal["normal", "battery_saver", "voice_only", "critical_pause"]
    advisory: str | None = None


class BatteryAwareScheduler:
    """Computes bounded frame-sampling intervals based on wearable battery & thermal state."""

    def __init__(
        self,
        *,
        normal_interval_s: float = 4.0,
        saver_interval_s: float = 9.0,
        saver_threshold_pct: int = 35,
        voice_only_threshold_pct: int = 20,
        critical_threshold_pct: int = 10,
    ) -> None:
        self.normal_interval_s = normal_interval_s
        self.saver_interval_s = saver_interval_s
        self.saver_threshold_pct = saver_threshold_pct
        self.voice_only_threshold_pct = voice_only_threshold_pct
        self.critical_threshold_pct = critical_threshold_pct

    def policy_for(self, battery_percent: int, *, thermal_throttled: bool = False) -> SamplingPolicy:
        pct = max(0, min(100, int(battery_percent)))
        if pct < self.critical_threshold_pct:
            return SamplingPolicy(
                awareness_enabled=False,
                interval_seconds=None,
                mode_label="critical_pause",
                advisory="Wearable battery is critically low. Continuous vision is paused.",
            )
        if thermal_throttled or pct < self.voice_only_threshold_pct:
            return SamplingPolicy(
                awareness_enabled=False,
                interval_seconds=None,
                mode_label="voice_only",
                advisory=(
                    "Wearable is warm; switched to voice-on-demand mode."
                    if thermal_throttled
                    else "Wearable battery is low; switched to voice-on-demand mode."
                ),
            )
        if pct < self.saver_threshold_pct:
            return SamplingPolicy(
                awareness_enabled=True,
                interval_seconds=self.saver_interval_s,
                mode_label="battery_saver",
                advisory="Battery saver active; reducing background camera checks.",
            )
        return SamplingPolicy(
            awareness_enabled=True,
            interval_seconds=self.normal_interval_s,
            mode_label="normal",
            advisory=None,
        )


class WearableAdapter(Protocol):
    @property
    def capabilities(self) -> WearableDeviceCapabilities: ...

    @property
    def state(self) -> WearableState: ...

    def connect(self) -> bool: ...
    def disconnect(self, *, clear_buffers: bool = True) -> None: ...
    def receive_frame(self, packet: WearableFramePacket) -> bool: ...
    def latest_frame(self) -> WearableFramePacket | None: ...
    def send_audio_response(self, reply: WearableAudioReply) -> bool: ...
    def cancel_inflight(self) -> int: ...


class MockWearableAdapter:
    """Reference simulated smart-glasses adapter for automated testing and integration demos.

    Explicitly sets `capabilities.is_simulated = True`. Keeps frames strictly in a bounded
    in-memory ring buffer (`max_buffered_frames=2`) so stale frames are evicted immediately
    and no raw images are written to disk.
    """

    def __init__(
        self,
        *,
        device_id: str = "sim-glasses-01",
        battery_percent: int = 85,
        require_privacy_led: bool = True,
        max_buffered_frames: int = 2,
    ) -> None:
        self._capabilities = WearableDeviceCapabilities(
            device_id=device_id,
            device_kind="smart_glasses",
            display_name="Simulated Accessibility Smart Glasses",
            camera_fov_deg=92.0,
            max_resolution=(1280, 720),
            has_microphone=True,
            has_open_ear_audio=True,
            has_privacy_led=True,
            has_hardware_button=True,
            transport="mock",
            is_simulated=True,
        )
        self._lock = threading.Lock()
        self._state: WearableState = "disconnected"
        self._battery_percent = max(0, min(100, int(battery_percent)))
        self._thermal_throttled = False
        self._require_privacy_led = require_privacy_led
        self._frames: deque[WearableFramePacket] = deque(maxlen=max(1, max_buffered_frames))
        self._audio_log: list[WearableAudioReply] = []
        self._inflight_request_ids: set[str] = set()
        self._cancelled_request_ids: set[str] = set()
        self._scheduler = BatteryAwareScheduler()
        self._reconnect_count = 0

    @property
    def capabilities(self) -> WearableDeviceCapabilities:
        return self._capabilities

    @property
    def state(self) -> WearableState:
        with self._lock:
            return self._state

    @property
    def battery_percent(self) -> int:
        with self._lock:
            return self._battery_percent

    @property
    def reconnect_count(self) -> int:
        with self._lock:
            return self._reconnect_count

    def sampling_policy(self) -> SamplingPolicy:
        with self._lock:
            return self._scheduler.policy_for(
                self._battery_percent,
                thermal_throttled=self._thermal_throttled,
            )

    def set_device_health(self, *, battery_percent: int | None = None, thermal_throttled: bool | None = None) -> SamplingPolicy:
        with self._lock:
            if battery_percent is not None:
                self._battery_percent = max(0, min(100, int(battery_percent)))
            if thermal_throttled is not None:
                self._thermal_throttled = bool(thermal_throttled)
            return self._scheduler.policy_for(
                self._battery_percent,
                thermal_throttled=self._thermal_throttled,
            )

    def connect(self) -> bool:
        with self._lock:
            if self._state == "reconnecting":
                self._reconnect_count += 1
            self._state = "connected"
            return True

    def simulate_disconnect_and_reconnect(self) -> bool:
        with self._lock:
            self._state = "reconnecting"
            self._frames.clear()
        return self.connect()

    def disconnect(self, *, clear_buffers: bool = True) -> None:
        with self._lock:
            self._state = "disconnected"
            if clear_buffers:
                self._frames.clear()
            self._inflight_request_ids.clear()

    def receive_frame(self, packet: WearableFramePacket) -> bool:
        if not packet.image_bytes or len(packet.image_bytes) > MAX_WEARABLE_FRAME_BYTES:
            raise ValueError("Wearable frame must be non-empty and within 10 MB limit.")
        if packet.device_id != self._capabilities.device_id:
            raise ValueError("Wearable frame device_id does not match connected adapter.")
        if self._require_privacy_led and self._capabilities.has_privacy_led and not packet.privacy_led_active:
            raise PermissionError("Privacy LED must be active before accepting wearable camera frames.")
        with self._lock:
            if self._state != "connected":
                return False
            self._frames.append(packet)
            return True

    def latest_frame(self) -> WearableFramePacket | None:
        with self._lock:
            return self._frames[-1] if self._frames else None

    def send_audio_response(self, reply: WearableAudioReply) -> bool:
        with self._lock:
            if self._state != "connected":
                return False
            self._audio_log.append(reply)
            return True

    def audio_history(self) -> tuple[WearableAudioReply, ...]:
        with self._lock:
            return tuple(self._audio_log)

    def cancel_inflight(self) -> int:
        with self._lock:
            count = len(self._inflight_request_ids)
            self._cancelled_request_ids.update(self._inflight_request_ids)
            self._inflight_request_ids.clear()
            return count

    def handle_voice_query(
        self,
        query: str,
        *,
        language: str = "en",
        analyzer: Callable[[WearableFramePacket, str, str], dict[str, Any]],
        request_id: str | None = None,
    ) -> WearableAudioReply:
        """Route a wearable voice query + latest in-memory frame through an authorized analyzer."""
        rid = request_id or f"wear-{uuid.uuid4().hex[:8]}"
        frame = self.latest_frame()
        if self.state != "connected":
            raise RuntimeError("Wearable device is not connected.")
        if frame is None:
            reply = WearableAudioReply(
                reply_id=rid,
                text="No wearable camera frame is available yet. Please try again.",
                language=language,
                frame_id=None,
            )
            self.send_audio_response(reply)
            return reply

        with self._lock:
            self._inflight_request_ids.add(rid)
        try:
            result = analyzer(frame, query, language)
            with self._lock:
                cancelled = rid in self._cancelled_request_ids
                self._inflight_request_ids.discard(rid)
                self._cancelled_request_ids.discard(rid)
            if cancelled:
                return WearableAudioReply(
                    reply_id=rid,
                    text="Cancelled.",
                    language=language,
                    frame_id=frame.frame_id,
                )
            text = str(result.get("response_text") or "").strip() or "I could not analyze that view clearly."
            reply = WearableAudioReply(
                reply_id=rid,
                text=text,
                language=str(result.get("language") or language),
                frame_id=frame.frame_id,
            )
            self.send_audio_response(reply)
            return reply
        except Exception:
            with self._lock:
                self._inflight_request_ids.discard(rid)
            raise
