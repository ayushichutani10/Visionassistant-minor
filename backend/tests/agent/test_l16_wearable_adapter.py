"""Phase L16 — Simulated Smart Glasses & Wearable Adapter Unit Tests.

Explicitly tests the simulated wearable adapter (`is_simulated=True`) without claiming
physical smart-glasses hardware testing.
"""

from __future__ import annotations

import threading
import pytest

from backend.app.services.wearable_adapter import (
    BatteryAwareScheduler,
    MockWearableAdapter,
    WearableFramePacket,
)


def _packet(frame_id: str, *, device_id: str = "sim-glasses-01", led: bool = True) -> WearableFramePacket:
    return WearableFramePacket(
        frame_id=frame_id,
        device_id=device_id,
        captured_at="2026-12-22T00:00:00+00:00",
        image_bytes=b"\xff\xd8\xff\xe0" + b"0" * 64,
        width=640,
        height=480,
        privacy_led_active=led,
        trigger="voice_query",
    )


def test_l16_mock_wearable_privacy_led_and_bounded_memory_buffer():
    adapter = MockWearableAdapter(device_id="sim-glasses-01", max_buffered_frames=2)
    assert adapter.capabilities.is_simulated is True
    assert adapter.capabilities.has_open_ear_audio is True
    assert adapter.state == "disconnected"

    # Rejects capture when privacy LED is off
    adapter.connect()
    with pytest.raises(PermissionError, match="Privacy LED"):
        adapter.receive_frame(_packet("f0", led=False))

    # Bounded ring buffer keeps only latest 2 frames (stale frame evicted)
    assert adapter.receive_frame(_packet("f1")) is True
    assert adapter.receive_frame(_packet("f2")) is True
    assert adapter.receive_frame(_packet("f3")) is True
    assert adapter.latest_frame() is not None
    assert adapter.latest_frame().frame_id == "f3"

    # Disconnect clears in-memory frame buffers
    adapter.disconnect(clear_buffers=True)
    assert adapter.latest_frame() is None
    assert adapter.state == "disconnected"


def test_l16_mock_wearable_reconnect_voice_query_and_cancellation():
    adapter = MockWearableAdapter(device_id="sim-glasses-01")
    adapter.connect()
    adapter.receive_frame(_packet("frame-101"))

    def fake_analyzer(frame: WearableFramePacket, query: str, language: str) -> dict:
        return {
            "response_text": f"Analyzed {frame.frame_id} for: {query}",
            "language": language,
        }

    reply = adapter.handle_voice_query("What am I holding?", analyzer=fake_analyzer)
    assert reply.frame_id == "frame-101"
    assert "frame-101" in reply.text
    assert len(adapter.audio_history()) == 1

    # Reconnect clears stale frame and increments counter
    assert adapter.simulate_disconnect_and_reconnect() is True
    assert adapter.reconnect_count == 1
    assert adapter.latest_frame() is None

    no_frame_reply = adapter.handle_voice_query("What is this?", analyzer=fake_analyzer)
    assert "No wearable camera frame" in no_frame_reply.text

    # Cancellation during in-flight analysis returns safe Cancelled reply
    adapter.receive_frame(_packet("frame-202"))
    entered = threading.Event()
    release = threading.Event()

    def slow_analyzer(frame, query, language):
        entered.set()
        release.wait(timeout=2.0)
        return {"response_text": "Too late"}

    result_box = []
    t = threading.Thread(
        target=lambda: result_box.append(
            adapter.handle_voice_query("Slow query", analyzer=slow_analyzer, request_id="req-cancel")
        )
    )
    t.start()
    assert entered.wait(timeout=2.0)
    assert adapter.cancel_inflight() == 1
    release.set()
    t.join(timeout=2.0)
    assert result_box[0].text == "Cancelled."


def test_l16_battery_and_thermal_aware_scheduler():
    scheduler = BatteryAwareScheduler()
    normal = scheduler.policy_for(80)
    assert normal.mode_label == "normal" and normal.awareness_enabled is True

    saver = scheduler.policy_for(28)
    assert saver.mode_label == "battery_saver" and saver.interval_seconds > normal.interval_seconds

    voice_only = scheduler.policy_for(15)
    assert voice_only.mode_label == "voice_only" and voice_only.awareness_enabled is False

    thermal = scheduler.policy_for(85, thermal_throttled=True)
    assert thermal.mode_label == "voice_only" and "warm" in (thermal.advisory or "")

    critical = scheduler.policy_for(6)
    assert critical.mode_label == "critical_pause" and critical.awareness_enabled is False
