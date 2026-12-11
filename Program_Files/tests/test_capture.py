"""Tests for import.py (capture pipeline). No hardware, network or .env needed.

Run from Program_Files/:  python -m pytest tests -q
"""
import importlib.util
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "import.py"


def load_module():
    # "import" is a Python keyword, so the file is loaded by path.
    spec = importlib.util.spec_from_file_location("csi_import", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def cap(monkeypatch):
    # Never let a test read the real .env.
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    for k in ["SUPABASE_URL", "SUPABASE_ANON_KEY", "ACTIVITY_API_URL",
              "PRESENCE_API_URL", "CSI_OUTPUT_DIR"]:
        monkeypatch.delenv(k, raising=False)
    return load_module()


def original_frame_to_image(payload: bytes) -> np.ndarray:
    """Verbatim maths from import.py before the change (commit 2616f79)."""
    frame_array = np.frombuffer(payload, dtype=np.uint8)
    csi_matrix = frame_array.reshape((400, 52)).T
    csi_norm = cv2.normalize(csi_matrix, None, 0, 255, cv2.NORM_MINMAX)
    return np.uint8(csi_norm)


def test_import_has_no_side_effects(cap):
    assert cap.supabase is None
    assert cap.BASE_OUTPUT_FOLDER == ""
    assert cap.SESSION_ID == ""


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_png_maths_unchanged_golden(cap, seed):
    rng = np.random.default_rng(seed)
    payload = rng.integers(0, 120, size=52 * 400, dtype=np.uint8).tobytes()
    new = cap.frame_to_image(payload)
    old = original_frame_to_image(payload)
    assert new.shape == (52, 400) and new.dtype == np.uint8
    assert np.array_equal(new, old)


def test_png_maths_constant_frame(cap):
    payload = bytes([7]) * (52 * 400)
    assert np.array_equal(cap.frame_to_image(payload), original_frame_to_image(payload))


def test_crc16_ccitt_false_check_value(cap):
    assert cap.crc16(b"123456789") == 0x29B1


def test_frame_filename_unique_and_safe(cap):
    a = cap.frame_filename("20261211-101500", "COM3", 7)
    b = cap.frame_filename("20261211-101500", "/dev/ttyUSB0", 7)
    assert a == "20261211-101500_COM3_000007"
    assert b == "20261211-101500_dev-ttyUSB0_000007"
    assert cap.frame_filename("20261211-101501", "COM3", 7) != a


class FakeSerial:
    def __init__(self, data: bytes):
        self.data = bytearray(data)

    @property
    def in_waiting(self):
        return len(self.data)

    def read(self, n):
        out = bytes(self.data[:n])
        del self.data[:n]
        return out


def build_frame(cap, payload: bytes, corrupt_crc=False) -> bytes:
    crc = cap.crc16(payload) ^ (1 if corrupt_crc else 0)
    return (b"START" + struct.pack(">H", len(payload)) + payload
            + struct.pack(">H", crc) + b"END")


def test_frame_reader_skips_logs_and_bad_crc(cap):
    import logging
    good = bytes(range(256)) * (52 * 400 // 256) + bytes(52 * 400 % 256)
    stream = (b"I (123) CSI_MAIN: Frame sent\n"
              + build_frame(cap, good, corrupt_crc=True)
              + b"junk"
              + build_frame(cap, good))
    reader = cap.FrameReader(FakeSerial(stream), logging.getLogger("t"))
    assert reader.read_frame() is None          # bad CRC dropped
    assert reader.read_frame() == good          # next frame recovered


def test_model_first_and_supabase_optional(cap, tmp_path, monkeypatch):
    import logging
    calls = []
    monkeypatch.setattr(cap, "ACTIVITY_API_URL", "http://m/predict/activity")
    monkeypatch.setattr(cap, "PRESENCE_API_URL", "http://m/predict/presence")
    monkeypatch.setattr(cap, "call_model_api", lambda url, fp: calls.append(url) or {"label": "x"})
    monkeypatch.setattr(cap, "upload_image", lambda fp: calls.append("upload") or "csi/x.png")
    monkeypatch.setattr(cap, "save_prediction_row", lambda *a: calls.append("row"))
    f = tmp_path / "a.png"
    f.write_bytes(b"x")
    run_now = lambda fn, *a: fn(*a)

    monkeypatch.setattr(cap, "supabase", None)
    cap.background_upload_and_infer(f, 1, logging.getLogger("t"), submit_upload=run_now)
    assert calls == ["http://m/predict/activity", "http://m/predict/presence"]

    calls.clear()
    monkeypatch.setattr(cap, "supabase", object())
    cap.background_upload_and_infer(f, 2, logging.getLogger("t"), submit_upload=run_now)
    assert calls == ["http://m/predict/activity", "http://m/predict/presence", "upload", "row"]


def test_blocked_supabase_does_not_delay_next_model_call(cap, tmp_path, monkeypatch):
    import logging
    import threading
    from concurrent.futures import ThreadPoolExecutor
    gate = threading.Event()
    model_calls = []
    monkeypatch.setattr(cap, "call_model_api", lambda url, fp: model_calls.append(fp.name) or {})
    monkeypatch.setattr(cap, "upload_image", lambda fp: gate.wait(5) or "x")
    monkeypatch.setattr(cap, "save_prediction_row", lambda *a: None)
    monkeypatch.setattr(cap, "supabase", object())
    uploads = ThreadPoolExecutor(max_workers=2)
    log = logging.getLogger("t")
    try:
        cap.background_upload_and_infer(tmp_path / "1.png", 1, log, submit_upload=uploads.submit)
        cap.background_upload_and_infer(tmp_path / "2.png", 2, log, submit_upload=uploads.submit)
        # Both frames reached the model while the first upload is still blocked.
        assert model_calls == ["1.png", "1.png", "2.png", "2.png"]
    finally:
        gate.set()
        uploads.shutdown(wait=True)


def test_latest_frame_sender_keeps_newest_and_order(cap):
    import logging
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    release = threading.Event()
    done = []

    def process(fp, n):
        if n == 1:
            release.wait(5)          # model busy on frame 1
        done.append(n)

    ex = ThreadPoolExecutor(max_workers=1)
    sender = cap.LatestFrameSender(ex, process, logging.getLogger("t"))
    for n in range(1, 6):            # frames 2..5 arrive while 1 is busy
        sender.offer(Path(f"{n}.png"), n)
    release.set()
    deadline = time.time() + 5
    while len(done) < 2 and time.time() < deadline:
        time.sleep(0.01)
    ex.shutdown(wait=True)
    assert done == [1, 5]            # newest waiting frame sent, older skipped


def test_model_failure_skips_upload(cap, tmp_path, monkeypatch):
    import logging
    import requests
    calls = []

    def boom(url, fp):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(cap, "call_model_api", boom)
    monkeypatch.setattr(cap, "upload_image", lambda fp: calls.append("upload"))
    monkeypatch.setattr(cap, "supabase", object())
    cap.background_upload_and_infer(tmp_path / "a.png", 1, logging.getLogger("t"))
    assert calls == []


def test_load_config_without_supabase(cap, monkeypatch, tmp_path):
    monkeypatch.setenv("ACTIVITY_API_URL", "http://m/predict/activity")
    monkeypatch.setenv("PRESENCE_API_URL", "http://m/predict/presence")
    monkeypatch.setenv("CSI_OUTPUT_DIR", str(tmp_path))
    cap.load_config()
    assert cap.supabase is None
    assert cap.BASE_OUTPUT_FOLDER == str(tmp_path)
    assert len(cap.SESSION_ID) == len("20261211-101500")


def test_load_config_requires_model_urls(cap):
    with pytest.raises(RuntimeError):
        cap.load_config()
