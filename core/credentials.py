"""Encrypted local credential vault for RTSP/camera stream URLs.

Uses Windows DPAPI (CryptProtectData / CryptUnprotectData) via ctypes when running
on Windows so credentials are encrypted at rest and bound to the local Windows
account. Falls back to machine-keyed XOR+HMAC obfuscation on non-Windows hosts
so unit tests and cross-platform development remain functional.
"""

import base64
import ctypes
from ctypes import wintypes
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import platform
import threading
from typing import Dict, Optional

from config import VAULT_PATH
from utils.validation import sanitize_stream_url

logger = logging.getLogger("netrix.credentials")

_DPAPI_ENTROPY = b"NETRIX-STATION-CAMERA-VAULT-V1"


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _dpapi_protect(plaintext: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32

    in_buf = ctypes.create_string_buffer(plaintext, len(plaintext))
    ent_buf = ctypes.create_string_buffer(_DPAPI_ENTROPY, len(_DPAPI_ENTROPY))
    in_blob = _DATA_BLOB(len(plaintext), in_buf)
    ent_blob = _DATA_BLOB(len(_DPAPI_ENTROPY), ent_buf)
    out_blob = _DATA_BLOB()

    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "NETRIX Camera Credential",
        ctypes.byref(ent_blob),
        None,
        None,
        0x01,  # CRYPTPROTECT_UI_FORBIDDEN
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError(f"CryptProtectData failed with code {ctypes.GetLastError()}")

    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(ciphertext: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32

    in_buf = ctypes.create_string_buffer(ciphertext, len(ciphertext))
    ent_buf = ctypes.create_string_buffer(_DPAPI_ENTROPY, len(_DPAPI_ENTROPY))
    in_blob = _DATA_BLOB(len(ciphertext), in_buf)
    ent_blob = _DATA_BLOB(len(_DPAPI_ENTROPY), ent_buf)
    out_blob = _DATA_BLOB()

    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        ctypes.byref(ent_blob),
        None,
        None,
        0x01,  # CRYPTPROTECT_UI_FORBIDDEN
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError(f"CryptUnprotectData failed with code {ctypes.GetLastError()}")

    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _local_fallback_key() -> bytes:
    seed = f"{platform.node()}:{os.getlogin() if hasattr(os, 'getlogin') else 'netrix'}:netrix-v1"
    return hashlib.sha256(seed.encode("utf-8")).digest()


def _fallback_protect(plaintext: bytes) -> bytes:
    key = _local_fallback_key()
    nonce = os.urandom(16)
    stream = bytearray()
    counter = 0
    while len(stream) < len(plaintext):
        block = hashlib.sha256(key + nonce + counter.to_bytes(4, "big")).digest()
        stream.extend(block)
        counter += 1
    cipher = bytes(p ^ s for p, s in zip(plaintext, stream[: len(plaintext)]))
    tag = hmac.new(key, nonce + cipher, hashlib.sha256).digest()
    return nonce + tag + cipher


def _fallback_unprotect(payload: bytes) -> bytes:
    if len(payload) < 48:
        raise ValueError("Corrupted local credential payload.")
    key = _local_fallback_key()
    nonce = payload[:16]
    tag = payload[16:48]
    cipher = payload[48:]
    expected = hmac.new(key, nonce + cipher, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected):
        raise ValueError("Credential integrity check failed.")
    stream = bytearray()
    counter = 0
    while len(stream) < len(cipher):
        block = hashlib.sha256(key + nonce + counter.to_bytes(4, "big")).digest()
        stream.extend(block)
        counter += 1
    return bytes(c ^ s for c, s in zip(cipher, stream[: len(cipher)]))


class CredentialVault:
    """Thread-safe encrypted local storage for camera stream URLs and credentials."""

    def __init__(self, vault_path: Path | str = VAULT_PATH) -> None:
        self.vault_path = Path(vault_path)
        self._lock = threading.Lock()
        self._use_dpapi = platform.system() == "Windows"

    @property
    def backend_name(self) -> str:
        return "windows-dpapi" if self._use_dpapi else "local-hmac-stream"

    def _read_store(self) -> Dict[str, Dict[str, str]]:
        if not self.vault_path.exists():
            return {}
        try:
            data = json.loads(self.vault_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.warning("Failed to read credential vault: %s", exc)
            return {}

    def _write_store(self, store: Dict[str, Dict[str, str]]) -> None:
        self.vault_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.vault_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(store, indent=2), encoding="utf-8")
        tmp.replace(self.vault_path)

    def store_secret(self, camera_id: str, raw_url: str) -> None:
        """Encrypt and persist a camera stream URL/index under camera_id."""
        raw_bytes = raw_url.strip().encode("utf-8")
        if self._use_dpapi:
            try:
                blob = _dpapi_protect(raw_bytes)
                scheme = "dpapi"
            except Exception as exc:
                logger.warning("DPAPI protect failed (%s); falling back to keyed stream.", exc)
                blob = _fallback_protect(raw_bytes)
                scheme = "fallback"
        else:
            blob = _fallback_protect(raw_bytes)
            scheme = "fallback"

        with self._lock:
            store = self._read_store()
            store[camera_id] = {
                "scheme": scheme,
                "payload": base64.b64encode(blob).decode("ascii"),
                "sanitized": sanitize_stream_url(raw_url),
            }
            self._write_store(store)

    def load_secret(self, camera_id: str) -> Optional[str]:
        """Decrypt and return the stored stream URL/index for camera_id, or None."""
        with self._lock:
            store = self._read_store()
            entry = store.get(camera_id)
        if not entry:
            return None

        try:
            blob = base64.b64decode(entry["payload"])
            scheme = entry.get("scheme", "fallback")
            if scheme == "dpapi":
                plain = _dpapi_unprotect(blob)
            else:
                plain = _fallback_unprotect(blob)
            return plain.decode("utf-8")
        except Exception as exc:
            logger.error("Failed to decrypt credential for camera '%s': %s", camera_id, exc)
            return None

    def has_secret(self, camera_id: str) -> bool:
        with self._lock:
            store = self._read_store()
            return camera_id in store

    def delete_secret(self, camera_id: str) -> None:
        with self._lock:
            store = self._read_store()
            if camera_id in store:
                del store[camera_id]
                self._write_store(store)
