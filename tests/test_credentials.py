"""Unit tests for encrypted local camera credential vault."""

from pathlib import Path

from core.credentials import CredentialVault


def test_vault_encrypts_and_decrypts_without_plaintext_leak(tmp_path: Path) -> None:
    vault_file = tmp_path / "credentials.vault.json"
    vault = CredentialVault(vault_path=vault_file)

    secret_url = "rtsp://station_admin:VillagePass#2026@192.168.10.25:554/cam/realmonitor"
    vault.store_secret("cam_north", secret_url)

    assert vault.has_secret("cam_north") is True
    raw_disk = vault_file.read_text(encoding="utf-8")
    assert "VillagePass#2026" not in raw_disk
    assert "station_admin" not in raw_disk
    assert "192.168.10.25:554" in raw_disk  # sanitized reference only

    restored = vault.load_secret("cam_north")
    assert restored == secret_url

    vault.delete_secret("cam_north")
    assert vault.has_secret("cam_north") is False
    assert vault.load_secret("cam_north") is None
