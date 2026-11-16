"""Portable preferences, restored by stable audio device identity."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys


def app_dir() -> Path:
    return Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent


def load_settings() -> tuple[dict, str | None]:
    path = app_dir() / "settings.json"
    if not path.exists():
        return {}, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("設定の形式が正しくありません")
        return data, None
    except (OSError, ValueError) as exc:
        return {}, f"設定を読み込めませんでした。機器を再選択してください: {exc}"


def save_settings(settings: dict) -> None:
    path = app_dir() / "settings.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def device_identity(device: dict) -> dict:
    return {"name": str(device.get("name", "")), "hostapi": str(device.get("hostapi_name", device.get("hostapi", "")))}


def find_device(devices: list[dict], saved: dict | None) -> int | None:
    if not isinstance(saved, dict):
        return None
    for index, device in enumerate(devices):
        if device_identity(device) == saved:
            return index
    return None
