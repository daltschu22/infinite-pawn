"""Optional client for a Spark GPU workload mode switcher."""

from __future__ import annotations

import time
from typing import Any

import requests


class SparkModeClient:
    """Talks to a LAN Spark Mode Switch service (e.g. port 8766) when configured."""

    def __init__(self, base_url: str, timeout: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.base_url)

    def status(self) -> dict[str, Any]:
        if not self.configured:
            return {"configured": False, "mode": "unmanaged", "working": False, "ready": {}}
        resp = requests.get(f"{self.base_url}/status", timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        data["configured"] = True
        return data

    def current_mode(self) -> str:
        st = self.status()
        return str(st.get("mode") or "unknown")

    def is_ready(self, mode: str) -> bool:
        if not self.configured:
            return True
        st = self.status()
        if st.get("working"):
            return False
        ready_map = st.get("ready") or {}
        if mode in ready_map:
            return bool(ready_map[mode])
        return st.get("mode") == mode

    def switch_to(self, target_mode: str, wait_timeout: float = 240.0) -> dict[str, Any]:
        if not self.configured:
            return {"mode": target_mode, "unmanaged": True}
        st = self.status()
        if st.get("mode") == target_mode and not st.get("working") and (st.get("ready") or {}).get(target_mode, True):
            return st
        resp = requests.post(
            f"{self.base_url}/switch",
            json={"target": target_mode},
            timeout=15.0,
        )
        resp.raise_for_status()
        deadline = time.time() + wait_timeout
        while time.time() < deadline:
            time.sleep(2.0)
            st = self.status()
            if st.get("error"):
                raise RuntimeError(f"Spark mode switch to {target_mode} failed: {st['error']}")
            if not st.get("working") and st.get("mode") == target_mode:
                ready_map = st.get("ready") or {}
                if ready_map.get(target_mode, True):
                    return st
        raise TimeoutError(f"Timed out waiting for Spark mode {target_mode} to become ready")
