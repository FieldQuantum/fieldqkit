"""Direct QCP REST integration (OpenQASM 2.0, API v1)."""

from __future__ import annotations

import os
import time
from itertools import combinations
from urllib.parse import quote, urlsplit
from uuid import uuid4

import requests

from ..backend import Backend, BackendAdapter, ResolvedBackend, is_connected_coupler
from ..platform_credentials import get_qcp_api_token
from ..task import OpenQasmSubmitRequest, ProviderTaskHandle, TaskAdapter

QCP_DEFAULT_URL = "https://cloud.xoherence.com"
_STATUS = {0: "Running", 1: "Running", 2: "Finished", 3: "Failed", 4: "Canceled"}


class QCPPlatform:
    """QCP transport. Credentials stay on the configured HTTPS origin."""

    def __init__(self, api_key: str | None = None, *, base_url: str | None = None):
        url = base_url or os.getenv("QCP_BASE_URL") or QCP_DEFAULT_URL
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.query or parsed.fragment:
            raise ValueError("QCP requires an HTTPS base URL")
        self.base_url = url.rstrip("/") + "/api/v1"
        self._session = requests.Session()
        self._session.headers.update({"Authorization": f"Bearer {api_key or get_qcp_api_token()}"})

    def _request(self, method, path, *, body=None, key=None):
        # Only GET and keyed submissions are safe to replay. Never retry cancel.
        attempts = 4 if method == "GET" or key else 1
        for attempt in range(attempts):
            delay = 0.5 * 2**attempt
            try:
                response = self._session.request(
                    method, self.base_url + path, json=body, timeout=(10, 30),
                    headers={"Idempotency-Key": key} if key else {},
                    allow_redirects=False,
                )
            except (requests.Timeout, requests.ConnectionError):
                if attempt + 1 == attempts:
                    raise
            else:
                status = response.status_code
                if status != 429 and status < 500:
                    break
                if attempt + 1 == attempts:
                    response.raise_for_status()
                if status == 429:
                    retry = response.headers.get("Retry-After", "")
                    if retry.isdigit():
                        delay = int(retry)
            time.sleep(delay)

        if not 200 <= status < 300:
            raise RuntimeError(f"QCP {method} {path} failed (HTTP {status})")
        envelope = response.json()
        if not isinstance(envelope, dict) or envelope.get("code") != 0:
            code = envelope.get("code") if isinstance(envelope, dict) else None
            raise RuntimeError(f"QCP {method} {path} failed (code {code})")
        data = envelope.get("data")
        if not isinstance(data, dict):
            raise RuntimeError("QCP response missing data")
        return data

    def list_available_hardware(self):
        items = self._request("GET", "/chips")["items"]
        return [
            {"provider": "qcp", "hardware_name": item["chip_name"], "status": item.get("status"),
             "queue_length": item.get("queue"), "raw": item}
            for item in items if item.get("chip_name")
        ]

    def chip(self, name):
        return self._request("GET", "/chips/" + quote(name, safe=""))

    def submit(self, *, chip_name, qasm, shots, name, idempotency_key=None):
        data = self._request(
            "POST", "/me/tasks", key=idempotency_key or str(uuid4()),
            body={"chip_name": chip_name, "qasm": qasm, "shots": shots, "name": name},
        )
        if not data.get("uuid"):
            raise RuntimeError("QCP submission missing uuid")
        return data["uuid"]

    def get_job(self, task_id):
        return self._request("GET", "/me/tasks/" + quote(task_id, safe=""))

    def result(self, task_id):
        return self._request("GET", "/me/tasks/" + quote(task_id, safe="") + "/result")

    def cancel(self, task_id):
        return self._request("POST", "/me/tasks/" + quote(task_id, safe="") + "/cancel")


def load_qcp_chip_info(name: str, platform: QCPPlatform | None = None) -> dict:
    """Keep original wire IDs. The catalog includes inactive physical qubits."""
    data = (platform or QCPPlatform()).chip(name)
    info = data["global_info"]
    if name == "Sim":
        n = int(info["nqubits_available"])
        qubits = {f"Q{i}": {"fidelity": 1.0} for i in range(n)}
        edges = data["simulator_info"].get("coupling_map")
        if edges is None:
            edges = combinations(range(n), 2)
        couplers = {
            f"C{i}": {"qubits_index": list(pair), "fidelity": 1.0}
            for i, pair in enumerate(edges)
        }
    else:
        qubits = {k: q for k, q in data["qubits_info"].items() if q.get("fidelity", 0) > 0}
        couplers = {
            k: c for k, c in data["couplers_info"].items()
            if is_connected_coupler(c) and all(f"Q{i}" in qubits for i in c["qubits_index"])
        }
    if not qubits:
        raise RuntimeError(f"QCP {name} has no usable qubits")
    priority = [group for group in data.get("priority_qubits", [])
                if group and all(f"Q{i}" in qubits for i in group)]
    return {**data, "chip_name": name, "qubits_info": qubits, "couplers_info": couplers,
            "priority_qubits": priority}


class QCPBackendAdapter(BackendAdapter):
    provider = "qcp"
    default_hardware_name = "XGM01"

    def __init__(self, *, platform_obj: QCPPlatform | None = None):
        self._platform = platform_obj or QCPPlatform()

    def _build_backend(self, name, *, num_qubits, profile=None):
        if profile is not None:
            return Backend(profile.raw_info)
        return Backend(load_qcp_chip_info(name, self._platform))


class QCPTaskAdapter(TaskAdapter):
    provider = "qcp"

    def __init__(self, client):
        self.client = client

    def submit_openqasm(self, submit_request: OpenQasmSubmitRequest, backend: ResolvedBackend):
        platform = backend.metadata["platform_obj"]
        task_id = platform.submit(
            chip_name=submit_request.chip_name, name=submit_request.name,
            qasm=submit_request.qasm, shots=submit_request.shots,
        )
        return ProviderTaskHandle(
            self.provider, task_id,
            {"platform_obj": platform, "chip_name": submit_request.chip_name},
        )

    def query_status(self, handle):
        job = handle.payload["platform_obj"].get_job(handle.task_id)
        return _STATUS[int(job["status"])]

    def fetch_result(self, handle):
        result = handle.payload["platform_obj"].result(handle.task_id)
        counts = result.get("counts")
        if not isinstance(counts, dict) or not counts:
            raise RuntimeError("QCP result missing counts")
        # Swapping classical destinations confirms c0 is leftmost on XGM01,
        # but rightmost on the Aer-backed Sim. Normalize only the latter.
        chip = result.get("chip_name") or handle.payload["chip_name"]
        if chip == "Sim":
            counts = {bits[::-1]: count for bits, count in counts.items()}
        return {"count": counts}

    def cancel_task(self, handle):
        handle.payload["platform_obj"].cancel(handle.task_id)
