"""Offline QCP contract tests. Never use a configured key or a live endpoint."""

from unittest.mock import Mock

import pytest
import requests

from fieldqkit import QuantumCircuit, QuantumHardwareClient
from fieldqkit.api import QCPPlatform, QCPBackendAdapter, QCPTaskAdapter
from fieldqkit.api.backend import infer_provider_from_chip
from fieldqkit.api.quantum_platform import qcp


def response(data=None, status=200, code=0):
    result = Mock(status_code=status, headers={})
    result.json.return_value = {"code": code, "data": data}
    return result


@pytest.fixture
def transport(monkeypatch):
    monkeypatch.setattr(qcp, "get_qcp_api_token", lambda: "dummy")
    monkeypatch.setenv("QCP_BASE_URL", "https://qcp.example")
    request = Mock()
    monkeypatch.setattr(requests.Session, "request", request)
    return request


def test_sparse_physical_layout(transport):
    assert infer_provider_from_chip("XGM01") == "qcp"
    assert infer_provider_from_chip("Baihua") == "quafu"
    assert infer_provider_from_chip("Simulator") == "simulator"
    transport.side_effect = [
        response({"items": [{"chip_name": "XGM01", "queue": 3}]}),
        response({
            "global_info": {"two_qubit_gate_basis": "CZ", "nqubits_available": 2},
            "priority_qubits": [[0]],
            "qubits_info": {"Q0": {"fidelity": 0}, "Q6": {"fidelity": .99}, "Q12": {"fidelity": .98}},
            "couplers_info": {
                "C0": {"qubits_index": [0, 6], "fidelity": .95},
                "C1": {"qubits_index": [6, 12], "fidelity": .98},
            },
        }),
    ]
    resolved = QCPBackendAdapter().resolve_backend(num_qubits=2)
    assert resolved.profile.topology.qubits == [6, 12]
    assert resolved.profile.topology.couplers == [(6, 12)]
    assert resolved.profile.calibration.queue_length == 3
    assert resolved.backend.priority_qubits == [[6, 12]]
    assert transport.call_count == 2


def test_sim_run_auto(transport):
    transport.side_effect = [
        response({"items": [{"chip_name": "Sim"}]}),
        response({"global_info": {"two_qubit_gate_basis": "CX", "nqubits_available": 3},
                  "simulator_info": {"coupling_map": None}}),
        response({"uuid": "test-id"}),
        response({"status": 2}),
        response({"counts": {"01": 8}}),
    ]
    client = QuantumHardwareClient()
    result = client.run_auto(QuantumCircuit(2).x(0), "demo", 2, prefer_chips="Sim",
                             shots=8, print_true=False)
    assert result.samples[0] == [[1, 0]] * 8
    assert client.chip_backend.graph.number_of_edges() == 3
    submit = transport.call_args_list[2]
    assert submit.args == ("POST", "https://qcp.example/api/v1/me/tasks")
    assert submit.kwargs["json"]["chip_name"] == "Sim"
    assert "OPENQASM 2.0" in submit.kwargs["json"]["qasm"]
    assert transport.call_args.args[1].endswith("/me/tasks/test-id/result")


@pytest.mark.parametrize("chip,c0,c1", [("XGM01", "10", "01"), ("Sim", "01", "10")])
def test_classical_order_by_device(transport, chip, c0, c1):
    # Measure the excited wire into c0, then swap the two classical destinations.
    transport.side_effect = [response({"chip_name": chip, "counts": {bits: 8}}) for bits in (c0, c1)]
    handle = qcp.ProviderTaskHandle("qcp", "a", {"platform_obj": QCPPlatform()})
    adapter = QCPTaskAdapter(client=None)
    assert adapter.fetch_result(handle) == {"count": {"10": 8}}
    assert adapter.fetch_result(handle) == {"count": {"01": 8}}


def test_idempotent_submission_and_cancel(transport, monkeypatch):
    monkeypatch.setattr(qcp.time, "sleep", lambda _: None)
    platform = QCPPlatform()
    transport.side_effect = [requests.Timeout(), response({"uuid": "a"}), requests.Timeout()]
    assert platform.submit(chip_name="Sim", qasm="test", shots=1, name="job") == "a"
    keys = [call.kwargs["headers"]["Idempotency-Key"] for call in transport.call_args_list]
    assert keys[0] and keys[0] == keys[1]
    with pytest.raises(requests.Timeout):
        platform.cancel("a")
    assert transport.call_count == 3


@pytest.mark.parametrize("status,code", [(401, 1011), (200, 3041), (302, 0)])
def test_error_not_retried(transport, status, code):
    transport.return_value = response({}, status, code)
    with pytest.raises(RuntimeError):
        QCPPlatform().get_job("a")
    assert transport.call_count == 1
    assert transport.call_args.kwargs["allow_redirects"] is False


@pytest.mark.parametrize("code,expected", [(0, "Running"), (1, "Running"), (2, "Finished"),
                                            (3, "Failed"), (4, "Canceled")])
def test_task_status(transport, code, expected):
    transport.return_value = response({"status": code})
    handle = qcp.ProviderTaskHandle("qcp", "a", {"platform_obj": QCPPlatform()})
    assert QCPTaskAdapter(client=None).query_status(handle) == expected
