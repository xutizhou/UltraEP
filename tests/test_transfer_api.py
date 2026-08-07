import sys
import types

import pytest
import torch


# The public Python API can be tested without building the CUDA extension.  The
# real distributed transfer path remains covered by test_e2e.py.
if "ultra_ep._C" not in sys.modules:
    fake_extension = types.ModuleType("ultra_ep._C")

    class _FakeCEvent:
        def __init__(self):
            self.wait_count = 0

        def current_stream_wait(self):
            self.wait_count += 1

    fake_extension.EventHandle = _FakeCEvent
    sys.modules["ultra_ep._C"] = fake_extension

from ultra_ep import EXTERNAL_PLACEMENT_TRANSFER_API_VERSION
from ultra_ep.manager import Manager
from ultra_ep.transfer import (
    CollectedExpertLoads,
    ReplicaStagingBuffers,
    TransferredExperts,
)


def test_external_placement_transfer_api_version_is_exported():
    assert EXTERNAL_PLACEMENT_TRANSFER_API_VERSION == 2


def test_collected_expert_loads_waits_and_returns_public_view():
    class _ReadyEvent:
        def __init__(self):
            self.wait_count = 0

        def current_stream_wait(self):
            self.wait_count += 1

    event = _ReadyEvent()
    loads = torch.arange(6, dtype=torch.int32).view(2, 3)
    collected = CollectedExpertLoads(event, loads)

    assert collected.current_stream_wait() is loads
    assert event.wait_count == 1


def test_transferred_experts_waits_and_keeps_public_buffers():
    class _ReadyEvent:
        def __init__(self):
            self.wait_count = 0

        def current_stream_wait(self):
            self.wait_count += 1

    event = _ReadyEvent()
    placement = (torch.zeros(1, dtype=torch.int32),)
    buffers = ReplicaStagingBuffers(
        fc1_weight=torch.empty(2, 3),
        fc2_weight=torch.empty(2, 5),
        fc1_weight_scale=None,
        fc2_weight_scale=None,
    )
    event.extra_tensors = placement
    transferred = TransferredExperts(event, buffers)

    transferred.current_stream_wait()

    assert event.wait_count == 1
    assert transferred.buffers is buffers
    assert transferred.ready_event.extra_tensors is placement


def test_outgoing_transfer_waits_for_exact_incoming_epoch_on_device_callback():
    class _ReadyEvent:
        def __init__(self):
            self.wait_count = 0

        def current_stream_wait(self):
            self.wait_count += 1

    event = _ReadyEvent()
    buffers = ReplicaStagingBuffers(
        fc1_weight=torch.empty(2, 3),
        fc2_weight=torch.empty(2, 5),
        fc1_weight_scale=None,
        fc2_weight_scale=None,
    )
    acquired_epochs = []
    transferred = TransferredExperts(
        event,
        buffers,
        completion_scope="outgoing",
        transfer_epoch=17,
        _wait_for_incoming=acquired_epochs.append,
    )

    transferred.current_stream_wait()
    assert event.wait_count == 1
    assert acquired_epochs == []

    transferred.current_stream_wait_for_incoming()
    assert event.wait_count == 2
    assert acquired_epochs == [17]


def test_global_transfer_incoming_wait_is_its_ready_event():
    class _ReadyEvent:
        def __init__(self):
            self.wait_count = 0

        def current_stream_wait(self):
            self.wait_count += 1

    event = _ReadyEvent()
    buffers = ReplicaStagingBuffers(
        fc1_weight=torch.empty(0),
        fc2_weight=torch.empty(0),
        fc1_weight_scale=None,
        fc2_weight_scale=None,
    )
    transferred = TransferredExperts(event, buffers)

    transferred.current_stream_wait_for_incoming()
    assert event.wait_count == 1


def test_outgoing_transfer_requires_epoch_and_incoming_wait():
    buffers = ReplicaStagingBuffers(
        fc1_weight=torch.empty(0),
        fc2_weight=torch.empty(0),
        fc1_weight_scale=None,
        fc2_weight_scale=None,
    )
    with pytest.raises(ValueError, match="requires a transfer epoch"):
        TransferredExperts(object(), buffers, completion_scope="outgoing")


def test_normalize_expert_tensors_accepts_stacked_rows_and_validates_layout():
    stacked = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    rows = Manager._normalize_expert_tensors(
        stacked,
        name="weights",
        count=3,
        dtype=torch.float32,
        numel=4,
        device=torch.device("cpu"),
    )
    assert len(rows) == 3
    assert all(row.is_contiguous() for row in rows)
    assert all(
        row.untyped_storage().data_ptr() == stacked.untyped_storage().data_ptr()
        for row in rows
    )

    with pytest.raises(ValueError, match="must contain 2 experts"):
        Manager._normalize_expert_tensors(
            stacked,
            name="weights",
            count=2,
            dtype=torch.float32,
            numel=4,
            device=torch.device("cpu"),
        )
    with pytest.raises(TypeError, match="must use"):
        Manager._normalize_expert_tensors(
            stacked,
            name="weights",
            count=3,
            dtype=torch.bfloat16,
            numel=4,
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="must be contiguous"):
        Manager._normalize_expert_tensors(
            torch.arange(24, dtype=torch.float32).reshape(3, 4, 2)[:, :, 0],
            name="weights",
            count=3,
            dtype=torch.float32,
            numel=4,
            device=torch.device("cpu"),
        )


def test_load_collection_validates_public_inputs_before_runtime_call():
    manager = object.__new__(Manager)
    manager.runtime = object()
    manager.num_global_logical_experts = 3
    manager.device = 0

    with pytest.raises(TypeError, match="local_loads must be a torch.Tensor"):
        manager.collect_loads([1, 2, 3])
    with pytest.raises(TypeError, match="local_loads must use torch.int32"):
        manager.collect_loads(torch.zeros(3, dtype=torch.int64))
    with pytest.raises(ValueError, match="local_loads must have shape"):
        manager.collect_loads(torch.zeros(2, dtype=torch.int32))
    with pytest.raises(ValueError, match="local_loads must be on cuda:0"):
        manager.collect_loads(torch.zeros(3, dtype=torch.int32))

    with pytest.raises(TypeError, match="topk_ids must be a torch.Tensor"):
        manager.collect_topk_loads([[0, 1]])
    with pytest.raises(TypeError, match="topk_ids must use torch.int64"):
        manager.collect_topk_loads(torch.zeros((1, 2), dtype=torch.int32))
    with pytest.raises(ValueError, match="topk_ids must have shape"):
        manager.collect_topk_loads(torch.zeros(2, dtype=torch.int64))
    with pytest.raises(ValueError, match="topk_ids must be on cuda:0"):
        manager.collect_topk_loads(torch.zeros((1, 2), dtype=torch.int64))


def test_close_is_explicit_and_idempotent():
    class _Closable:
        def __init__(self):
            self.close_count = 0

        def close(self):
            self.close_count += 1

    class _Runtime:
        def __init__(self):
            self.destroy_count = 0

        def destroy(self):
            self.destroy_count += 1

    manager = object.__new__(Manager)
    runtime = _Runtime()
    profiler = _Closable()
    manager.runtime = runtime
    manager._load_profiler = profiler
    manager._comm_stream = object()
    manager._expert_loads_per_rank = object()
    manager._replica_staging_buffers = object()
    manager.real_num_alloc_layers = 2
    manager._registered_master_tensors = [object(), object()]

    manager.close()
    manager.close()

    assert runtime.destroy_count == 1
    assert profiler.close_count == 1
    assert manager.runtime is None
    assert manager._expert_loads_per_rank is None
    assert manager._registered_master_tensors == [None, None]
    with pytest.raises(RuntimeError, match="closed"):
        _ = manager.replica_staging_buffers
