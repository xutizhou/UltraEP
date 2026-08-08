"""Distributed correctness smoke test for the external placement transfer API."""

import os

import torch
import torch.distributed as dist

from ultra_ep import Manager


def _value(physical_id: int, numel: int, dtype: torch.dtype) -> torch.Tensor:
    values = torch.arange(numel, device="cuda", dtype=torch.float32)
    return (values + physical_id * 17).to(dtype)


def _placement(world_size: int, local_masters: int, local_replicas: int):
    local_physical = local_masters + local_replicas
    num_logical = world_size * local_masters
    physical_to_logical = torch.empty(
        world_size * local_physical, dtype=torch.int32, device="cuda"
    )
    logical_to_physical = torch.full(
        (num_logical, world_size), -1, dtype=torch.int32, device="cuda"
    )
    counts = torch.ones(num_logical, dtype=torch.int32, device="cuda")

    for rank in range(world_size):
        physical_base = rank * local_physical
        logical_base = rank * local_masters
        for local_id in range(local_masters):
            logical_id = logical_base + local_id
            physical_id = physical_base + local_id
            physical_to_logical[physical_id] = logical_id
            logical_to_physical[logical_id, 0] = physical_id
        for replica_id in range(local_replicas):
            logical_id = (rank + replica_id + 1) % num_logical
            physical_id = physical_base + local_masters + replica_id
            physical_to_logical[physical_id] = logical_id
            offset = int(counts[logical_id].item())
            logical_to_physical[logical_id, offset] = physical_id
            counts[logical_id] += 1
    return physical_to_logical, logical_to_physical, counts


def main() -> None:
    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    group = dist.group.WORLD

    local_masters = 2
    local_replicas = 1
    local_physical = local_masters + local_replicas
    fc1_numel, fc2_numel = 32, 16
    scale1_numel, scale2_numel = 4, 2
    manager = Manager(
        group=group,
        num_layers=1,
        num_local_master_experts=local_masters,
        num_local_redundant_experts=local_replicas,
        expert_fc1_numel=fc1_numel,
        expert_fc2_numel=fc2_numel,
        is_train=False,
        explicitly_destroy=True,
        weight_data_dtype=torch.bfloat16,
        weight_scale_dtype=torch.float32,
        expert_fc1_weight_scale_numel=scale1_numel,
        expert_fc2_weight_scale_numel=scale2_numel,
    )

    physical_base = dist.get_rank() * local_physical
    fc1 = torch.stack(
        [
            _value(physical_base + i, fc1_numel, torch.bfloat16)
            for i in range(local_masters)
        ]
        + [torch.full((fc1_numel,), -1, dtype=torch.bfloat16, device="cuda")]
    )
    fc2 = torch.stack(
        [
            _value(physical_base + i, fc2_numel, torch.bfloat16)
            for i in range(local_masters)
        ]
        + [torch.full((fc2_numel,), -1, dtype=torch.bfloat16, device="cuda")]
    )
    fc1_scale = torch.stack(
        [
            _value(physical_base + i, scale1_numel, torch.float32)
            for i in range(local_masters)
        ]
        + [torch.full((scale1_numel,), -1, dtype=torch.float32, device="cuda")]
    )
    fc2_scale = torch.stack(
        [
            _value(physical_base + i, scale2_numel, torch.float32)
            for i in range(local_masters)
        ]
        + [torch.full((scale2_numel,), -1, dtype=torch.float32, device="cuda")]
    )
    physical_to_logical, logical_to_physical, counts = _placement(
        dist.get_world_size(), local_masters, local_replicas
    )

    local_loads = (
        torch.arange(
            dist.get_world_size() * local_masters,
            dtype=torch.int32,
            device="cuda",
        )
        + dist.get_rank() * 10
    )
    gathered_loads, gathered_ready = manager.all_gather_loads(local_loads)
    gathered_ready.current_stream_wait()
    expected_loads = torch.stack(
        [
            torch.arange(
                dist.get_world_size() * local_masters,
                dtype=torch.int32,
                device="cuda",
            )
            + rank * 10
            for rank in range(dist.get_world_size())
        ]
    )
    torch.testing.assert_close(gathered_loads, expected_loads)

    event = manager.transfer_from_placement(
        0,
        fc1,
        fc2,
        physical_to_logical,
        logical_to_physical,
        counts,
        fc1_scale,
        fc2_scale,
    )
    event.current_stream_wait()
    torch.cuda.synchronize()

    replica_physical = physical_base + local_masters
    logical_id = int(physical_to_logical[replica_physical].item())
    master_physical = int(logical_to_physical[logical_id, 0].item())
    expected_fc1 = _value(master_physical, fc1_numel, torch.bfloat16)
    torch.testing.assert_close(fc1[-1], expected_fc1)
    torch.testing.assert_close(
        fc2[-1], _value(master_physical, fc2_numel, torch.bfloat16)
    )
    torch.testing.assert_close(
        fc1_scale[-1], _value(master_physical, scale1_numel, torch.float32)
    )
    torch.testing.assert_close(
        fc2_scale[-1], _value(master_physical, scale2_numel, torch.float32)
    )

    dist.barrier()
    manager.destroy()
    dist.destroy_process_group()
    if local_rank == 0:
        print("external placement transfer: PASS", flush=True)


if __name__ == "__main__":
    main()
