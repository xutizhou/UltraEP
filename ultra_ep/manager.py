import torch
import torch.distributed as dist
from collections.abc import Sequence
from typing import List, Optional

import ultra_ep._C as _C
from .config import load_tuning_from_env
from .runtime import init_runtime
from .event import EventHandle
from .profiling import ExpertLoadProfiler, load_profile_config
from .reroute import _DenseRerouteFunction
from .transfer import (
    CollectedExpertLoads,
    CompletionScope,
    ReplicaStagingBuffers,
    TransferredExperts,
)
from .util import (
    profile_physical_loads_from_quota_triton,
    check_dtype,
    dtype_element_size,
)


class Manager:
    def __init__(
        self,
        group: dist.ProcessGroup,
        num_layers: int,
        num_local_master_experts: int,
        num_local_redundant_experts: int,
        expert_fc1_numel: int,
        expert_fc2_numel: int,
        is_train: bool = True,
        explicitly_destroy: bool = False,
        max_microbatches: int = 1,
        legacy_placement: bool = False,
        weight_data_dtype: torch.dtype = torch.bfloat16,
        weight_scale_dtype: torch.dtype = torch.float32,
        expert_fc1_weight_scale_numel: int = 0,
        expert_fc2_weight_scale_numel: int = 0,
        grad_dtype: torch.dtype = torch.float32,
    ):
        self._load_profile_config = load_profile_config()
        if self._load_profile_config.enabled and legacy_placement:
            raise AssertionError(
                "UltraEP load profiling is only supported by quota placement; "
                "disable ULTRA_EP_LOAD_PROFILING or legacy_placement."
            )

        self.nvl_domain_size = init_runtime(group)

        self.group = group
        self.id = id(group)
        self.device = torch.cuda.current_device()
        self.rank = group.rank()
        self.num_ranks = group.size()

        self.num_layers = num_layers
        self.num_local_master_experts = num_local_master_experts
        self.num_local_redundant_experts = num_local_redundant_experts
        self.expert_fc1_numel = expert_fc1_numel
        self.expert_fc2_numel = expert_fc2_numel
        self.expert_total_numel = expert_fc1_numel + expert_fc2_numel
        self.expert_fc1_weight_scale_numel = expert_fc1_weight_scale_numel
        self.expert_fc2_weight_scale_numel = expert_fc2_weight_scale_numel
        self.expert_weight_scale_total_numel = (
            expert_fc1_weight_scale_numel + expert_fc2_weight_scale_numel
        )
        self.weight_data_dtype = check_dtype("weight_data_dtype", weight_data_dtype)
        self.weight_scale_dtype = check_dtype("weight_scale_dtype", weight_scale_dtype)
        self.grad_dtype = check_dtype("grad_dtype", grad_dtype)
        if self.grad_dtype is not torch.float32:
            raise ValueError("UltraEP currently supports only fp32 gradients")
        self.weight_data_element_bytes = dtype_element_size(self.weight_data_dtype)
        self.weight_scale_element_bytes = dtype_element_size(self.weight_scale_dtype)
        self.grad_element_bytes = dtype_element_size(self.grad_dtype)
        self.num_local_physical_experts = (
            num_local_master_experts + num_local_redundant_experts
        )
        self.num_global_physical_experts = (
            self.num_local_physical_experts * self.num_ranks
        )
        self.num_global_logical_experts = num_local_master_experts * self.num_ranks
        self.is_train = is_train

        # PP/VPP support: multiple micro-batches may be in-flight simultaneously.
        # Each (real_layer, microbatch_slot) pair gets a unique "virtual layer ID"
        # so that placement maps and reroute buffers don't collide across micro-batches.
        # For DDP-only (max_microbatches=1) the virtual ID equals the real layer ID.
        self.max_microbatches = max(1, max_microbatches)
        self.real_num_alloc_layers = num_layers + 3  # padding for 1-indexed layer IDs
        self.num_alloc_layers = self.real_num_alloc_layers * self.max_microbatches

        # Master weight/grad pointer pools, indexed by real layer.
        self.local_master_fc1_weight_ptr_pool = [None] * self.real_num_alloc_layers
        self.local_master_fc2_weight_ptr_pool = [None] * self.real_num_alloc_layers
        self.local_master_fc1_weight_scale_ptr_pool = [
            None
        ] * self.real_num_alloc_layers
        self.local_master_fc2_weight_scale_ptr_pool = [
            None
        ] * self.real_num_alloc_layers
        self.local_master_fc1_grad_ptr_pool = [None] * self.real_num_alloc_layers
        self.local_master_fc2_grad_ptr_pool = [None] * self.real_num_alloc_layers
        # Pointer tensors alone do not own the underlying expert storage.  Keep
        # registered master tensors alive for the full registration lifetime.
        self._registered_master_tensors = [None] * self.real_num_alloc_layers

        # Per-real-layer micro-batch slot counters (wraps modulo max_microbatches)
        self._mb_counters = [0] * self.real_num_alloc_layers

        tuning = load_tuning_from_env()
        self.grad_reduce_num_sms = tuning.grad_reduce_num_sms
        self.grad_reduce_deterministic = tuning.grad_reduce_deterministic

        # Create cpp handle
        self.explicitly_destroy = explicitly_destroy
        self.legacy_placement = legacy_placement
        self.quota_kernel_stage = tuning.quota_kernel_stage
        self.quota_reroute_interleave = tuning.quota_reroute_interleave
        weight_sync_plan_mode = tuning.weight_sync_plan_mode
        weight_sync_plan_mode_id = tuning.weight_sync_plan_mode_id
        if self.nvl_domain_size <= 8 and weight_sync_plan_mode != "direct":
            if self.rank == 0:
                print(
                    "UltraEP: NVL domain size <= 8; forcing weight_sync "
                    f"plan mode to direct (was {weight_sync_plan_mode}).",
                    flush=True,
                )
            weight_sync_plan_mode = "direct"
            weight_sync_plan_mode_id = 0
        self.weight_sync_plan_mode = weight_sync_plan_mode
        self.weight_sync_relay_min_replicas = tuning.weight_sync_relay_min_replicas
        self.weight_sync_relay_max_relays = tuning.weight_sync_relay_max_relays
        self.weight_sync_relay_min_fanout_gain = (
            tuning.weight_sync_relay_min_fanout_gain
        )
        self.reroute_mode = "round_robin" if legacy_placement else "quota"
        self.runtime = _C.Manager(
            self.num_alloc_layers,
            num_local_master_experts,
            num_local_redundant_experts,
            expert_fc1_numel,
            expert_fc2_numel,
            self.weight_data_element_bytes,
            self.weight_scale_element_bytes,
            expert_fc1_weight_scale_numel,
            expert_fc2_weight_scale_numel,
            self.grad_element_bytes,
            is_train,
            explicitly_destroy,
            legacy_placement,
            tuning.balance_threshold,
            tuning.quota_locality_aware,
            tuning.quota_min_tokens_per_replica,
            tuning.quota_allow_zero_master_quota,
            tuning.quota_oracle_eps,
            tuning.quota_kernel_stage,
            tuning.quota_reroute_interleave,
            self.grad_reduce_num_sms,
            self.grad_reduce_deterministic,
            weight_sync_plan_mode_id,
            tuning.weight_sync_relay_min_replicas,
            tuning.weight_sync_relay_max_relays,
            tuning.weight_sync_relay_min_fanout_gain,
        )
        assert self.runtime.is_available()
        ts: torch.Stream = self.runtime.get_comm_stream()
        self._comm_stream = torch.cuda.Stream(
            stream_id=ts.stream_id,
            device_index=ts.device_index,
            device_type=ts.device_type,
        )

        # Placement maps are device-resident. Tests and diagnostics should reduce
        # metrics on GPU and only materialize small scalar summaries for printing.
        self._physical_to_logical_map: torch.Tensor = (
            self.runtime.get_physical_to_logical_map_tensor()
        )
        self._logical_to_physical_map: torch.Tensor = (
            self.runtime.get_logical_to_physical_map_tensor()
        )
        self._logical_replica_counts: torch.Tensor = (
            self.runtime.get_logical_replica_counts_tensor()
        )
        self._logical_instance_quota: torch.Tensor = (
            self.runtime.get_logical_instance_quota_tensor()
        )
        self._logical_instance_quota_prefix: torch.Tensor = (
            self.runtime.get_logical_instance_quota_prefix_tensor()
        )
        self._rank_quota_prefix: torch.Tensor = (
            self.runtime.get_rank_quota_prefix_tensor()
        )
        self._expert_loads_per_rank: torch.Tensor = (
            self.runtime.get_expert_loads_per_rank_tensor()
        )
        # Full buffers keep the original contiguous expert layout for backward
        # compatibility. The fc1/fc2 tensors below are strided views into these
        # buffers: each expert row is contiguous, while rows use the full-expert stride.
        self.local_replica_weight_buffer: torch.Tensor = (
            self.runtime.get_local_replica_weight_buffer_tensor()
            .view(self.weight_data_dtype)
            .view(self.num_local_redundant_experts, self.expert_total_numel)
        )
        self.local_replica_fc1_weight_buffer: torch.Tensor = (
            self.runtime.get_local_replica_fc1_weight_buffer_tensor()
            .view(self.weight_data_dtype)
            .view(self.num_local_redundant_experts, self.expert_fc1_numel)
        )
        self.local_replica_fc2_weight_buffer: torch.Tensor = (
            self.runtime.get_local_replica_fc2_weight_buffer_tensor()
            .view(self.weight_data_dtype)
            .view(self.num_local_redundant_experts, self.expert_fc2_numel)
        )
        self.local_replica_weight_scale_buffer_raw: torch.Tensor = (
            self.runtime.get_local_replica_weight_scale_buffer_tensor()
        )
        raw_fc1_scale_buffer = (
            self.runtime.get_local_replica_fc1_weight_scale_buffer_tensor()
        )
        raw_fc2_scale_buffer = (
            self.runtime.get_local_replica_fc2_weight_scale_buffer_tensor()
        )
        if self.expert_weight_scale_total_numel > 0:
            self.local_replica_fc1_weight_scale_buffer: torch.Tensor = (
                raw_fc1_scale_buffer.view(self.weight_scale_dtype).view(
                    self.num_local_redundant_experts,
                    self.expert_fc1_weight_scale_numel,
                )
            )
            self.local_replica_fc2_weight_scale_buffer: torch.Tensor = (
                raw_fc2_scale_buffer.view(self.weight_scale_dtype).view(
                    self.num_local_redundant_experts,
                    self.expert_fc2_weight_scale_numel,
                )
            )
        else:
            self.local_replica_fc1_weight_scale_buffer = torch.empty(
                (self.num_local_redundant_experts, 0),
                dtype=self.weight_scale_dtype,
                device=raw_fc1_scale_buffer.device,
            )
            self.local_replica_fc2_weight_scale_buffer = torch.empty(
                (self.num_local_redundant_experts, 0),
                dtype=self.weight_scale_dtype,
                device=raw_fc2_scale_buffer.device,
            )
        # Grad buffer only available in training mode
        if self.is_train:
            self.local_replica_grad_buffer: torch.Tensor = (
                self.runtime.get_local_replica_grad_buffer_tensor()
            )
            self.local_replica_fc1_grad_buffer: torch.Tensor = (
                self.runtime.get_local_replica_fc1_grad_buffer_tensor()
            )
            self.local_replica_fc2_grad_buffer: torch.Tensor = (
                self.runtime.get_local_replica_fc2_grad_buffer_tensor()
            )
        else:
            self.local_replica_grad_buffer = None
            self.local_replica_fc1_grad_buffer = None
            self.local_replica_fc2_grad_buffer = None

        self._replica_staging_buffers = ReplicaStagingBuffers(
            fc1_weight=self.local_replica_fc1_weight_buffer,
            fc2_weight=self.local_replica_fc2_weight_buffer,
            fc1_weight_scale=(
                self.local_replica_fc1_weight_scale_buffer
                if self.expert_weight_scale_total_numel > 0
                else None
            ),
            fc2_weight_scale=(
                self.local_replica_fc2_weight_scale_buffer
                if self.expert_weight_scale_total_numel > 0
                else None
            ),
        )

        self.check_tensors_blob_from_cpp()
        self._load_profiler = ExpertLoadProfiler(
            config=self._load_profile_config,
            group_rank=self.rank,
            global_rank=dist.get_rank() if dist.is_initialized() else self.rank,
            metadata={
                "ep_group_id": f"{self.id:x}",
                "ep_rank": self.rank,
                "ep_size": self.num_ranks,
                "num_layers": self.num_layers,
                "max_microbatches": self.max_microbatches,
                "num_local_master_experts": self.num_local_master_experts,
                "num_local_redundant_experts": self.num_local_redundant_experts,
                "num_local_physical_experts": self.num_local_physical_experts,
                "num_global_logical_experts": self.num_global_logical_experts,
                "num_global_physical_experts": self.num_global_physical_experts,
                "nvl_domain_size": self.nvl_domain_size,
                "placement_mode": self.reroute_mode,
            },
        )

    @property
    def physical_to_logical_map(self) -> torch.Tensor:
        return self._physical_to_logical_map

    @property
    def logical_to_physical_map(self) -> torch.Tensor:
        return self._logical_to_physical_map

    @property
    def logical_replica_counts(self) -> torch.Tensor:
        return self._logical_replica_counts

    @property
    def logical_instance_quota(self) -> torch.Tensor:
        return self._logical_instance_quota

    @property
    def logical_instance_quota_prefix(self) -> torch.Tensor:
        return self._logical_instance_quota_prefix

    @property
    def rank_quota_prefix(self) -> torch.Tensor:
        return self._rank_quota_prefix

    def get_quota_tensor(self, layer_id: int) -> torch.Tensor:
        return self._logical_instance_quota[layer_id]

    def get_quota_prefix_tensor(self, layer_id: int) -> torch.Tensor:
        return self._logical_instance_quota_prefix[layer_id]

    def get_rank_quota_prefix_tensor(self, layer_id: int) -> torch.Tensor:
        return self._rank_quota_prefix[layer_id]

    @property
    def replica_staging_buffers(self) -> ReplicaStagingBuffers:
        """Rank-local redundant-expert buffers shared by every registered layer."""

        self._require_open()
        return self._replica_staging_buffers

    def _require_open(self) -> None:
        if self.runtime is None:
            raise RuntimeError("UltraEP manager is closed")

    def close(self) -> None:
        """Collectively release this manager and its NVSHMEM runtime.

        Every rank in the EP group must call ``close`` in the same order after
        all transfers and staging-buffer consumers have completed.  The method
        is idempotent on each rank; it is intentionally not called from a Python
        destructor because teardown contains collectives.
        """

        if self.runtime is None:
            return
        self._load_profiler.close()
        self.runtime.destroy()
        self.runtime = None
        self._comm_stream = None
        self._expert_loads_per_rank = None
        self._replica_staging_buffers = None
        self._registered_master_tensors = [None] * self.real_num_alloc_layers

    def destroy(self):
        """Backward-compatible alias for :meth:`close`."""

        self.close()

    def allocate_microbatch_slot(self, real_layer_id: int) -> int:
        """Allocate the next virtual layer ID for this real layer.

        Maps ``(real_layer_id, mb_slot)`` → ``virtual_layer_id`` using:
            ``virtual = real_layer_id * max_microbatches + (counter % max_microbatches)``

        The counter wraps modulo ``max_microbatches``, so once a micro-batch's
        backward completes and frees a slot, that slot can be reused by a later
        micro-batch.  The caller must ensure ``max_microbatches`` is at least as
        large as the peak number of in-flight micro-batches per layer.

        For DDP-only (``max_microbatches == 1``), the virtual ID equals the real
        layer ID and the counter overhead is a single integer increment.
        """
        assert real_layer_id < self.real_num_alloc_layers
        mb_slot = self._mb_counters[real_layer_id] % self.max_microbatches
        self._mb_counters[real_layer_id] += 1
        return real_layer_id * self.max_microbatches + mb_slot

    def _real_layer_id(self, virtual_layer_id: int) -> int:
        """Map a virtual layer ID back to the real layer ID."""
        return virtual_layer_id // self.max_microbatches

    def _profile_physical_loads_from_quota(
        self, layer_id: int, fused: bool = True
    ) -> torch.Tensor:
        l2p = self._logical_to_physical_map[layer_id]
        quota = self._logical_instance_quota[layer_id]
        if fused:
            return profile_physical_loads_from_quota_triton(
                self._physical_to_logical_map[layer_id],
                l2p,
                quota,
            )

        flat_l2p = l2p.reshape(-1)
        flat_quota = quota.reshape(-1)
        valid = flat_l2p >= 0
        post_loads = torch.zeros(
            (self.num_global_physical_experts,),
            dtype=torch.int32,
            device=quota.device,
        )
        post_loads.scatter_add_(
            0,
            flat_l2p.clamp_min(0),
            torch.where(valid, flat_quota, torch.zeros_like(flat_quota)),
        )
        return post_loads

    @staticmethod
    def _normalize_expert_tensors(
        tensors: Sequence[torch.Tensor] | torch.Tensor,
        *,
        name: str,
        count: int,
        dtype: torch.dtype,
        numel: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, ...]:
        if isinstance(tensors, torch.Tensor):
            if tensors.ndim == 0:
                raise ValueError(f"{name} must have an expert dimension")
            values = tuple(tensors.unbind(0))
        else:
            try:
                values = tuple(tensors)
            except TypeError as exc:
                raise TypeError(
                    f"{name} must be a tensor or sequence of tensors"
                ) from exc

        if len(values) != count:
            raise ValueError(f"{name} must contain {count} experts, got {len(values)}")
        for index, tensor in enumerate(values):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name}[{index}] must be a torch.Tensor")
            if tensor.dtype != dtype:
                raise TypeError(f"{name}[{index}] must use {dtype}, got {tensor.dtype}")
            if tensor.device != device:
                raise ValueError(
                    f"{name}[{index}] must be on {device}, got {tensor.device}"
                )
            if tensor.numel() != numel:
                raise ValueError(
                    f"{name}[{index}] must contain {numel} elements, "
                    f"got {tensor.numel()}"
                )
            if not tensor.is_contiguous():
                raise ValueError(f"{name}[{index}] must be contiguous")
        return values

    def register_master_tensors(
        self,
        layer_id: int,
        fc1_weights: Sequence[torch.Tensor] | torch.Tensor,
        fc2_weights: Sequence[torch.Tensor] | torch.Tensor,
        fc1_weight_scales: Sequence[torch.Tensor] | torch.Tensor | None = None,
        fc2_weight_scales: Sequence[torch.Tensor] | torch.Tensor | None = None,
    ) -> None:
        """Register persistent master tensors used as transfer sources.

        Registration must happen after the framework's final weight transforms.
        Re-register a layer if its tensor storage is replaced, and never replace
        a registration while a transfer from that layer is in flight.
        """

        self._require_open()
        if (
            not isinstance(layer_id, int)
            or not 0 <= layer_id < self.real_num_alloc_layers
        ):
            raise ValueError(
                f"layer_id must be in [0, {self.real_num_alloc_layers}), "
                f"got {layer_id!r}"
            )

        tensor_device = torch.device("cuda", self.device)
        count = self.num_local_master_experts
        fc1_weights = self._normalize_expert_tensors(
            fc1_weights,
            name="fc1_weights",
            count=count,
            dtype=self.weight_data_dtype,
            numel=self.expert_fc1_numel,
            device=tensor_device,
        )
        fc2_weights = self._normalize_expert_tensors(
            fc2_weights,
            name="fc2_weights",
            count=count,
            dtype=self.weight_data_dtype,
            numel=self.expert_fc2_numel,
            device=tensor_device,
        )

        if self.expert_weight_scale_total_numel > 0:
            if fc1_weight_scales is None or fc2_weight_scales is None:
                raise ValueError(
                    "fc1_weight_scales and fc2_weight_scales are required when "
                    "weight scale storage is configured"
                )
            fc1_weight_scales = self._normalize_expert_tensors(
                fc1_weight_scales,
                name="fc1_weight_scales",
                count=count,
                dtype=self.weight_scale_dtype,
                numel=self.expert_fc1_weight_scale_numel,
                device=tensor_device,
            )
            fc2_weight_scales = self._normalize_expert_tensors(
                fc2_weight_scales,
                name="fc2_weight_scales",
                count=count,
                dtype=self.weight_scale_dtype,
                numel=self.expert_fc2_weight_scale_numel,
                device=tensor_device,
            )
        elif fc1_weight_scales is not None or fc2_weight_scales is not None:
            raise ValueError("weight scales were passed but scale storage is disabled")
        else:
            fc1_weight_scales = ()
            fc2_weight_scales = ()

        def _to_dataptr_tensor(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
            return torch.tensor(
                [tensor.data_ptr() for tensor in tensors],
                dtype=torch.int64,
                device=tensor_device,
            ).contiguous()

        self.local_master_fc1_weight_ptr_pool[layer_id] = _to_dataptr_tensor(
            fc1_weights
        )
        self.local_master_fc2_weight_ptr_pool[layer_id] = _to_dataptr_tensor(
            fc2_weights
        )

        if self.expert_weight_scale_total_numel > 0:
            self.local_master_fc1_weight_scale_ptr_pool[layer_id] = _to_dataptr_tensor(
                fc1_weight_scales
            )
            self.local_master_fc2_weight_scale_ptr_pool[layer_id] = _to_dataptr_tensor(
                fc2_weight_scales
            )
        else:
            empty_ptrs = torch.empty(0, dtype=torch.int64, device=tensor_device)
            self.local_master_fc1_weight_scale_ptr_pool[layer_id] = empty_ptrs
            self.local_master_fc2_weight_scale_ptr_pool[layer_id] = empty_ptrs

        self._registered_master_tensors[layer_id] = (
            *fc1_weights,
            *fc2_weights,
            *fc1_weight_scales,
            *fc2_weight_scales,
        )

    def construct_local_master_ptr_pool(
        self,
        layer_id: int,
        fc1_weights: List[torch.Tensor],
        fc2_weights: List[torch.Tensor],
        fc1_grads: Optional[List[torch.Tensor]] = None,
        fc2_grads: Optional[List[torch.Tensor]] = None,
        fc1_weight_scales: Optional[List[torch.Tensor]] = None,
        fc2_weight_scales: Optional[List[torch.Tensor]] = None,
    ):
        self._require_open()
        assert layer_id < self.real_num_alloc_layers
        assert len(fc1_weights) == self.num_local_master_experts
        assert len(fc2_weights) == self.num_local_master_experts

        def check_tensors_dtype(tensors: List[torch.Tensor], dtype: torch.dtype):
            for t in tensors:
                assert t.dtype == dtype, (
                    f"Expected weight/grad dtype {dtype}, got {t.dtype}"
                )

        check_tensors_dtype(fc1_weights, self.weight_data_dtype)
        check_tensors_dtype(fc2_weights, self.weight_data_dtype)

        def _to_dataptr_tensor(tensors: List[torch.Tensor], device) -> torch.Tensor:
            return torch.tensor(
                [t.data_ptr() for t in tensors], dtype=torch.int64, device=device
            ).contiguous()

        weight_or_grad_device = torch.device("cuda", self.device)
        self.local_master_fc1_weight_ptr_pool[layer_id] = _to_dataptr_tensor(
            fc1_weights, device=weight_or_grad_device
        )
        self.local_master_fc2_weight_ptr_pool[layer_id] = _to_dataptr_tensor(
            fc2_weights, device=weight_or_grad_device
        )

        if self.expert_weight_scale_total_numel > 0:
            if fc1_weight_scales is None or fc2_weight_scales is None:
                raise AssertionError(
                    "Weight scale tensors are required when scale numel is non-zero"
                )
            assert len(fc1_weight_scales) == self.num_local_master_experts
            assert len(fc2_weight_scales) == self.num_local_master_experts
            check_tensors_dtype(fc1_weight_scales, self.weight_scale_dtype)
            check_tensors_dtype(fc2_weight_scales, self.weight_scale_dtype)
            self.local_master_fc1_weight_scale_ptr_pool[layer_id] = _to_dataptr_tensor(
                fc1_weight_scales, device=weight_or_grad_device
            )
            self.local_master_fc2_weight_scale_ptr_pool[layer_id] = _to_dataptr_tensor(
                fc2_weight_scales, device=weight_or_grad_device
            )
        else:
            empty_ptrs = torch.empty(0, dtype=torch.int64, device=weight_or_grad_device)
            self.local_master_fc1_weight_scale_ptr_pool[layer_id] = empty_ptrs
            self.local_master_fc2_weight_scale_ptr_pool[layer_id] = empty_ptrs

        if self.is_train:
            assert fc1_grads is not None and fc2_grads is not None, (
                "Grad tensors required in training mode"
            )
            assert len(fc1_grads) == self.num_local_master_experts
            assert len(fc2_grads) == self.num_local_master_experts
            check_tensors_dtype(fc1_grads, self.grad_dtype)
            check_tensors_dtype(fc2_grads, self.grad_dtype)
            self.local_master_fc1_grad_ptr_pool[layer_id] = _to_dataptr_tensor(
                fc1_grads, device=weight_or_grad_device
            )
            self.local_master_fc2_grad_ptr_pool[layer_id] = _to_dataptr_tensor(
                fc2_grads, device=weight_or_grad_device
            )

        self._registered_master_tensors[layer_id] = (
            *fc1_weights,
            *fc2_weights,
            *(fc1_weight_scales if fc1_weight_scales is not None else ()),
            *(fc2_weight_scales if fc2_weight_scales is not None else ()),
            *(fc1_grads if fc1_grads is not None else ()),
            *(fc2_grads if fc2_grads is not None else ()),
        )

    def grad_reduce(
        self,
        layer_id: int,
        previous_event: Optional[EventHandle] = None,
        async_finish: bool = False,
    ):
        """Aggregate replica gradients to masters.

        Args:
            layer_id: Virtual layer ID (encodes both real layer and micro-batch
                slot).  Used for placement map lookup in C++.  Master pointer
                pools are looked up by the real layer ID derived from this.

        Notes:
            The grad-reduce SM budget is controlled globally via the
            ``ULTRA_EP_GRAD_REDUCE_NUM_SMS`` environment variable.
            Set ``ULTRA_EP_GRAD_REDUCE_DETERMINISTIC=1`` to use the deterministic
            non-atomic path.
        """
        assert layer_id < self.num_alloc_layers
        real_lid = self._real_layer_id(layer_id)
        assert (
            self.local_master_fc1_grad_ptr_pool[real_lid] is not None
            and self.local_master_fc2_grad_ptr_pool[real_lid] is not None
        )
        event = self.runtime.grad_reduce(
            layer_id,
            self.local_master_fc1_grad_ptr_pool[real_lid],
            self.local_master_fc2_grad_ptr_pool[real_lid],
            getattr(previous_event, "event", None),
            async_finish,
        )
        return EventHandle(event)

    def weight_sync(
        self,
        layer_id: int,
        previous_event: Optional[EventHandle] = None,
        async_finish: bool = False,
    ):
        """
        Synchronize master weights to replicas.

        The runtime derives a deterministic communication plan from the current
        placement. Mild cases stay on the flat direct fan-out path; extreme hot
        masters may use a staged relay plan to reduce source-side bottlenecks.

        Args:
            layer_id: Virtual layer ID.  Used for placement map lookup in C++.
                Master pointer pools are looked up by the derived real layer ID.
            previous_event: Optional event to wait for before starting.
            async_finish: If True, return immediately with an event handle.

        Returns:
            EventHandle if async_finish=True, else None.
        """
        assert layer_id < self.num_alloc_layers
        real_lid = self._real_layer_id(layer_id)
        assert (
            self.local_master_fc1_weight_ptr_pool[real_lid] is not None
            and self.local_master_fc2_weight_ptr_pool[real_lid] is not None
            and self.local_master_fc1_weight_scale_ptr_pool[real_lid] is not None
            and self.local_master_fc2_weight_scale_ptr_pool[real_lid] is not None
        )
        with torch.cuda.nvtx.range(f"Launch weight_sync (layer {layer_id})"):
            event = self.runtime.weight_sync(
                layer_id,
                self.local_master_fc1_weight_ptr_pool[real_lid],
                self.local_master_fc2_weight_ptr_pool[real_lid],
                self.local_master_fc1_weight_scale_ptr_pool[real_lid],
                self.local_master_fc2_weight_scale_ptr_pool[real_lid],
                getattr(previous_event, "event", None),
                async_finish,
            )
            return EventHandle(event)

    def _validate_external_placement_tensors(
        self,
        physical_to_logical_map: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_counts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        expected = (
            (
                "physical_to_logical_map",
                physical_to_logical_map,
                (self.num_global_physical_experts,),
            ),
            (
                "logical_to_physical_map",
                logical_to_physical_map,
                (self.num_global_logical_experts, self.num_ranks),
            ),
            (
                "logical_replica_counts",
                logical_replica_counts,
                (self.num_global_logical_experts,),
            ),
        )
        for name, tensor, shape in expected:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
            if tensor.dtype != torch.int32:
                raise TypeError(f"{name} must use torch.int32, got {tensor.dtype}")
            if tensor.device != torch.device("cuda", self.device):
                raise ValueError(
                    f"{name} must be on cuda:{self.device}, got {tensor.device}"
                )
            if tuple(tensor.shape) != shape:
                raise ValueError(
                    f"{name} must have shape {shape}, got {tuple(tensor.shape)}"
                )
            if not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous")
        return (
            physical_to_logical_map,
            logical_to_physical_map,
            logical_replica_counts,
        )

    def transfer(
        self,
        layer_id: int,
        physical_to_logical_map: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_counts: torch.Tensor,
        previous_event: EventHandle | TransferredExperts | None = None,
        *,
        completion_scope: CompletionScope = "global",
    ) -> TransferredExperts:
        """Asynchronously transfer masters into externally placed replica slots.

        This collective communication-only API consumes device-resident placement
        tensors directly; it never builds a host route plan.  Every EP rank must
        call it in the same order with the same ``completion_scope``. The
        placement must preserve UltraEP's fixed master slots, use only rank-local
        scratch slots for replicas, keep at most one copy of a logical expert per
        rank, and keep every replica in its master's NVLink domain.

        ``global`` retains the backward-compatible NVSHMEM barrier before the
        returned event. ``outgoing`` returns once this rank has completed and
        published its own peer writes. The caller may overlap an existing
        all-rank operation, then must call
        ``TransferredExperts.current_stream_wait_for_incoming`` before reading
        local staging. That method enqueues exact-epoch NVSHMEM signal waits;
        it does not synchronize the CPU. Before starting another outgoing
        transfer, every rank must finish that incoming wait and all staging
        reads, then enter an all-rank rendezvous. A subsequent UltraEP load
        fcollect satisfies this ordering contract.

        The current CUDA stream is always treated as a placement-producer
        dependency.  Calling from this manager's communication stream preserves
        its existing stream order without inserting a self-wait.
        ``previous_event`` is an additional dependency, not a replacement for
        that ordering.  The returned staging buffers are shared across layers;
        finish consuming them before starting a transfer that may overwrite them.
        """

        self._require_open()
        if completion_scope not in ("global", "outgoing"):
            raise ValueError("completion_scope must be either 'global' or 'outgoing'")
        if not isinstance(layer_id, int) or not 0 <= layer_id < self.num_alloc_layers:
            raise ValueError(
                f"layer_id must be in [0, {self.num_alloc_layers}), got {layer_id!r}"
            )
        real_lid = self._real_layer_id(layer_id)
        if not (
            self.local_master_fc1_weight_ptr_pool[real_lid] is not None
            and self.local_master_fc2_weight_ptr_pool[real_lid] is not None
            and self.local_master_fc1_weight_scale_ptr_pool[real_lid] is not None
            and self.local_master_fc2_weight_scale_ptr_pool[real_lid] is not None
        ):
            raise RuntimeError(
                f"master tensors for real layer {real_lid} are not registered"
            )

        placement_tensors = self._validate_external_placement_tensors(
            physical_to_logical_map,
            logical_to_physical_map,
            logical_replica_counts,
        )
        if isinstance(previous_event, TransferredExperts):
            previous_event = previous_event.ready_event
        if previous_event is not None and not isinstance(previous_event, EventHandle):
            raise TypeError(
                "previous_event must be an EventHandle or TransferredExperts"
            )

        comm_stream = self.get_comm_stream()
        for tensor in placement_tensors:
            tensor.record_stream(comm_stream)

        with torch.cuda.nvtx.range(
            f"Launch external-placement transfer (layer {layer_id})"
        ):
            event, transfer_epoch = self.runtime.weight_sync_from_placement_scoped(
                physical_to_logical_map,
                logical_to_physical_map,
                logical_replica_counts,
                self.local_master_fc1_weight_ptr_pool[real_lid],
                self.local_master_fc2_weight_ptr_pool[real_lid],
                self.local_master_fc1_weight_scale_ptr_pool[real_lid],
                self.local_master_fc2_weight_scale_ptr_pool[real_lid],
                getattr(previous_event, "event", None),
                True,
                completion_scope == "global",
            )
        if event is None:
            raise RuntimeError("UltraEP transfer did not return a ready event")
        ready_event = EventHandle(event, extra_tensors=placement_tensors)
        return TransferredExperts(
            ready_event=ready_event,
            buffers=self.replica_staging_buffers,
            completion_scope=completion_scope,
            transfer_epoch=transfer_epoch,
            _wait_for_incoming=(
                self._current_stream_wait_for_transfer_incoming
                if completion_scope == "outgoing"
                else None
            ),
        )

    def _current_stream_wait_for_transfer_incoming(self, epoch: int) -> None:
        self._require_open()
        self.runtime.wait_for_weight_sync_incoming(epoch)

    @property
    def logical_loads_per_rank(self) -> torch.Tensor:
        """Borrow the latest ``[ep_size, num_logical_experts]`` result view.

        Readiness belongs to the handle returned by the matching collection.
        The next collection or internal placement update overwrites this view;
        ``close`` invalidates it.
        """

        self._require_open()
        return self._expert_loads_per_rank

    def collect_loads(self, local_loads: torch.Tensor) -> CollectedExpertLoads:
        """Asynchronously collect logical-expert loads through NVSHMEM.

        Every EP rank must call this collective in the same order. ``local_loads``
        is produced on the current stream; the returned event orders consumers
        after UltraEP's communication stream without a host synchronization.
        Consumers subsequently enqueued on this manager's communication stream
        inherit that order; consumers on another stream must wait on the handle.
        Enqueue all consumers before starting another collection or internal
        placement update because the manager reuses one result buffer.
        """

        self._require_open()
        if not isinstance(local_loads, torch.Tensor):
            raise TypeError("local_loads must be a torch.Tensor")
        if local_loads.dtype != torch.int32:
            raise TypeError(
                f"local_loads must use torch.int32, got {local_loads.dtype}"
            )
        expected_shape = (self.num_global_logical_experts,)
        if tuple(local_loads.shape) != expected_shape:
            raise ValueError(
                f"local_loads must have shape {expected_shape}, "
                f"got {tuple(local_loads.shape)}"
            )
        expected_device = torch.device("cuda", self.device)
        if local_loads.device != expected_device:
            raise ValueError(
                f"local_loads must be on {expected_device}, got {local_loads.device}"
            )
        if not local_loads.is_contiguous():
            raise ValueError("local_loads must be contiguous")

        comm_stream = self.get_comm_stream()
        local_loads.record_stream(comm_stream)
        event = self.runtime.fcollect_loads(local_loads, True)
        return self._collected_loads(event, local_loads)

    def collect_topk_loads(self, topk_ids: torch.Tensor) -> CollectedExpertLoads:
        """Fuse sparse local counting with NVSHMEM load collection.

        This latency-oriented variant keeps histogram and collective launches in
        one native call while leaving placement and rerouting outside UltraEP.
        A consumer subsequently enqueued on this manager's communication stream
        inherits collection order; consumers on another stream must wait on the
        returned handle.
        Like ``collect_loads``, its borrowed result is overwritten by the next
        collection or internal placement update. IDs outside the logical expert
        range are ignored, which permits ``-1`` padding entries.
        """

        self._require_open()
        if not isinstance(topk_ids, torch.Tensor):
            raise TypeError("topk_ids must be a torch.Tensor")
        if topk_ids.dtype != torch.int64:
            raise TypeError(f"topk_ids must use torch.int64, got {topk_ids.dtype}")
        if topk_ids.ndim != 2:
            raise ValueError(
                f"topk_ids must have shape [num_tokens, top_k], got {topk_ids.shape}"
            )
        expected_device = torch.device("cuda", self.device)
        if topk_ids.device != expected_device:
            raise ValueError(
                f"topk_ids must be on {expected_device}, got {topk_ids.device}"
            )
        if not topk_ids.is_contiguous():
            raise ValueError("topk_ids must be contiguous")

        comm_stream = self.get_comm_stream()
        topk_ids.record_stream(comm_stream)
        event = self.runtime.fcollect_topk_loads(topk_ids, True)
        return self._collected_loads(event, topk_ids)

    def _collected_loads(
        self, event, input_tensor: torch.Tensor
    ) -> CollectedExpertLoads:
        if event is None:
            raise RuntimeError("UltraEP load collection did not return a ready event")
        return CollectedExpertLoads(
            ready_event=EventHandle(event, extra_tensors=(input_tensor,)),
            loads_per_rank=self._expert_loads_per_rank,
        )

    def weight_sync_from_placement(
        self,
        layer_id: int,
        physical_to_logical_map: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_counts: torch.Tensor,
        previous_event: Optional[EventHandle] = None,
        async_finish: bool = False,
    ) -> EventHandle:
        """Backward-compatible wrapper around :meth:`transfer`."""

        transferred = self.transfer(
            layer_id,
            physical_to_logical_map,
            logical_to_physical_map,
            logical_replica_counts,
            previous_event,
        )
        if async_finish:
            return transferred.ready_event
        transferred.current_stream_wait()
        return EventHandle(extra_tensors=transferred.ready_event.extra_tensors)

    def set_weight_sync_plan_mode(self, plan_mode: str):
        normalized = plan_mode.lower().replace("_", "")
        mode_ids = {"direct": 0, "adaptive": 1, "adaptiverelay": 1, "forcerelay": 2}
        if normalized not in mode_ids:
            raise ValueError(
                "plan_mode must be one of: direct, adaptive_relay, force_relay"
            )
        self.weight_sync_plan_mode = normalized
        self.runtime.set_weight_sync_plan_mode(mode_ids[normalized])

    def set_grad_reduce_deterministic(self, deterministic: bool):
        self.grad_reduce_deterministic = bool(deterministic)
        self.runtime.set_grad_reduce_deterministic(
            self.grad_reduce_deterministic, self.grad_reduce_num_sms
        )

    def update_placement(
        self,
        layer_id: int,
        routing_map: torch.Tensor,
        verify_reduced_loads: bool = False,
    ):
        """
        Update expert placement for a single layer based on real-time load statistics.

        Runs the default device placement algorithm and only falls back to the
        legacy CPU implementation when ``legacy_placement=True``:
          1. Masters remain fixed at their pre-assigned positions.
          2. Per NVL domain, greedily replicates the most loaded experts.
          3. Per NVL domain, packs replicas to GPU slots via LPT bin-packing,
             ensuring replicas are never placed on the same GPU as their master.

        Deterministic: all ranks compute identical results, no broadcast needed.

        Args:
            layer_id: The MoE layer index to update.
            routing_map: [num_tokens, num_global_logical_experts] bool tensor, logical routing map.
        """
        assert layer_id < self.num_alloc_layers
        with torch.cuda.nvtx.range(f"Update placement (layer {layer_id})"):
            self.runtime.update_placement(layer_id, routing_map)
        self._load_profiler.stage_pre(
            layer_id,
            self._real_layer_id(layer_id),
            self.runtime.get_global_logical_expert_loads_tensor(),
        )
        if verify_reduced_loads:
            global_logical_expert_loads = routing_map.sum(dim=0, dtype=torch.int32)
            dist.all_reduce(global_logical_expert_loads, group=self.group)
            assert torch.equal(
                global_logical_expert_loads,
                self.runtime.get_global_logical_expert_loads_tensor(),
            )

    def update_placement_sparse(
        self,
        layer_id: int,
        topk_ids: torch.Tensor,
    ):
        assert layer_id < self.num_alloc_layers
        self.runtime.update_placement_sparse(layer_id, topk_ids)
        with torch.cuda.stream(self.get_comm_stream()):
            self._load_profiler.stage_pre(
                layer_id,
                self._real_layer_id(layer_id),
                self.runtime.get_global_logical_expert_loads_tensor(),
            )

    def reroute(
        self,
        layer_id: int,
        probs: torch.Tensor,
        routing_map: torch.Tensor,
        backend: str = "cuda",
    ):
        """
        Expand routing from logical experts to physical experts using deterministic
        round-robin dispatch.

        For each logical expert l with C_l = lcnts[l] physical instances,
        the k-th token (by global token index) routed to l is dispatched to
        physical expert l2p[l, k % C_l].

        Args:
            layer_id: The MoE layer index to reroute.
            probs: [num_tokens, num_logical_experts] float tensor, routing probabilities.
            routing_map: [num_tokens, num_logical_experts] bool tensor, logical routing map.
        Returns:
            expanded_probs: [num_tokens, num_physical_experts] float tensor, expanded probabilities.
            expanded_routing_map: [num_tokens, num_physical_experts] bool tensor, physical routing map.
        """

        if backend != "cuda":
            raise ValueError(
                "Only backend='cuda' is supported; CPU reroute has been removed"
            )

        expanded_probs, expanded_routing_map = self._dense_reroute(
            layer_id, probs, routing_map
        )
        if self._load_profiler.has_staged(layer_id):
            self._load_profiler.record_post(
                layer_id, self._profile_physical_loads_from_quota(layer_id)
            )

        return expanded_probs, expanded_routing_map

    def _dense_reroute(
        self,
        layer_id: int,
        probs: torch.Tensor,
        routing_map: torch.Tensor,
    ):
        """Dense reroute through the fused device kernel."""
        if self.is_train and probs.requires_grad:
            expanded_probs, expanded_routing_map = _DenseRerouteFunction.apply(
                probs,
                routing_map,
                self.runtime,
                layer_id,
            )
        else:
            with torch.cuda.nvtx.range(f"Dense reroute forward (layer {layer_id})"):
                expanded_probs, expanded_routing_map = (
                    self.runtime.dense_reroute_forward(layer_id, probs, routing_map)
                )

        return expanded_probs, expanded_routing_map

    def reroute_sparse(
        self,
        layer_id: int,
        topk_ids: torch.Tensor,
    ):
        assert layer_id < self.num_alloc_layers

        self.runtime.reroute_sparse(layer_id, topk_ids)
        if self._load_profiler.has_staged(layer_id):
            self._load_profiler.record_post(
                layer_id, self._profile_physical_loads_from_quota(layer_id)
            )

    def check_tensors_blob_from_cpp(self):
        assert (
            self._physical_to_logical_map.device == torch.device("cuda", self.device)
            and self._logical_to_physical_map.device
            == torch.device("cuda", self.device)
            and self._logical_replica_counts.device == torch.device("cuda", self.device)
            and self._logical_instance_quota.device == torch.device("cuda", self.device)
            and self._logical_instance_quota_prefix.device
            == torch.device("cuda", self.device)
        )
        assert (
            self._physical_to_logical_map.dtype == torch.int32
            and self._logical_to_physical_map.dtype == torch.int32
            and self._logical_replica_counts.dtype == torch.int32
            and self._logical_instance_quota.dtype == torch.int32
            and self._logical_instance_quota_prefix.dtype == torch.int32
        )
        assert (
            self._physical_to_logical_map.shape
            == (
                self.num_alloc_layers,
                self.num_global_physical_experts,
            )
            and self._logical_to_physical_map.shape
            == (self.num_alloc_layers, self.num_global_logical_experts, self.num_ranks)
            and self._logical_replica_counts.shape
            == (
                self.num_alloc_layers,
                self.num_global_logical_experts,
            )
            and self._logical_instance_quota.shape
            == (self.num_alloc_layers, self.num_global_logical_experts, self.num_ranks)
            and self._logical_instance_quota_prefix.shape
            == (self.num_alloc_layers, self.num_global_logical_experts, self.num_ranks)
        )
        assert self._rank_quota_prefix.device == torch.device("cuda", self.device)
        assert self._rank_quota_prefix.dtype == torch.int32
        assert self._rank_quota_prefix.shape == (
            self.num_alloc_layers,
            self.num_global_logical_experts,
            self.num_ranks,
        )
        assert self._expert_loads_per_rank.device == torch.device("cuda", self.device)
        assert self._expert_loads_per_rank.dtype == torch.int32
        assert self._expert_loads_per_rank.shape == (
            self.num_ranks,
            self.num_global_logical_experts,
        )
        assert self.local_replica_weight_buffer.device == torch.device(
            "cuda", self.device
        )
        assert self.local_replica_weight_buffer.dtype == self.weight_data_dtype
        assert self.local_replica_weight_buffer.shape == (
            self.num_local_redundant_experts,
            self.expert_total_numel,
        )
        assert self.local_replica_fc1_weight_buffer.device == torch.device(
            "cuda", self.device
        )
        assert self.local_replica_fc1_weight_buffer.dtype == self.weight_data_dtype
        assert self.local_replica_fc1_weight_buffer.shape == (
            self.num_local_redundant_experts,
            self.expert_fc1_numel,
        )
        assert self.local_replica_fc2_weight_buffer.device == torch.device(
            "cuda", self.device
        )
        assert self.local_replica_fc2_weight_buffer.dtype == self.weight_data_dtype
        assert self.local_replica_fc2_weight_buffer.shape == (
            self.num_local_redundant_experts,
            self.expert_fc2_numel,
        )
        assert self.local_replica_weight_scale_buffer_raw.device == torch.device(
            "cuda", self.device
        )
        assert self.local_replica_weight_scale_buffer_raw.dtype == torch.uint8
        assert self.local_replica_fc1_weight_scale_buffer.device == torch.device(
            "cuda", self.device
        )
        assert (
            self.local_replica_fc1_weight_scale_buffer.dtype == self.weight_scale_dtype
        )
        assert self.local_replica_fc1_weight_scale_buffer.shape == (
            self.num_local_redundant_experts,
            self.expert_fc1_weight_scale_numel,
        )
        assert self.local_replica_fc2_weight_scale_buffer.device == torch.device(
            "cuda", self.device
        )
        assert (
            self.local_replica_fc2_weight_scale_buffer.dtype == self.weight_scale_dtype
        )
        assert self.local_replica_fc2_weight_scale_buffer.shape == (
            self.num_local_redundant_experts,
            self.expert_fc2_weight_scale_numel,
        )
        if self.is_train:
            assert self.local_replica_grad_buffer.device == torch.device(
                "cuda", self.device
            )
            assert self.local_replica_grad_buffer.dtype == self.grad_dtype
            assert self.local_replica_grad_buffer.shape == (
                self.num_local_redundant_experts,
                self.expert_total_numel,
            )
            assert self.local_replica_fc1_grad_buffer.device == torch.device(
                "cuda", self.device
            )
            assert self.local_replica_fc1_grad_buffer.dtype == self.grad_dtype
            assert self.local_replica_fc1_grad_buffer.shape == (
                self.num_local_redundant_experts,
                self.expert_fc1_numel,
            )
            assert self.local_replica_fc2_grad_buffer.device == torch.device(
                "cuda", self.device
            )
            assert self.local_replica_fc2_grad_buffer.dtype == self.grad_dtype
            assert self.local_replica_fc2_grad_buffer.shape == (
                self.num_local_redundant_experts,
                self.expert_fc2_numel,
            )

    def get_comm_stream(self) -> torch.Stream:
        self._require_open()
        return self._comm_stream
