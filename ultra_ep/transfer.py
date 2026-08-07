"""Public types for communication-only expert transfers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import torch

from .event import EventHandle

CompletionScope = Literal["global", "outgoing"]


@dataclass(frozen=True, slots=True)
class CollectedExpertLoads:
    """One in-flight all-rank logical-expert load collection.

    The result is a borrowed, manager-owned NVSHMEM tensor view. Consumers
    subsequently enqueued on the same manager communication stream inherit its
    order; call ``current_stream_wait`` before consuming it on any other CUDA
    stream. Enqueue every consumer before starting another load collection or
    internal placement update. Either operation overwrites the view, and closing
    the manager invalidates it.
    """

    ready_event: EventHandle
    loads_per_rank: torch.Tensor

    def current_stream_wait(self) -> torch.Tensor:
        self.ready_event.current_stream_wait()
        return self.loads_per_rank


@dataclass(frozen=True, slots=True)
class ReplicaStagingBuffers:
    """Stable views of UltraEP's rank-local redundant-expert storage.

    Rows are indexed by the local redundant-slot offset.  The buffers are shared
    by every layer owned by one manager and remain valid only until that manager
    is closed.
    """

    fc1_weight: torch.Tensor
    fc2_weight: torch.Tensor
    fc1_weight_scale: torch.Tensor | None
    fc2_weight_scale: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class TransferredExperts:
    """One in-flight external-placement expert transfer.

    ``current_stream_wait`` waits only the declared ``completion_scope``:
    ``global`` means every rank has finished writing every staging buffer,
    while ``outgoing`` means this rank has finished and published its own peer
    writes. For outgoing completion, call
    ``current_stream_wait_for_incoming`` after the downstream all-rank
    rendezvous and before reading the local staging buffers.

    Staging storage is shared across transfers. Finish its incoming wait and
    all reads on every rank, then enter an all-rank rendezvous before starting
    another outgoing transfer. This prevents a faster sender from overwriting
    an exact-epoch signal before a slower receiver consumes it.
    Placement tensors are kept alive by the handle until it is released.
    """

    ready_event: EventHandle
    buffers: ReplicaStagingBuffers
    completion_scope: CompletionScope = "global"
    transfer_epoch: int | None = None
    _wait_for_incoming: Callable[[int], None] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.completion_scope not in ("global", "outgoing"):
            raise ValueError("completion_scope must be either 'global' or 'outgoing'")
        if self.completion_scope == "outgoing" and (
            self.transfer_epoch is None or self._wait_for_incoming is None
        ):
            raise ValueError(
                "outgoing completion requires a transfer epoch and incoming wait"
            )

    def current_stream_wait(self) -> None:
        """Wait for this handle's declared completion scope."""

        self.ready_event.current_stream_wait()

    def current_stream_wait_for_incoming(self) -> None:
        """Order the current CUDA stream after all incoming peer writes.

        For an outgoing-scoped transfer this first waits for the local outgoing
        event, then enqueues stream-ordered NVSHMEM waits for the exact transfer
        epoch. No CPU synchronization is performed. Global handles already
        include incoming completion and simply wait their ready event.
        """

        self.current_stream_wait()
        if self.completion_scope == "outgoing":
            assert self.transfer_epoch is not None
            assert self._wait_for_incoming is not None
            self._wait_for_incoming(self.transfer_epoch)
