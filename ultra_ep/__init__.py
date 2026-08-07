import torch  # noqa: F401

import ultra_ep._C as _C  # noqa: F401

from .manager import Manager
from .runtime import init_runtime
from .event import EventHandle
from .transfer import (
    CollectedExpertLoads,
    CompletionScope,
    ReplicaStagingBuffers,
    TransferredExperts,
)

EXTERNAL_PLACEMENT_TRANSFER_API_VERSION = 2

__all__ = [
    "EXTERNAL_PLACEMENT_TRANSFER_API_VERSION",
    "EventHandle",
    "CollectedExpertLoads",
    "CompletionScope",
    "Manager",
    "ReplicaStagingBuffers",
    "TransferredExperts",
    "init_runtime",
]

__version__ = "1.0.0"
