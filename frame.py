"""Frame contract shared by the capture source and every consumer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True, eq=False)
class Frame:
    """BGR image with a sequence number and monotonic receipt time."""

    seq: int
    timestamp: float
    image: npt.NDArray[np.uint8]

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


class FrameSource(Protocol):
    def latest(self) -> Frame | None: ...

    def close(self) -> None: ...
