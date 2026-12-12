"""Replay requests contain revision values and never own model storage."""

from dataclasses import dataclass

from .context import Revision


@dataclass(frozen=True, slots=True)
class FullReplay:
    """Read the original source and replay each changed retained token stream."""


@dataclass(frozen=True, slots=True)
class _ReplayProposal:
    revision: Revision


class _BoundReplay:
    observation_policy = None

    def __init__(self) -> None:
        self._closed = False

    def propose(self, target: Revision, *, base: None = None) -> _ReplayProposal:
        if self._closed:
            raise RuntimeError("method is closed")
        return _ReplayProposal(target)

    def close(self) -> None:
        self._closed = True
