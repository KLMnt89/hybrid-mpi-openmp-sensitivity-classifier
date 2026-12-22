"""Many files packed into flat arrays, which MPI can send and compiled code can read."""

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from ..classification.metadata_scoring import PRIVILEGED_OWNERS
from ..utils.data_structures import FileMetadata


def pack(texts: Sequence[bytes]):
    """All texts end to end, plus where each one starts; text i is data[starts[i]:starts[i + 1]]."""
    starts = np.zeros(len(texts) + 1, dtype=np.int64)
    np.cumsum([len(text) for text in texts], out=starts[1:])
    return np.frombuffer(b"".join(texts), dtype=np.uint8), starts


@dataclass
class Batch:
    content: np.ndarray
    content_starts: np.ndarray
    paths: np.ndarray
    path_starts: np.ndarray
    permissions: np.ndarray
    privileged: np.ndarray

    @classmethod
    def from_files(cls, files: List[FileMetadata]) -> "Batch":
        content, content_starts = pack([f.content.encode("utf-8", errors="ignore") for f in files])
        paths, path_starts = pack([f.path.encode("utf-8", errors="ignore") for f in files])
        return cls(
            content, content_starts, paths, path_starts,
            np.array([f.permissions for f in files], dtype=np.int32),
            np.array([f.owner in PRIVILEGED_OWNERS for f in files], dtype=np.uint8),
        )

    def __len__(self) -> int:
        return len(self.permissions)

    def split(self, parts: int) -> List["Batch"]:
        """Consecutive pieces with about the same number of bytes, not the same number of files."""
        targets = np.linspace(0, self.content_starts[-1], parts + 1)
        cuts = np.searchsorted(self.content_starts, targets)
        cuts[0], cuts[-1] = 0, len(self)
        return [self._slice(a, b) for a, b in zip(cuts[:-1], cuts[1:])]

    def _slice(self, a: int, b: int) -> "Batch":
        content, paths = self.content_starts[a:b + 1], self.path_starts[a:b + 1]
        return Batch(
            self.content[content[0]:content[-1]], content - content[0],
            self.paths[paths[0]:paths[-1]], paths - paths[0],
            self.permissions[a:b], self.privileged[a:b],
        )
