"""Optional embedding support (spec section 15).

Wraps the existing SigLIP2 + Multilingual E5 encoders from semantic_images.
Embeddings are used ONLY for internal aids: layout grouping, near-duplicate
page detection, representative-page selection and context retrieval ranking.
They must never verify money or technical values, skip pages, or reach the
final JSONL. Loading is lazy so runs without `--embeddings` pay nothing.
"""
from __future__ import annotations


class EmbeddingSupport:
    def __init__(self, device: str = "auto"):
        self.device = device
        self._encoders = None
        self._failed = False

    @property
    def encoders(self):
        if self._encoders is None and not self._failed:
            try:
                from ..semantic_images import Encoders
                self._encoders = Encoders(self.device)
            except Exception:
                self._failed = True
        return self._encoders

    @property
    def available(self) -> bool:
        return self.encoders is not None

    def visual(self, image):
        encoders = self.encoders
        if encoders is None:
            return None
        import numpy as np
        return np.asarray(encoders.visual(image))

    def text(self, value: str, query: bool = False):
        encoders = self.encoders
        if encoders is None:
            return None
        import numpy as np
        return np.asarray(encoders.text(value, query=query))

    def group_similar(self, vectors: list, threshold: float = 0.97) -> list[int]:
        """Cluster near-identical page thumbnails; returns group ids per page.

        Used to spot repeated blank/separator/cover layouts cheaply. Cosine
        similarity here never gates extraction or verification.
        """
        import numpy as np
        groups = []
        assigned = [-1] * len(vectors)
        valid = [i for i, v in enumerate(vectors) if v is not None]
        if not valid:
            return [0] * len(vectors)
        matrix = np.stack([vectors[i] for i in valid])
        scores = matrix @ matrix.T
        np.fill_diagonal(scores, -1.0)
        next_group = 0
        for row, i in enumerate(valid):
            if assigned[i] >= 0:
                continue
            assigned[i] = next_group
            for col in range(row + 1, len(valid)):
                j = valid[col]
                if assigned[j] < 0 and scores[row, col] >= threshold:
                    assigned[j] = next_group
            next_group += 1
        for i in range(len(assigned)):
            if assigned[i] < 0:
                assigned[i] = next_group
                next_group += 1
        return assigned