"""Streaming (image, label) dataset over Hugging Face ILSVRC/imagenet-1k parquet shards.

Labels are the standard ILSVRC class indices (the order of the torchvision weights). Module-level class
so that DataLoader workers can pickle it on Windows (spawn).
"""
from __future__ import annotations

import io

import numpy as np
import torch
from PIL import Image


class ParquetImages(torch.utils.data.IterableDataset):
    """Shards are split across DataLoader workers. The HF shards are already shuffled; `shuffle`
    additionally permutes shard and row order. `limit` caps the total number of samples per pass."""

    def __init__(self, files: list[str], transform, limit: int | None = None, shuffle: bool = False, seed: int = 0):
        super().__init__()
        self.files, self.tf, self.limit, self.shuffle, self.seed = list(files), transform, limit, shuffle, seed

    def __iter__(self):
        import pyarrow.parquet as pq

        wi = torch.utils.data.get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        rng = np.random.default_rng([self.seed, wid, int(torch.initial_seed() % (1 << 31))])
        mine = self.files[wid::nw]
        if self.shuffle:
            mine = [mine[i] for i in rng.permutation(len(mine))]
        quota = None if self.limit is None else self.limit // nw + (1 if wid < self.limit % nw else 0)
        n = 0
        for f in mine:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                t = pf.read_row_group(rg, columns=["image", "label"]).to_pydict()
                order = rng.permutation(len(t["label"])) if self.shuffle else range(len(t["label"]))
                for i in order:
                    if quota is not None and n >= quota:
                        return
                    img = Image.open(io.BytesIO(t["image"][i]["bytes"])).convert("RGB")
                    yield self.tf(img), int(t["label"][i])
                    n += 1
