from math import isqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.config import KMeansSettings
from src.models.dinov3_encoder import DINOv3Encoder


class KMeansAnomalyDetector:
    """Model the global distribution of raw normal patch embeddings."""

    def __init__(self, centroids: Tensor) -> None:
        self.centroids = centroids

    @classmethod
    @torch.inference_mode()
    def fit(
        cls, encoder: DINOv3Encoder, loader: DataLoader, side: int, config: KMeansSettings
    ) -> "KMeansAnomalyDetector":
        """Stream all patches once to a temporary local matrix for sklearn.fit."""
        device = next(encoder.parameters()).device
        shape = (len(loader.dataset) * side**2, encoder.output_dim)
        if shape[0] < config.n_clusters:
            raise ValueError("Fewer training patches than clusters")
        with TemporaryDirectory() as folder:
            features = np.memmap(Path(folder) / "patches.dat", mode="w+", dtype="float32", shape=shape)
            offset = 0
            for images in tqdm(loader, desc="Normal embeddings"):
                patches = encoder(images.to(device)).flatten(0, 1)
                features[offset:offset + len(patches)] = patches.cpu().numpy()
                offset += len(patches)
            if offset != shape[0]:
                raise ValueError("Expected all training patches exactly once")
            model = MiniBatchKMeans(**config.model_dump(), compute_labels=False)
            model.fit(features)
            del features
        return cls(torch.from_numpy(model.cluster_centers_).to(device))

    def score(self, full: Tensor) -> Tensor:
        """Return the nearest Euclidean centroid distance per patch [B, H, W]."""
        batch, patches, dim = full.shape
        side = isqrt(patches)
        distances = torch.cdist(full.reshape(-1, dim), self.centroids,
                                compute_mode="donot_use_mm_for_euclid_dist")
        return distances.amin(dim=1).view(batch, side, side)
