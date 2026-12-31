"""Latent space dimensionality reduction (PCA, t-SNE, optional UMAP) and diagnostics."""

from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score


def compute_latent_projection(
    latents: np.ndarray,
    method: str = "pca",
    random_state: int = 42,
    n_components: int = 2,
    perplexity: float = 30.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Projects latent vectors to 2D via PCA, t-SNE, or UMAP (graceful fallback if unavailable)."""
    z = np.asarray(latents, dtype=np.float32)
    m = method.lower()
    meta: Dict[str, Any] = {"method": m, "n_samples": int(len(z))}

    if m == "pca":
        model = PCA(n_components=n_components, random_state=random_state)
        emb = model.fit_transform(z)
        meta["explained_variance_ratio"] = [float(v) for v in model.explained_variance_ratio_]
        meta["total_explained_variance"] = float(np.sum(model.explained_variance_ratio_))
        return emb, meta

    if m == "tsne":
        safe_perp = min(float(perplexity), max(5.0, float(len(z) - 1) / 3.0))
        model = TSNE(
            n_components=n_components,
            perplexity=safe_perp,
            random_state=random_state,
            init="pca",
            learning_rate="auto",
        )
        emb = model.fit_transform(z)
        meta["perplexity"] = safe_perp
        return emb, meta

    if m == "umap":
        try:
            import umap  # type: ignore[import-not-found]

            try:
                reducer = umap.UMAP(
                    n_components=n_components,
                    random_state=random_state,
                    n_jobs=1,
                    compatibility_layout=True,
                )
            except TypeError:
                reducer = umap.UMAP(n_components=n_components, random_state=random_state, n_jobs=1)
            emb = reducer.fit_transform(z)
            return emb, meta
        except ImportError:
            # Graceful fallback to PCA with explicit warning flag
            model = PCA(n_components=n_components, random_state=random_state)
            emb = model.fit_transform(z)
            meta["method"] = "pca"
            meta["fallback_from"] = "umap"
            meta["note"] = "umap-learn not installed; fell back to PCA."
            meta["explained_variance_ratio"] = [float(v) for v in model.explained_variance_ratio_]
            meta["total_explained_variance"] = float(np.sum(model.explained_variance_ratio_))
            return emb, meta

    raise ValueError(f"Unsupported projection method: {method}. Choose pca, tsne, or umap.")


def compute_latent_cluster_metrics(latents: np.ndarray, labels: np.ndarray, max_samples: int = 3000, seed: int = 42) -> Dict[str, Any]:
    """Computes class silhouette score in latent space."""
    z = np.asarray(latents, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    if len(z) > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(z), size=max_samples, replace=False)
        z, y = z[idx], y[idx]
    score = float(silhouette_score(z, y)) if len(np.unique(y)) > 1 else 0.0
    return {"silhouette_score": score, "num_samples": int(len(z))}
