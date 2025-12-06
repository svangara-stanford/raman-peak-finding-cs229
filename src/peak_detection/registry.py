"""
Registry of available peak detection backends.

Provides a simple mechanism to look up detection functions and metadata by technique
name (e.g. ``"bayesian"``, ``"em_mixture_model"``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Optional, Sequence

import numpy as np

from . import DetectedPeak, DetectionResult, PeakIdentifier


DetectionCallable = Callable[
    [np.ndarray, np.ndarray],
    DetectionResult,
]


@dataclass(frozen=True)
class TechniqueSpec:
    """Metadata describing a peak detection backend."""

    name: str
    detect: Callable[..., DetectionResult]
    description: str
    default_output_subdir: str


class DetectionRegistry:
    """Simple registry storing peak detection backends by name."""

    def __init__(self) -> None:
        self._techniques: Dict[str, TechniqueSpec] = {}

    def register(self, spec: TechniqueSpec) -> None:
        key = spec.name.lower()
        if key in self._techniques:
            raise ValueError(f"Duplicate registration for technique '{spec.name}'.")
        self._techniques[key] = spec

    def get(self, name: str) -> TechniqueSpec:
        try:
            return self._techniques[name.lower()]
        except KeyError as exc:
            raise KeyError(
                f"Unknown technique '{name}'. Available: {', '.join(self._techniques)}"
            ) from exc

    def list_names(self) -> Sequence[str]:
        return tuple(self._techniques)


registry = DetectionRegistry()


def _init_default_registry() -> None:
    """Populate the global registry with known backends."""
    from ..bayesian import detect_peaks as bayesian_detect
    from ..em_mixture_model import detect_peaks as em_detect
    from ..vae_peak_model import detect_peaks as vae_detect
    from ..amortized_bayes import detect_peaks as amortized_detect
    from ..nmf_pca import detect_peaks as nmf_detect

    registry.register(
        TechniqueSpec(
            name="bayesian",
            detect=bayesian_detect,
            description="MCMC Bayesian inference with pseudo-Voigt peaks.",
            default_output_subdir="bayesian",
        )
    )
    registry.register(
        TechniqueSpec(
            name="em_mixture_model",
            detect=em_detect,
            description="Gaussian/Lorentzian EM decomposition.",
            default_output_subdir="em_mixture_model",
        )
    )
    registry.register(
        TechniqueSpec(
            name="vae_peak_model",
            detect=vae_detect,
            description="Variational autoencoder latent peak activations.",
            default_output_subdir="vae_peak_model",
        )
    )
    registry.register(
        TechniqueSpec(
            name="amortized_bayes",
            detect=amortized_detect,
            description="Neural network approximating Bayesian posterior summaries.",
            default_output_subdir="amortized_bayes",
        )
    )
    registry.register(
        TechniqueSpec(
            name="nmf_pca",
            detect=nmf_detect,
            description="Non-negative matrix factorization / PCA baseline method.",
            default_output_subdir="nmf_pca",
        )
    )


_init_default_registry()

__all__ = [
    "DetectionRegistry",
    "TechniqueSpec",
    "registry",
]

