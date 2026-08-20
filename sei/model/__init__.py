"""Open-set, few-shot specific-emitter identification.

``EmitterModel`` is the single operational facade: train base emitters,
optionally meta-train on base-only episodes, embed I/Q windows, atomically
enroll one or several emitters without retraining, fit the known-only OFSCIL
threshold, identify samples, cluster already-rejected embeddings, and restore
complete state. The automatic clustering search cap and frozen result/state
containers are also public; state tensors are defensive copies and remain
ordinary mutable tensors.
"""

from ._emitter import (
    EmitterModel,
    EmitterModelState,
    Identification,
    MAX_AUTOMATIC_UNKNOWN_CLUSTERS,
    MetaTrainingReport,
    ThresholdStatistics,
    TrainingReport,
    UnknownClustering,
)

__all__ = [
    "EmitterModel",
    "EmitterModelState",
    "Identification",
    "MAX_AUTOMATIC_UNKNOWN_CLUSTERS",
    "MetaTrainingReport",
    "ThresholdStatistics",
    "TrainingReport",
    "UnknownClustering",
]
