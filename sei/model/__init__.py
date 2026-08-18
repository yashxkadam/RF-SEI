"""Open-set, few-shot specific-emitter identification.

``EmitterModel`` is the single operational facade: train base emitters, embed
I/Q windows, enroll a new physical emitter without retraining, fit a known-only
rejection threshold, identify samples, and reconstruct complete in-memory
state. The other exports are frozen result/state containers returned by it;
state tensors are defensive copies and remain ordinary mutable tensors.
"""

from ._emitter import (
    EmitterModel,
    EmitterModelState,
    Identification,
    ThresholdStatistics,
    TrainingReport,
)

__all__ = [
    "EmitterModel",
    "EmitterModelState",
    "Identification",
    "ThresholdStatistics",
    "TrainingReport",
]
