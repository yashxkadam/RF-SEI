"""Reproducible base, incremental, and open-set experiment orchestration."""

from __future__ import annotations

import json
import math
import os
import random
import shutil
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from types import MappingProxyType
from typing import Final, Iterable, Mapping

import torch

from sei.model import (
    EmitterModel,
    EmitterModelState,
    Identification,
    MAX_AUTOMATIC_UNKNOWN_CLUSTERS,
    MetaTrainingReport,
    ThresholdStatistics,
    TrainingReport,
    UnknownClustering,
)
from sei.signals import CaptureRecord, SignalSplits, SignalWindow, WindowDataset


_SUPPORT_SHOTS = 5
_UNKNOWN_LABEL = "UNKNOWN"
_MAX_TORCH_SEED: Final = 2**64 - 1
ABLATION_PRESET_NAMES: Final = (
    "baseline",
    "ofscil_complete",
    "ofscil_complete_meta",
    "ofscil_complete_meta_orthogonal",
    "ofscil_complete_meta_calibrator",
    "full_current_phase",
)
_DEFERRED_ABLATIONS: Final = {
    "multi_feature": "multi-feature input is deferred beyond the current phase",
    "reciprocal_osr": "reciprocal-point open-set recognition is deferred",
    "full_combined": (
        "depends on the deferred multi-feature and reciprocal-point work"
    ),
}


def ablation_availability() -> dict[str, object]:
    """Describe runnable and explicitly deferred comparison modes."""

    return {
        "available": list(ABLATION_PRESET_NAMES),
        "deferred": dict(_DEFERRED_ABLATIONS),
        "strongest_current": "full_current_phase",
    }


class ExperimentError(ValueError):
    """Raised when an experiment plan or dataset cannot satisfy the protocol."""


@dataclass(frozen=True, slots=True)
class ExperimentMetrics:
    """Identification and open-set metrics for one evaluation stage.

    Empty accuracy groups and ratios with a zero denominator are ``None``.
    Harmonic accuracy is ``0.0`` when both populated component accuracies are zero.
    """

    sample_count: int
    known_identification_accuracy: float | None
    unknown_detection_accuracy: float | None
    unknown_detection_precision: float | None
    unknown_detection_recall: float | None
    unknown_detection_f1: float | None
    overall_accuracy: float | None
    old_emitter_accuracy: float | None
    new_emitter_accuracy: float | None
    harmonic_accuracy: float | None
    per_emitter_accuracy: dict[str, float]
    confusion_labels: tuple[str, ...]
    confusion_matrix: tuple[tuple[int, ...], ...]

    @classmethod
    def from_predictions(
        cls,
        *,
        true_emitters: Iterable[str],
        predicted_emitters: Iterable[str | None],
        known_emitters: Iterable[str],
        old_emitters: Iterable[str] = (),
        new_emitters: Iterable[str] = (),
    ) -> ExperimentMetrics:
        truth = tuple(true_emitters)
        predictions = tuple(predicted_emitters)
        known = tuple(known_emitters)
        old = frozenset(old_emitters)
        new = frozenset(new_emitters)
        if len(truth) != len(predictions):
            raise ExperimentError("true and predicted emitter counts must match")
        if len(known) != len(set(known)):
            raise ExperimentError("known emitters must be unique")
        known_set = frozenset(known)
        if _UNKNOWN_LABEL in known_set:
            raise ExperimentError(
                f"emitter ID {_UNKNOWN_LABEL!r} is reserved for open-set output"
            )
        if not old <= known_set or not new <= known_set or old & new:
            raise ExperimentError(
                "old and new emitters must be disjoint subsets of known emitters"
            )
        invalid_predictions = {
            prediction
            for prediction in predictions
            if prediction is not None and prediction not in known_set
        }
        if invalid_predictions:
            raise ExperimentError(
                f"predictions contain emitters outside the known set: "
                f"{sorted(invalid_predictions)!r}"
            )

        unknown = _UNKNOWN_LABEL
        labels = known + (unknown,)
        label_indices = {label: index for index, label in enumerate(labels)}
        mapped_truth = tuple(
            emitter_id if emitter_id in known_set else unknown for emitter_id in truth
        )
        mapped_predictions = tuple(
            emitter_id if emitter_id is not None else unknown
            for emitter_id in predictions
        )
        matrix = [[0 for _ in labels] for _ in labels]
        for actual, predicted in zip(mapped_truth, mapped_predictions, strict=True):
            matrix[label_indices[actual]][label_indices[predicted]] += 1

        known_indices = tuple(
            index for index, emitter_id in enumerate(truth) if emitter_id in known_set
        )
        old_indices = tuple(
            index for index, emitter_id in enumerate(truth) if emitter_id in old
        )
        new_indices = tuple(
            index for index, emitter_id in enumerate(truth) if emitter_id in new
        )

        def identification_accuracy(indices: tuple[int, ...]) -> float | None:
            if not indices:
                return None
            correct = sum(predictions[index] == truth[index] for index in indices)
            return correct / len(indices)

        sample_count = len(truth)
        true_unknown = tuple(label == unknown for label in mapped_truth)
        predicted_unknown = tuple(label == unknown for label in mapped_predictions)
        true_positives = sum(
            actual and predicted
            for actual, predicted in zip(
                true_unknown, predicted_unknown, strict=True
            )
        )
        true_negatives = sum(
            not actual and not predicted
            for actual, predicted in zip(
                true_unknown, predicted_unknown, strict=True
            )
        )
        false_positives = sum(
            not actual and predicted
            for actual, predicted in zip(
                true_unknown, predicted_unknown, strict=True
            )
        )
        false_negatives = sum(
            actual and not predicted
            for actual, predicted in zip(
                true_unknown, predicted_unknown, strict=True
            )
        )
        detection_accuracy = (
            (true_positives + true_negatives) / sample_count
            if sample_count
            else None
        )
        precision_denominator = true_positives + false_positives
        precision = (
            true_positives / precision_denominator
            if precision_denominator
            else None
        )
        recall_denominator = true_positives + false_negatives
        recall = (
            true_positives / recall_denominator if recall_denominator else None
        )
        if precision is None or recall is None:
            f1 = None
        elif precision + recall == 0.0:
            f1 = 0.0
        else:
            f1 = 2.0 * precision * recall / (precision + recall)

        old_accuracy = identification_accuracy(old_indices)
        new_accuracy = identification_accuracy(new_indices)
        if old_accuracy is None or new_accuracy is None:
            harmonic_accuracy = None
        elif old_accuracy + new_accuracy == 0.0:
            harmonic_accuracy = 0.0
        else:
            harmonic_accuracy = (
                2.0
                * old_accuracy
                * new_accuracy
                / (old_accuracy + new_accuracy)
            )
        per_emitter_accuracy = {
            emitter_id: (
                sum(
                    mapped_truth[index] == mapped_predictions[index]
                    for index, actual in enumerate(truth)
                    if actual == emitter_id
                )
                / sum(actual == emitter_id for actual in truth)
            )
            for emitter_id in sorted(set(truth))
        }

        return cls(
            sample_count=sample_count,
            known_identification_accuracy=identification_accuracy(known_indices),
            unknown_detection_accuracy=detection_accuracy,
            unknown_detection_precision=precision,
            unknown_detection_recall=recall,
            unknown_detection_f1=f1,
            overall_accuracy=(
                sum(
                    actual == predicted
                    for actual, predicted in zip(
                        mapped_truth, mapped_predictions, strict=True
                    )
                )
                / sample_count
                if sample_count
                else None
            ),
            old_emitter_accuracy=old_accuracy,
            new_emitter_accuracy=new_accuracy,
            harmonic_accuracy=harmonic_accuracy,
            per_emitter_accuracy=per_emitter_accuracy,
            confusion_labels=labels,
            confusion_matrix=tuple(tuple(row) for row in matrix),
        )


def aggregate_fold_metrics(
    metrics_by_mode: Mapping[str, Iterable[ExperimentMetrics]],
    *,
    baseline_mode: str = "baseline",
) -> dict[str, dict[str, object]]:
    """Aggregate paired fold metrics with population standard deviations."""

    folds = {mode: tuple(metrics) for mode, metrics in metrics_by_mode.items()}
    if baseline_mode not in folds:
        raise ExperimentError(f"baseline mode {baseline_mode!r} is required")
    fold_count = len(folds[baseline_mode])
    if fold_count == 0:
        raise ExperimentError("at least one completed baseline fold is required")
    if any(len(mode_folds) != fold_count for mode_folds in folds.values()):
        raise ExperimentError("all modes must contain the same paired folds")

    def summarize(values: tuple[float, ...]) -> dict[str, object]:
        if not values:
            return {
                "mean": None,
                "standard_deviation": None,
                "fold_count": 0,
            }
        mean = sum(values) / len(values)
        deviation = math.sqrt(
            sum((value - mean) ** 2 for value in values) / len(values)
        )
        return {
            "mean": mean,
            "standard_deviation": deviation,
            "fold_count": len(values),
        }

    metric_names = (
        "known_identification_accuracy",
        "old_emitter_accuracy",
        "new_emitter_accuracy",
        "harmonic_accuracy",
        "unknown_detection_accuracy",
        "unknown_detection_precision",
        "unknown_detection_recall",
        "unknown_detection_f1",
        "overall_accuracy",
    )
    aggregated: dict[str, dict[str, object]] = {}
    baseline = folds[baseline_mode]
    for mode, mode_folds in folds.items():
        mode_metrics: dict[str, object] = {}
        for metric_name in metric_names:
            values = tuple(
                float(value)
                for fold in mode_folds
                if (value := getattr(fold, metric_name)) is not None
            )
            paired_changes = tuple(
                float(mode_value) - float(baseline_value)
                for mode_fold, baseline_fold in zip(
                    mode_folds, baseline, strict=True
                )
                if (mode_value := getattr(mode_fold, metric_name)) is not None
                and (baseline_value := getattr(baseline_fold, metric_name))
                is not None
            )
            summary = summarize(values)
            summary["paired_change_from_baseline"] = summarize(paired_changes)
            mode_metrics[metric_name] = summary
        emitters = sorted(
            {
                emitter_id
                for fold in (*mode_folds, *baseline)
                for emitter_id in fold.per_emitter_accuracy
            }
        )
        per_emitter: dict[str, dict[str, object]] = {}
        for emitter_id in emitters:
            values = tuple(
                fold.per_emitter_accuracy[emitter_id]
                for fold in mode_folds
                if emitter_id in fold.per_emitter_accuracy
            )
            paired_changes = tuple(
                mode_fold.per_emitter_accuracy[emitter_id]
                - baseline_fold.per_emitter_accuracy[emitter_id]
                for mode_fold, baseline_fold in zip(
                    mode_folds, baseline, strict=True
                )
                if emitter_id in mode_fold.per_emitter_accuracy
                and emitter_id in baseline_fold.per_emitter_accuracy
            )
            summary = summarize(values)
            summary["paired_change_from_baseline"] = summarize(paired_changes)
            per_emitter[emitter_id] = summary
        mode_metrics["per_emitter_accuracy"] = per_emitter
        aggregated[mode] = mode_metrics
    return aggregated


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Effective role counts and model-run controls for an experiment.

    Role counts cover every emitter that has at least one window in the supplied
    splits; the runner does not silently leave additional emitters unassigned.
    """

    base_emitter_count: int
    incremental_emitter_count: int
    unknown_emitter_count: int
    seed: int = 0
    device: str = "cpu"
    deterministic: bool = True
    epochs: int = 50
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8
    min_delta: float = 1e-4
    max_gradient_norm: float = 5.0
    threshold_confidence: float = 0.95
    threshold_scale: float = 1.0
    augmentation_weight: float = 0.1
    augmentation_mode: str = "noise_consistency"
    augmentation_noise_std: float = 0.02
    augmentation_alpha: float = 0.5
    augmentation_noise_variance: float = 4e-4
    augmentation_probability: float = 1.0
    augmentation_label_strategy: str = "source_a"
    calibrate_enrollment: bool = False
    calibration_strength: float = 0.1
    calibration_temperature: float = 16.0
    enrollment_session_size: int = 1
    require_distinct_enrollment_captures: bool = False
    meta_episode_count: int = 0
    meta_pseudo_old_emitter_count: int = 1
    meta_pseudo_new_emitter_count: int = 1
    meta_pseudo_unknown_emitter_count: int = 1
    meta_support_shots: int = 1
    meta_query_shots: int = 1
    meta_learning_rate: float = 1e-4
    meta_unknown_margin_weight: float = 0.0
    meta_unknown_distance_margin: float = 0.5
    prototype_separation_weight: float = 0.0
    learned_meta_calibrator: bool = False
    cluster_unknowns: bool = False
    unknown_cluster_count: int | None = None
    min_unknown_clusters: int = 1
    max_unknown_clusters: int = 8

    def __post_init__(self) -> None:
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError("seed must be an integer")
        if not 0 <= self.seed <= _MAX_TORCH_SEED:
            raise ValueError("seed must be between 0 and 2**64 - 1")
        for name, value in (
            ("base_emitter_count", self.base_emitter_count),
            ("incremental_emitter_count", self.incremental_emitter_count),
            ("unknown_emitter_count", self.unknown_emitter_count),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.base_emitter_count < 2:
            raise ValueError("base_emitter_count must be at least two")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be a non-empty string")
        if not isinstance(self.deterministic, bool):
            raise TypeError("deterministic must be a boolean")
        for name, value in (("epochs", self.epochs), ("batch_size", self.batch_size)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.patience, int) or isinstance(self.patience, bool):
            raise ValueError("patience must be a positive integer")
        if self.patience <= 0:
            raise ValueError("patience must be a positive integer")
        for name, value, allow_zero in (
            ("learning_rate", self.learning_rate, False),
            ("weight_decay", self.weight_decay, True),
            ("min_delta", self.min_delta, True),
            ("max_gradient_norm", self.max_gradient_norm, False),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                or value < 0.0
                or (not allow_zero and value == 0.0)
            ):
                qualifier = "non-negative" if allow_zero else "positive"
                raise ValueError(f"{name} must be finite and {qualifier}")
        if (
            not isinstance(self.threshold_confidence, (int, float))
            or isinstance(self.threshold_confidence, bool)
            or not math.isfinite(float(self.threshold_confidence))
            or not 0.0 < self.threshold_confidence < 1.0
        ):
            raise ValueError("threshold_confidence must be between zero and one")
        if (
            not isinstance(self.threshold_scale, (int, float))
            or isinstance(self.threshold_scale, bool)
            or not math.isfinite(float(self.threshold_scale))
            or self.threshold_scale <= 0.0
        ):
            raise ValueError("threshold_scale must be finite and positive")
        if not isinstance(self.calibrate_enrollment, bool):
            raise TypeError("calibrate_enrollment must be a boolean")
        if not isinstance(self.require_distinct_enrollment_captures, bool):
            raise TypeError(
                "require_distinct_enrollment_captures must be a boolean"
            )
        if self.augmentation_mode not in {
            "none",
            "noise_consistency",
            "ofscil_class",
        }:
            raise ValueError("augmentation_mode is not supported")
        if self.augmentation_label_strategy not in {"source_a", "source_b"}:
            raise ValueError("augmentation_label_strategy is not supported")
        for name, value in (
            ("augmentation_weight", self.augmentation_weight),
            ("augmentation_noise_std", self.augmentation_noise_std),
            ("augmentation_noise_variance", self.augmentation_noise_variance),
            ("meta_unknown_margin_weight", self.meta_unknown_margin_weight),
            ("prototype_separation_weight", self.prototype_separation_weight),
        ):
            _finite_configuration_number(value, name, allow_zero=True)
        for name, value in (
            ("augmentation_alpha", self.augmentation_alpha),
            ("augmentation_probability", self.augmentation_probability),
            ("calibration_strength", self.calibration_strength),
        ):
            number = _finite_configuration_number(value, name, allow_zero=True)
            if number > 1.0:
                raise ValueError(f"{name} must be between zero and one")
        _finite_configuration_number(
            self.calibration_temperature,
            "calibration_temperature",
            allow_zero=False,
        )
        _finite_configuration_number(
            self.meta_learning_rate, "meta_learning_rate", allow_zero=False
        )
        unknown_margin = _finite_configuration_number(
            self.meta_unknown_distance_margin,
            "meta_unknown_distance_margin",
            allow_zero=True,
        )
        if unknown_margin > 2.0:
            raise ValueError("meta_unknown_distance_margin must be at most two")
        for name, value in (
            ("enrollment_session_size", self.enrollment_session_size),
            ("meta_pseudo_old_emitter_count", self.meta_pseudo_old_emitter_count),
            ("meta_pseudo_new_emitter_count", self.meta_pseudo_new_emitter_count),
            (
                "meta_pseudo_unknown_emitter_count",
                self.meta_pseudo_unknown_emitter_count,
            ),
            ("meta_support_shots", self.meta_support_shots),
            ("meta_query_shots", self.meta_query_shots),
            ("min_unknown_clusters", self.min_unknown_clusters),
            ("max_unknown_clusters", self.max_unknown_clusters),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            not isinstance(self.meta_episode_count, int)
            or isinstance(self.meta_episode_count, bool)
            or self.meta_episode_count < 0
        ):
            raise ValueError("meta_episode_count must be a non-negative integer")
        if self.meta_episode_count > 0 and (
            self.meta_pseudo_old_emitter_count
            + self.meta_pseudo_new_emitter_count
            + self.meta_pseudo_unknown_emitter_count
            > self.base_emitter_count
        ):
            raise ValueError(
                "meta episode roles exceed the configured base emitter count"
            )
        if not isinstance(self.learned_meta_calibrator, bool):
            raise TypeError("learned_meta_calibrator must be a boolean")
        if self.learned_meta_calibrator and self.meta_episode_count == 0:
            raise ValueError(
                "learned_meta_calibrator requires meta_episode_count greater than zero"
            )
        if not isinstance(self.cluster_unknowns, bool):
            raise TypeError("cluster_unknowns must be a boolean")
        if self.unknown_cluster_count is not None and (
            not isinstance(self.unknown_cluster_count, int)
            or isinstance(self.unknown_cluster_count, bool)
            or self.unknown_cluster_count <= 0
        ):
            raise ValueError("unknown_cluster_count must be positive or None")
        if self.min_unknown_clusters > self.max_unknown_clusters:
            raise ValueError(
                "min_unknown_clusters cannot exceed max_unknown_clusters"
            )
        if (
            self.unknown_cluster_count is None
            and self.max_unknown_clusters > MAX_AUTOMATIC_UNKNOWN_CLUSTERS
        ):
            raise ValueError(
                "max_unknown_clusters must be at most "
                f"{MAX_AUTOMATIC_UNKNOWN_CLUSTERS} for automatic estimation"
            )


def ablation_presets(
    base: ExperimentConfig,
    *,
    modes: Iterable[str] | None = None,
) -> Mapping[str, ExperimentConfig]:
    """Build requested feature ablations over one shared experiment protocol."""

    if not isinstance(base, ExperimentConfig):
        raise TypeError("base must be an ExperimentConfig")
    requested_modes = tuple(ABLATION_PRESET_NAMES if modes is None else modes)
    if not requested_modes or len(requested_modes) != len(set(requested_modes)):
        raise ExperimentError("ablation modes must be non-empty and unique")
    unavailable = tuple(
        mode for mode in requested_modes if mode not in ABLATION_PRESET_NAMES
    )
    if unavailable:
        raise ExperimentError(f"ablation modes are unavailable: {unavailable!r}")
    shared = replace(
        base,
        enrollment_session_size=max(1, base.incremental_emitter_count),
        augmentation_weight=0.1,
        augmentation_mode="noise_consistency",
        augmentation_noise_std=0.02,
        augmentation_alpha=0.5,
        augmentation_noise_variance=4e-4,
        augmentation_probability=1.0,
        augmentation_label_strategy="source_a",
        calibrate_enrollment=False,
        calibration_strength=0.1,
        calibration_temperature=16.0,
        meta_episode_count=0,
        meta_pseudo_old_emitter_count=1,
        meta_pseudo_new_emitter_count=1,
        meta_pseudo_unknown_emitter_count=1,
        meta_support_shots=2,
        meta_query_shots=1,
        meta_learning_rate=1e-4,
        meta_unknown_margin_weight=0.0,
        meta_unknown_distance_margin=0.5,
        prototype_separation_weight=0.0,
        learned_meta_calibrator=False,
        cluster_unknowns=False,
        unknown_cluster_count=None,
        min_unknown_clusters=1,
        max_unknown_clusters=8,
    )
    presets: dict[str, ExperimentConfig] = {}
    if "baseline" in requested_modes:
        presets["baseline"] = shared

    nonbaseline_modes = tuple(
        mode for mode in requested_modes if mode != "baseline"
    )
    if nonbaseline_modes:
        complete = replace(
            shared,
            augmentation_mode="ofscil_class",
            calibrate_enrollment=True,
        )
        if "ofscil_complete" in requested_modes:
            presets["ofscil_complete"] = complete

        meta_modes = tuple(
            mode
            for mode in requested_modes
            if mode
            in {
                "ofscil_complete_meta",
                "ofscil_complete_meta_orthogonal",
                "ofscil_complete_meta_calibrator",
                "full_current_phase",
            }
        )
        if meta_modes:
            if base.base_emitter_count < 3:
                raise ExperimentError(
                    f"evaluation mode {meta_modes[0]!r} requires at least three "
                    "base emitters"
                )
            meta = replace(complete, meta_episode_count=8)
            if "ofscil_complete_meta" in requested_modes:
                presets["ofscil_complete_meta"] = meta
            if "ofscil_complete_meta_orthogonal" in requested_modes:
                presets["ofscil_complete_meta_orthogonal"] = replace(
                    meta, prototype_separation_weight=0.1
                )
            if "ofscil_complete_meta_calibrator" in requested_modes:
                presets["ofscil_complete_meta_calibrator"] = replace(
                    meta, learned_meta_calibrator=True
                )
            if "full_current_phase" in requested_modes:
                presets["full_current_phase"] = replace(
                    meta,
                    meta_unknown_margin_weight=0.1,
                    prototype_separation_weight=0.1,
                    learned_meta_calibrator=True,
                    cluster_unknowns=True,
                )
    return MappingProxyType({mode: presets[mode] for mode in requested_modes})


@dataclass(frozen=True, slots=True)
class MetaEpisodeConfig:
    """Seeded role and shot counts for base-training-only meta tasks."""

    episode_count: int
    pseudo_old_emitter_count: int
    pseudo_new_emitter_count: int
    pseudo_unknown_emitter_count: int
    support_shots: int
    query_shots: int
    seed: int = 0

    def __post_init__(self) -> None:
        for name, value in (
            ("episode_count", self.episode_count),
            ("pseudo_old_emitter_count", self.pseudo_old_emitter_count),
            ("pseudo_new_emitter_count", self.pseudo_new_emitter_count),
            ("pseudo_unknown_emitter_count", self.pseudo_unknown_emitter_count),
            ("support_shots", self.support_shots),
            ("query_shots", self.query_shots),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ExperimentError(f"{name} must be a positive integer")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ExperimentError("meta episode seed must be a non-negative integer")


EpisodeSample = tuple[int, str]


@dataclass(frozen=True, slots=True)
class MetaEpisode:
    """One temporary disjoint pseudo-old/new/unknown training assignment."""

    episode_index: int
    pseudo_old_emitters: tuple[str, ...]
    pseudo_new_emitters: tuple[str, ...]
    pseudo_unknown_emitters: tuple[str, ...]
    support_samples: tuple[EpisodeSample, ...]
    old_query_samples: tuple[EpisodeSample, ...]
    new_query_samples: tuple[EpisodeSample, ...]
    unknown_query_samples: tuple[EpisodeSample, ...]


def sample_meta_episodes(
    base_training_labels: Iterable[str],
    configuration: MetaEpisodeConfig,
) -> tuple[MetaEpisode, ...]:
    """Sample deterministic episodes from base-training labels only.

    Indices refer to the caller's base-training tensor. Samples may be reused
    across episodes, but roles and support/query samples never overlap within
    an episode.
    """

    if not isinstance(configuration, MetaEpisodeConfig):
        raise TypeError("configuration must be a MetaEpisodeConfig")
    labels = tuple(base_training_labels)
    if not labels:
        raise ExperimentError("meta episodes require base-training samples")
    by_emitter: dict[str, list[int]] = {}
    for index, emitter_id in enumerate(labels):
        if not isinstance(emitter_id, str) or not emitter_id.strip():
            raise ExperimentError("meta episode emitter IDs must be non-empty strings")
        if emitter_id == _UNKNOWN_LABEL:
            raise ExperimentError(f"emitter ID {_UNKNOWN_LABEL!r} is reserved")
        by_emitter.setdefault(emitter_id, []).append(index)
    emitters = sorted(by_emitter)
    role_count = (
        configuration.pseudo_old_emitter_count
        + configuration.pseudo_new_emitter_count
        + configuration.pseudo_unknown_emitter_count
    )
    if len(emitters) < role_count:
        raise ExperimentError(
            "meta episode roles require "
            f"{role_count} distinct base-training emitters; found {len(emitters)}"
        )
    required_samples = configuration.support_shots + configuration.query_shots
    insufficient = {
        emitter_id: len(indices)
        for emitter_id, indices in by_emitter.items()
        if len(indices) < required_samples
    }
    if insufficient:
        raise ExperimentError(
            "each base-training emitter needs at least "
            f"support_shots + query_shots = {required_samples} samples; "
            f"insufficient={insufficient!r}"
        )

    episodes: list[MetaEpisode] = []
    for episode_index in range(configuration.episode_count):
        randomizer = random.Random(
            f"sei-meta-episode-v1:{configuration.seed}:{episode_index}"
        )
        selected_emitters = randomizer.sample(emitters, role_count)
        old_stop = configuration.pseudo_old_emitter_count
        new_stop = old_stop + configuration.pseudo_new_emitter_count
        old_emitters = tuple(selected_emitters[:old_stop])
        new_emitters = tuple(selected_emitters[old_stop:new_stop])
        unknown_emitters = tuple(selected_emitters[new_stop:])
        support: list[EpisodeSample] = []
        old_queries: list[EpisodeSample] = []
        new_queries: list[EpisodeSample] = []
        unknown_queries: list[EpisodeSample] = []
        for emitter_id in old_emitters:
            chosen = randomizer.sample(
                by_emitter[emitter_id], configuration.query_shots
            )
            old_queries.extend((index, emitter_id) for index in chosen)
        for emitter_id in new_emitters:
            chosen = randomizer.sample(by_emitter[emitter_id], required_samples)
            support.extend(
                (index, emitter_id)
                for index in chosen[: configuration.support_shots]
            )
            new_queries.extend(
                (index, emitter_id)
                for index in chosen[configuration.support_shots :]
            )
        for emitter_id in unknown_emitters:
            chosen = randomizer.sample(
                by_emitter[emitter_id], configuration.query_shots
            )
            unknown_queries.extend((index, emitter_id) for index in chosen)
        episodes.append(
            MetaEpisode(
                episode_index=episode_index,
                pseudo_old_emitters=old_emitters,
                pseudo_new_emitters=new_emitters,
                pseudo_unknown_emitters=unknown_emitters,
                support_samples=tuple(support),
                old_query_samples=tuple(old_queries),
                new_query_samples=tuple(new_queries),
                unknown_query_samples=tuple(unknown_queries),
            )
        )
    return tuple(episodes)


@dataclass(frozen=True, slots=True)
class ExperimentPlan:
    """Disjoint emitter roles, with incremental order defining session order."""

    seed: int
    base_emitters: tuple[str, ...]
    incremental_emitters: tuple[str, ...]
    unknown_emitters: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError("seed must be an integer")
        if not 0 <= self.seed <= _MAX_TORCH_SEED:
            raise ValueError("seed must be between 0 and 2**64 - 1")
        roles = self.all_emitters
        if _UNKNOWN_LABEL in roles:
            raise ExperimentError(
                f"emitter ID {_UNKNOWN_LABEL!r} is reserved for open-set output"
            )
        if len(roles) != len(set(roles)):
            raise ExperimentError(
                "an emitter may not occupy multiple experiment roles"
            )

    @property
    def all_emitters(self) -> tuple[str, ...]:
        return self.base_emitters + self.incremental_emitters + self.unknown_emitters

    def support_samples(
        self,
        splits: SignalSplits,
        emitter_id: str,
        *,
        require_distinct_captures: bool = False,
    ) -> tuple[SignalWindow, ...]:
        """Select the session's deterministic five shots from the train split."""

        if emitter_id not in self.incremental_emitters:
            raise ValueError(f"{emitter_id!r} is not an incremental emitter")
        if require_distinct_captures:
            test_ranges: dict[Path, list[tuple[int, int]]] = {}
            test_capture_ids = set(splits.test.capture_ids)
            for capture in splits.test.captures:
                path, start, stop = capture.source_range
                test_ranges.setdefault(path, []).append((start, stop))
            candidates: list[CaptureRecord] = []
            seen_capture_ids: set[str] = set()
            for capture in sorted(
                splits.train.captures,
                key=lambda candidate: candidate.capture_id,
            ):
                if (
                    capture.emitter_id != emitter_id
                    or capture.capture_id in seen_capture_ids
                    or capture.capture_id in test_capture_ids
                    or capture.sample_count < splits.train.window_length
                ):
                    continue
                path, start, stop = capture.source_range
                if any(
                    start < other_stop and other_start < stop
                    for other_start, other_stop in test_ranges.get(path, ())
                ):
                    continue
                seen_capture_ids.add(capture.capture_id)
                candidates.append(capture)
            if len(candidates) < _SUPPORT_SHOTS:
                raise ExperimentError(
                    f"incremental emitter {emitter_id!r} requires exactly five "
                    "distinct training capture IDs; "
                    f"found {len(candidates)}"
                )

            generator = random.Random(f"sei-support-v2:{self.seed}:{emitter_id}")
            generator.shuffle(candidates)
            selected_captures = []
            seen_group_parts: list[set[str]] = []
            while len(selected_captures) < _SUPPORT_SHOTS:
                def diversity_score(candidate: CaptureRecord) -> int:
                    group_id = candidate.split_group_id
                    return sum(
                        index >= len(seen_group_parts)
                        or part not in seen_group_parts[index]
                        for index, part in enumerate(group_id)
                    )

                selected = max(candidates, key=diversity_score)
                candidates.remove(selected)
                selected_captures.append(selected)
                while len(seen_group_parts) < len(selected.split_group_id):
                    seen_group_parts.append(set())
                for index, part in enumerate(selected.split_group_id):
                    seen_group_parts[index].add(part)

            support = []
            for capture in selected_captures:
                capture_windows = WindowDataset(
                    (capture,),
                    window_length=splits.train.window_length,
                    stride=splits.train.stride,
                    normalization=splits.train.normalization,
                )
                support.append(capture_windows[generator.randrange(len(capture_windows))])
            return tuple(support)

        test_ranges = _source_ranges(splits.test)
        all_candidates = sorted(
            (
                window
                for window in splits.train
                if window.emitter_id == emitter_id
            ),
            key=lambda window: (
                window.capture_id,
                window.window_start,
                window.window_stop,
            ),
        )
        candidates = [
            window
            for window in all_candidates
            if not _overlaps_ranges(window, test_ranges)
        ]
        if len(candidates) < _SUPPORT_SHOTS:
            if len(candidates) < len(all_candidates):
                raise ExperimentError(
                    f"support candidate pool for incremental emitter {emitter_id!r} "
                    "overlaps test evaluation data; exactly five clean training "
                    f"support samples are required; found {len(candidates)}"
                )
            raise ExperimentError(
                f"incremental emitter {emitter_id!r} requires exactly five "
                f"training support samples; found {len(candidates)}"
            )
        generator = random.Random(f"sei-support-v1:{self.seed}:{emitter_id}")
        return tuple(generator.sample(candidates, _SUPPORT_SHOTS))

    @classmethod
    def from_emitters(
        cls,
        emitter_ids: Iterable[str],
        configuration: ExperimentConfig,
    ) -> ExperimentPlan:
        emitters = sorted(set(emitter_ids))
        expected_count = (
            configuration.base_emitter_count
            + configuration.incremental_emitter_count
            + configuration.unknown_emitter_count
        )
        if len(emitters) != expected_count:
            raise ValueError(
                f"configuration assigns {expected_count} emitters, "
                f"but the dataset provides {len(emitters)}"
            )

        random.Random(configuration.seed).shuffle(emitters)
        base_stop = configuration.base_emitter_count
        incremental_stop = base_stop + configuration.incremental_emitter_count
        return cls(
            seed=configuration.seed,
            base_emitters=tuple(emitters[:base_stop]),
            incremental_emitters=tuple(emitters[base_stop:incremental_stop]),
            unknown_emitters=tuple(emitters[incremental_stop:]),
        )

    @classmethod
    def balanced_rotations(
        cls,
        emitter_ids: Iterable[str],
        configuration: ExperimentConfig,
    ) -> tuple[ExperimentPlan, ...]:
        """Build deterministic cyclic folds balanced across configured roles."""

        emitters = sorted(set(emitter_ids))
        expected_count = (
            configuration.base_emitter_count
            + configuration.incremental_emitter_count
            + configuration.unknown_emitter_count
        )
        if len(emitters) != expected_count:
            raise ValueError(
                f"configuration assigns {expected_count} emitters, "
                f"but the dataset provides {len(emitters)}"
            )
        random.Random(configuration.seed).shuffle(emitters)
        rotations: list[ExperimentPlan] = []
        for offset in range(len(emitters)):
            rotated = emitters[offset:] + emitters[:offset]
            base_stop = configuration.base_emitter_count
            incremental_stop = base_stop + configuration.incremental_emitter_count
            rotations.append(
                cls(
                    seed=configuration.seed,
                    base_emitters=tuple(rotated[:base_stop]),
                    incremental_emitters=tuple(rotated[base_stop:incremental_stop]),
                    unknown_emitters=tuple(rotated[incremental_stop:]),
                )
            )
        return tuple(rotations)


SampleReference = tuple[str, str, int, int]


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Observable result of the pre-enrollment or post-session evaluation."""

    stage: str
    session_index: int
    enrolled_emitter: str | None
    enrolled_emitters: tuple[str, ...]
    known_emitters: tuple[str, ...]
    old_emitters: tuple[str, ...]
    new_emitters: tuple[str, ...]
    support_samples: tuple[SampleReference, ...]
    calibration_samples: tuple[SampleReference, ...]
    threshold_statistics: ThresholdStatistics
    identifications: tuple[Identification, ...]
    metrics: ExperimentMetrics
    inference_runtime_seconds: float


@dataclass(frozen=True, slots=True)
class RunResult:
    """Complete in-memory result of one reproducible experiment lifecycle."""

    configuration: ExperimentConfig
    plan: ExperimentPlan
    encoder_version: str
    encoder_frozen_after_base: bool
    encoder_unchanged_after_enrollment: bool
    model_configuration: tuple[tuple[str, object], ...]
    model_reproducibility: tuple[tuple[str, object], ...]
    training_report: TrainingReport
    meta_training_report: MetaTrainingReport | None
    training_runtime_seconds: float
    inference_runtime_seconds: float
    evaluations: tuple[EvaluationResult, ...]
    unknown_clustering: UnknownClustering | None = field(
        repr=False, compare=False
    )
    final_model_state: EmitterModelState = field(repr=False, compare=False)

    @property
    def final_known_emitters(self) -> tuple[str, ...]:
        return self.evaluations[-1].known_emitters

    def to_dict(self) -> dict[str, object]:
        """Return the complete result as JSON-native values."""

        payload = _json_native(
            {
                "configuration": asdict(self.configuration),
                "plan": asdict(self.plan),
                "encoder_version": self.encoder_version,
                "encoder_frozen_after_base": self.encoder_frozen_after_base,
                "encoder_unchanged_after_enrollment": (
                    self.encoder_unchanged_after_enrollment
                ),
                "model_configuration": self.model_configuration,
                "model_reproducibility": self.model_reproducibility,
                "training_report": asdict(self.training_report),
                "meta_training_report": (
                    None
                    if self.meta_training_report is None
                    else asdict(self.meta_training_report)
                ),
                "evaluations": tuple(
                    {
                        key: value
                        for key, value in asdict(evaluation).items()
                        if key != "inference_runtime_seconds"
                    }
                    for evaluation in self.evaluations
                ),
                "unknown_clustering": (
                    None
                    if self.unknown_clustering is None
                    else asdict(self.unknown_clustering)
                ),
            }
        )
        if not isinstance(payload, dict):
            raise TypeError("run result serialization did not produce an object")
        serialized_plan = payload["plan"]
        if not isinstance(serialized_plan, dict):
            raise TypeError("experiment plan serialization did not produce an object")
        payload["model_configuration"] = {
            key: _json_native(value) for key, value in self.model_configuration
        }
        payload["model_reproducibility"] = {
            key: _json_native(value) for key, value in self.model_reproducibility
        }
        serialized_plan["sessions"] = [
            {
                "session_index": evaluation.session_index,
                **(
                    {"emitter_id": evaluation.enrolled_emitter}
                    if evaluation.enrolled_emitter is not None
                    else {"emitter_ids": list(evaluation.enrolled_emitters)}
                ),
            }
            for evaluation in self.evaluations[1:]
        ]
        payload["final_known_emitters"] = list(self.final_known_emitters)
        return payload

    @property
    def summary(self) -> dict[str, object]:
        """Return a concise JSON-native final-run summary."""

        final_metrics = self.evaluations[-1].metrics
        return {
            "seed": self.configuration.seed,
            "sessions_completed": len(self.evaluations) - 1,
            "final_known_emitters": list(self.final_known_emitters),
            "final_metrics": {
                "known_identification_accuracy": (
                    final_metrics.known_identification_accuracy
                ),
                "unknown_detection_accuracy": (
                    final_metrics.unknown_detection_accuracy
                ),
                "unknown_detection_precision": (
                    final_metrics.unknown_detection_precision
                ),
                "unknown_detection_recall": final_metrics.unknown_detection_recall,
                "unknown_detection_f1": final_metrics.unknown_detection_f1,
                "overall_accuracy": final_metrics.overall_accuracy,
                "old_emitter_accuracy": final_metrics.old_emitter_accuracy,
                "new_emitter_accuracy": final_metrics.new_emitter_accuracy,
                "harmonic_accuracy": final_metrics.harmonic_accuracy,
            },
        }


def run_experiment(
    splits: SignalSplits,
    configuration: ExperimentConfig,
    *,
    plan: ExperimentPlan | None = None,
    artifact_dir: str | Path | None = None,
) -> RunResult:
    """Train, optionally meta-train, evaluate, enroll sessions, and reevaluate."""

    _reject_partition_identity_overlap(splits)
    _reject_partition_overlap(
        splits.train.captures,
        splits.validation.captures,
        left_partition="train",
        right_partition="validation",
    )
    _reject_partition_overlap(
        splits.train.captures,
        splits.test.captures,
        left_partition="train",
        right_partition="test",
    )
    _reject_partition_overlap(
        splits.validation.captures,
        splits.test.captures,
        left_partition="validation",
        right_partition="test",
    )
    available_emitters = _dataset_emitter_ids(splits.train)
    available_emitters.update(_dataset_emitter_ids(splits.validation))
    available_emitters.update(_dataset_emitter_ids(splits.test))
    effective_plan = plan or ExperimentPlan.from_emitters(
        available_emitters, configuration
    )
    _validate_plan(effective_plan, configuration, available_emitters)

    base_train = _dataset_for_emitters(
        splits.train, frozenset(effective_plan.base_emitters)
    )
    base_validation = _dataset_for_emitters(
        splits.validation, frozenset(effective_plan.base_emitters)
    )
    _require_dataset_samples_for_each(
        base_train, effective_plan.base_emitters, partition="train"
    )
    _require_dataset_samples_for_each(
        base_validation, effective_plan.base_emitters, partition="validation"
    )
    session_support = {
        emitter_id: effective_plan.support_samples(
            splits,
            emitter_id,
            require_distinct_captures=(
                configuration.require_distinct_enrollment_captures
            ),
        )
        for emitter_id in effective_plan.incremental_emitters
    }
    enrollment_windows = tuple(
        window
        for emitter_id in effective_plan.incremental_emitters
        for window in session_support[emitter_id]
    )
    _reject_partition_overlap(
        base_train.captures,
        enrollment_windows,
        left_partition="base training",
        right_partition="enrollment",
    )

    model = EmitterModel(
        device=configuration.device,
        seed=configuration.seed,
        deterministic=configuration.deterministic,
        augmentation_weight=configuration.augmentation_weight,
        augmentation_mode=configuration.augmentation_mode,
        augmentation_noise_std=configuration.augmentation_noise_std,
        augmentation_alpha=configuration.augmentation_alpha,
        augmentation_noise_variance=configuration.augmentation_noise_variance,
        augmentation_probability=configuration.augmentation_probability,
        augmentation_label_strategy=configuration.augmentation_label_strategy,
        calibration_strength=configuration.calibration_strength,
        calibration_temperature=configuration.calibration_temperature,
        learned_meta_calibrator=configuration.learned_meta_calibrator,
    )
    base_training_signals = _IQWindowDataset(base_train)
    base_training_labels = _window_labels(base_train)
    training_started_at = perf_counter()
    training_report = model.fit_base(
        base_training_signals,
        base_training_labels,
        validation_signals=_IQWindowDataset(base_validation),
        validation_labels=_window_labels(base_validation),
        epochs=configuration.epochs,
        batch_size=configuration.batch_size,
        learning_rate=configuration.learning_rate,
        weight_decay=configuration.weight_decay,
        patience=configuration.patience,
        min_delta=configuration.min_delta,
        max_gradient_norm=configuration.max_gradient_norm,
    )
    encoder_frozen_after_base = model.encoder_frozen
    meta_training_report: MetaTrainingReport | None = None
    if configuration.meta_episode_count > 0:
        episodes = sample_meta_episodes(
            base_training_labels,
            MetaEpisodeConfig(
                episode_count=configuration.meta_episode_count,
                pseudo_old_emitter_count=configuration.meta_pseudo_old_emitter_count,
                pseudo_new_emitter_count=configuration.meta_pseudo_new_emitter_count,
                pseudo_unknown_emitter_count=(
                    configuration.meta_pseudo_unknown_emitter_count
                ),
                support_shots=configuration.meta_support_shots,
                query_shots=configuration.meta_query_shots,
                seed=configuration.seed,
            ),
        )
        meta_training_report = model.meta_train(
            base_training_signals,
            base_training_labels,
            episodes,
            learning_rate=configuration.meta_learning_rate,
            weight_decay=configuration.weight_decay,
            max_gradient_norm=configuration.max_gradient_norm,
            unknown_margin_weight=configuration.meta_unknown_margin_weight,
            unknown_distance_margin=configuration.meta_unknown_distance_margin,
            prototype_separation_weight=configuration.prototype_separation_weight,
        )
        if not model.encoder_frozen:
            raise RuntimeError("meta-training did not refreeze the encoder")
    training_runtime_seconds = perf_counter() - training_started_at
    encoder_parameters_before_enrollment = model.state.encoder_parameters
    threshold = model.fit_threshold(
        _IQWindowDataset(base_validation),
        _window_labels(base_validation),
        confidence=configuration.threshold_confidence,
        scale=configuration.threshold_scale,
        batch_size=configuration.batch_size,
    )
    evaluations = [
        _evaluate(
            model,
            splits.test,
            batch_size=configuration.batch_size,
            stage="before_enrollment",
            session_index=0,
            enrolled_emitter=None,
            enrolled_emitters=(),
            old_emitters=tuple(model.known_emitters),
            new_emitters=(),
            support_samples=(),
            calibration_windows=base_validation,
            threshold_statistics=threshold,
        )
    ]

    incremental_sessions = tuple(
        effective_plan.incremental_emitters[
            start : start + configuration.enrollment_session_size
        ]
        for start in range(
            0,
            len(effective_plan.incremental_emitters),
            configuration.enrollment_session_size,
        )
    )
    for session_index, session_emitters in enumerate(
        incremental_sessions, start=1
    ):
        old_emitters = tuple(model.known_emitters)
        support = tuple(
            window
            for emitter_id in session_emitters
            for window in session_support[emitter_id]
        )
        model.enroll(
            {
                emitter_id: _stack_signals(session_support[emitter_id])
                for emitter_id in session_emitters
            },
            calibrate=configuration.calibrate_enrollment,
        )
        current_known = tuple(model.known_emitters)
        calibration_windows = _dataset_for_emitters(
            splits.validation, frozenset(current_known)
        )
        _require_dataset_samples_for_each(
            calibration_windows,
            current_known,
            partition="validation",
        )
        threshold = model.fit_threshold(
            _IQWindowDataset(calibration_windows),
            _window_labels(calibration_windows),
            confidence=configuration.threshold_confidence,
            scale=configuration.threshold_scale,
            batch_size=configuration.batch_size,
        )
        evaluations.append(
            _evaluate(
                model,
                splits.test,
                batch_size=configuration.batch_size,
                stage=f"after_session_{session_index}",
                session_index=session_index,
                enrolled_emitter=(
                    session_emitters[0] if len(session_emitters) == 1 else None
                ),
                enrolled_emitters=session_emitters,
                old_emitters=old_emitters,
                new_emitters=session_emitters,
                support_samples=support,
                calibration_windows=calibration_windows,
                threshold_statistics=threshold,
            )
        )

    unknown_clustering: UnknownClustering | None = None
    if configuration.cluster_unknowns:
        final_evaluation = evaluations[-1]
        rejected_indices = tuple(
            index
            for index, identification in enumerate(
                final_evaluation.identifications
            )
            if not identification.known
        )
        if rejected_indices:
            current_known = tuple(model.known_emitters)
            known_windows = _dataset_for_emitters(
                splits.validation, frozenset(current_known)
            )
            _require_dataset_samples_for_each(
                known_windows, current_known, partition="validation"
            )
            if (
                configuration.unknown_cluster_count is None
                and configuration.min_unknown_clusters > len(rejected_indices)
            ):
                raise ExperimentError(
                    "min_unknown_clusters exceeds the rejected sample count"
                )
            rejected = torch.utils.data.Subset(
                _IQWindowDataset(splits.test),
                rejected_indices,
            )
            unknown_clustering = model.cluster_unknown(
                model.embed(
                    rejected,
                    batch_size=configuration.batch_size,
                ),
                known_embeddings=model.embed(
                    _IQWindowDataset(known_windows),
                    batch_size=configuration.batch_size,
                ),
                known_labels=_window_labels(known_windows),
                unknown_cluster_count=configuration.unknown_cluster_count,
                min_unknown_clusters=configuration.min_unknown_clusters,
                max_unknown_clusters=min(
                    configuration.max_unknown_clusters, len(rejected_indices)
                ),
            )

    model_state = model.state
    encoder_unchanged_after_enrollment = (
        encoder_parameters_before_enrollment.keys()
        == model_state.encoder_parameters.keys()
        and all(
            torch.equal(
                encoder_parameters_before_enrollment[name],
                model_state.encoder_parameters[name],
            )
            for name in encoder_parameters_before_enrollment
        )
    )
    result = RunResult(
        configuration=configuration,
        plan=effective_plan,
        encoder_version=model.encoder_version,
        encoder_frozen_after_base=encoder_frozen_after_base,
        encoder_unchanged_after_enrollment=encoder_unchanged_after_enrollment,
        model_configuration=tuple(sorted(model_state.configuration.items())),
        model_reproducibility=tuple(sorted(model_state.reproducibility.items())),
        training_report=training_report,
        meta_training_report=meta_training_report,
        training_runtime_seconds=training_runtime_seconds,
        inference_runtime_seconds=sum(
            evaluation.inference_runtime_seconds for evaluation in evaluations
        ),
        evaluations=tuple(evaluations),
        unknown_clustering=unknown_clustering,
        final_model_state=model_state,
    )
    if artifact_dir is not None:
        _write_artifacts(result, Path(artifact_dir))
    return result


def _reject_partition_identity_overlap(splits: SignalSplits) -> None:
    partitions = (
        ("train", splits.train),
        ("validation", splits.validation),
        ("test", splits.test),
    )
    for left_index, (left_name, left) in enumerate(partitions):
        for right_name, right in partitions[left_index + 1 :]:
            shared_groups = left.split_group_ids & right.split_group_ids
            if shared_groups:
                raise ExperimentError(
                    f"{left_name} split group overlaps {right_name}: "
                    f"{sorted(shared_groups)!r}"
                )
            shared_capture_ids = set(left.capture_ids) & set(right.capture_ids)
            if shared_capture_ids:
                raise ExperimentError(
                    f"{left_name} capture ID overlaps {right_name}: "
                    f"{sorted(shared_capture_ids)!r}"
                )


def _validate_plan(
    plan: ExperimentPlan,
    configuration: ExperimentConfig,
    available_emitters: set[str],
) -> None:
    if plan.seed != configuration.seed:
        raise ExperimentError("plan seed must match the experiment configuration seed")
    expected_role_lengths = (
        configuration.base_emitter_count,
        configuration.incremental_emitter_count,
        configuration.unknown_emitter_count,
    )
    actual_role_lengths = (
        len(plan.base_emitters),
        len(plan.incremental_emitters),
        len(plan.unknown_emitters),
    )
    if actual_role_lengths != expected_role_lengths:
        raise ExperimentError("plan role counts do not match the configuration")
    if set(plan.all_emitters) != available_emitters:
        raise ExperimentError(
            "plan emitters do not match emitters with available windows"
        )


class _IQWindowDataset(torch.utils.data.Dataset[torch.Tensor]):
    """Tensor-only indexed view over the public lazy signal dataset."""

    def __init__(self, windows: WindowDataset) -> None:
        self._windows = windows

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self._windows[index].iq


def _dataset_for_emitters(
    dataset: WindowDataset,
    emitter_ids: frozenset[str],
) -> WindowDataset:
    return WindowDataset(
        (
            capture
            for capture in dataset.captures
            if capture.emitter_id in emitter_ids
        ),
        window_length=dataset.window_length,
        stride=dataset.stride,
        normalization=dataset.normalization,
    )


def _dataset_emitter_ids(dataset: WindowDataset) -> set[str]:
    return {
        capture.emitter_id
        for capture in dataset.captures
        if capture.sample_count >= dataset.window_length
    }


def _capture_window_count(
    capture: CaptureRecord,
    dataset: WindowDataset,
) -> int:
    if capture.sample_count < dataset.window_length:
        return 0
    return 1 + (
        capture.sample_count - dataset.window_length
    ) // dataset.stride


def _window_labels(dataset: WindowDataset) -> tuple[str, ...]:
    return tuple(
        capture.emitter_id
        for capture in dataset.captures
        for _ in range(_capture_window_count(capture, dataset))
    )


def _dataset_sample_references(
    dataset: WindowDataset,
    *,
    partition: str,
) -> tuple[SampleReference, ...]:
    return tuple(
        (
            partition,
            capture.capture_id,
            window_index * dataset.stride,
            window_index * dataset.stride + dataset.window_length,
        )
        for capture in dataset.captures
        for window_index in range(_capture_window_count(capture, dataset))
    )


def _require_dataset_samples_for_each(
    dataset: WindowDataset,
    emitter_ids: tuple[str, ...],
    *,
    partition: str,
) -> None:
    present = _dataset_emitter_ids(dataset)
    missing = tuple(
        emitter_id for emitter_id in emitter_ids if emitter_id not in present
    )
    if missing:
        raise ExperimentError(
            f"{partition} partition has no samples for emitters {missing!r}"
        )


def _windows_for_emitters(
    windows: tuple[SignalWindow, ...],
    emitter_ids: frozenset[str],
) -> tuple[SignalWindow, ...]:
    return tuple(window for window in windows if window.emitter_id in emitter_ids)


def _reject_partition_overlap(
    left_windows: Iterable[SignalWindow | CaptureRecord],
    right_windows: Iterable[SignalWindow | CaptureRecord],
    *,
    left_partition: str,
    right_partition: str,
) -> None:
    right_ranges = _source_ranges(right_windows)
    for window in left_windows:
        if _overlaps_ranges(window, right_ranges):
            raise ExperimentError(
                f"{left_partition} sample {window.capture_id!r} overlaps "
                f"{right_partition} evaluation data"
            )


def _source_ranges(
    windows: Iterable[SignalWindow | CaptureRecord],
) -> dict[Path, list[tuple[int, int]]]:
    ranges: dict[Path, list[tuple[int, int]]] = {}
    for window in windows:
        path, start, stop = window.source_range
        ranges.setdefault(path, []).append((start, stop))
    return ranges


def _overlaps_ranges(
    window: SignalWindow | CaptureRecord,
    ranges: dict[Path, list[tuple[int, int]]],
) -> bool:
    path, start, stop = window.source_range
    return any(
        start < other_stop and other_start < stop
        for other_start, other_stop in ranges.get(path, ())
    )


def _require_samples_for_each(
    windows: tuple[SignalWindow, ...],
    emitter_ids: tuple[str, ...],
    *,
    partition: str,
) -> None:
    present = {window.emitter_id for window in windows}
    missing = tuple(
        emitter_id for emitter_id in emitter_ids if emitter_id not in present
    )
    if missing:
        raise ExperimentError(
            f"{partition} partition has no samples for emitters {missing!r}"
        )


def _stack_signals(windows: tuple[SignalWindow, ...]) -> torch.Tensor:
    return torch.stack(tuple(window.iq for window in windows))


def _sample_references(
    windows: tuple[SignalWindow, ...],
    *,
    partition: str,
) -> tuple[SampleReference, ...]:
    return tuple(
        (partition, window.capture_id, window.window_start, window.window_stop)
        for window in windows
    )


def _evaluate(
    model: EmitterModel,
    test_windows: WindowDataset,
    *,
    batch_size: int,
    stage: str,
    session_index: int,
    enrolled_emitter: str | None,
    enrolled_emitters: tuple[str, ...],
    old_emitters: tuple[str, ...],
    new_emitters: tuple[str, ...],
    support_samples: tuple[SignalWindow, ...],
    calibration_windows: WindowDataset,
    threshold_statistics: ThresholdStatistics,
) -> EvaluationResult:
    inference_started_at = perf_counter()
    if test_windows:
        identifications = model.identify(
            _IQWindowDataset(test_windows),
            batch_size=batch_size,
        )
        if not isinstance(identifications, tuple):
            identifications = (identifications,)
        predictions = tuple(
            identification.predicted_emitter for identification in identifications
        )
    else:
        identifications = ()
        predictions = ()
    known_emitters = tuple(model.known_emitters)
    metrics = ExperimentMetrics.from_predictions(
        true_emitters=_window_labels(test_windows),
        predicted_emitters=predictions,
        known_emitters=known_emitters,
        old_emitters=old_emitters,
        new_emitters=new_emitters,
    )
    return EvaluationResult(
        stage=stage,
        session_index=session_index,
        enrolled_emitter=enrolled_emitter,
        enrolled_emitters=enrolled_emitters,
        known_emitters=known_emitters,
        old_emitters=old_emitters,
        new_emitters=new_emitters,
        support_samples=_sample_references(support_samples, partition="train"),
        calibration_samples=_dataset_sample_references(
            calibration_windows,
            partition="validation",
        ),
        threshold_statistics=threshold_statistics,
        identifications=identifications,
        metrics=metrics,
        inference_runtime_seconds=perf_counter() - inference_started_at,
    )


def _json_native(value: object) -> object:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): _json_native(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_native(item) for item in value]
    return value


def _finite_configuration_number(
    value: object, name: str, *, allow_zero: bool
) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or float(value) < 0.0
        or (not allow_zero and float(value) == 0.0)
    ):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return float(value)


def _write_artifacts(result: RunResult, directory: Path) -> None:
    payloads = {
        "result.json": result.to_dict(),
        "summary.json": result.summary,
    }
    serialized = {
        filename: json.dumps(payload, indent=2, sort_keys=True) + "\n"
        for filename, payload in payloads.items()
    }
    _write_files(serialized, directory)


def _write_files(contents: Mapping[str, str], directory: Path) -> None:
    """Atomically create one artifact directory without replacing any file."""

    if directory.exists():
        for filename in contents:
            if (directory / filename).exists():
                raise ExperimentError(
                    f"artifact target {filename!r} already exists"
                )
        raise ExperimentError(f"artifact directory {str(directory)!r} already exists")

    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary_directory = Path(
        mkdtemp(
            dir=directory.parent,
            prefix=f".{directory.name}.",
            suffix=".tmp",
        )
    )
    try:
        for filename, content in contents.items():
            with (temporary_directory / filename).open(
                mode="x",
                encoding="utf-8",
            ) as artifact:
                artifact.write(content)
                artifact.flush()
                os.fsync(artifact.fileno())
        _fsync_directory(temporary_directory)
        try:
            temporary_directory.rename(directory)
        except OSError as error:
            if directory.exists():
                raise ExperimentError(
                    f"artifact directory {str(directory)!r} already exists"
                ) from error
            raise
        _fsync_directory(directory.parent)
    finally:
        if temporary_directory.exists():
            shutil.rmtree(temporary_directory)


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


from ._e2e import (
    DatasetIdentity,
    EndToEndResult,
    ValidationCheck,
    run_end_to_end,
    write_end_to_end_report,
)


__all__ = [
    "ABLATION_PRESET_NAMES",
    "DatasetIdentity",
    "EndToEndResult",
    "EvaluationResult",
    "ExperimentConfig",
    "ExperimentError",
    "ExperimentMetrics",
    "ExperimentPlan",
    "MetaEpisode",
    "MetaEpisodeConfig",
    "RunResult",
    "ValidationCheck",
    "aggregate_fold_metrics",
    "ablation_availability",
    "ablation_presets",
    "run_end_to_end",
    "run_experiment",
    "sample_meta_episodes",
    "write_end_to_end_report",
]
