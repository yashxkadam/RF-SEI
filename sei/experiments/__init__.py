"""Reproducible base, incremental, and open-set experiment orchestration."""

from __future__ import annotations

import json
import math
import os
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import mkdtemp
from typing import Iterable

import torch

from sei.model import EmitterModel, ThresholdStatistics, TrainingReport
from sei.signals import SignalSplits, SignalWindow


_SUPPORT_SHOTS = 5
_UNKNOWN_LABEL = "UNKNOWN"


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
            confusion_labels=labels,
            confusion_matrix=tuple(tuple(row) for row in matrix),
        )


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
    calibrate_enrollment: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError("seed must be an integer")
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
    ) -> tuple[SignalWindow, ...]:
        """Select the session's deterministic five shots from the train split."""

        if emitter_id not in self.incremental_emitters:
            raise ValueError(f"{emitter_id!r} is not an incremental emitter")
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


SampleReference = tuple[str, str, int, int]


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Observable result of the pre-enrollment or post-session evaluation."""

    stage: str
    session_index: int
    enrolled_emitter: str | None
    known_emitters: tuple[str, ...]
    old_emitters: tuple[str, ...]
    new_emitters: tuple[str, ...]
    support_samples: tuple[SampleReference, ...]
    calibration_samples: tuple[SampleReference, ...]
    threshold_statistics: ThresholdStatistics
    metrics: ExperimentMetrics


@dataclass(frozen=True, slots=True)
class RunResult:
    """Complete in-memory result of one reproducible experiment lifecycle."""

    configuration: ExperimentConfig
    plan: ExperimentPlan
    encoder_version: str
    model_configuration: tuple[tuple[str, int | float], ...]
    model_reproducibility: tuple[tuple[str, object], ...]
    training_report: TrainingReport
    evaluations: tuple[EvaluationResult, ...]

    @property
    def final_known_emitters(self) -> tuple[str, ...]:
        return self.evaluations[-1].known_emitters

    def to_dict(self) -> dict[str, object]:
        """Return the complete result as JSON-native values."""

        payload = _json_native(asdict(self))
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
            {"session_index": index, "emitter_id": emitter_id}
            for index, emitter_id in enumerate(
                self.plan.incremental_emitters, start=1
            )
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
    """Train, calibrate, evaluate, enroll sequentially, and reevaluate."""

    train_windows = tuple(splits.train)
    validation_windows = tuple(splits.validation)
    test_windows = tuple(splits.test)
    _reject_partition_overlap(
        train_windows,
        test_windows,
        left_partition="train",
        right_partition="test",
    )
    _reject_partition_overlap(
        validation_windows,
        test_windows,
        left_partition="validation",
        right_partition="test",
    )
    available_emitters = {
        window.emitter_id
        for window in train_windows + validation_windows + test_windows
    }
    effective_plan = plan or ExperimentPlan.from_emitters(
        available_emitters, configuration
    )
    _validate_plan(effective_plan, configuration, available_emitters)

    base_train = _windows_for_emitters(
        train_windows, frozenset(effective_plan.base_emitters)
    )
    base_validation = _windows_for_emitters(
        validation_windows, frozenset(effective_plan.base_emitters)
    )
    _require_samples_for_each(
        base_train, effective_plan.base_emitters, partition="train"
    )
    _require_samples_for_each(
        base_validation, effective_plan.base_emitters, partition="validation"
    )

    model = EmitterModel(
        device=configuration.device,
        seed=configuration.seed,
        deterministic=configuration.deterministic,
    )
    training_report = model.fit_base(
        _stack_signals(base_train),
        tuple(window.emitter_id for window in base_train),
        validation_signals=_stack_signals(base_validation),
        validation_labels=tuple(window.emitter_id for window in base_validation),
        epochs=configuration.epochs,
        batch_size=configuration.batch_size,
        learning_rate=configuration.learning_rate,
        weight_decay=configuration.weight_decay,
        patience=configuration.patience,
        min_delta=configuration.min_delta,
        max_gradient_norm=configuration.max_gradient_norm,
    )
    threshold = model.fit_threshold(
        _stack_signals(base_validation),
        tuple(window.emitter_id for window in base_validation),
        confidence=configuration.threshold_confidence,
        scale=configuration.threshold_scale,
    )
    evaluations = [
        _evaluate(
            model,
            test_windows,
            stage="before_enrollment",
            session_index=0,
            enrolled_emitter=None,
            old_emitters=tuple(model.known_emitters),
            new_emitters=(),
            support_samples=(),
            calibration_windows=base_validation,
            threshold_statistics=threshold,
        )
    ]

    for session_index, emitter_id in enumerate(
        effective_plan.incremental_emitters, start=1
    ):
        old_emitters = tuple(model.known_emitters)
        support = effective_plan.support_samples(splits, emitter_id)
        model.enroll(
            emitter_id,
            _stack_signals(support),
            calibrate=configuration.calibrate_enrollment,
        )
        current_known = tuple(model.known_emitters)
        calibration_windows = _windows_for_emitters(
            validation_windows, frozenset(current_known)
        )
        _require_samples_for_each(
            calibration_windows,
            current_known,
            partition="validation",
        )
        threshold = model.fit_threshold(
            _stack_signals(calibration_windows),
            tuple(window.emitter_id for window in calibration_windows),
            confidence=configuration.threshold_confidence,
            scale=configuration.threshold_scale,
        )
        evaluations.append(
            _evaluate(
                model,
                test_windows,
                stage=f"after_session_{session_index}",
                session_index=session_index,
                enrolled_emitter=emitter_id,
                old_emitters=old_emitters,
                new_emitters=(emitter_id,),
                support_samples=support,
                calibration_windows=calibration_windows,
                threshold_statistics=threshold,
            )
        )

    model_state = model.state
    result = RunResult(
        configuration=configuration,
        plan=effective_plan,
        encoder_version=model.encoder_version,
        model_configuration=tuple(sorted(model_state.configuration.items())),
        model_reproducibility=tuple(sorted(model_state.reproducibility.items())),
        training_report=training_report,
        evaluations=tuple(evaluations),
    )
    if artifact_dir is not None:
        _write_artifacts(result, Path(artifact_dir))
    return result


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


def _windows_for_emitters(
    windows: tuple[SignalWindow, ...],
    emitter_ids: frozenset[str],
) -> tuple[SignalWindow, ...]:
    return tuple(window for window in windows if window.emitter_id in emitter_ids)


def _reject_partition_overlap(
    left_windows: tuple[SignalWindow, ...],
    right_windows: tuple[SignalWindow, ...],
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
    windows: Iterable[SignalWindow],
) -> dict[Path, list[tuple[int, int]]]:
    ranges: dict[Path, list[tuple[int, int]]] = {}
    for window in windows:
        path, start, stop = window.source_range
        ranges.setdefault(path, []).append((start, stop))
    return ranges


def _overlaps_ranges(
    window: SignalWindow,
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
    test_windows: tuple[SignalWindow, ...],
    *,
    stage: str,
    session_index: int,
    enrolled_emitter: str | None,
    old_emitters: tuple[str, ...],
    new_emitters: tuple[str, ...],
    support_samples: tuple[SignalWindow, ...],
    calibration_windows: tuple[SignalWindow, ...],
    threshold_statistics: ThresholdStatistics,
) -> EvaluationResult:
    if test_windows:
        identifications = model.identify(_stack_signals(test_windows))
        if not isinstance(identifications, tuple):
            identifications = (identifications,)
        predictions = tuple(
            identification.predicted_emitter for identification in identifications
        )
    else:
        predictions = ()
    known_emitters = tuple(model.known_emitters)
    metrics = ExperimentMetrics.from_predictions(
        true_emitters=tuple(window.emitter_id for window in test_windows),
        predicted_emitters=predictions,
        known_emitters=known_emitters,
        old_emitters=old_emitters,
        new_emitters=new_emitters,
    )
    return EvaluationResult(
        stage=stage,
        session_index=session_index,
        enrolled_emitter=enrolled_emitter,
        known_emitters=known_emitters,
        old_emitters=old_emitters,
        new_emitters=new_emitters,
        support_samples=_sample_references(support_samples, partition="train"),
        calibration_samples=_sample_references(
            calibration_windows, partition="validation"
        ),
        threshold_statistics=threshold_statistics,
        metrics=metrics,
    )


def _json_native(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_native(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_native(item) for item in value]
    return value


def _write_artifacts(result: RunResult, directory: Path) -> None:
    payloads = {
        "result.json": result.to_dict(),
        "summary.json": result.summary,
    }
    serialized = {
        filename: json.dumps(payload, indent=2, sort_keys=True) + "\n"
        for filename, payload in payloads.items()
    }
    if directory.exists():
        for filename in serialized:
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
        for filename, content in serialized.items():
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


__all__ = [
    "EvaluationResult",
    "ExperimentConfig",
    "ExperimentError",
    "ExperimentMetrics",
    "ExperimentPlan",
    "RunResult",
    "run_experiment",
]
