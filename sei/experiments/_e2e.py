"""Public end-to-end validation orchestration."""

from __future__ import annotations

import json
import hashlib
import math
import os
import platform
import re
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from html import escape
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory, mkstemp
from time import perf_counter
from typing import Callable, Iterable, Mapping

import numpy as np
import torch

from sei.model import EmitterModel, Identification
from sei.model._emitter import (
    _EMBEDDING_DIM,
    _STATE_SCHEMA_VERSION,
    _resolve_device,
)
from sei.signals import CaptureRecord, SignalSplits, SignalWindow, WindowDataset
from sei.store import SQLiteStore

from . import (
    ABLATION_PRESET_NAMES,
    ExperimentConfig,
    ExperimentError,
    ExperimentMetrics,
    ExperimentPlan,
    EvaluationResult,
    RunResult,
    _IQWindowDataset,
    _dataset_for_emitters,
    _dataset_emitter_ids,
    _window_labels,
    _write_files,
    ablation_availability,
    ablation_presets,
    aggregate_fold_metrics,
    run_experiment,
)


_RUN_SLUG_MAX_LENGTH = 96
_RUN_SLUG_PATTERN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_RESULT_SCHEMA_VERSION = 1
_EVALUATION_PROTOCOL_VERSION = 4
_CHECKPOINT_PROTOCOL_VERSION = 4
_MISSING_DIAGNOSTIC_GROUP = "<missing>"
_EXECUTION_ENVIRONMENT_NAMES = (
    "CUBLAS_WORKSPACE_CONFIG",
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "PYTORCH_ENABLE_MPS_FALLBACK",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NVIDIA_TF32_OVERRIDE",
    "PYTHONHASHSEED",
)
_VALIDATION_CHECK_NAMES = frozenset(
    {
        "emitter_roles_disjoint",
        "sample_partitions_disjoint",
        "lifecycle_samples_disjoint",
        "threshold_uses_no_test_data",
        "enrollment_uses_exactly_five_samples",
        "encoder_frozen_after_base",
        "enrollment_preserves_encoder_parameters",
        "model_state_saved_through_store",
        "store_close_reopen_restores_model",
        "restored_predictions_identical",
        "base_emitters_remain_available",
        "unknown_signals_remain_rejectable",
        "temporary_database_removed",
        "metrics_and_confusion_matrices_consistent",
    }
)


@dataclass(frozen=True, slots=True)
class DatasetIdentity:
    """Machine-readable identity of the prepared public signal splits."""

    name: str
    version: str
    loader: str
    source: str


@dataclass(frozen=True, slots=True)
class ValidationCheck:
    """One pipeline-integrity assertion and concise supporting evidence."""

    name: str
    passed: bool
    evidence: str


@dataclass(frozen=True, slots=True)
class EndToEndResult:
    """Structured result of one complete public validation lifecycle."""

    schema_version: int
    run_id: str
    status: str
    dataset: DatasetIdentity
    experiment: RunResult
    validation_checks: tuple[ValidationCheck, ...]
    predictions_before_restore: tuple[Identification, ...]
    predictions_after_restore: tuple[Identification, ...]
    sample_counts: dict[str, object]
    runtime_seconds: float
    limitations: tuple[str, ...]
    signal_preparation: dict[str, object]
    role_schedule: tuple[ExperimentPlan, ...] = ()
    fold_indices: tuple[int, ...] = ()
    fold_results: tuple[dict[str, object], ...] = ()
    aggregate_metrics: dict[str, object] = field(default_factory=dict)
    aggregate_confusion_matrices: dict[str, dict[str, object]] = field(
        default_factory=dict
    )
    ablation_status: dict[str, object] = field(default_factory=dict)
    leakage_checks: dict[str, object] = field(default_factory=dict)
    diagnostics: dict[str, object] = field(default_factory=dict)
    failures: tuple[dict[str, object], ...] = ()
    grid_execution: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """Return a versioned JSON-native validation document."""

        evaluations = self.experiment.evaluations
        before_metrics = asdict(evaluations[0].metrics)
        final_metrics = asdict(evaluations[-1].metrics)
        effective_configuration = asdict(self.experiment.configuration)
        effective_configuration["signal_preparation"] = self.signal_preparation
        training_runtime_seconds = self.experiment.training_runtime_seconds
        inference_runtime_seconds = self.experiment.inference_runtime_seconds
        runtime_scope = "single_lifecycle"
        if self.role_schedule:
            cell_runtimes = tuple(
                runtime
                for record in self.fold_results
                if isinstance((runtime := record.get("runtime")), Mapping)
            )
            training_runtime_seconds = sum(
                float(runtime.get("training_seconds", 0.0))
                for runtime in cell_runtimes
            )
            inference_runtime_seconds = sum(
                float(runtime.get("inference_seconds", 0.0))
                for runtime in cell_runtimes
            )
            runtime_scope = "all_completed_grid_cells"
        payload = {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "status": self.status,
            "dataset_identity": asdict(self.dataset),
            "seed": self.experiment.configuration.seed,
            "effective_configuration": effective_configuration,
            "versions": {
                "result_schema": self.schema_version,
                "sei_module": _package_version(),
                "model_state_schema": (
                    self.experiment.final_model_state.schema_version
                ),
                "encoder": self.experiment.encoder_version,
                "torch": str(torch.__version__),
            },
            "emitter_roles": {
                "base": self.experiment.plan.base_emitters,
                "incremental": self.experiment.plan.incremental_emitters,
                "unknown": self.experiment.plan.unknown_emitters,
            },
            "session_plan": [
                {
                    "session_index": evaluation.session_index,
                    **(
                        {"emitter_id": evaluation.enrolled_emitter}
                        if evaluation.enrolled_emitter is not None
                        else {"emitter_ids": evaluation.enrolled_emitters}
                    ),
                    "enrollment_shots": len(evaluation.support_samples),
                }
                for evaluation in evaluations[1:]
            ],
            "sample_counts": self.sample_counts,
            "validation_checks": {
                check.name: {
                    "status": "PASS" if check.passed else "FAIL",
                    "evidence": check.evidence,
                }
                for check in self.validation_checks
            },
            "before_enrollment_metrics": before_metrics,
            "per_session_metrics": [
                {
                    "stage": evaluation.stage,
                    "session_index": evaluation.session_index,
                    "enrolled_emitter": evaluation.enrolled_emitter,
                    "enrolled_emitters": evaluation.enrolled_emitters,
                    "metrics": asdict(evaluation.metrics),
                }
                for evaluation in evaluations[1:]
            ],
            "final_metrics": final_metrics,
            "confusion_matrices": [
                {
                    "stage": evaluation.stage,
                    "labels": evaluation.metrics.confusion_labels,
                    "values": evaluation.metrics.confusion_matrix,
                }
                for evaluation in evaluations
            ],
            "restoration": {
                "database": "temporary SQLite database (removed)",
                "prediction_count": len(self.predictions_before_restore),
                "predictions_identical": (
                    self.predictions_before_restore
                    == self.predictions_after_restore
                ),
                "predictions_before_restore": [
                    asdict(identification)
                    for identification in self.predictions_before_restore
                ],
            },
            "runtime": {
                "seconds": round(self.runtime_seconds, 6),
                "training_seconds": round(training_runtime_seconds, 6),
                "inference_seconds": round(inference_runtime_seconds, 6),
                "device": self.experiment.configuration.device,
                "scope": runtime_scope,
            },
            "limitations": self.limitations,
            "lifecycle": _lifecycle_summary(self),
            "experiment": self.experiment.to_dict(),
        }
        if self.role_schedule:
            payload.update(
                {
                    "role_schedule": [
                        {"fold_index": index, **asdict(plan)}
                        for index, plan in zip(
                            self.fold_indices
                            or tuple(range(1, len(self.role_schedule) + 1)),
                            self.role_schedule,
                            strict=True,
                        )
                    ],
                    "fold_results": self.fold_results,
                    "aggregate_metrics": self.aggregate_metrics,
                    "aggregate_confusion_matrices": (
                        self.aggregate_confusion_matrices
                    ),
                    "ablation_availability": self.ablation_status,
                    "leakage_checks": self.leakage_checks,
                    "diagnostics": self.diagnostics,
                    "failures": self.failures,
                    "grid_execution": self.grid_execution,
                }
            )
        native = _json_native(payload)
        if not isinstance(native, dict):
            raise TypeError("end-to-end result serialization did not produce an object")
        return native


def run_end_to_end(
    splits: SignalSplits,
    configuration: ExperimentConfig,
    *,
    dataset: DatasetIdentity,
    run_id: str,
    plan: ExperimentPlan | None = None,
    plans: Iterable[ExperimentPlan] | None = None,
    fold_indices: Iterable[int] | None = None,
    modes: Iterable[str] | None = None,
    limitations: Iterable[str] = (),
    signal_preparation: Mapping[str, object] | None = None,
    resume_path: str | Path | None = None,
) -> EndToEndResult:
    """Run the public experiment pipeline without producing artifacts."""

    _validate_run_id(run_id)
    if plans is not None or modes is not None or fold_indices is not None:
        if plan is not None:
            raise ValueError("plan and plans cannot be supplied together")
        return _paired_end_to_end_result(
            splits,
            configuration,
            dataset=dataset,
            run_id=run_id,
            plans=plans,
            fold_indices=fold_indices,
            modes=modes,
            limitations=limitations,
            signal_preparation=signal_preparation,
            resume_path=resume_path,
        )
    if resume_path is not None:
        raise ValueError("resume_path is only valid for paired evaluation")

    started_at = perf_counter()
    experiment = run_experiment(splits, configuration, plan=plan)
    predictions_before_restore = experiment.evaluations[-1].identifications
    model_version = "end-to-end-final"
    saved_through_store = False
    reopened_and_restored = False
    with TemporaryDirectory(prefix="sei-e2e-") as temporary_directory:
        database_path = Path(temporary_directory) / "state.sqlite3"
        store = SQLiteStore.open(database_path)
        try:
            store.save_model_state(model_version, experiment.final_model_state)
            saved_through_store = store.list_model_states() == (model_version,)
        finally:
            store.close()

        reopened = SQLiteStore.open(database_path)
        try:
            restored_state = reopened.load_model_state(model_version)
            reopened_and_restored = True
        finally:
            reopened.close()

        restored_model = EmitterModel.from_state(
            restored_state,
            device=configuration.device,
        )
        if len(splits.test):
            restored_output = restored_model.identify(
                _IQWindowDataset(splits.test),
                batch_size=configuration.batch_size,
            )
            predictions_after_restore = (
                restored_output
                if isinstance(restored_output, tuple)
                else (restored_output,)
            )
        else:
            predictions_after_restore = ()
    temporary_database_removed = not database_path.exists()

    effective_plan = experiment.plan
    role_sets = (
        set(effective_plan.base_emitters),
        set(effective_plan.incremental_emitters),
        set(effective_plan.unknown_emitters),
    )
    roles_disjoint = all(
        left.isdisjoint(right) for left, right in combinations(role_sets, 2)
    )
    partitions_disjoint = _partitions_are_disjoint(splits)
    shot_counts = tuple(
        len(evaluation.support_samples) for evaluation in experiment.evaluations[1:]
    )
    enrollment_check_passed = bool(shot_counts) and all(
        count == 5 * len(evaluation.new_emitters)
        for count, evaluation in zip(
            shot_counts, experiment.evaluations[1:], strict=True
        )
    )
    calibration_is_validation_only = all(
        sample[0] == "validation"
        for evaluation in experiment.evaluations
        for sample in evaluation.calibration_samples
    )
    base_emitters_available = set(effective_plan.base_emitters) <= set(
        experiment.final_known_emitters
    )
    unknown_test_count = sum(
        emitter_id in effective_plan.unknown_emitters
        for emitter_id in _window_labels(splits.test)
    )
    unknowns_remain_rejectable = (
        set(effective_plan.unknown_emitters).isdisjoint(
            experiment.final_known_emitters
        )
        and unknown_test_count > 0
    )
    metrics_consistent = _metrics_are_finite_and_consistent(
        experiment.evaluations
    )
    sample_counts: dict[str, object] = {
        "train_partition": len(splits.train),
        "validation_partition": len(splits.validation),
        "test_partition": len(splits.test),
        "base_training": len(
            _dataset_for_emitters(
                splits.train,
                frozenset(effective_plan.base_emitters),
            )
        ),
        "threshold_calibration": [
            len(evaluation.calibration_samples)
            for evaluation in experiment.evaluations
        ],
        "enrollment": [
            len(evaluation.support_samples)
            for evaluation in experiment.evaluations[1:]
        ],
        "test_evaluation": [
            evaluation.metrics.sample_count
            for evaluation in experiment.evaluations
        ],
    }
    checks = (
        ValidationCheck(
            name="emitter_roles_disjoint",
            passed=roles_disjoint,
            evidence=(
                f"base={len(role_sets[0])}, incremental={len(role_sets[1])}, "
                f"unknown={len(role_sets[2])}"
            ),
        ),
        ValidationCheck(
            name="sample_partitions_disjoint",
            passed=partitions_disjoint,
            evidence="train, validation, and test source ranges are pairwise disjoint",
        ),
        ValidationCheck(
            name="lifecycle_samples_disjoint",
            passed=(
                roles_disjoint
                and partitions_disjoint
                and bool(experiment.training_report.validation_losses)
            ),
            evidence=(
                "base fitting uses base/train with validation early stopping; "
                "threshold fitting uses validation; enrollment uses "
                "incremental/train; evaluation uses test"
            ),
        ),
        ValidationCheck(
            name="threshold_uses_no_test_data",
            passed=calibration_is_validation_only and partitions_disjoint,
            evidence="all threshold samples come from the validation partition",
        ),
        ValidationCheck(
            name="enrollment_uses_exactly_five_samples",
            passed=enrollment_check_passed,
            evidence=(
                "session shot counts: " + ", ".join(map(str, shot_counts))
                if shot_counts
                else "no incremental enrollment sessions"
            ),
        ),
        ValidationCheck(
            name="encoder_frozen_after_base",
            passed=experiment.encoder_frozen_after_base,
            evidence=f"encoder_frozen={experiment.encoder_frozen_after_base}",
        ),
        ValidationCheck(
            name="enrollment_preserves_encoder_parameters",
            passed=experiment.encoder_unchanged_after_enrollment,
            evidence=(
                "encoder tensors match the frozen pre-enrollment checkpoint"
            ),
        ),
        ValidationCheck(
            name="model_state_saved_through_store",
            passed=saved_through_store,
            evidence=f"SQLite model version: {model_version}",
        ),
        ValidationCheck(
            name="store_close_reopen_restores_model",
            passed=reopened_and_restored,
            evidence="state loaded after closing and reopening SQLite",
        ),
        ValidationCheck(
            name="restored_predictions_identical",
            passed=predictions_before_restore == predictions_after_restore,
            evidence=(
                f"compared {len(predictions_before_restore)} identifications"
            ),
        ),
        ValidationCheck(
            name="base_emitters_remain_available",
            passed=base_emitters_available,
            evidence=(
                f"base emitters retained: {len(effective_plan.base_emitters)}"
            ),
        ),
        ValidationCheck(
            name="unknown_signals_remain_rejectable",
            passed=unknowns_remain_rejectable,
            evidence=(
                f"unknown test samples outside known set: {unknown_test_count}"
            ),
        ),
        ValidationCheck(
            name="temporary_database_removed",
            passed=temporary_database_removed,
            evidence="temporary SQLite database removed after restoration",
        ),
        ValidationCheck(
            name="metrics_and_confusion_matrices_consistent",
            passed=metrics_consistent,
            evidence=(
                f"validated {len(experiment.evaluations)} evaluation stages"
            ),
        ),
    )
    return EndToEndResult(
        schema_version=_RESULT_SCHEMA_VERSION,
        run_id=run_id,
        status="PASS" if all(check.passed for check in checks) else "FAIL",
        dataset=dataset,
        experiment=experiment,
        validation_checks=checks,
        predictions_before_restore=predictions_before_restore,
        predictions_after_restore=predictions_after_restore,
        sample_counts=sample_counts,
        runtime_seconds=perf_counter() - started_at,
        limitations=tuple(limitations),
        signal_preparation=dict(signal_preparation or {}),
    )


def _paired_end_to_end_result(
    splits: SignalSplits,
    configuration: ExperimentConfig,
    *,
    dataset: DatasetIdentity,
    run_id: str,
    plans: Iterable[ExperimentPlan] | None,
    fold_indices: Iterable[int] | None,
    modes: Iterable[str] | None,
    limitations: Iterable[str],
    signal_preparation: Mapping[str, object] | None,
    resume_path: str | Path | None,
) -> EndToEndResult:
    """Evaluate paired folds and modes through the existing single lifecycle."""

    if plans is None:
        emitters = _dataset_emitter_ids(splits.train)
        emitters.update(_dataset_emitter_ids(splits.validation))
        emitters.update(_dataset_emitter_ids(splits.test))
        schedule = ExperimentPlan.balanced_rotations(emitters, configuration)
    else:
        schedule = tuple(plans)
    if not schedule:
        raise ExperimentError("paired evaluation requires at least one fold")
    effective_fold_indices = (
        tuple(range(1, len(schedule) + 1))
        if fold_indices is None
        else tuple(fold_indices)
    )
    if (
        len(effective_fold_indices) != len(schedule)
        or any(
            type(index) is not int or index <= 0
            for index in effective_fold_indices
        )
        or len(effective_fold_indices) != len(set(effective_fold_indices))
    ):
        raise ExperimentError(
            "fold_indices must be unique positive non-boolean integers "
            "matching the plans"
        )
    mode_names = tuple(ABLATION_PRESET_NAMES if modes is None else modes)
    if not mode_names or len(mode_names) != len(set(mode_names)):
        raise ExperimentError("evaluation modes must be non-empty and unique")
    unavailable = tuple(
        mode for mode in mode_names if mode not in ABLATION_PRESET_NAMES
    )
    if unavailable:
        raise ExperimentError(f"evaluation modes are unavailable: {unavailable!r}")
    presets = ablation_presets(configuration, modes=mode_names)
    limitations_tuple = tuple(limitations)
    preparation = dict(signal_preparation or {})
    test_truth = _window_labels(splits.test)
    support_by_fold: list[dict[str, tuple[object, ...]]] = []
    enrollment_ids_by_fold: list[dict[str, list[str]]] = []
    for fold_index, fold_plan in zip(
        effective_fold_indices, schedule, strict=True
    ):
        _validate_grid_plan(fold_plan, configuration, fold_index)
        selected = {
            emitter_id: fold_plan.support_samples(
                splits,
                emitter_id,
                require_distinct_captures=(
                    configuration.require_distinct_enrollment_captures
                ),
            )
            for emitter_id in fold_plan.incremental_emitters
        }
        support_by_fold.append(selected)
        enrollment_ids_by_fold.append(
            {
                emitter_id: [sample.capture_id for sample in samples]
                for emitter_id, samples in selected.items()
            }
        )

    protocol_identity = _protocol_identity(configuration)
    fingerprint = _evaluation_fingerprint(
        splits,
        configuration,
        dataset=dataset,
        run_id=run_id,
        schedule=schedule,
        fold_indices=effective_fold_indices,
        mode_names=mode_names,
        presets=presets,
        support_by_fold=support_by_fold,
        limitations=limitations_tuple,
        signal_preparation=preparation,
        protocol_identity=protocol_identity,
    )
    anchor_mode = "baseline" if "baseline" in mode_names else mode_names[0]
    anchor_key = (effective_fold_indices[0], anchor_mode)
    requested_keys = {
        (fold_index, mode)
        for fold_index in effective_fold_indices
        for mode in mode_names
    }
    resumed_records, resumed_failures = _load_resume_records(
        resume_path,
        run_id=run_id,
        fingerprint=fingerprint,
        requested_keys=requested_keys,
        schedule=schedule,
        fold_indices=effective_fold_indices,
        enrollment_ids_by_fold=enrollment_ids_by_fold,
        presets=presets,
        signal_preparation=preparation,
        protocol_identity=protocol_identity,
        test_truth=test_truth,
        test_dataset=splits.test,
    )
    resumed_records.pop(anchor_key, None)
    fold_results_by_key = dict(resumed_records)
    failures_by_key = dict(resumed_failures)
    representative: EndToEndResult | None = None
    executed_cell_count = 0
    for local_fold_index, (fold_index, fold_plan) in enumerate(
        zip(effective_fold_indices, schedule, strict=True)
    ):
        execution_modes = (
            (anchor_mode,) + tuple(mode for mode in mode_names if mode != anchor_mode)
            if local_fold_index == 0
            else mode_names
        )
        for mode in execution_modes:
            key = (fold_index, mode)
            if key != anchor_key and key in resumed_records:
                continue
            executed_cell_count += 1
            try:
                cell = run_end_to_end(
                    splits,
                    presets[mode],
                    dataset=dataset,
                    run_id=_paired_cell_run_id(run_id, fold_index, mode),
                    plan=fold_plan,
                    limitations=limitations_tuple,
                    signal_preparation=preparation,
                )
                expected_support = tuple(
                    sample.capture_id
                    for emitter_id in fold_plan.incremental_emitters
                    for sample in support_by_fold[local_fold_index][emitter_id]
                )
                actual_support = tuple(
                    reference[1]
                    for reference in cell.experiment.evaluations[-1].support_samples
                )
                if actual_support != expected_support:
                    raise ExperimentError(
                        "paired ablations selected different enrollment examples"
                    )
                if representative is None:
                    representative = cell
                cell_diagnostics = _grouped_evaluation_diagnostics(
                    splits.test,
                    cell.experiment.evaluations[-1],
                )
                fold_results_by_key[key] = _fold_result_record(
                    cell,
                    fold_index=fold_index,
                    mode=mode,
                    enrollment_capture_ids=enrollment_ids_by_fold[
                        local_fold_index
                    ],
                    diagnostics=cell_diagnostics,
                    test_truth=test_truth,
                )
                if cell.status == "PASS":
                    failures_by_key.pop(key, None)
                else:
                    failures_by_key[key] = {
                        "fold_index": fold_index,
                        "mode": mode,
                        "phase": "validation",
                        "error_type": "ValidationFailure",
                        "message": "one or more end-to-end checks failed",
                    }
            except Exception as error:
                fold_results_by_key.pop(key, None)
                failures_by_key[key] = {
                    "fold_index": fold_index,
                    "mode": mode,
                    "phase": "evaluation",
                    "error_type": type(error).__name__,
                    "message": str(error),
                }
            if resume_path is not None and representative is not None:
                checkpoint_records = {
                    record_key: record
                    for record_key, record in fold_results_by_key.items()
                    if record_key != anchor_key and record.get("status") == "PASS"
                }
                checkpoint = _build_paired_result(
                    representative,
                    splits=splits,
                    dataset=dataset,
                    run_id=run_id,
                    schedule=schedule,
                    fold_indices=effective_fold_indices,
                    mode_names=mode_names,
                    fold_results_by_key=checkpoint_records,
                    failures_by_key=failures_by_key,
                    enrollment_ids_by_fold=enrollment_ids_by_fold,
                    limitations=limitations_tuple,
                    signal_preparation=preparation,
                    fingerprint=fingerprint,
                    protocol_identity=protocol_identity,
                    executed_cell_count=executed_cell_count,
                    resumed_cell_count=len(resumed_records),
                    requested_cell_count=len(requested_keys),
                )
                _write_resume_checkpoint(Path(resume_path), checkpoint)
    if representative is None:
        raise ExperimentError(
            "paired evaluation completed no live cells; "
            f"failures={tuple(failures_by_key.values())!r}"
        )
    return _build_paired_result(
        representative,
        splits=splits,
        dataset=dataset,
        run_id=run_id,
        schedule=schedule,
        fold_indices=effective_fold_indices,
        mode_names=mode_names,
        fold_results_by_key=fold_results_by_key,
        failures_by_key=failures_by_key,
        enrollment_ids_by_fold=enrollment_ids_by_fold,
        limitations=limitations_tuple,
        signal_preparation=preparation,
        fingerprint=fingerprint,
        protocol_identity=protocol_identity,
        executed_cell_count=executed_cell_count,
        resumed_cell_count=len(resumed_records),
        requested_cell_count=len(requested_keys),
    )


def _fold_result_record(
    cell: EndToEndResult,
    *,
    fold_index: int,
    mode: str,
    enrollment_capture_ids: Mapping[str, list[str]],
    diagnostics: Mapping[str, Mapping[str, Mapping[str, int]]],
    test_truth: tuple[str, ...],
) -> dict[str, object]:
    before_evaluation = cell.experiment.evaluations[0]
    final_evaluation = cell.experiment.evaluations[-1]
    final_metrics = cell.experiment.evaluations[-1].metrics
    unknown_clustering = cell.experiment.unknown_clustering
    effective_configuration = asdict(cell.experiment.configuration)
    effective_configuration["signal_preparation"] = cell.signal_preparation
    return {
        "fold_index": fold_index,
        "mode": mode,
        "status": cell.status,
        "seed": cell.experiment.plan.seed,
        "effective_configuration": effective_configuration,
        "model_configuration": dict(cell.experiment.model_configuration),
        "model_reproducibility": dict(cell.experiment.model_reproducibility),
        "emitter_roles": {
            "base": cell.experiment.plan.base_emitters,
            "incremental": cell.experiment.plan.incremental_emitters,
            "unknown": cell.experiment.plan.unknown_emitters,
        },
        "enrollment_capture_ids": dict(enrollment_capture_ids),
        "before_metrics": _metrics_record(before_evaluation, test_truth),
        "final_metrics": _metrics_record(final_evaluation, test_truth),
        "confusion_matrices": [
            {
                "stage": evaluation.stage,
                "labels": evaluation.metrics.confusion_labels,
                "values": evaluation.metrics.confusion_matrix,
            }
            for evaluation in cell.experiment.evaluations
        ],
        "training": asdict(cell.experiment.training_report),
        "feature_reports": {
            "meta_training": (
                None
                if cell.experiment.meta_training_report is None
                else asdict(cell.experiment.meta_training_report)
            ),
            "meta_calibrator_trained": (
                cell.experiment.final_model_state.meta_calibrator_trained
            ),
            "unknown_clustering": (
                None
                if unknown_clustering is None
                else {
                    "assignments": unknown_clustering.assignments,
                    "centers": (
                        unknown_clustering.centers.detach().cpu().tolist()
                    ),
                    "known_center_labels": unknown_clustering.known_center_labels,
                    "unknown_cluster_count": (
                        unknown_clustering.unknown_cluster_count
                    ),
                    "iterations": unknown_clustering.iterations,
                    "converged": unknown_clustering.converged,
                    "estimated": unknown_clustering.estimated,
                }
            ),
        },
        "runtime": {
            "training_seconds": cell.experiment.training_runtime_seconds,
            "inference_seconds": cell.experiment.inference_runtime_seconds,
            "total_seconds": cell.runtime_seconds,
        },
        "validation_checks": {
            check.name: check.passed for check in cell.validation_checks
        },
        "diagnostics": {
            dimension: dict(values) for dimension, values in diagnostics.items()
        },
    }


def _metrics_record(
    evaluation: EvaluationResult,
    test_truth: tuple[str, ...],
) -> dict[str, object]:
    if len(evaluation.identifications) != len(test_truth):
        raise ExperimentError(
            "evaluation identifications do not match the test partition"
        )
    known_emitters = frozenset(evaluation.known_emitters)
    evidence: dict[str, dict[str, int]] = {}
    for emitter in sorted(set(test_truth)):
        indices = tuple(
            index
            for index, actual_emitter in enumerate(test_truth)
            if actual_emitter == emitter
        )
        correct_count = sum(
            (
                evaluation.identifications[index].predicted_emitter == emitter
                if emitter in known_emitters
                else evaluation.identifications[index].predicted_emitter is None
            )
            for index in indices
        )
        evidence[emitter] = {
            "sample_count": len(indices),
            "correct_count": correct_count,
        }
    metrics = asdict(evaluation.metrics)
    metrics["per_emitter_evidence"] = evidence
    return metrics


def _build_paired_result(
    representative: EndToEndResult,
    *,
    splits: SignalSplits,
    dataset: DatasetIdentity,
    run_id: str,
    schedule: tuple[ExperimentPlan, ...],
    fold_indices: tuple[int, ...],
    mode_names: tuple[str, ...],
    fold_results_by_key: Mapping[tuple[int, str], dict[str, object]],
    failures_by_key: Mapping[tuple[int, str], dict[str, object]],
    enrollment_ids_by_fold: list[dict[str, list[str]]],
    limitations: tuple[str, ...],
    signal_preparation: dict[str, object],
    fingerprint: str,
    protocol_identity: dict[str, object],
    executed_cell_count: int,
    resumed_cell_count: int,
    requested_cell_count: int,
) -> EndToEndResult:
    ordered_records = tuple(
        fold_results_by_key[key]
        for fold_index in fold_indices
        for mode in mode_names
        if (key := (fold_index, mode)) in fold_results_by_key
    )
    test_truth = _window_labels(splits.test)
    complete_metrics: dict[str, tuple[ExperimentMetrics, ...]] = {}
    for mode in mode_names:
        records = tuple(
            fold_results_by_key.get((fold_index, mode))
            for fold_index in fold_indices
        )
        if all(
            record is not None and record.get("status") == "PASS"
            for record in records
        ):
            complete_metrics[mode] = tuple(
                _metrics_from_mapping(
                    record["final_metrics"],
                    test_truth=test_truth,
                )
                for record in records
                if record is not None
            )
    aggregate: dict[str, object] = {}
    if "baseline" in complete_metrics:
        aggregate = aggregate_fold_metrics(complete_metrics)
    availability = ablation_availability()
    availability["evaluated"] = list(mode_names)
    test_capture_ids = set(splits.test.capture_ids)
    leakage = {
        "capture_groups_disjoint": _capture_groups_are_disjoint(splits),
        "source_ranges_disjoint": _partitions_are_disjoint(splits),
        "enrollment_test_captures_disjoint": all(
            set(capture_ids).isdisjoint(test_capture_ids)
            for by_emitter in enrollment_ids_by_fold
            for capture_ids in by_emitter.values()
        ),
        "roles_disjoint": all(
            len(plan.all_emitters) == len(set(plan.all_emitters))
            for plan in schedule
        ),
    }
    grouped_accuracy: dict[str, dict[str, dict[str, list[float]]]] = {
        mode: {"distance": {}, "center_frequency": {}}
        for mode in mode_names
    }
    for record in ordered_records:
        mode = str(record["mode"])
        final_metrics = _metrics_from_mapping(
            record.get("final_metrics"),
            test_truth=test_truth,
        )
        record_diagnostics = _validate_resume_diagnostics(
            record.get("diagnostics"),
            test_dataset=splits.test,
            final_metrics=final_metrics,
        )
        for dimension in ("distance", "center_frequency"):
            values = record_diagnostics[dimension]
            for value, accuracy in values.items():
                grouped_accuracy[mode][dimension].setdefault(
                    str(value), []
                ).append(float(accuracy))
    diagnostics = _dataset_metadata_diagnostics(splits)
    diagnostics["accuracy_by_distance"] = {
        mode: _summarize_grouped_accuracy(values["distance"])
        for mode, values in grouped_accuracy.items()
    }
    diagnostics["accuracy_by_center_frequency"] = {
        mode: _summarize_grouped_accuracy(values["center_frequency"])
        for mode, values in grouped_accuracy.items()
    }
    failures = tuple(
        failures_by_key[key]
        for key in sorted(failures_by_key)
        if key not in fold_results_by_key
        or fold_results_by_key[key].get("status") != "PASS"
    )
    successful_keys = {
        key
        for key, record in fold_results_by_key.items()
        if record.get("status") == "PASS"
    }
    runtime_seconds = sum(
        float(record.get("runtime", {}).get("total_seconds", 0.0))
        for record in ordered_records
    )
    return EndToEndResult(
        schema_version=representative.schema_version,
        run_id=run_id,
        status=(
            "PASS"
            if successful_keys
            == {
                (fold_index, mode)
                for fold_index in fold_indices
                for mode in mode_names
            }
            and not failures
            and all(leakage.values())
            else "FAIL"
        ),
        dataset=dataset,
        experiment=representative.experiment,
        validation_checks=representative.validation_checks,
        predictions_before_restore=representative.predictions_before_restore,
        predictions_after_restore=representative.predictions_after_restore,
        sample_counts=representative.sample_counts,
        runtime_seconds=runtime_seconds,
        limitations=limitations,
        signal_preparation=signal_preparation,
        role_schedule=schedule,
        fold_indices=fold_indices,
        fold_results=ordered_records,
        aggregate_metrics=aggregate,
        aggregate_confusion_matrices=_aggregate_confusion_matrices(
            ordered_records
        ),
        ablation_status=availability,
        leakage_checks=leakage,
        diagnostics=diagnostics,
        failures=failures,
        grid_execution={
            "evaluation_protocol_version": _EVALUATION_PROTOCOL_VERSION,
            "checkpoint_protocol_version": _CHECKPOINT_PROTOCOL_VERSION,
            "protocol_identity": protocol_identity,
            "protocol_fingerprint": fingerprint,
            "requested_cell_count": requested_cell_count,
            "completed_cell_count": len(successful_keys),
            "executed_cell_count": executed_cell_count,
            "resumed_cell_count": resumed_cell_count,
        },
    )


def _metrics_from_mapping(
    value: object,
    *,
    test_truth: tuple[str, ...],
) -> ExperimentMetrics:
    if not isinstance(value, Mapping):
        raise ExperimentError("resumed final_metrics must be an object")
    try:
        sample_count = value["sample_count"]
        if (
            not isinstance(sample_count, int)
            or isinstance(sample_count, bool)
            or sample_count < 0
        ):
            raise ValueError("sample_count must be a non-negative integer")
        per_emitter = value["per_emitter_accuracy"]
        if not isinstance(per_emitter, Mapping) or any(
            not isinstance(emitter, str) or not emitter
            for emitter in per_emitter
        ):
            raise ValueError("per_emitter_accuracy must map emitter IDs to values")
        labels_value = value["confusion_labels"]
        matrix_value = value["confusion_matrix"]
        if (
            not isinstance(labels_value, (list, tuple))
            or not labels_value
            or any(not isinstance(label, str) or not label for label in labels_value)
            or len(labels_value) != len(set(labels_value))
            or labels_value[-1] != "UNKNOWN"
        ):
            raise ValueError("confusion_labels are malformed")
        if not isinstance(matrix_value, (list, tuple)):
            raise ValueError("confusion_matrix must be an array")
        labels = tuple(labels_value)
        matrix: tuple[tuple[int, ...], ...] = tuple(
            tuple(row) if isinstance(row, (list, tuple)) else ()
            for row in matrix_value
        )
        if (
            len(matrix) != len(labels)
            or any(len(row) != len(labels) for row in matrix)
            or any(
                not isinstance(count, int)
                or isinstance(count, bool)
                or count < 0
                for row in matrix
                for count in row
            )
            or sum(sum(row) for row in matrix) != sample_count
        ):
            raise ValueError("confusion_matrix is inconsistent with sample_count")
        evidence_accuracies = _validated_per_emitter_evidence(
            value.get("per_emitter_evidence"),
            stored_accuracies=per_emitter,
            test_truth=test_truth,
        )
        return ExperimentMetrics(
            sample_count=sample_count,
            known_identification_accuracy=_optional_float(
                value["known_identification_accuracy"]
            ),
            unknown_detection_accuracy=_optional_float(
                value["unknown_detection_accuracy"]
            ),
            unknown_detection_precision=_optional_float(
                value["unknown_detection_precision"]
            ),
            unknown_detection_recall=_optional_float(
                value["unknown_detection_recall"]
            ),
            unknown_detection_f1=_optional_float(value["unknown_detection_f1"]),
            overall_accuracy=_optional_float(value["overall_accuracy"]),
            old_emitter_accuracy=_optional_float(value["old_emitter_accuracy"]),
            new_emitter_accuracy=_optional_float(value["new_emitter_accuracy"]),
            harmonic_accuracy=_optional_float(value["harmonic_accuracy"]),
            per_emitter_accuracy=evidence_accuracies,
            confusion_labels=labels,
            confusion_matrix=matrix,
        )
    except ExperimentError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise ExperimentError("resumed final_metrics are malformed") from error


def _validated_per_emitter_evidence(
    value: object,
    *,
    stored_accuracies: Mapping[object, object],
    test_truth: tuple[str, ...],
) -> dict[str, float]:
    expected_counts = dict(sorted(Counter(test_truth).items()))
    if (
        not isinstance(value, Mapping)
        or set(value) != set(expected_counts)
        or set(stored_accuracies) != set(expected_counts)
    ):
        raise ExperimentError(
            "resume checkpoint per-emitter evidence is incomplete"
        )
    accuracies: dict[str, float] = {}
    for emitter, expected_count in expected_counts.items():
        counts = value[emitter]
        if not isinstance(counts, Mapping) or set(counts) != {
            "sample_count",
            "correct_count",
        }:
            raise ExperimentError(
                "resume checkpoint per-emitter evidence is malformed"
            )
        sample_count = counts["sample_count"]
        correct_count = counts["correct_count"]
        if (
            not isinstance(sample_count, int)
            or isinstance(sample_count, bool)
            or sample_count != expected_count
            or not isinstance(correct_count, int)
            or isinstance(correct_count, bool)
            or not 0 <= correct_count <= sample_count
        ):
            raise ExperimentError(
                "resume checkpoint per-emitter evidence is inconsistent"
            )
        expected_accuracy = correct_count / sample_count
        try:
            stored_accuracy = _required_metric_float(
                stored_accuracies[emitter]
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ExperimentError(
                "resume checkpoint per-emitter evidence is inconsistent"
            ) from error
        if not math.isclose(
            stored_accuracy,
            expected_accuracy,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ExperimentError(
                "resume checkpoint per-emitter evidence is inconsistent"
            )
        accuracies[emitter] = expected_accuracy
    return accuracies


def _optional_float(value: object) -> float | None:
    return None if value is None else _required_metric_float(value)


def _required_metric_float(value: object) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("metric must be numeric")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError("metric must be finite and between zero and one")
    return number


def _evaluation_fingerprint(
    splits: SignalSplits,
    configuration: ExperimentConfig,
    *,
    dataset: DatasetIdentity,
    run_id: str,
    schedule: tuple[ExperimentPlan, ...],
    fold_indices: tuple[int, ...],
    mode_names: tuple[str, ...],
    presets: Mapping[str, ExperimentConfig],
    support_by_fold: list[dict[str, tuple[object, ...]]],
    limitations: tuple[str, ...],
    signal_preparation: Mapping[str, object],
    protocol_identity: Mapping[str, object],
) -> str:
    capture_payload_digests = _capture_payload_digests(splits)
    manifest = {
        "protocol_identity": dict(protocol_identity),
        "run_id": run_id,
        "dataset": asdict(dataset),
        "configuration": asdict(configuration),
        "mode_names": mode_names,
        "mode_configurations": {
            mode: asdict(presets[mode]) for mode in mode_names
        },
        "schedule": [asdict(plan) for plan in schedule],
        "fold_indices": fold_indices,
        "limitations": limitations,
        "signal_preparation": dict(signal_preparation),
        "partitions": {
            name: {
                "window_length": partition.window_length,
                "stride": partition.stride,
                "normalization": partition.normalization,
                "captures": [
                    {
                        "capture_id": capture.capture_id,
                        "capture_path": str(capture.capture_path),
                        "capture_sha256": capture_payload_digests[
                            capture.capture_path
                        ],
                        "emitter_id": capture.emitter_id,
                        "split_group_id": capture.split_group_id,
                        "sample_count": capture.sample_count,
                        "sample_rate": capture.sample_rate,
                        "center_frequency": capture.center_frequency,
                        "source_sample_start": capture.source_sample_start,
                        "encoding": asdict(capture.encoding),
                        "metadata": dict(capture.metadata),
                    }
                    for capture in partition.captures
                ],
            }
            for name, partition in (
                ("train", splits.train),
                ("validation", splits.validation),
                ("test", splits.test),
            )
        },
        "support": [
            {
                emitter_id: [
                    {
                        "capture_id": sample.capture_id,
                        "window_start": sample.window_start,
                        "window_stop": sample.window_stop,
                        "source_range": tuple(map(str, sample.source_range)),
                    }
                    for sample in samples
                ]
                for emitter_id, samples in selected.items()
            }
            for selected in support_by_fold
        ],
    }
    encoded = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _protocol_identity(configuration: ExperimentConfig) -> dict[str, object]:
    resolved_device = _resolve_device(configuration.device)
    return {
        "evaluation_protocol_version": _EVALUATION_PROTOCOL_VERSION,
        "checkpoint_protocol_version": _CHECKPOINT_PROTOCOL_VERSION,
        "result_schema": _RESULT_SCHEMA_VERSION,
        "model_state_schema": _STATE_SCHEMA_VERSION,
        "host_identity_sha256": _host_identity_hash(),
        "execution_policy": _torch_execution_policy(configuration),
        "resolved_device": str(resolved_device),
        "device_identity": _device_identity(resolved_device),
        "platform": {
            "os": platform.system(),
            "release": platform.release(),
            "architecture": platform.machine(),
            "processor": platform.processor(),
            "python_implementation": platform.python_implementation(),
        },
        "accelerator_runtime": {
            "cuda": torch.version.cuda,
            "hip": getattr(torch.version, "hip", None),
            "cudnn": torch.backends.cudnn.version(),
            "cuda_available": torch.cuda.is_available(),
            "mps_built": torch.backends.mps.is_built(),
            "mps_available": torch.backends.mps.is_available(),
        },
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "sei_module": _package_version(),
    }


def _host_identity_hash() -> str:
    material = json.dumps(
        {
            "hardware_node": f"{uuid.getnode():012x}",
            "network_node": platform.node(),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(b"sei-resume-host-v1\0" + material).hexdigest()


def _torch_execution_policy(
    configuration: ExperimentConfig,
) -> dict[str, object]:
    return {
        "requested_deterministic": configuration.deterministic,
        "threads": {
            "intra_op": torch.get_num_threads(),
            "inter_op": torch.get_num_interop_threads(),
        },
        "deterministic_algorithms": {
            "enabled": torch.are_deterministic_algorithms_enabled(),
            "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        },
        "matmul": {
            "float32_precision": torch.get_float32_matmul_precision(),
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "allow_fp16_reduced_precision_reduction": (
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
            ),
            "allow_bf16_reduced_precision_reduction": (
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            ),
        },
        "cudnn": {
            "enabled": torch.backends.cudnn.enabled,
            "benchmark": torch.backends.cudnn.benchmark,
            "deterministic": torch.backends.cudnn.deterministic,
            "allow_tf32": torch.backends.cudnn.allow_tf32,
        },
        "environment": {
            name: os.environ.get(name) for name in _EXECUTION_ENVIRONMENT_NAMES
        },
    }


def _device_identity(device: torch.device) -> dict[str, object]:
    if device.type == "cuda":
        index = device.index
        if index is None:
            index = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        return {
            "type": "cuda",
            "index": index,
            "name": properties.name,
            "compute_capability": [properties.major, properties.minor],
            "total_memory": properties.total_memory,
        }
    if device.type == "mps":
        return {
            "type": "mps",
            "index": device.index,
            "name": "Apple Metal Performance Shaders",
        }
    return {
        "type": device.type,
        "index": device.index,
        "name": platform.processor() or platform.machine(),
    }


def _capture_payload_digests(splits: SignalSplits) -> dict[Path, str]:
    paths = {
        capture.capture_path
        for partition in (splits.train, splits.validation, splits.test)
        for capture in partition.captures
    }
    digests: dict[Path, str] = {}
    for path in sorted(paths, key=str):
        try:
            with path.open("rb") as stream:
                digests[path] = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError as error:
            raise ExperimentError(
                f"cannot fingerprint capture payload {str(path)!r}"
            ) from error
    return digests


def _load_resume_records(
    resume_path: str | Path | None,
    *,
    run_id: str,
    fingerprint: str,
    requested_keys: set[tuple[int, str]],
    schedule: tuple[ExperimentPlan, ...],
    fold_indices: tuple[int, ...],
    enrollment_ids_by_fold: list[dict[str, list[str]]],
    presets: Mapping[str, ExperimentConfig],
    signal_preparation: Mapping[str, object],
    protocol_identity: Mapping[str, object],
    test_truth: tuple[str, ...],
    test_dataset: WindowDataset,
) -> tuple[
    dict[tuple[int, str], dict[str, object]],
    dict[tuple[int, str], dict[str, object]],
]:
    if resume_path is None or not Path(resume_path).exists():
        return {}, {}
    try:
        document = json.loads(
            Path(resume_path).read_text(encoding="utf-8"),
            parse_constant=_reject_nonstandard_json_number,
        )
        _require_finite_json_numbers(document)
    except (OSError, ValueError) as error:
        raise ExperimentError("resume checkpoint is unreadable") from error
    if (
        not isinstance(document, dict)
        or document.get("schema_version") != _RESULT_SCHEMA_VERSION
        or document.get("run_id") != run_id
    ):
        raise ExperimentError("resume checkpoint does not match this run")
    execution = document.get("grid_execution")
    if (
        not isinstance(execution, dict)
        or execution.get("evaluation_protocol_version")
        != _EVALUATION_PROTOCOL_VERSION
        or execution.get("checkpoint_protocol_version")
        != _CHECKPOINT_PROTOCOL_VERSION
        or execution.get("protocol_identity") != protocol_identity
        or execution.get("protocol_fingerprint") != fingerprint
    ):
        raise ExperimentError("resume checkpoint protocol fingerprint mismatch")
    records: dict[tuple[int, str], dict[str, object]] = {}
    raw_records = document.get("fold_results", [])
    if not isinstance(raw_records, list):
        raise ExperimentError("resume checkpoint fold_results are malformed")
    for raw_record in raw_records:
        if not isinstance(raw_record, dict):
            raise ExperimentError("resume checkpoint fold result is malformed")
        raw_fold_index = raw_record.get("fold_index")
        raw_mode = raw_record.get("mode")
        if (
            not isinstance(raw_fold_index, int)
            or isinstance(raw_fold_index, bool)
            or not isinstance(raw_mode, str)
        ):
            raise ExperimentError("resume checkpoint contains an invalid cell")
        key = (raw_fold_index, raw_mode)
        if key not in requested_keys or key in records:
            raise ExperimentError("resume checkpoint contains an invalid cell")
        if raw_record.get("status") != "PASS":
            continue
        fold_index, mode = key
        local_fold_index = fold_indices.index(fold_index)
        expected_plan = schedule[local_fold_index]
        expected_configuration = presets[mode]
        _validate_resume_cell_contract(
            raw_record,
            expected_plan=expected_plan,
            expected_configuration=expected_configuration,
            signal_preparation=signal_preparation,
            protocol_identity=protocol_identity,
        )
        roles = raw_record.get("emitter_roles")
        if not isinstance(roles, dict) or any(
            tuple(roles.get(name, ())) != tuple(expected)
            for name, expected in (
                ("base", expected_plan.base_emitters),
                ("incremental", expected_plan.incremental_emitters),
                ("unknown", expected_plan.unknown_emitters),
            )
        ):
            raise ExperimentError("resume checkpoint role schedule mismatch")
        enrollment = raw_record.get("enrollment_capture_ids")
        if not isinstance(enrollment, dict) or {
            str(emitter): list(capture_ids)
            for emitter, capture_ids in enrollment.items()
        } != enrollment_ids_by_fold[local_fold_index]:
            raise ExperimentError("resume checkpoint enrollment mismatch")
        try:
            before_metrics = _metrics_from_mapping(
                raw_record.get("before_metrics"),
                test_truth=test_truth,
            )
        except ExperimentError as error:
            raise ExperimentError(
                "resume checkpoint before_metrics are malformed"
            ) from error
        final_metrics = _metrics_from_mapping(
            raw_record.get("final_metrics"),
            test_truth=test_truth,
        )
        _validate_resume_confusion_matrices(
            raw_record.get("confusion_matrices"),
            before_metrics=before_metrics,
            final_metrics=final_metrics,
        )
        _validate_metrics_against_confusion(
            before_metrics,
            expected_plan,
            include_incremental=False,
            test_truth=test_truth,
        )
        _validate_metrics_against_confusion(
            final_metrics,
            expected_plan,
            include_incremental=True,
            test_truth=test_truth,
        )
        _validate_resume_diagnostics(
            raw_record.get("diagnostics"),
            test_dataset=test_dataset,
            final_metrics=final_metrics,
        )
        _validate_resume_feature_reports(
            raw_record.get("feature_reports"),
            configuration=expected_configuration,
            final_metrics=final_metrics,
        )
        records[key] = raw_record
    failures: dict[tuple[int, str], dict[str, object]] = {}
    raw_failures = document.get("failures", [])
    if not isinstance(raw_failures, list):
        raise ExperimentError("resume checkpoint failures are malformed")
    for failure in raw_failures:
        if not isinstance(failure, dict):
            raise ExperimentError("resume checkpoint failure is malformed")
        key = (int(failure.get("fold_index", 0)), str(failure.get("mode")))
        if key not in requested_keys:
            raise ExperimentError("resume checkpoint contains an invalid failure")
        failures[key] = failure
    return records, failures


def _validate_resume_cell_contract(
    record: Mapping[str, object],
    *,
    expected_plan: ExperimentPlan,
    expected_configuration: ExperimentConfig,
    signal_preparation: Mapping[str, object],
    protocol_identity: Mapping[str, object],
) -> None:
    seed = record.get("seed")
    if (
        not isinstance(seed, int)
        or isinstance(seed, bool)
        or seed != expected_plan.seed
        or seed != expected_configuration.seed
    ):
        raise ExperimentError("resume checkpoint cell seed does not match")

    expected_effective = asdict(expected_configuration)
    expected_effective["signal_preparation"] = dict(signal_preparation)
    if record.get("effective_configuration") != _json_native(expected_effective):
        raise ExperimentError(
            "resume checkpoint effective_configuration does not match"
        )
    if record.get("model_configuration") != _expected_model_configuration(
        expected_configuration
    ):
        raise ExperimentError("resume checkpoint model_configuration does not match")
    expected_reproducibility = {
        "seed": expected_configuration.seed,
        "deterministic": expected_configuration.deterministic,
        "requested_device": expected_configuration.device,
        "resolved_device": protocol_identity["resolved_device"],
    }
    if record.get("model_reproducibility") != expected_reproducibility:
        raise ExperimentError(
            "resume checkpoint model_reproducibility does not match"
        )

    checks = record.get("validation_checks")
    if (
        not isinstance(checks, Mapping)
        or set(checks) != _VALIDATION_CHECK_NAMES
        or any(value is not True for value in checks.values())
    ):
        raise ExperimentError(
            "resume checkpoint validation_checks must all be present and true"
        )
    _validate_resume_training_report(
        record.get("training"),
        configuration=expected_configuration,
    )
    _validate_resume_runtime(record.get("runtime"))


def _expected_model_configuration(
    configuration: ExperimentConfig,
) -> dict[str, object]:
    return {
        "angular_weight": 1.0,
        "prototype_weight": 0.25,
        "augmentation_weight": configuration.augmentation_weight,
        "augmentation_mode": configuration.augmentation_mode,
        "angular_margin": 0.2,
        "angular_adaptivity": 0.1,
        "cosine_scale": 16.0,
        "prototype_margin": 0.2,
        "augmentation_noise_std": configuration.augmentation_noise_std,
        "augmentation_alpha": configuration.augmentation_alpha,
        "augmentation_noise_variance": configuration.augmentation_noise_variance,
        "augmentation_probability": configuration.augmentation_probability,
        "augmentation_label_strategy": configuration.augmentation_label_strategy,
        "representative_shots": 5,
        "calibration_strength": configuration.calibration_strength,
        "calibration_temperature": configuration.calibration_temperature,
        "learned_meta_calibrator": configuration.learned_meta_calibrator,
    }


def _validate_resume_training_report(
    value: object,
    *,
    configuration: ExperimentConfig,
) -> None:
    sequence_names = (
        "losses",
        "angular_losses",
        "prototype_losses",
        "augmentation_losses",
        "gradient_norms",
        "validation_losses",
    )
    expected_keys = {
        "epochs_run",
        "best_epoch",
        "stopped_early",
        "stopping_reason",
        *sequence_names,
    }
    if not isinstance(value, Mapping) or set(value) != expected_keys:
        raise ExperimentError("resume checkpoint training report is malformed")
    epochs_run = value["epochs_run"]
    best_epoch = value["best_epoch"]
    stopped_early = value["stopped_early"]
    stopping_reason = value["stopping_reason"]
    if (
        not isinstance(epochs_run, int)
        or isinstance(epochs_run, bool)
        or not 1 <= epochs_run <= configuration.epochs
        or not isinstance(best_epoch, int)
        or isinstance(best_epoch, bool)
        or not 1 <= best_epoch <= epochs_run
        or not isinstance(stopped_early, bool)
        or stopped_early != (epochs_run < configuration.epochs)
        or stopping_reason
        != ("patience_exhausted" if stopped_early else "max_epochs")
    ):
        raise ExperimentError("resume checkpoint training report is inconsistent")
    for name in sequence_names:
        sequence = value[name]
        if (
            not isinstance(sequence, list)
            or len(sequence) != epochs_run
            or any(not _is_nonnegative_finite_number(item) for item in sequence)
        ):
            raise ExperimentError("resume checkpoint training report is malformed")


def _validate_resume_feature_reports(
    value: object,
    *,
    configuration: ExperimentConfig,
    final_metrics: ExperimentMetrics,
) -> None:
    if not isinstance(value, Mapping) or set(value) != {
        "meta_training",
        "meta_calibrator_trained",
        "unknown_clustering",
    }:
        raise ExperimentError("resume checkpoint feature_reports are malformed")
    expected_calibrator = bool(
        configuration.learned_meta_calibrator
        and configuration.meta_episode_count > 0
    )
    if value["meta_calibrator_trained"] is not expected_calibrator:
        raise ExperimentError("resume checkpoint feature_reports are inconsistent")

    meta_training = value["meta_training"]
    meta_sequences = (
        "losses",
        "known_query_losses",
        "new_query_losses",
        "unknown_margin_losses",
        "prototype_separation_losses",
        "gradient_norms",
    )
    if configuration.meta_episode_count == 0:
        if meta_training is not None:
            raise ExperimentError(
                "resume checkpoint feature_reports are inconsistent"
            )
    elif (
        not isinstance(meta_training, Mapping)
        or set(meta_training) != {"episodes_run", *meta_sequences}
        or meta_training["episodes_run"] != configuration.meta_episode_count
        or any(
            not isinstance(meta_training[name], list)
            or len(meta_training[name]) != configuration.meta_episode_count
            or any(
                not _is_nonnegative_finite_number(item)
                for item in meta_training[name]
            )
            for name in meta_sequences
        )
    ):
        raise ExperimentError("resume checkpoint feature_reports are malformed")

    clustering = value["unknown_clustering"]
    rejected_count = sum(row[-1] for row in final_metrics.confusion_matrix)
    if not configuration.cluster_unknowns:
        if clustering is not None:
            raise ExperimentError(
                "resume checkpoint feature_reports are inconsistent"
            )
        return
    if rejected_count == 0:
        if clustering is not None:
            raise ExperimentError(
                "resume checkpoint unknown clustering is inconsistent"
            )
        return
    if clustering is None:
        raise ExperimentError(
            "resume checkpoint unknown clustering is inconsistent"
        )
    if not isinstance(clustering, Mapping) or set(clustering) != {
        "assignments",
        "centers",
        "known_center_labels",
        "unknown_cluster_count",
        "iterations",
        "converged",
        "estimated",
    }:
        raise ExperimentError("resume checkpoint unknown clustering is malformed")
    assignments = clustering["assignments"]
    centers = clustering["centers"]
    known_labels = clustering["known_center_labels"]
    cluster_count = clustering["unknown_cluster_count"]
    iterations = clustering["iterations"]
    expected_estimated = configuration.unknown_cluster_count is None
    expected_known_labels = list(final_metrics.confusion_labels[:-1])
    if (
        not isinstance(assignments, list)
        or len(assignments) != rejected_count
        or any(
            not isinstance(item, int) or isinstance(item, bool) or item < 0
            for item in assignments
        )
        or not isinstance(centers, list)
        or not centers
        or any(
            not isinstance(row, list)
            or len(row) != _EMBEDDING_DIM
            or any(not _is_finite_number(item) for item in row)
            or not math.isclose(
                math.sqrt(sum(float(item) ** 2 for item in row)),
                1.0,
                rel_tol=1e-5,
                abs_tol=1e-5,
            )
            for row in centers
        )
        or not isinstance(known_labels, list)
        or known_labels != expected_known_labels
        or not isinstance(cluster_count, int)
        or isinstance(cluster_count, bool)
        or cluster_count > rejected_count
        or len(centers) != len(known_labels) + cluster_count
        or any(item >= len(centers) for item in assignments)
        or not isinstance(iterations, int)
        or isinstance(iterations, bool)
        or not 1 <= iterations <= 100
        or not isinstance(clustering["converged"], bool)
        or not isinstance(clustering["estimated"], bool)
        or clustering["estimated"] is not expected_estimated
        or (clustering["converged"] and iterations < 2)
        or (not clustering["converged"] and iterations != 100)
    ):
        raise ExperimentError("resume checkpoint unknown clustering is malformed")
    if expected_estimated:
        maximum = min(configuration.max_unknown_clusters, rejected_count)
        if not configuration.min_unknown_clusters <= cluster_count <= maximum:
            raise ExperimentError(
                "resume checkpoint unknown clustering is inconsistent"
            )
    elif cluster_count != configuration.unknown_cluster_count:
        raise ExperimentError(
            "resume checkpoint unknown clustering is inconsistent"
        )


def _validate_resume_runtime(value: object) -> None:
    if not isinstance(value, Mapping) or set(value) != {
        "training_seconds",
        "inference_seconds",
        "total_seconds",
    }:
        raise ExperimentError("resume checkpoint runtime is malformed")
    training = value["training_seconds"]
    inference = value["inference_seconds"]
    total = value["total_seconds"]
    if (
        not _is_nonnegative_finite_number(training)
        or not _is_nonnegative_finite_number(inference)
        or not _is_nonnegative_finite_number(total)
        or float(total) + 1e-12 < float(training) + float(inference)
    ):
        raise ExperimentError("resume checkpoint runtime is inconsistent")


def _validate_resume_diagnostics(
    value: object,
    *,
    test_dataset: WindowDataset,
    final_metrics: ExperimentMetrics,
) -> dict[str, dict[str, float]]:
    if not isinstance(value, Mapping) or set(value) != {
        "distance",
        "center_frequency",
    }:
        raise ExperimentError("resume checkpoint diagnostics are malformed")
    expected_values = _diagnostic_values_by_dimension(test_dataset)
    expected_correct_count = sum(
        row[index]
        for index, row in enumerate(final_metrics.confusion_matrix)
    )
    accuracies: dict[str, dict[str, float]] = {}
    for dimension_name, group_values in expected_values.items():
        expected_counts = Counter(
            _diagnostic_group_key(group) for group in group_values
        )
        dimension = value[dimension_name]
        if not isinstance(dimension, Mapping) or set(dimension) != set(
            expected_counts
        ):
            raise ExperimentError(
                "resume checkpoint grouped diagnostic evidence does not match "
                "test metadata"
            )
        dimension_accuracies: dict[str, float] = {}
        for group, expected_count in expected_counts.items():
            evidence = dimension[group]
            if not isinstance(evidence, Mapping) or set(evidence) != {
                "sample_count",
                "correct_count",
            }:
                raise ExperimentError(
                    "resume checkpoint grouped diagnostic evidence is malformed"
                )
            sample_count = evidence["sample_count"]
            correct_count = evidence["correct_count"]
            if (
                not isinstance(sample_count, int)
                or isinstance(sample_count, bool)
                or sample_count != expected_count
                or not isinstance(correct_count, int)
                or isinstance(correct_count, bool)
                or not 0 <= correct_count <= sample_count
            ):
                raise ExperimentError(
                    "resume checkpoint grouped diagnostic evidence is inconsistent"
                )
            dimension_accuracies[group] = correct_count / sample_count
        if (
            sum(expected_counts.values()) != final_metrics.sample_count
            or sum(
                int(dimension[group]["correct_count"])
                for group in expected_counts
            )
            != expected_correct_count
        ):
            raise ExperimentError(
                "resume checkpoint grouped diagnostic evidence does not match "
                "the final confusion diagonal"
            )
        accuracies[dimension_name] = dimension_accuracies
    return accuracies


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_nonnegative_finite_number(value: object) -> bool:
    return _is_finite_number(value) and float(value) >= 0.0


def _validate_resume_confusion_matrices(
    value: object,
    *,
    before_metrics: ExperimentMetrics,
    final_metrics: ExperimentMetrics,
) -> None:
    if not isinstance(value, list) or not value:
        raise ExperimentError("resume checkpoint confusion_matrices are malformed")
    if before_metrics.sample_count != final_metrics.sample_count:
        raise ExperimentError("resume checkpoint metric sample counts do not match")
    parsed: list[tuple[tuple[str, ...], tuple[tuple[int, ...], ...]]] = []
    for raw_matrix in value:
        if not isinstance(raw_matrix, Mapping):
            raise ExperimentError(
                "resume checkpoint confusion_matrices are malformed"
            )
        stage = raw_matrix.get("stage")
        labels_value = raw_matrix.get("labels")
        rows_value = raw_matrix.get("values")
        if (
            not isinstance(stage, str)
            or not stage
            or not isinstance(labels_value, list)
            or not labels_value
            or any(not isinstance(label, str) or not label for label in labels_value)
            or len(labels_value) != len(set(labels_value))
            or labels_value[-1] != "UNKNOWN"
            or not isinstance(rows_value, list)
        ):
            raise ExperimentError(
                "resume checkpoint confusion_matrices are malformed"
            )
        labels = tuple(labels_value)
        if any(not isinstance(row, list) for row in rows_value):
            raise ExperimentError(
                "resume checkpoint confusion_matrices are malformed"
            )
        rows = tuple(tuple(row) for row in rows_value)
        if (
            len(rows) != len(labels)
            or any(len(row) != len(labels) for row in rows)
            or any(
                not isinstance(count, int)
                or isinstance(count, bool)
                or count < 0
                for row in rows
                for count in row
            )
            or sum(sum(row) for row in rows) != before_metrics.sample_count
        ):
            raise ExperimentError(
                "resume checkpoint confusion_matrices are inconsistent"
            )
        parsed.append((labels, rows))
    if parsed[0] != (
        before_metrics.confusion_labels,
        before_metrics.confusion_matrix,
    ) or parsed[-1] != (
        final_metrics.confusion_labels,
        final_metrics.confusion_matrix,
    ):
        raise ExperimentError(
            "resume checkpoint confusion_matrices do not match metrics"
        )


def _validate_metrics_against_confusion(
    metrics: ExperimentMetrics,
    plan: ExperimentPlan,
    *,
    include_incremental: bool,
    test_truth: tuple[str, ...],
) -> None:
    expected_known_emitters = frozenset(plan.base_emitters) | (
        frozenset(plan.incremental_emitters)
        if include_incremental
        else frozenset()
    )
    known_emitters = metrics.confusion_labels[:-1]
    if (
        metrics.confusion_labels[-1] != "UNKNOWN"
        or frozenset(known_emitters) != expected_known_emitters
        or len(known_emitters) != len(expected_known_emitters)
    ):
        raise ExperimentError(
            "resume checkpoint metrics are inconsistent with confusion labels"
        )
    matrix = metrics.confusion_matrix
    truth_counts = Counter(test_truth)
    if (
        metrics.sample_count != len(test_truth)
        or any(emitter not in plan.all_emitters for emitter in truth_counts)
        or tuple(sum(row) for row in matrix)
        != tuple(truth_counts.get(emitter, 0) for emitter in known_emitters)
        + (
            sum(
                count
                for emitter, count in truth_counts.items()
                if emitter not in expected_known_emitters
            ),
        )
    ):
        raise ExperimentError(
            "resume checkpoint metrics do not match test split evidence"
        )
    unknown_index = len(known_emitters)
    known_total = sum(sum(matrix[index]) for index in range(unknown_index))
    known_correct = sum(matrix[index][index] for index in range(unknown_index))
    unknown_total = sum(matrix[unknown_index])
    true_unknown = matrix[unknown_index][unknown_index]
    false_unknown = sum(
        matrix[index][unknown_index] for index in range(unknown_index)
    )
    missed_unknown = sum(matrix[unknown_index][:unknown_index])
    sample_count = metrics.sample_count
    physical_unknown_correct = sum(
        metrics.per_emitter_accuracy[emitter] * count
        for emitter, count in truth_counts.items()
        if emitter not in expected_known_emitters
    )
    if not math.isclose(
        physical_unknown_correct,
        float(true_unknown),
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ExperimentError(
            "resume checkpoint physical-unknown evidence is inconsistent with "
            "the UNKNOWN confusion cell"
        )

    precision = _ratio_or_none(true_unknown, true_unknown + false_unknown)
    recall = _ratio_or_none(true_unknown, true_unknown + missed_unknown)
    f1 = (
        None
        if precision is None or recall is None
        else 0.0
        if precision + recall == 0.0
        else 2.0 * precision * recall / (precision + recall)
    )

    def role_accuracy(emitters: tuple[str, ...]) -> float | None:
        indices = tuple(
            known_emitters.index(emitter)
            for emitter in emitters
            if emitter in known_emitters
        )
        total = sum(sum(matrix[index]) for index in indices)
        correct = sum(matrix[index][index] for index in indices)
        return _ratio_or_none(correct, total)

    old_accuracy = role_accuracy(plan.base_emitters)
    new_accuracy = role_accuracy(
        plan.incremental_emitters if include_incremental else ()
    )
    harmonic_accuracy = (
        None
        if old_accuracy is None or new_accuracy is None
        else 0.0
        if old_accuracy + new_accuracy == 0.0
        else 2.0
        * old_accuracy
        * new_accuracy
        / (old_accuracy + new_accuracy)
    )
    expected_scalars = {
        "known_identification_accuracy": _ratio_or_none(
            known_correct, known_total
        ),
        "unknown_detection_accuracy": _ratio_or_none(
            true_unknown + (known_total - false_unknown),
            sample_count,
        ),
        "unknown_detection_precision": precision,
        "unknown_detection_recall": recall,
        "unknown_detection_f1": f1,
        "overall_accuracy": _ratio_or_none(
            known_correct + true_unknown,
            sample_count,
        ),
        "old_emitter_accuracy": old_accuracy,
        "new_emitter_accuracy": new_accuracy,
        "harmonic_accuracy": harmonic_accuracy,
    }
    if any(
        not _optional_metric_matches(getattr(metrics, name), expected)
        for name, expected in expected_scalars.items()
    ):
        raise ExperimentError(
            "resume checkpoint scalar metrics are inconsistent with confusion evidence"
        )
    if any(emitter not in plan.all_emitters for emitter in metrics.per_emitter_accuracy):
        raise ExperimentError(
            "resume checkpoint per-emitter metrics contain an unexpected emitter"
        )
    for index, emitter in enumerate(known_emitters):
        emitter_total = sum(matrix[index])
        if emitter_total == 0:
            continue
        expected = matrix[index][index] / emitter_total
        if not _optional_metric_matches(
            metrics.per_emitter_accuracy.get(emitter), expected
        ):
            raise ExperimentError(
                "resume checkpoint per-emitter metrics are inconsistent with "
                "confusion evidence"
            )


def _ratio_or_none(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _optional_metric_matches(
    actual: float | None,
    expected: float | None,
) -> bool:
    if actual is None or expected is None:
        return actual is expected
    return math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)


def _reject_nonstandard_json_number(value: str) -> object:
    raise ValueError(f"non-standard JSON number {value!r}")


def _require_finite_json_numbers(value: object) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("JSON numbers must be finite")
    if isinstance(value, Mapping):
        for item in value.values():
            _require_finite_json_numbers(item)
    elif isinstance(value, list):
        for item in value:
            _require_finite_json_numbers(item)


def _write_resume_checkpoint(path: Path, result: EndToEndResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(
        result.to_dict(),
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
    descriptor, temporary_name = mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _validate_grid_plan(
    plan: ExperimentPlan,
    configuration: ExperimentConfig,
    fold_index: int,
) -> None:
    if plan.seed != configuration.seed:
        raise ExperimentError(f"fold {fold_index} seed does not match configuration")
    actual = (
        len(plan.base_emitters),
        len(plan.incremental_emitters),
        len(plan.unknown_emitters),
    )
    expected = (
        configuration.base_emitter_count,
        configuration.incremental_emitter_count,
        configuration.unknown_emitter_count,
    )
    if actual != expected:
        raise ExperimentError(f"fold {fold_index} role counts do not match")


def _capture_groups_are_disjoint(splits: SignalSplits) -> bool:
    partitions = (splits.train, splits.validation, splits.test)
    return all(
        not (left.split_group_ids & right.split_group_ids)
        for left, right in combinations(partitions, 2)
    )


def _grouped_evaluation_diagnostics(
    dataset: WindowDataset,
    evaluation: EvaluationResult,
) -> dict[str, dict[str, dict[str, int]]]:
    """Record auditable correctness counts for metadata-stratified accuracy."""

    truth = _window_labels(dataset)
    predictions = tuple(
        None
        if identification.predicted_emitter is None
        else str(identification.predicted_emitter)
        for identification in evaluation.identifications
    )
    values_by_dimension = _diagnostic_values_by_dimension(dataset)
    if len(truth) != len(predictions):
        raise ExperimentError(
            "diagnostic prediction count does not match the test partition"
        )
    if any(len(values) != len(truth) for values in values_by_dimension.values()):
        raise ExperimentError(
            "diagnostic metadata count does not match the test partition"
        )
    diagnostics: dict[str, dict[str, dict[str, int]]] = {}
    known_emitters = frozenset(evaluation.known_emitters)
    for dimension, values in values_by_dimension.items():
        group_values = tuple(_diagnostic_group_key(value) for value in values)
        groups = sorted(set(group_values))
        dimension_evidence: dict[str, dict[str, int]] = {}
        for group in groups:
            indices = tuple(
                index
                for index, value in enumerate(group_values)
                if value == group
            )
            correct_count = sum(
                (
                    predictions[index] == truth[index]
                    if truth[index] in known_emitters
                    else predictions[index] is None
                )
                for index in indices
            )
            dimension_evidence[group] = {
                "sample_count": len(indices),
                "correct_count": correct_count,
            }
        diagnostics[dimension] = dimension_evidence
    return diagnostics


def _diagnostic_values_by_dimension(
    dataset: WindowDataset,
) -> dict[str, tuple[str | None, ...]]:
    return {
        "distance": _window_capture_values(
            dataset,
            lambda capture: capture.metadata.get("distance"),
        ),
        "center_frequency": _window_capture_values(
            dataset,
            lambda capture: _frequency_label(capture.center_frequency),
        ),
    }


def _diagnostic_group_key(value: str | None) -> str:
    if value is None:
        return _MISSING_DIAGNOSTIC_GROUP
    if value == _MISSING_DIAGNOSTIC_GROUP or value.startswith("\\"):
        return "\\" + value
    return value


def _window_capture_values(
    dataset: WindowDataset,
    value_for_capture: Callable[[CaptureRecord], object],
) -> tuple[str | None, ...]:
    values: list[str | None] = []
    for capture in dataset.captures:
        raw_value = value_for_capture(capture)
        value = None if raw_value is None else str(raw_value)
        values.extend(
            value
            for _ in range(
                max(
                    0,
                    1
                    + (capture.sample_count - dataset.window_length)
                    // dataset.stride,
                )
                if capture.sample_count >= dataset.window_length
                else 0
            )
        )
    return tuple(values)


def _frequency_label(frequency: float | None) -> str | None:
    if frequency is None:
        return None
    numeric = float(frequency)
    return str(int(numeric)) if numeric.is_integer() else f"{numeric:.12g}"


def _summarize_grouped_accuracy(
    values_by_group: Mapping[str, list[float]],
) -> dict[str, dict[str, float | int]]:
    summaries: dict[str, dict[str, float | int]] = {}
    for group, values in sorted(values_by_group.items()):
        mean = sum(values) / len(values)
        summaries[group] = {
            "mean": mean,
            "standard_deviation": math.sqrt(
                sum((value - mean) ** 2 for value in values) / len(values)
            ),
            "fold_count": len(values),
        }
    return summaries


def _dataset_metadata_diagnostics(
    splits: SignalSplits,
) -> dict[str, object]:
    captures = {
        capture.capture_id: capture
        for partition in (splits.train, splits.validation, splits.test)
        for capture in partition.captures
    }.values()
    by_emitter: dict[str, dict[str, int]] = {}
    by_frequency: dict[str, dict[str, int]] = {}
    emitter_counts: dict[str, int] = {}
    for capture in captures:
        emitter_counts[capture.emitter_id] = (
            emitter_counts.get(capture.emitter_id, 0) + 1
        )
        frequency = _frequency_label(capture.center_frequency)
        if frequency is None:
            continue
        emitter_distribution = by_emitter.setdefault(capture.emitter_id, {})
        emitter_distribution[frequency] = emitter_distribution.get(frequency, 0) + 1
        frequency_distribution = by_frequency.setdefault(frequency, {})
        frequency_distribution[capture.emitter_id] = (
            frequency_distribution.get(capture.emitter_id, 0) + 1
        )
    frequency_samples = sum(sum(values.values()) for values in by_frequency.values())
    frequency_accuracy = (
        sum(max(values.values()) for values in by_frequency.values())
        / frequency_samples
        if frequency_samples
        else None
    )
    capture_count = sum(emitter_counts.values())
    global_accuracy = (
        max(emitter_counts.values()) / capture_count
        if capture_count and emitter_counts
        else None
    )
    potential_shortcut = bool(
        frequency_accuracy is not None
        and global_accuracy is not None
        and frequency_accuracy > global_accuracy
    )
    return {
        "center_frequency_distribution_by_emitter": {
            emitter: dict(sorted(distribution.items()))
            for emitter, distribution in sorted(by_emitter.items())
        },
        "frequency_identity_shortcut": {
            "potential_identity_shortcut": potential_shortcut,
            "frequency_only_majority_accuracy": frequency_accuracy,
            "global_majority_accuracy": global_accuracy,
            "warning": (
                "Center frequency is associated with emitter identity; strong "
                "accuracy alone does not prove hardware fingerprinting."
                if potential_shortcut
                else "No frequency-only advantage was observed, but this does "
                "not by itself establish hardware fingerprinting."
            ),
        },
    }


def _aggregate_confusion_matrices(
    fold_results: Iterable[Mapping[str, object]],
) -> dict[str, dict[str, object]]:
    records = tuple(fold_results)
    aggregated: dict[str, dict[str, object]] = {}
    modes = sorted(
        {
            str(record["mode"])
            for record in records
            if record.get("status") == "PASS"
        }
    )
    for mode in modes:
        matrices = tuple(
            record["confusion_matrices"][-1]  # type: ignore[index]
            for record in records
            if record.get("status") == "PASS" and record.get("mode") == mode
        )
        emitter_labels = sorted(
            {
                str(label)
                for matrix in matrices
                for label in matrix["labels"]  # type: ignore[index]
                if label != "UNKNOWN"
            }
        )
        labels = tuple(emitter_labels) + ("UNKNOWN",)
        indices = {label: index for index, label in enumerate(labels)}
        values = [[0 for _ in labels] for _ in labels]
        for matrix in matrices:
            matrix_labels = tuple(str(label) for label in matrix["labels"])
            for row_index, row in enumerate(matrix["values"]):
                for column_index, count in enumerate(row):
                    values[indices[matrix_labels[row_index]]][
                        indices[matrix_labels[column_index]]
                    ] += int(count)
        aggregated[mode] = {
            "stage": "aggregate-final",
            "fold_count": len(matrices),
            "labels": labels,
            "values": tuple(tuple(row) for row in values),
        }
    return aggregated


def write_end_to_end_report(
    result: EndToEndResult,
    artifact_root: str | Path = "artifacts/e2e",
    *,
    resume_path: str | Path | None = None,
) -> Path:
    """Persist one explicit run as exactly ``result.json`` and ``report.html``."""

    _validate_run_id(result.run_id)
    checkpoint = (
        None
        if resume_path is None
        else _validated_resume_cleanup_path(
            resume_path,
            artifact_root=artifact_root,
            run_id=result.run_id,
        )
    )
    document = result.to_dict()
    result_json = json.dumps(
        document,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
    serialized_document = json.loads(result_json)
    report_html = _render_report(
        serialized_document,
        result_json.encode("utf-8"),
    )
    run_directory = Path(artifact_root) / result.run_id
    _write_files(
        {
            "result.json": result_json,
            "report.html": report_html,
        },
        run_directory,
    )
    if checkpoint is not None and checkpoint.exists():
        checkpoint.unlink()
    return run_directory


def _validate_run_id(value: object) -> None:
    _validate_run_slug(value, "run_id")


def _paired_cell_run_id(run_id: str, fold_index: int, mode: str) -> str:
    candidate = f"{run_id}-fold-{fold_index}-{mode}"
    if len(candidate) <= _RUN_SLUG_MAX_LENGTH:
        return candidate
    digest = hashlib.sha256(candidate.encode("ascii")).hexdigest()
    return f"cell-{digest}"


def _validate_run_slug(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) > _RUN_SLUG_MAX_LENGTH
        or _RUN_SLUG_PATTERN.fullmatch(value) is None
    ):
        raise ValueError(
            f"{name} must be a conservative slug of at most "
            f"{_RUN_SLUG_MAX_LENGTH} ASCII characters"
        )
    return value


def _validated_resume_cleanup_path(
    resume_path: str | Path,
    *,
    artifact_root: str | Path,
    run_id: str,
) -> Path:
    resolved_root = Path(artifact_root).expanduser().resolve()
    expected = resolved_root / f".{run_id}.checkpoint.json"
    supplied = Path(resume_path).expanduser()
    if (
        supplied.name != expected.name
        or supplied.parent.resolve() != resolved_root
        or supplied.is_symlink()
    ):
        raise ValueError(
            "resume_path must be the canonical checkpoint inside artifact_root"
        )
    return expected


def _render_report(document: dict[str, object], result_bytes: bytes) -> str:
    status = str(document["status"])
    run_id = str(document["run_id"])
    dataset = document["dataset_identity"]
    roles = document["emitter_roles"]
    counts = document["sample_counts"]
    lifecycle = document["lifecycle"]
    runtime = document["runtime"]
    versions = document["versions"]
    limitations = document["limitations"]
    before = document["before_enrollment_metrics"]
    final = document["final_metrics"]
    matrices = document["confusion_matrices"]
    digest = hashlib.sha256(result_bytes).hexdigest()
    status_class = "pass" if status == "PASS" else "fail"

    metric_rows = "".join(
        _metric_row(key, label, before, final)
        for key, label in (
            ("overall_accuracy", "Overall accuracy"),
            ("known_identification_accuracy", "Known identification"),
            ("unknown_detection_accuracy", "Unknown detection"),
            ("unknown_detection_f1", "Unknown detection F1"),
            ("old_emitter_accuracy", "Base / old emitters"),
            ("new_emitter_accuracy", "Incremental emitter"),
            ("harmonic_accuracy", "Old–new harmonic"),
        )
    )
    matrix_records = (matrices[0], matrices[-1])
    matrix_html = "".join(
        _confusion_matrix(
            matrix,
            "Before enrollment" if index == 0 else "After enrollment",
        )
        for index, matrix in enumerate(matrix_records)
    )
    lifecycle_html = "".join(
        f'<li><h3>{_human_label(name)}</h3><p>{_e(lifecycle[name])}</p></li>'
        for name in _LIFECYCLE_ORDER
    )
    limitation_html = (
        "".join(f"<li>{_e(item)}</li>" for item in limitations)
        if limitations
        else "<li>None recorded.</li>"
    )
    role_rows = "".join(
        f"<dt>{_e(label)}</dt><dd>{_e(', '.join(values))}</dd>"
        for label, values in (
            ("Base", roles["base"]),
            ("Incremental", roles["incremental"]),
            ("Unknown", roles["unknown"]),
        )
    )
    aggregate_html = _aggregate_report_sections(document)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="sei-result-sha256" content="{digest}">
<title>SEI validation {_e(run_id)}</title>
<style>{_REPORT_CSS}</style>
</head>
<body data-status="{_e(status)}">
<main>
  <header class="report-header {status_class}">
    <div class="status-block"><span>Pipeline integrity</span><strong>{_e(status)}</strong></div>
    <div>
      <p class="eyebrow">RF specific-emitter identification · end-to-end validation</p>
      <h1>{_e(run_id)}</h1>
      <p class="lede">Signals → training → calibration → identification → five-shot enrollment → persistence → exact restoration</p>
    </div>
    <dl class="run-facts">
      <div><dt>Seed</dt><dd>{_e(document['seed'])}</dd></div>
      <div><dt>Device</dt><dd>{_e(runtime['device'])}</dd></div>
      <div><dt>Runtime</dt><dd>{float(runtime['seconds']):.3f} s</dd></div>
    </dl>
  </header>

  <section id="pipeline" aria-labelledby="pipeline-title">
    <div class="section-heading"><p>Integrity path</p><h2 id="pipeline-title">Public pipeline</h2></div>
    {_pipeline_svg(document)}
  </section>

  <section id="dataset-roles" class="split" aria-labelledby="dataset-title">
    <div>
      <div class="section-heading"><p>Input</p><h2 id="dataset-title">Dataset</h2></div>
      <dl class="definition-grid">
        <dt>Identity</dt><dd>{_e(dataset['name'])} · {_e(dataset['version'])}</dd>
        <dt>Loader</dt><dd>{_e(dataset['loader'])}</dd>
        <dt>Source</dt><dd>{_e(dataset['source'])}</dd>
        <dt>Windows</dt><dd>{_e(counts['train_partition'])} train · {_e(counts['validation_partition'])} calibration · {_e(counts['test_partition'])} test</dd>
      </dl>
    </div>
    <div>
      <div class="section-heading"><p>Protocol</p><h2>Emitter roles</h2></div>
      <dl class="definition-grid roles">{role_rows}</dl>
    </div>
  </section>

  {aggregate_html}

  <section id="lifecycle" aria-labelledby="lifecycle-title">
    <div class="section-heading"><p>Method</p><h2 id="lifecycle-title">Validation lifecycle</h2></div>
    <ol class="lifecycle">{lifecycle_html}</ol>
  </section>

  <section id="metric-comparison" aria-labelledby="metrics-title">
    <div class="section-heading"><p>Measured evidence</p><h2 id="metrics-title">Before / after comparison</h2></div>
    <div class="metric-layout">
      <table class="metrics">
        <thead><tr><th>Metric</th><th>Before</th><th>Final</th><th>Δ</th></tr></thead>
        <tbody>{metric_rows}</tbody>
      </table>
      <div class="score-panel">
        <h3>Final rejection distances</h3>
        <p>Cosine distance by held-out sample; dashed line is the fitted rejection threshold.</p>
        {_distance_plot(document)}
      </div>
    </div>
  </section>

  <section id="confusion-matrices" aria-labelledby="matrices-title">
    <div class="section-heading"><p>Classification counts</p><h2 id="matrices-title">Confusion matrices</h2></div>
    <div class="matrix-grid">{matrix_html}</div>
  </section>

  <section id="runtime-limitations" class="split closing" aria-labelledby="runtime-title">
    <div>
      <div class="section-heading"><p>Execution</p><h2 id="runtime-title">Runtime &amp; versions</h2></div>
      <dl class="definition-grid compact">
        <dt>Runtime</dt><dd>{float(runtime['seconds']):.3f} seconds</dd>
        <dt>SEI module</dt><dd>{_e(versions['sei_module'])}</dd>
        <dt>Model state</dt><dd>schema {_e(versions['model_state_schema'])}</dd>
        <dt>Encoder</dt><dd>{_e(versions['encoder'])}</dd>
        <dt>PyTorch</dt><dd>{_e(versions['torch'])}</dd>
      </dl>
    </div>
    <div>
      <div class="section-heading"><p>Scope</p><h2>Known limitations</h2></div>
      <ul class="limitations">{limitation_html}</ul>
      <p class="integrity-note">PASS/FAIL reflects pipeline integrity. Accuracy is reported evidence and is not a pass criterion.</p>
    </div>
  </section>
</main>
</body>
</html>
"""


def _metric_row(
    key: str,
    label: str,
    before: dict[str, object],
    final: dict[str, object],
) -> str:
    before_value = before[key]
    final_value = final[key]
    if before_value is None or final_value is None:
        delta = "—"
    else:
        delta = f"{(float(final_value) - float(before_value)) * 100:+.1f} pp"
    return (
        f"<tr><th>{_e(label)}</th>"
        f'<td data-metric="before.{key}" data-value="{_e(before_value)}">'
        f"{_format_metric(before_value)}</td>"
        f'<td data-metric="final.{key}" data-value="{_e(final_value)}">'
        f"{_format_metric(final_value)}</td>"
        f"<td>{delta}</td></tr>"
    )


def _aggregate_report_sections(document: dict[str, object]) -> str:
    schedule = document.get("role_schedule")
    if not isinstance(schedule, list) or not schedule:
        return ""
    folds = document.get("fold_results", [])
    aggregate = document.get("aggregate_metrics", {})
    aggregate_matrices = document.get("aggregate_confusion_matrices", {})
    availability = document.get("ablation_availability", {})
    leakage = document.get("leakage_checks", {})
    diagnostics = document.get("diagnostics", {})
    failures = document.get("failures", [])
    evaluated = availability.get("evaluated", [])
    deferred = availability.get("deferred", {})
    schedule_rows = "".join(
        "<tr>"
        f"<th>{_e(fold['fold_index'])}</th>"
        f"<td>{_e(', '.join(fold['base_emitters']))}</td>"
        f"<td>{_e(', '.join(fold['incremental_emitters']))}</td>"
        f"<td>{_e(', '.join(fold['unknown_emitters']))}</td>"
        "</tr>"
        for fold in schedule
    )
    leakage_rows = "".join(
        f"<dt>{_e(_human_label(name))}</dt>"
        f"<dd>{'PASS' if passed else 'FAIL'}</dd>"
        for name, passed in leakage.items()
    )
    deferred_rows = "".join(
        f"<dt>{_e(name)}</dt><dd>{_e(reason)}</dd>"
        for name, reason in deferred.items()
    ) or "<dt>Deferred</dt><dd>None</dd>"

    comparison_rows = "".join(
        _aggregate_mode_row(mode, metrics)
        for mode, metrics in aggregate.items()
    ) or '<tr><td colspan="7">No complete numerical comparison.</td></tr>'
    paired_rows = "".join(
        "<tr>"
        f"<th>{_e(mode)}</th>"
        + "".join(
            f"<td>{_format_delta(metrics[name]['paired_change_from_baseline'])}</td>"
            for name in (
                "old_emitter_accuracy",
                "new_emitter_accuracy",
                "harmonic_accuracy",
                "unknown_detection_f1",
                "overall_accuracy",
            )
        )
        + "</tr>"
        for mode, metrics in aggregate.items()
    ) or '<tr><td colspan="6">No paired changes available.</td></tr>'

    matrix_records: list[tuple[str, dict[str, object]]] = []
    if isinstance(aggregate_matrices, dict):
        for requested_mode, title in (
            ("baseline", "Baseline · aggregate"),
            ("full_current_phase", "Best current · aggregate"),
        ):
            matrix = aggregate_matrices.get(requested_mode)
            if isinstance(matrix, dict):
                matrix_records.append((title, matrix))
    if not matrix_records and isinstance(aggregate_matrices, dict):
        matrix_records.extend(
            (f"{mode} · aggregate", matrix)
            for mode, matrix in tuple(aggregate_matrices.items())[:1]
        )
    matrix_html = "".join(
        _confusion_matrix(matrix, title) for title, matrix in matrix_records
    ) or "<p>No completed confusion matrix is available.</p>"

    diagnostic_rows = "".join(
        f"<dt>{_e(_human_label(name))}</dt><dd>{_e(_diagnostic_summary(value))}</dd>"
        for name, value in diagnostics.items()
    ) or (
        "<dt>Status</dt><dd>No distance or center-frequency diagnostics "
        "were recorded.</dd>"
    )
    training_seconds = sum(
        float(fold.get("runtime", {}).get("training_seconds", 0.0))
        for fold in folds
    )
    inference_seconds = sum(
        float(fold.get("runtime", {}).get("inference_seconds", 0.0))
        for fold in folds
    )
    failure_rows = "".join(
        "<li>"
        f"Fold {_e(failure.get('fold_index'))} · {_e(failure.get('mode'))}: "
        f"{_e(failure.get('error_type'))} — {_e(failure.get('message'))}"
        "</li>"
        for failure in failures
    ) or "<li>None.</li>"
    return f"""
  <section id="protocol-summary" class="split" aria-labelledby="protocol-summary-title">
    <div>
      <div class="section-heading"><p>Evaluation grid</p><h2 id="protocol-summary-title">Protocol summary</h2></div>
      <dl class="definition-grid compact">
        <dt>Folds</dt><dd>{len(schedule)}</dd>
        <dt>Evaluated modes</dt><dd>{_e(', '.join(evaluated))}</dd>
        <dt>Completed cells</dt><dd>{len(folds)}</dd>
        <dt>Strongest current</dt><dd>{_e(availability.get('strongest_current'))}</dd>
        {leakage_rows}
      </dl>
    </div>
    <div>
      <div class="section-heading"><p>Availability</p><h2>Deferred work</h2></div>
      <dl class="definition-grid compact">{deferred_rows}</dl>
    </div>
  </section>

  <section id="role-schedule" aria-labelledby="role-schedule-title">
    <div class="section-heading"><p>Paired protocol</p><h2 id="role-schedule-title">Balanced role rotations</h2></div>
    <div class="table-scroll"><table class="metrics"><thead><tr><th>Fold</th><th>Base</th><th>Incremental</th><th>Unknown</th></tr></thead><tbody>{schedule_rows}</tbody></table></div>
  </section>

  <section id="ablation-comparison" aria-labelledby="ablation-title">
    <div class="section-heading"><p>Mean ± population SD</p><h2 id="ablation-title">Ablation comparison with error bars</h2></div>
    <div class="table-scroll"><table class="metrics"><thead><tr><th>Mode</th><th>Old</th><th>New</th><th>HA</th><th>Unknown F1</th><th>Overall</th><th>Error bar</th></tr></thead><tbody>{comparison_rows}</tbody></table></div>
  </section>

  <section id="paired-change" aria-labelledby="paired-title">
    <div class="section-heading"><p>Fold-aligned deltas</p><h2 id="paired-title">Paired change from baseline</h2></div>
    <div class="table-scroll"><table class="metrics"><thead><tr><th>Mode</th><th>Old</th><th>New</th><th>HA</th><th>Unknown F1</th><th>Overall</th></tr></thead><tbody>{paired_rows}</tbody></table></div>
  </section>

  <section id="aggregate-confusion-matrices" aria-labelledby="aggregate-matrices-title">
    <div class="section-heading"><p>Final stage</p><h2 id="aggregate-matrices-title">Baseline versus best-current confusion matrices</h2></div>
    <div class="matrix-grid">{matrix_html}</div>
  </section>

  <section id="dataset-diagnostics" aria-labelledby="diagnostics-title">
    <div class="section-heading"><p>Shortcut audit</p><h2 id="diagnostics-title">Distance and center-frequency diagnostics</h2></div>
    <dl class="definition-grid compact">{diagnostic_rows}</dl>
  </section>

  <section id="runtime-failures" class="split" aria-labelledby="grid-runtime-title">
    <div><div class="section-heading"><p>Grid execution</p><h2 id="grid-runtime-title">Runtime</h2></div>
      <dl class="definition-grid compact"><dt>Training</dt><dd>{training_seconds:.3f} seconds</dd><dt>Inference</dt><dd>{inference_seconds:.3f} seconds</dd></dl>
    </div>
    <div><div class="section-heading"><p>Resilience</p><h2>Failures</h2></div><ul class="limitations">{failure_rows}</ul></div>
  </section>
"""


def _aggregate_mode_row(mode: str, metrics: dict[str, object]) -> str:
    names = (
        "old_emitter_accuracy",
        "new_emitter_accuracy",
        "harmonic_accuracy",
        "unknown_detection_f1",
        "overall_accuracy",
    )
    cells = "".join(
        f"<td>{_format_summary(metrics[name])}</td>" for name in names
    )
    overall = metrics["overall_accuracy"]
    mean = overall.get("mean")
    deviation = overall.get("standard_deviation")
    if mean is None or deviation is None:
        error_bar = "—"
    else:
        center = 8.0 + 84.0 * float(mean)
        spread = 84.0 * float(deviation)
        left = max(8.0, center - spread)
        right = min(92.0, center + spread)
        error_bar = (
            '<svg viewBox="0 0 100 18" width="120" height="22" '
            'role="img" aria-label="overall accuracy mean plus or minus standard deviation">'
            f'<line x1="{left:.2f}" x2="{right:.2f}" y1="9" y2="9" stroke="currentColor"/>'
            f'<circle cx="{center:.2f}" cy="9" r="3" fill="currentColor"/>'
            "</svg>"
        )
    return f"<tr><th>{_e(mode)}</th>{cells}<td>{error_bar}</td></tr>"


def _format_summary(summary: dict[str, object]) -> str:
    mean = summary.get("mean")
    deviation = summary.get("standard_deviation")
    if mean is None or deviation is None:
        return "—"
    return f"{float(mean) * 100:.1f}% ± {float(deviation) * 100:.1f}"


def _format_delta(summary: dict[str, object]) -> str:
    mean = summary.get("mean")
    deviation = summary.get("standard_deviation")
    if mean is None or deviation is None:
        return "—"
    return f"{float(mean) * 100:+.1f} ± {float(deviation) * 100:.1f} pp"


def _diagnostic_summary(value: object) -> str:
    if isinstance(value, dict):
        return "; ".join(f"{key}: {item}" for key, item in value.items())
    if isinstance(value, list):
        return ", ".join(map(str, value))
    return str(value)


def _confusion_matrix(matrix: dict[str, object], title: str) -> str:
    labels = matrix["labels"]
    values = matrix["values"]
    header = "".join(f"<th>{_e(label)}</th>" for label in labels)
    rows = "".join(
        "<tr>"
        f"<th>{_e(label)}</th>"
        + "".join(
            f'<td data-matrix-cell="{_e(matrix["stage"])}:{_e(label)}:{_e(labels[column_index])}" '
            f'data-value="{_e(value)}" '
            f'class="{"diagonal" if row_index == column_index else ""}">{_e(value)}</td>'
            for column_index, value in enumerate(row)
        )
        + "</tr>"
        for row_index, (label, row) in enumerate(zip(labels, values, strict=True))
    )
    return (
        f'<figure data-matrix="{_e(matrix["stage"])}"><figcaption>{_e(title)}</figcaption>'
        '<p class="axis-note">Rows: actual · columns: predicted</p>'
        f'<div class="table-scroll"><table class="matrix"><thead><tr><th></th>{header}</tr></thead>'
        f"<tbody>{rows}</tbody></table></div></figure>"
    )


def _pipeline_svg(document: dict[str, object]) -> str:
    checks = document["validation_checks"]
    stages = (
        (
            "Signals",
            (
                "emitter_roles_disjoint",
                "sample_partitions_disjoint",
                "lifecycle_samples_disjoint",
            ),
        ),
        ("Base train", ("encoder_frozen_after_base",)),
        ("Calibrate", ("threshold_uses_no_test_data",)),
        ("Identify", ("metrics_and_confusion_matrices_consistent",)),
        (
            "5-shot enroll",
            ("enrollment_uses_exactly_five_samples", "base_emitters_remain_available"),
        ),
        ("Re-evaluate", ("unknown_signals_remain_rejectable",)),
        ("Persist", ("model_state_saved_through_store",)),
        (
            "Restore + compare",
            (
                "store_close_reopen_restores_model",
                "restored_predictions_identical",
                "temporary_database_removed",
            ),
        ),
    )
    positions = (
        (15, 18),
        (250, 18),
        (485, 18),
        (720, 18),
        (720, 142),
        (485, 142),
        (250, 142),
        (15, 142),
    )
    nodes = []
    for (label, names), (x, y) in zip(stages, positions, strict=True):
        passed = all(checks[name]["status"] == "PASS" for name in names)
        stage_status = "PASS" if passed else "FAIL"
        stage_class = "stage-pass" if passed else "stage-fail"
        nodes.append(
            f'<g class="{stage_class}" data-stage="{_e(label)}" data-status="{stage_status}">'
            f'<rect x="{x}" y="{y}" width="210" height="66" rx="2"/>'
            f'<circle cx="{x + 17}" cy="{y + 18}" r="5"/>'
            f'<text class="stage-label" x="{x + 30}" y="{y + 23}">{_e(label)}</text>'
            f'<text class="stage-status" x="{x + 17}" y="{y + 49}">{stage_status}</text>'
            "</g>"
        )
    return (
        '<div class="pipeline-scroll"><svg class="pipeline" viewBox="0 0 945 226" '
        'role="img" aria-label="End-to-end validation pipeline">'
        '<polyline class="signal-path" points="120,51 355,51 590,51 825,51 825,175 590,175 355,175 120,175"/>'
        + "".join(nodes)
        + "</svg></div>"
    )


def _distance_plot(document: dict[str, object]) -> str:
    predictions = document["restoration"]["predictions_before_restore"]
    if not predictions:
        return '<p class="empty-plot">No test predictions.</p>'
    distances = [float(item["distance"]) for item in predictions]
    threshold = float(predictions[0]["threshold"])
    ceiling = max(max(distances), threshold, 0.001) * 1.12
    left, top, width, height = 42.0, 12.0, 646.0, 104.0
    threshold_y = top + height - (threshold / ceiling * height)
    circles = []
    for index, (distance, prediction) in enumerate(
        zip(distances, predictions, strict=True)
    ):
        x = left + (index / max(len(distances) - 1, 1)) * width
        y = top + height - (distance / ceiling * height)
        decision_class = "accepted" if prediction["known"] else "rejected"
        circles.append(
            f'<circle class="{decision_class}" cx="{x:.2f}" cy="{y:.2f}" r="3.2">'
            f"<title>sample {index + 1}: distance {distance:.5f}</title></circle>"
        )
    return (
        '<svg class="distance-plot" viewBox="0 0 720 145" role="img" '
        'aria-label="Final cosine distances and rejection threshold">'
        f'<line class="axis" x1="{left}" y1="{top + height}" x2="{left + width}" y2="{top + height}"/>'
        f'<line class="threshold" x1="{left}" y1="{threshold_y:.2f}" x2="{left + width}" y2="{threshold_y:.2f}"/>'
        f'<text x="{left}" y="{threshold_y - 5:.2f}">threshold {threshold:.4f}</text>'
        + "".join(circles)
        + f'<text x="{left}" y="137">1</text><text text-anchor="end" x="{left + width}" y="137">{len(distances)} held-out samples</text>'
        + "</svg>"
    )


def _format_metric(value: object) -> str:
    return "—" if value is None else f"{float(value) * 100:.1f}%"


def _human_label(value: str) -> str:
    return value.replace("_", " ").capitalize()


def _e(value: object) -> str:
    return escape(str(value), quote=True)


_REPORT_CSS = """
:root{--paper:#eef2f3;--sheet:#fff;--ink:#162126;--muted:#5d6a70;--rule:#b9c6cb;--signal:#245f73;--pass:#2f6b4f;--fail:#9b4038;--reject:#8a6426}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}main{max-width:1120px;margin:24px auto;background:var(--sheet);padding:30px 38px 34px;box-shadow:0 2px 14px rgba(22,33,38,.08)}
h1,h2,h3,p{margin-top:0}h1,h2{font-family:"Arial Narrow","Aptos Narrow","Helvetica Neue",sans-serif;font-stretch:condensed}h1{margin-bottom:5px;font-size:30px;line-height:1.05;letter-spacing:.01em}h2{margin:0;font-size:19px;letter-spacing:.015em}h3{margin-bottom:4px;font-size:13px}.eyebrow,.section-heading p,dt,.status-block span{color:var(--muted);font:600 10px/1.2 ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:.09em;text-transform:uppercase}.lede{margin:0;color:var(--muted);font-size:12px}
.report-header{display:grid;grid-template-columns:142px 1fr 220px;gap:25px;align-items:center;border-top:5px solid var(--pass);padding-top:18px}.report-header.fail{border-color:var(--fail)}.status-block{border-right:1px solid var(--rule);padding:8px 20px 8px 0}.status-block span{display:block;margin-bottom:8px}.status-block strong{color:var(--pass);font:700 28px/1 ui-monospace,SFMono-Regular,Menlo,monospace}.fail .status-block strong{color:var(--fail)}.run-facts{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:0}.run-facts div{border-left:1px solid var(--rule);padding-left:10px}.run-facts dt{margin-bottom:4px}.run-facts dd{margin:0;font:600 12px ui-monospace,SFMono-Regular,Menlo,monospace}
section{margin-top:24px;padding-top:17px;border-top:1px solid var(--rule)}.section-heading{display:flex;align-items:baseline;gap:13px;margin-bottom:12px}.section-heading p{width:105px;margin:0}.split{display:grid;grid-template-columns:1fr 1fr;gap:38px}.definition-grid{display:grid;grid-template-columns:105px 1fr;gap:6px 12px;margin:0}.definition-grid dt{padding-top:3px}.definition-grid dd{margin:0;min-width:0;font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;overflow-wrap:anywhere}.roles dd{color:var(--signal);font-weight:650}
.pipeline-scroll{overflow-x:auto}.pipeline{display:block;min-width:760px;width:100%;height:auto}.signal-path{fill:none;stroke:var(--signal);stroke-width:2;stroke-dasharray:4 5}.pipeline rect{fill:var(--sheet);stroke:var(--rule);stroke-width:1.4}.pipeline circle{fill:var(--pass)}.pipeline .stage-fail circle{fill:var(--fail)}.pipeline text{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}.stage-label{fill:var(--ink);font-size:14px;font-weight:650}.stage-status{fill:var(--pass);font-size:10px;font-weight:700;letter-spacing:.08em}.stage-fail .stage-status{fill:var(--fail)}
.lifecycle{display:grid;grid-template-columns:repeat(7,1fr);gap:0;margin:0;padding:0;list-style:none;counter-reset:step}.lifecycle li{counter-increment:step;min-width:0;padding:0 12px;border-left:1px solid var(--rule)}.lifecycle li:first-child{border-left:0;padding-left:0}.lifecycle h3:before{content:counter(step,decimal-leading-zero) " / ";color:var(--signal);font-family:ui-monospace,SFMono-Regular,Menlo,monospace}.lifecycle p{margin:0;color:var(--muted);font-size:10.5px;line-height:1.45}
.metric-layout{display:grid;grid-template-columns:minmax(480px,1fr) minmax(320px,.9fr);gap:28px;align-items:start}table{border-collapse:collapse;width:100%}th{text-align:left}.metrics th,.metrics td{padding:7px 9px;border-bottom:1px solid #d9e0e3}.metrics thead th{color:var(--muted);font:600 10px ui-monospace,SFMono-Regular,Menlo,monospace;text-transform:uppercase}.metrics tbody th{font-weight:550}.metrics td{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;text-align:right}.score-panel{border-left:1px solid var(--rule);padding-left:22px}.score-panel p,.axis-note{margin-bottom:8px;color:var(--muted);font-size:10.5px}.distance-plot{display:block;width:100%;height:auto}.distance-plot text{fill:var(--muted);font:9px ui-monospace,SFMono-Regular,Menlo,monospace}.distance-plot .axis{stroke:var(--rule)}.distance-plot .threshold{stroke:var(--reject);stroke-dasharray:5 4}.distance-plot .accepted{fill:var(--signal)}.distance-plot .rejected{fill:var(--reject)}
.matrix-grid{display:grid;grid-template-columns:1fr 1fr;gap:28px}.matrix-grid figure{margin:0}.matrix-grid figcaption{font-weight:650}.table-scroll{overflow-x:auto}.matrix{margin-top:8px}.matrix th,.matrix td{min-width:42px;padding:6px 8px;border:1px solid #d5dde0;text-align:center;font:11px ui-monospace,SFMono-Regular,Menlo,monospace}.matrix th{color:var(--muted);font-weight:650}.matrix td.diagonal{background:#e5efeb;color:#204f3c;font-weight:700}.closing{align-items:start}.compact{grid-template-columns:105px minmax(0,1fr)}.limitations{margin:0;padding-left:18px}.limitations li{margin-bottom:5px}.integrity-note{margin:13px 0 0;padding-top:10px;border-top:1px solid var(--rule);color:var(--muted);font-size:11px}.empty-plot{padding:25px 0;text-align:center}
@media(max-width:780px){main{margin:0;padding:22px 18px;box-shadow:none}.report-header{grid-template-columns:1fr}.status-block{border-right:0;border-bottom:1px solid var(--rule);padding-bottom:14px}.run-facts{grid-template-columns:repeat(3,1fr)}.split,.metric-layout,.matrix-grid{grid-template-columns:1fr}.lifecycle{grid-template-columns:1fr 1fr}.lifecycle li{margin-bottom:12px}.score-panel{border-left:0;padding:14px 0 0;border-top:1px solid var(--rule)}}
@media print{@page{size:A4 landscape;margin:9mm}body{background:#fff;font-size:10px}main{max-width:none;margin:0;padding:0;box-shadow:none}section{margin-top:14px;padding-top:10px;break-inside:avoid}.report-header{padding-top:10px}.lifecycle p{font-size:8px}.pipeline{max-height:145px}.metrics th,.metrics td,.matrix th,.matrix td{padding:4px 6px}.distance-plot{max-height:105px}}
"""


_LIFECYCLE_ORDER = (
    "input",
    "base_training",
    "threshold_calibration",
    "identification",
    "enrollment",
    "persistence",
    "output",
)


def _partitions_are_disjoint(splits: SignalSplits) -> bool:
    partitions = (splits.train, splits.validation, splits.test)
    for left, right in combinations(partitions, 2):
        if left.split_group_ids & right.split_group_ids:
            return False
        if set(left.capture_ids) & set(right.capture_ids):
            return False
        right_ranges: dict[Path, list[tuple[int, int]]] = {}
        for capture in right.captures:
            path, start, stop = capture.source_range
            right_ranges.setdefault(path, []).append((start, stop))
        for capture in left.captures:
            path, start, stop = capture.source_range
            if any(
                start < other_stop and other_start < stop
                for other_start, other_stop in right_ranges.get(path, ())
            ):
                return False
    return True


def _metrics_are_finite_and_consistent(evaluations: tuple[object, ...]) -> bool:
    for evaluation in evaluations:
        metrics = evaluation.metrics
        for value in asdict(metrics).values():
            if isinstance(value, float) and not math.isfinite(value):
                return False
        labels = metrics.confusion_labels
        matrix = metrics.confusion_matrix
        if len(matrix) != len(labels):
            return False
        if any(len(row) != len(labels) for row in matrix):
            return False
        if any(
            not isinstance(value, int) or value < 0
            for row in matrix
            for value in row
        ):
            return False
        if sum(sum(row) for row in matrix) != metrics.sample_count:
            return False
    return True


def _lifecycle_summary(result: EndToEndResult) -> dict[str, str]:
    experiment = result.experiment
    counts = result.sample_counts
    calibration_counts = counts["threshold_calibration"]
    enrollment_counts = counts["enrollment"]
    return {
        "input": (
            f"Prepared disjoint I/Q splits with {counts['train_partition']} train, "
            f"{counts['validation_partition']} calibration, and "
            f"{counts['test_partition']} test windows across "
            f"{len(experiment.plan.all_emitters)} emitters."
        ),
        "base_training": (
            f"The CNN trained for {experiment.training_report.epochs_run} epoch(s) "
            f"on {counts['base_training']} windows from "
            f"{len(experiment.plan.base_emitters)} base emitters; encoder frozen: "
            f"{str(experiment.encoder_frozen_after_base).lower()}."
        ),
        "threshold_calibration": (
            "Open-set thresholds used validation windows only; stage counts: "
            + ", ".join(map(str, calibration_counts))
            + "."
        ),
        "identification": (
            f"Each of {len(experiment.evaluations)} stages evaluated "
            f"{counts['test_partition']} held-out test windows, including the "
            "unknown-emitter role."
        ),
        "enrollment": (
            f"{len(experiment.evaluations) - 1} incremental session(s) "
            "enrolled labeled training windows with shot counts: "
            + ", ".join(map(str, enrollment_counts))
            + "."
        ),
        "persistence": (
            "The final public model state was saved to temporary SQLite, the "
            f"store was closed and reopened, and {len(result.predictions_before_restore)} "
            "restored identifications matched exactly before database removal."
        ),
        "output": (
            "The versioned result records pipeline-integrity checks and measured "
            "accuracy without using accuracy as a PASS criterion."
        ),
    }


def _package_version() -> str:
    try:
        return version("sei")
    except PackageNotFoundError:
        return "unknown"


def _json_native(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_native(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_native(item) for item in value]
    return value


__all__ = [
    "DatasetIdentity",
    "EndToEndResult",
    "ValidationCheck",
    "run_end_to_end",
    "write_end_to_end_report",
]
