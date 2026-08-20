from __future__ import annotations

import copy
import json
import math
import os
import platform
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from sei.experiments import _e2e
from sei.experiments import (
    DatasetIdentity,
    ExperimentConfig,
    ExperimentError,
    ExperimentPlan,
    run_end_to_end,
    write_end_to_end_report,
)
from sei.signals import CaptureRecord, IQEncoding, SignalCorpus, SignalSplits


_DATASET = DatasetIdentity(
    name="resume-integrity fixture",
    version="1",
    loader="test fixture",
    source="temporary files",
)


def test_resume_rejects_nonfinite_metric_evidence(tmp_path: Path) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    checkpoint["fold_results"][0]["final_metrics"]["overall_accuracy"] = math.nan
    resume_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    with pytest.raises(ExperimentError, match="resume checkpoint"):
        _run_paired(splits, configuration, plans, resume_path)


def test_resume_rejects_out_of_range_metric_evidence(tmp_path: Path) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    checkpoint["fold_results"][0]["final_metrics"]["overall_accuracy"] = 1.01
    resume_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    with pytest.raises(ExperimentError, match="resumed final_metrics"):
        _run_paired(splits, configuration, plans, resume_path)


def test_resume_rejects_corrupted_before_metrics(tmp_path: Path) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    checkpoint["fold_results"][0]["before_metrics"]["overall_accuracy"] = -0.01
    resume_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    with pytest.raises(ExperimentError, match="resume checkpoint"):
        _run_paired(splits, configuration, plans, resume_path)


def test_resume_rejects_inconsistent_record_confusion_matrix(tmp_path: Path) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    final_matrix = checkpoint["fold_results"][0]["confusion_matrices"][-1]
    final_matrix["values"][0][0] += 1
    resume_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    with pytest.raises(ExperimentError, match="confusion_matrices"):
        _run_paired(splits, configuration, plans, resume_path)


def test_resume_rejects_confusion_matrix_with_wrong_total(tmp_path: Path) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    final_metrics = checkpoint["fold_results"][0]["final_metrics"]
    final_metrics["confusion_matrix"][0][0] += 1
    resume_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    with pytest.raises(ExperimentError, match="resumed final_metrics"):
        _run_paired(splits, configuration, plans, resume_path)


def test_resume_rejects_zero_sample_cell_for_nonempty_test_split(
    tmp_path: Path,
) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    cell = checkpoint["fold_results"][0]
    for name in ("before_metrics", "final_metrics"):
        metrics = cell[name]
        metrics["sample_count"] = 0
        metrics["confusion_matrix"] = [
            [0 for _ in metrics["confusion_labels"]]
            for _ in metrics["confusion_labels"]
        ]
        metrics["per_emitter_accuracy"] = {}
        for metric_name in (
            "known_identification_accuracy",
            "unknown_detection_accuracy",
            "unknown_detection_precision",
            "unknown_detection_recall",
            "unknown_detection_f1",
            "overall_accuracy",
            "old_emitter_accuracy",
            "new_emitter_accuracy",
            "harmonic_accuracy",
        ):
            metrics[metric_name] = None
    for matrix in cell["confusion_matrices"]:
        matrix["values"] = [
            [0 for _ in matrix["labels"]] for _ in matrix["labels"]
        ]
    resume_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    with pytest.raises(ExperimentError, match="resume checkpoint"):
        _run_paired(splits, configuration, plans, resume_path)


@pytest.mark.parametrize(
    ("metrics_name", "matrix_index"),
    (("before_metrics", 0), ("final_metrics", -1)),
)
def test_resume_binds_confusion_truth_rows_to_test_emitter_counts(
    tmp_path: Path,
    metrics_name: str,
    matrix_index: int,
) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    cell = checkpoint["fold_results"][0]
    matrix = cell[metrics_name]["confusion_matrix"]
    column = next(
        index for index, count in enumerate(matrix[0]) if count > 0
    )
    matrix[0][column] -= 1
    matrix[1][column] += 1
    cell["confusion_matrices"][matrix_index]["values"] = copy.deepcopy(matrix)
    resume_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    with pytest.raises(ExperimentError, match="test split evidence"):
        _run_paired(splits, configuration, plans, resume_path)


def test_checkpoint_audits_every_physical_emitter_accuracy_with_counts(
    tmp_path: Path,
) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    cell = checkpoint["fold_results"][0]
    expected_counts = {
        emitter: sum(window.emitter_id == emitter for window in splits.test)
        for emitter in plans[1].all_emitters
    }

    for name in ("before_metrics", "final_metrics"):
        metrics = cell[name]
        evidence = metrics["per_emitter_evidence"]
        assert set(evidence) == set(expected_counts)
        assert {
            emitter: counts["sample_count"]
            for emitter, counts in evidence.items()
        } == expected_counts
        assert metrics["per_emitter_accuracy"] == {
            emitter: counts["correct_count"] / counts["sample_count"]
            for emitter, counts in evidence.items()
        }


def test_resume_rejects_unknown_emitter_accuracy_without_count_evidence(
    tmp_path: Path,
) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    metrics = checkpoint["fold_results"][0]["final_metrics"]
    unknown_emitter = plans[1].unknown_emitters[0]
    accuracy = metrics["per_emitter_accuracy"][unknown_emitter]
    metrics["per_emitter_accuracy"][unknown_emitter] = (
        0.0 if accuracy != 0.0 else 1.0
    )
    resume_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    with pytest.raises(ExperimentError, match="per-emitter evidence"):
        _run_paired(splits, configuration, plans, resume_path)


def test_resume_reconciles_physical_unknown_evidence_with_unknown_cell(
    tmp_path: Path,
) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    metrics = checkpoint["fold_results"][0]["final_metrics"]
    unknown_emitter = plans[1].unknown_emitters[0]
    counts = metrics["per_emitter_evidence"][unknown_emitter]
    counts["correct_count"] = (
        0 if counts["correct_count"] != 0 else counts["sample_count"]
    )
    metrics["per_emitter_accuracy"][unknown_emitter] = (
        counts["correct_count"] / counts["sample_count"]
    )
    resume_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    with pytest.raises(ExperimentError, match="physical-unknown evidence"):
        _run_paired(splits, configuration, plans, resume_path)


def test_checkpoint_serializes_grouped_diagnostic_count_evidence(
    tmp_path: Path,
) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    result = _run_paired(splits, configuration, plans, resume_path)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    diagnostics = checkpoint["fold_results"][0]["diagnostics"]

    for dimension in ("distance", "center_frequency"):
        assert diagnostics[dimension]
        assert sum(
            evidence["sample_count"]
            for evidence in diagnostics[dimension].values()
        ) == len(splits.test)
        assert all(
            set(evidence) == {"sample_count", "correct_count"}
            and 0 <= evidence["correct_count"] <= evidence["sample_count"]
            for evidence in diagnostics[dimension].values()
        )
    for group, summary in result.diagnostics["accuracy_by_distance"][
        "baseline"
    ].items():
        derived = [
            fold["diagnostics"]["distance"][group]["correct_count"]
            / fold["diagnostics"]["distance"][group]["sample_count"]
            for fold in result.fold_results
        ]
        assert summary["mean"] == pytest.approx(sum(derived) / len(derived))


@pytest.mark.parametrize(
    "corruption",
    ("sample_count", "correct_count", "group_membership"),
)
def test_resume_rejects_grouped_diagnostics_not_bound_to_test_metadata(
    tmp_path: Path,
    corruption: str,
) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    groups = checkpoint["fold_results"][0]["diagnostics"]["distance"]
    evidence = next(iter(groups.values()))
    if corruption == "sample_count":
        evidence["sample_count"] += 1
    elif corruption == "correct_count":
        evidence["correct_count"] = evidence["sample_count"] + 1
    else:
        groups["forged-distance"] = {"sample_count": 1, "correct_count": 1}
    resume_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    with pytest.raises(ExperimentError, match="grouped diagnostic evidence"):
        _run_paired(splits, configuration, plans, resume_path)


def test_resume_reconciles_grouped_correct_counts_with_final_confusion(
    tmp_path: Path,
) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    groups = checkpoint["fold_results"][0]["diagnostics"]["distance"]
    evidence = next(iter(groups.values()))
    if evidence["correct_count"] > 0:
        evidence["correct_count"] -= 1
    else:
        evidence["correct_count"] += 1
    resume_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    with pytest.raises(ExperimentError, match="confusion diagonal"):
        _run_paired(splits, configuration, plans, resume_path)


def test_checkpoint_writer_refuses_nonstandard_json_numbers(tmp_path: Path) -> None:
    class NonfiniteResult:
        @staticmethod
        def to_dict() -> dict[str, float]:
            return {"metric": math.nan}

    checkpoint = tmp_path / "resume.json"

    with pytest.raises(ValueError):
        _e2e._write_resume_checkpoint(checkpoint, NonfiniteResult())  # type: ignore[arg-type]

    assert not checkpoint.exists()


def test_resume_fingerprint_changes_when_capture_payload_changes(
    tmp_path: Path,
) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)
    capture_path = splits.train.captures[0].capture_path
    payload = bytearray(capture_path.read_bytes())
    payload[0] ^= 1
    capture_path.write_bytes(payload)

    with pytest.raises(ExperimentError, match="fingerprint mismatch"):
        _run_paired(splits, configuration, plans, resume_path)


def test_public_runner_rejects_unsafe_run_id_before_checkpoint_write(
    tmp_path: Path,
) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"

    with pytest.raises(ValueError, match="run_id must be a conservative slug"):
        _run_paired(
            splits,
            configuration,
            plans,
            resume_path,
            run_id="./escaped",
        )

    assert not resume_path.exists()


def test_resume_rejects_tampering_any_trusted_cell_contract_field(
    tmp_path: Path,
) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)
    original = json.loads(resume_path.read_text(encoding="utf-8"))

    def false_validation_check(cell: dict[str, object]) -> None:
        checks = cell["validation_checks"]
        checks[next(iter(checks))] = False  # type: ignore[index,call-overload]

    corruptions = (
        ("validation_checks", false_validation_check),
        ("seed", lambda cell: cell.__setitem__("seed", 20)),
        (
            "effective_configuration",
            lambda cell: cell["effective_configuration"].__setitem__(  # type: ignore[union-attr]
                "epochs", 2
            ),
        ),
        (
            "model_configuration",
            lambda cell: cell["model_configuration"].__setitem__(  # type: ignore[union-attr]
                "representative_shots", 4
            ),
        ),
        (
            "model_reproducibility",
            lambda cell: cell["model_reproducibility"].__setitem__(  # type: ignore[union-attr]
                "resolved_device", "cuda"
            ),
        ),
        (
            "feature_reports",
            lambda cell: cell["feature_reports"].__setitem__(  # type: ignore[union-attr]
                "meta_calibrator_trained", True
            ),
        ),
        (
            "training",
            lambda cell: cell["training"].__setitem__(  # type: ignore[union-attr]
                "epochs_run", 0
            ),
        ),
        (
            "runtime",
            lambda cell: cell["runtime"].__setitem__(  # type: ignore[union-attr]
                "total_seconds", -1.0
            ),
        ),
    )
    for field, corrupt in corruptions:
        checkpoint = copy.deepcopy(original)
        corrupt(checkpoint["fold_results"][0])
        resume_path.write_text(json.dumps(checkpoint), encoding="utf-8")

        with pytest.raises(ExperimentError, match="resume checkpoint"):
            _run_paired(splits, configuration, plans, resume_path)


def test_resume_recomputes_scalar_metrics_from_confusion_evidence(
    tmp_path: Path,
) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    metrics = checkpoint["fold_results"][0]["final_metrics"]
    metrics["overall_accuracy"] = (
        0.0 if metrics["overall_accuracy"] != 0.0 else 1.0
    )
    resume_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    with pytest.raises(ExperimentError, match="inconsistent with confusion"):
        _run_paired(splits, configuration, plans, resume_path)


def test_checkpoint_declares_protocol_and_environment_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    execution = checkpoint["grid_execution"]

    assert execution["evaluation_protocol_version"] == 4
    assert execution["checkpoint_protocol_version"] == 4
    assert execution["protocol_identity"] == {
        "accelerator_runtime": {
            "cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "cudnn": torch.backends.cudnn.version(),
            "hip": getattr(torch.version, "hip", None),
            "mps_available": torch.backends.mps.is_available(),
            "mps_built": torch.backends.mps.is_built(),
        },
        "checkpoint_protocol_version": 4,
        "device_identity": {
            "index": None,
            "name": platform.processor() or platform.machine(),
            "type": "cpu",
        },
        "evaluation_protocol_version": 4,
        "execution_policy": execution["protocol_identity"]["execution_policy"],
        "host_identity_sha256": execution["protocol_identity"][
            "host_identity_sha256"
        ],
        "model_state_schema": 2,
        "numpy": np.__version__,
        "platform": {
            "architecture": platform.machine(),
            "os": platform.system(),
            "processor": platform.processor(),
            "python_implementation": platform.python_implementation(),
            "release": platform.release(),
        },
        "python": platform.python_version(),
        "resolved_device": "cpu",
        "result_schema": checkpoint["schema_version"],
        "sei_module": _e2e._package_version(),
        "torch": str(torch.__version__),
    }

    monkeypatch.setattr(_e2e, "_package_version", lambda: "incompatible-build")
    with pytest.raises(ExperimentError, match="fingerprint mismatch"):
        _run_paired(splits, configuration, plans, resume_path)


def test_checkpoint_identity_binds_host_and_torch_execution_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    identity = checkpoint["grid_execution"]["protocol_identity"]
    environment_names = (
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

    assert len(identity["host_identity_sha256"]) == 64
    int(identity["host_identity_sha256"], 16)
    assert identity["execution_policy"] == {
        "cudnn": {
            "allow_tf32": torch.backends.cudnn.allow_tf32,
            "benchmark": torch.backends.cudnn.benchmark,
            "deterministic": torch.backends.cudnn.deterministic,
            "enabled": torch.backends.cudnn.enabled,
        },
        "deterministic_algorithms": {
            "enabled": torch.are_deterministic_algorithms_enabled(),
            "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        },
        "environment": {
            name: os.environ.get(name) for name in environment_names
        },
        "matmul": {
            "allow_bf16_reduced_precision_reduction": (
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            ),
            "allow_fp16_reduced_precision_reduction": (
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
            ),
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "float32_precision": torch.get_float32_matmul_precision(),
        },
        "requested_deterministic": configuration.deterministic,
        "threads": {
            "inter_op": torch.get_num_interop_threads(),
            "intra_op": torch.get_num_threads(),
        },
    }

    monkeypatch.setattr(_e2e, "_host_identity_hash", lambda: "0" * 64)
    with pytest.raises(ExperimentError, match="fingerprint mismatch"):
        _run_paired(splits, configuration, plans, resume_path)


def test_report_refuses_to_delete_noncanonical_resume_path(tmp_path: Path) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "unrelated.json"
    result = _run_paired(splits, configuration, plans, resume_path)
    artifact_root = tmp_path / "artifacts"

    with pytest.raises(ValueError, match="canonical checkpoint"):
        write_end_to_end_report(
            result,
            artifact_root,
            resume_path=resume_path,
        )

    assert resume_path.exists()
    assert not artifact_root.exists()


def test_feature_heavy_cell_passes_complete_resume_contract(tmp_path: Path) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    resume_path = tmp_path / "resume.json"
    options = {
        "plans": plans[:1],
        "fold_indices": (1,),
        "modes": ("baseline", "full_current_phase"),
        "dataset": _DATASET,
        "run_id": "feature-heavy-resume",
        "resume_path": resume_path,
    }
    first = run_end_to_end(splits, configuration, **options)

    resumed = run_end_to_end(splits, configuration, **options)

    assert first.status == resumed.status == "PASS"
    assert resumed.grid_execution["resumed_cell_count"] == 1
    assert resumed.grid_execution["executed_cell_count"] == 1


@pytest.mark.parametrize(
    "corruption",
    (
        "assignment_index",
        "assignment_length",
        "known_labels",
        "center_width",
        "center_norm",
        "estimated",
        "iterations",
        "cluster_count",
        "missing",
    ),
)
def test_resume_rejects_semantically_invalid_unknown_clustering(
    tmp_path: Path,
    corruption: str,
) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    configuration = replace(configuration, threshold_scale=1e-6)
    resume_path = tmp_path / "resume.json"
    options = {
        "plans": plans[:1],
        "fold_indices": (1,),
        "modes": ("baseline", "full_current_phase"),
        "dataset": _DATASET,
        "run_id": "clustering-resume-integrity",
        "resume_path": resume_path,
    }
    run_end_to_end(splits, configuration, **options)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    clustering = checkpoint["fold_results"][0]["feature_reports"][
        "unknown_clustering"
    ]
    assert clustering is not None
    if corruption == "assignment_index":
        clustering["assignments"].append(len(clustering["centers"]))
    elif corruption == "assignment_length":
        clustering["assignments"].pop()
    elif corruption == "known_labels":
        clustering["known_center_labels"][0] = "forged-emitter"
    elif corruption == "center_width":
        clustering["centers"][0].pop()
    elif corruption == "center_norm":
        clustering["centers"][0] = [
            0.0 for _ in clustering["centers"][0]
        ]
    elif corruption == "estimated":
        clustering["estimated"] = not clustering["estimated"]
    elif corruption == "iterations":
        clustering["iterations"] = 0
    elif corruption == "cluster_count":
        clustering["unknown_cluster_count"] += 1
    else:
        checkpoint["fold_results"][0]["feature_reports"][
            "unknown_clustering"
        ] = None
    resume_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    with pytest.raises(ExperimentError, match="unknown clustering"):
        run_end_to_end(splits, configuration, **options)


def test_semantically_valid_unknown_clustering_checkpoint_resumes(
    tmp_path: Path,
) -> None:
    splits, configuration, plans = _paired_fixture(tmp_path)
    configuration = replace(configuration, threshold_scale=1e-6)
    resume_path = tmp_path / "resume.json"
    options = {
        "plans": plans[:1],
        "fold_indices": (1,),
        "modes": ("baseline", "full_current_phase"),
        "dataset": _DATASET,
        "run_id": "valid-clustering-resume",
        "resume_path": resume_path,
    }
    run_end_to_end(splits, configuration, **options)
    checkpoint = json.loads(resume_path.read_text(encoding="utf-8"))
    clustering = checkpoint["fold_results"][0]["feature_reports"][
        "unknown_clustering"
    ]

    assert clustering is not None
    resumed = run_end_to_end(splits, configuration, **options)
    assert resumed.grid_execution["resumed_cell_count"] == 1


def test_checkpoint_resumes_with_live_model_confusion_label_order(
    tmp_path: Path,
) -> None:
    splits, configuration, plans = _paired_fixture(
        tmp_path,
        reverse_capture_order=True,
    )
    resume_path = tmp_path / "resume.json"
    _run_paired(splits, configuration, plans, resume_path)

    resumed = _run_paired(splits, configuration, plans, resume_path)

    assert resumed.grid_execution["resumed_cell_count"] == 1


def _run_paired(
    splits: SignalSplits,
    configuration: ExperimentConfig,
    plans: tuple[ExperimentPlan, ...],
    resume_path: Path,
    *,
    run_id: str = "resume-integrity",
):
    return run_end_to_end(
        splits,
        configuration,
        plans=plans,
        fold_indices=(1, 2),
        modes=("baseline",),
        dataset=_DATASET,
        run_id=run_id,
        resume_path=resume_path,
    )


def _paired_fixture(
    tmp_path: Path,
    *,
    reverse_capture_order: bool = False,
) -> tuple[SignalSplits, ExperimentConfig, tuple[ExperimentPlan, ...]]:
    emitters = tuple(f"radio-{letter}" for letter in "abcde")
    window_length = 64
    captures: list[CaptureRecord] = []
    capture_order = tuple(reversed(emitters)) if reverse_capture_order else emitters
    for emitter_id in capture_order:
        emitter_index = emitters.index(emitter_id)
        for group_index in range(3):
            for capture_index in range(6):
                phase = emitter_index + group_index / 10 + capture_index / 100
                pairs = tuple(
                    (
                        math.cos((emitter_index + 1) * sample / 9 + phase),
                        math.sin((emitter_index + 1) * sample / 9 + phase),
                    )
                    for sample in range(window_length)
                )
                capture_id = (
                    f"{capture_order.index(emitter_id):02d}-{emitter_id}-"
                    f"group-{group_index}-capture-{capture_index}"
                    if reverse_capture_order
                    else f"{emitter_id}-group-{group_index}-"
                    f"capture-{capture_index}"
                )
                capture_path = tmp_path / f"{capture_id}.bin"
                capture_path.write_bytes(
                    struct.pack(
                        f"<{len(pairs) * 2}f",
                        *(component for pair in pairs for component in pair),
                    )
                )
                captures.append(
                    CaptureRecord(
                        capture_id=capture_id,
                        capture_path=capture_path,
                        emitter_id=emitter_id,
                        split_group_id=(emitter_id, str(group_index)),
                        sample_count=window_length,
                        sample_rate=10_000_000,
                        center_frequency=2_406_500_000,
                        encoding=IQEncoding("<f4"),
                        metadata={"distance": f"{emitter_index % 2 + 1}m"},
                    )
                )
    splits = SignalCorpus(captures).split(
        window_length=window_length,
        stride=window_length,
        ratios=(1 / 3, 1 / 3, 1 / 3),
        seed=11,
        normalization="unit_power",
    )
    configuration = ExperimentConfig(
        seed=19,
        base_emitter_count=3,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        epochs=1,
        batch_size=12,
    )
    plans = ExperimentPlan.balanced_rotations(emitters, configuration)[:2]
    return splits, configuration, plans
