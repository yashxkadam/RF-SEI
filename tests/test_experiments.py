from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import replace
from pathlib import Path

import pytest

from sei.experiments import (
    ExperimentConfig,
    ExperimentError,
    ExperimentMetrics,
    ExperimentPlan,
    run_experiment,
)
from sei.signals import (
    CaptureRecord,
    IQEncoding,
    SignalCorpus,
    SignalSplits,
    WindowDataset,
    load_genesys_hovering,
)


_UAV_SMOKE_ROOT = os.environ.get("SEI_UAV_SMOKE_ROOT")


def _synthetic_splits(
    tmp_path: Path,
    *,
    windows_per_group: int = 6,
    emitters: tuple[str, ...] = (
        "radio-a",
        "radio-b",
        "radio-c",
        "radio-d",
    ),
) -> SignalSplits:
    records: list[CaptureRecord] = []
    window_length = 64
    for emitter_index, emitter_id in enumerate(emitters):
        for group_index in range(3):
            pairs = [
                (
                    math.cos((emitter_index + 1) * sample / 9.0 + group_index / 10.0),
                    math.sin((emitter_index + 1) * sample / 9.0 + group_index / 10.0),
                )
                for sample in range(window_length * windows_per_group)
            ]
            capture_id = f"{emitter_id}-group-{group_index}"
            capture_path = tmp_path / f"{capture_id}.bin"
            capture_path.write_bytes(
                struct.pack(
                    f"<{len(pairs) * 2}f",
                    *(component for pair in pairs for component in pair),
                )
            )
            records.append(
                CaptureRecord(
                    capture_id=capture_id,
                    capture_path=capture_path,
                    emitter_id=emitter_id,
                    split_group_id=(emitter_id, str(group_index)),
                    sample_count=len(pairs),
                    sample_rate=10_000_000,
                    center_frequency=2_406_500_000,
                    encoding=IQEncoding("<f4"),
                )
            )

    return SignalCorpus(records).split(
        window_length=window_length,
        stride=window_length,
        ratios=(1 / 3, 1 / 3, 1 / 3),
        seed=11,
        normalization="unit_power",
    )


def test_same_seed_produces_the_same_disjoint_emitter_plan() -> None:
    emitters = ("radio-f", "radio-c", "radio-a", "radio-e", "radio-b", "radio-d")
    configuration = ExperimentConfig(
        seed=2026,
        base_emitter_count=2,
        incremental_emitter_count=2,
        unknown_emitter_count=2,
    )

    first = ExperimentPlan.from_emitters(emitters, configuration)
    second = ExperimentPlan.from_emitters(reversed(emitters), configuration)

    assert first == second
    assert len(first.base_emitters) == 2
    assert len(first.incremental_emitters) == 2
    assert len(first.unknown_emitters) == 2
    assert set(first.base_emitters).isdisjoint(first.incremental_emitters)
    assert set(first.base_emitters).isdisjoint(first.unknown_emitters)
    assert set(first.incremental_emitters).isdisjoint(first.unknown_emitters)
    assert set(first.all_emitters) == set(emitters)


def test_different_seeds_change_generated_role_or_session_assignments() -> None:
    emitters = ("radio-f", "radio-c", "radio-a", "radio-e", "radio-b", "radio-d")
    first = ExperimentPlan.from_emitters(
        emitters,
        ExperimentConfig(
            seed=0,
            base_emitter_count=2,
            incremental_emitter_count=2,
            unknown_emitter_count=2,
        ),
    )
    second = ExperimentPlan.from_emitters(
        emitters,
        ExperimentConfig(
            seed=1,
            base_emitter_count=2,
            incremental_emitter_count=2,
            unknown_emitter_count=2,
        ),
    )

    assert (
        first.base_emitters,
        first.incremental_emitters,
        first.unknown_emitters,
    ) != (
        second.base_emitters,
        second.incremental_emitters,
        second.unknown_emitters,
    )


def test_explicit_plan_rejects_an_emitter_in_multiple_roles() -> None:
    with pytest.raises(ExperimentError, match="multiple experiment roles"):
        ExperimentPlan(
            seed=2026,
            base_emitters=("radio-a", "radio-b"),
            incremental_emitters=("radio-b",),
            unknown_emitters=("radio-c",),
        )


@pytest.mark.parametrize("seed", [True, 1.0])
def test_explicit_plan_requires_an_integer_seed(seed: object) -> None:
    with pytest.raises(TypeError, match="seed must be an integer"):
        ExperimentPlan(
            seed=seed,  # type: ignore[arg-type]
            base_emitters=("radio-a", "radio-b"),
            incremental_emitters=("radio-c",),
            unknown_emitters=("radio-d",),
        )


def test_session_selects_exactly_five_non_test_support_samples(tmp_path: Path) -> None:
    splits = _synthetic_splits(tmp_path)
    plan = ExperimentPlan(
        seed=17,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    support = plan.support_samples(splits, "radio-c")

    assert len(support) == 5
    repeated_support = plan.support_samples(splits, "radio-c")
    assert tuple(
        (sample.capture_id, sample.window_range) for sample in support
    ) == tuple((sample.capture_id, sample.window_range) for sample in repeated_support)
    assert all(sample.emitter_id == "radio-c" for sample in support)
    assert {sample.capture_id for sample in support} <= set(splits.train.capture_ids)
    assert {sample.capture_id for sample in support}.isdisjoint(splits.test.capture_ids)


def test_session_reports_when_five_training_shots_are_unavailable(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(tmp_path, windows_per_group=4)
    plan = ExperimentPlan(
        seed=19,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    with pytest.raises(
        ExperimentError,
        match=r"radio-c.*exactly five.*found 4",
    ):
        plan.support_samples(splits, "radio-c")


def test_session_rejects_support_that_overlaps_test_evaluation(tmp_path: Path) -> None:
    splits = _synthetic_splits(tmp_path)
    unsafe_splits = SignalSplits(
        train=splits.train,
        validation=splits.validation,
        test=splits.train,
    )
    plan = ExperimentPlan(
        seed=23,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    with pytest.raises(ExperimentError, match=r"support.*overlaps.*test"):
        plan.support_samples(unsafe_splits, "radio-c")


def test_session_ignores_overlapping_candidates_when_five_clean_shots_exist(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(tmp_path)
    contaminated_capture = next(
        capture
        for capture in splits.test.captures
        if capture.emitter_id == "radio-c"
    )
    mixed_train = WindowDataset(
        splits.train.captures + (contaminated_capture,),
        window_length=64,
        stride=64,
        normalization="unit_power",
    )
    mixed_splits = SignalSplits(
        train=mixed_train,
        validation=splits.validation,
        test=splits.test,
    )
    plan = ExperimentPlan(
        seed=23,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    support = plan.support_samples(mixed_splits, "radio-c")

    assert len(support) == 5
    assert {sample.capture_id for sample in support}.isdisjoint(
        splits.test.capture_ids
    )


def test_run_rejects_validation_samples_that_overlap_test(tmp_path: Path) -> None:
    splits = _synthetic_splits(tmp_path)
    unsafe_splits = SignalSplits(
        train=splits.train,
        validation=splits.test,
        test=splits.test,
    )
    configuration = ExperimentConfig(
        seed=24,
        base_emitter_count=2,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        device="cpu",
        epochs=1,
        batch_size=12,
    )
    plan = ExperimentPlan(
        seed=24,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    with pytest.raises(ExperimentError, match=r"validation.*overlaps.*test"):
        run_experiment(unsafe_splits, configuration, plan=plan)


def test_run_rejects_training_samples_that_overlap_test(tmp_path: Path) -> None:
    splits = _synthetic_splits(tmp_path)
    unsafe_splits = SignalSplits(
        train=splits.test,
        validation=splits.validation,
        test=splits.test,
    )
    configuration = ExperimentConfig(
        seed=25,
        base_emitter_count=2,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        device="cpu",
        epochs=1,
        batch_size=12,
    )
    plan = ExperimentPlan(
        seed=25,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    with pytest.raises(ExperimentError, match=r"train.*overlaps.*test"):
        run_experiment(unsafe_splits, configuration, plan=plan)


def test_metrics_and_confusion_matrix_are_correct() -> None:
    metrics = ExperimentMetrics.from_predictions(
        true_emitters=(
            "radio-a",
            "radio-a",
            "radio-b",
            "radio-b",
            "intruder",
            "intruder",
        ),
        predicted_emitters=(
            "radio-a",
            None,
            "radio-b",
            "radio-a",
            None,
            "radio-b",
        ),
        known_emitters=("radio-a", "radio-b"),
        old_emitters=("radio-a",),
        new_emitters=("radio-b",),
    )

    assert metrics.known_identification_accuracy == pytest.approx(0.5)
    assert metrics.unknown_detection_accuracy == pytest.approx(2 / 3)
    assert metrics.unknown_detection_precision == pytest.approx(0.5)
    assert metrics.unknown_detection_recall == pytest.approx(0.5)
    assert metrics.unknown_detection_f1 == pytest.approx(0.5)
    assert metrics.overall_accuracy == pytest.approx(0.5)
    assert metrics.old_emitter_accuracy == pytest.approx(0.5)
    assert metrics.new_emitter_accuracy == pytest.approx(0.5)
    assert metrics.harmonic_accuracy == pytest.approx(0.5)
    assert metrics.confusion_labels == ("radio-a", "radio-b", "UNKNOWN")
    assert metrics.confusion_matrix == (
        (1, 0, 1),
        (1, 1, 0),
        (0, 1, 1),
    )


def test_metrics_reserve_unknown_as_the_confusion_label() -> None:
    with pytest.raises(ExperimentError, match=r"UNKNOWN.*reserved"):
        ExperimentMetrics.from_predictions(
            true_emitters=("UNKNOWN",),
            predicted_emitters=("UNKNOWN",),
            known_emitters=("UNKNOWN",),
            old_emitters=("UNKNOWN",),
        )


def test_metrics_explicitly_represent_empty_groups_and_zero_denominators() -> None:
    empty = ExperimentMetrics.from_predictions(
        true_emitters=(),
        predicted_emitters=(),
        known_emitters=("radio-a",),
        old_emitters=("radio-a",),
    )
    missed_unknown = ExperimentMetrics.from_predictions(
        true_emitters=("radio-a", "intruder"),
        predicted_emitters=("radio-a", "radio-a"),
        known_emitters=("radio-a",),
        old_emitters=("radio-a",),
    )
    all_wrong = ExperimentMetrics.from_predictions(
        true_emitters=("radio-a", "radio-b"),
        predicted_emitters=(None, None),
        known_emitters=("radio-a", "radio-b"),
        old_emitters=("radio-a",),
        new_emitters=("radio-b",),
    )

    assert empty.known_identification_accuracy is None
    assert empty.unknown_detection_accuracy is None
    assert empty.unknown_detection_precision is None
    assert empty.unknown_detection_recall is None
    assert empty.unknown_detection_f1 is None
    assert empty.overall_accuracy is None
    assert empty.old_emitter_accuracy is None
    assert empty.new_emitter_accuracy is None
    assert empty.harmonic_accuracy is None
    assert empty.confusion_matrix == ((0, 0), (0, 0))
    assert missed_unknown.unknown_detection_precision is None
    assert missed_unknown.unknown_detection_recall == 0.0
    assert missed_unknown.unknown_detection_f1 is None
    assert all_wrong.old_emitter_accuracy == 0.0
    assert all_wrong.new_emitter_accuracy == 0.0
    assert all_wrong.harmonic_accuracy == 0.0


def test_tiny_synthetic_run_trains_evaluates_enrolls_and_reevaluates(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(tmp_path)
    configuration = ExperimentConfig(
        seed=29,
        base_emitter_count=2,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        device="cpu",
        epochs=1,
        batch_size=12,
    )
    plan = ExperimentPlan(
        seed=29,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    result = run_experiment(splits, configuration, plan=plan)

    assert result.configuration == configuration
    assert result.plan == plan
    assert result.training_report.epochs_run == 1
    assert len(result.evaluations) == 2
    before, after = result.evaluations
    assert before.stage == "before_enrollment"
    assert before.enrolled_emitter is None
    assert before.known_emitters == ("radio-a", "radio-b")
    assert before.new_emitters == ()
    assert set(before.threshold_statistics.calibrated_emitters) == {
        "radio-a",
        "radio-b",
    }
    assert before.metrics.sample_count == len(splits.test)
    assert all(sample[0] == "validation" for sample in before.calibration_samples)
    assert after.stage == "after_session_1"
    assert after.enrolled_emitter == "radio-c"
    assert after.old_emitters == ("radio-a", "radio-b")
    assert after.new_emitters == ("radio-c",)
    assert after.known_emitters == ("radio-a", "radio-b", "radio-c")
    assert len(after.support_samples) == 5
    assert all(sample[0] == "train" for sample in after.support_samples)
    assert all(sample[0] == "validation" for sample in after.calibration_samples)
    assert set(after.threshold_statistics.calibrated_emitters) == {
        "radio-a",
        "radio-b",
        "radio-c",
    }
    assert after.metrics.sample_count == len(splits.test)
    assert result.final_known_emitters == ("radio-a", "radio-b", "radio-c")


def test_same_seed_reproduces_a_generated_plan_and_complete_run(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(tmp_path)
    configuration = ExperimentConfig(
        seed=32,
        base_emitter_count=2,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        device="cpu",
        epochs=1,
        batch_size=12,
    )

    first = run_experiment(splits, configuration)
    second = run_experiment(splits, configuration)

    assert first.plan == second.plan
    assert first.evaluations[-1].support_samples == (
        second.evaluations[-1].support_samples
    )
    assert first.to_dict() == second.to_dict()


def test_sequential_sessions_preserve_previously_enrolled_emitters(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(
        tmp_path,
        emitters=("radio-a", "radio-b", "radio-c", "radio-d", "radio-e"),
    )
    configuration = ExperimentConfig(
        seed=30,
        base_emitter_count=2,
        incremental_emitter_count=2,
        unknown_emitter_count=1,
        device="cpu",
        epochs=1,
        batch_size=12,
    )
    plan = ExperimentPlan(
        seed=30,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c", "radio-d"),
        unknown_emitters=("radio-e",),
    )

    result = run_experiment(splits, configuration, plan=plan)

    first_session, second_session = result.evaluations[1:]
    assert first_session.known_emitters == ("radio-a", "radio-b", "radio-c")
    assert second_session.old_emitters == ("radio-a", "radio-b", "radio-c")
    assert second_session.new_emitters == ("radio-d",)
    assert second_session.known_emitters == (
        "radio-a",
        "radio-b",
        "radio-c",
        "radio-d",
    )
    assert set(second_session.threshold_statistics.calibrated_emitters) == set(
        second_session.known_emitters
    )


def test_artifacts_reproduce_the_in_memory_result(tmp_path: Path) -> None:
    splits = _synthetic_splits(tmp_path)
    artifact_directory = tmp_path / "artifacts"
    configuration = ExperimentConfig(
        seed=31,
        base_emitter_count=2,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        device="cpu",
        epochs=1,
        batch_size=12,
        learning_rate=2e-3,
        weight_decay=2e-4,
        patience=3,
        min_delta=2e-4,
        max_gradient_norm=4.0,
    )
    plan = ExperimentPlan(
        seed=31,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    result = run_experiment(
        splits,
        configuration,
        plan=plan,
        artifact_dir=artifact_directory,
    )

    assert {path.name for path in artifact_directory.iterdir()} == {
        "result.json",
        "summary.json",
    }
    artifact = json.loads(
        (artifact_directory / "result.json").read_text(encoding="utf-8")
    )
    summary = json.loads(
        (artifact_directory / "summary.json").read_text(encoding="utf-8")
    )
    assert artifact == result.to_dict()
    assert summary == result.summary
    assert artifact["configuration"]["seed"] == 31
    assert artifact["configuration"]["learning_rate"] == pytest.approx(2e-3)
    assert artifact["configuration"]["weight_decay"] == pytest.approx(2e-4)
    assert artifact["configuration"]["patience"] == 3
    assert artifact["configuration"]["min_delta"] == pytest.approx(2e-4)
    assert artifact["configuration"]["max_gradient_norm"] == pytest.approx(4.0)
    assert artifact["model_configuration"]["representative_shots"] == 5
    assert artifact["model_reproducibility"]["seed"] == 31
    assert artifact["model_reproducibility"]["resolved_device"] == "cpu"
    assert artifact["encoder_version"]
    assert {
        "base_emitter_count",
        "incremental_emitter_count",
        "unknown_emitter_count",
        "seed",
        "device",
        "deterministic",
        "epochs",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "patience",
        "min_delta",
        "max_gradient_norm",
        "threshold_confidence",
        "threshold_scale",
        "calibrate_enrollment",
    } <= artifact["configuration"].keys()
    assert artifact["plan"]["base_emitters"] == ["radio-a", "radio-b"]
    assert artifact["plan"]["incremental_emitters"] == ["radio-c"]
    assert artifact["plan"]["unknown_emitters"] == ["radio-d"]
    assert artifact["plan"]["sessions"] == [
        {"emitter_id": "radio-c", "session_index": 1}
    ]
    assert len(artifact["evaluations"]) == 2
    metric_keys = {
        "sample_count",
        "known_identification_accuracy",
        "unknown_detection_accuracy",
        "unknown_detection_precision",
        "unknown_detection_recall",
        "unknown_detection_f1",
        "overall_accuracy",
        "old_emitter_accuracy",
        "new_emitter_accuracy",
        "harmonic_accuracy",
        "confusion_labels",
        "confusion_matrix",
    }
    for evaluation in artifact["evaluations"]:
        metrics = evaluation["metrics"]
        assert metric_keys <= metrics.keys()
        assert metrics["confusion_labels"][-1] == "UNKNOWN"
        assert len(metrics["confusion_matrix"]) == len(metrics["confusion_labels"])
        assert all(
            len(row) == len(metrics["confusion_labels"])
            for row in metrics["confusion_matrix"]
        )
    assert summary["seed"] == 31
    assert summary["sessions_completed"] == 1
    assert summary["final_known_emitters"] == ["radio-a", "radio-b", "radio-c"]
    assert {
        "known_identification_accuracy",
        "unknown_detection_accuracy",
        "unknown_detection_precision",
        "unknown_detection_recall",
        "unknown_detection_f1",
        "overall_accuracy",
        "old_emitter_accuracy",
        "new_emitter_accuracy",
        "harmonic_accuracy",
    } == summary["final_metrics"].keys()


def test_artifacts_never_overwrite_an_existing_research_run(tmp_path: Path) -> None:
    splits = _synthetic_splits(tmp_path)
    artifact_directory = tmp_path / "artifacts"
    artifact_directory.mkdir()
    existing_result = artifact_directory / "result.json"
    existing_result.write_text("keep this run\n", encoding="utf-8")
    configuration = ExperimentConfig(
        seed=33,
        base_emitter_count=2,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        device="cpu",
        epochs=1,
        batch_size=12,
    )
    plan = ExperimentPlan(
        seed=33,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    with pytest.raises(ExperimentError, match=r"artifact.*result\.json.*exists"):
        run_experiment(
            splits,
            configuration,
            plan=plan,
            artifact_dir=artifact_directory,
        )

    assert existing_result.read_text(encoding="utf-8") == "keep this run\n"
    assert {path.name for path in artifact_directory.iterdir()} == {"result.json"}


@pytest.mark.skipif(
    not _UAV_SMOKE_ROOT,
    reason="set SEI_UAV_SMOKE_ROOT to opt into the capped real-UAV smoke test",
)
def test_capped_real_uav_experiment_smoke(tmp_path: Path) -> None:
    source_root = Path(_UAV_SMOKE_ROOT or "")
    subset_root = tmp_path / "uav-subset"
    subset_root.mkdir()
    stems = tuple(
        f"{uav}_12ft_burst{burst}_1"
        for uav in ("uav1", "uav2", "uav3", "uav5")
        for burst in (1, 2, 3)
    )
    for stem in stems:
        for suffix in (".bin", ".json"):
            source = source_root / f"{stem}{suffix}"
            if not source.is_file():
                pytest.fail(f"real-UAV smoke fixture is missing {source}")
            (subset_root / source.name).symlink_to(source.resolve())

    indexed = load_genesys_hovering(subset_root)
    window_length = 2_048
    capped = SignalCorpus(
        replace(
            capture,
            sample_count=min(capture.sample_count, 6 * window_length),
        )
        for capture in indexed.captures
    )
    splits = capped.split(
        window_length=window_length,
        stride=window_length,
        ratios=(1 / 3, 1 / 3, 1 / 3),
        seed=37,
        normalization="unit_power",
    )
    emitters = sorted({capture.emitter_id for capture in capped.captures})
    assert len(emitters) == 4
    plan = ExperimentPlan(
        seed=37,
        base_emitters=tuple(emitters[:2]),
        incremental_emitters=(emitters[2],),
        unknown_emitters=(emitters[3],),
    )

    result = run_experiment(
        splits,
        ExperimentConfig(
            seed=37,
            base_emitter_count=2,
            incremental_emitter_count=1,
            unknown_emitter_count=1,
            device="cpu",
            epochs=1,
            batch_size=12,
        ),
        plan=plan,
    )

    assert result.training_report.epochs_run == 1
    assert len(result.evaluations) == 2
    assert len(result.evaluations[-1].support_samples) == 5
