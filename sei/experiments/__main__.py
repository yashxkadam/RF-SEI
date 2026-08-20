"""Explicit end-to-end validation command."""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Final, Iterable, Mapping

from sei.signals import (
    CaptureRecord,
    SignalCorpus,
    SignalSplits,
    load_genesys_hovering,
)

from . import (
    ABLATION_PRESET_NAMES,
    DatasetIdentity,
    ExperimentConfig,
    ExperimentPlan,
    ablation_availability,
    run_end_to_end,
    write_end_to_end_report,
)
from ._e2e import _RUN_SLUG_MAX_LENGTH, _validate_run_slug


_APPROVED_DATASET_LOADERS: Final[
    Mapping[str, Callable[[str | Path], SignalCorpus]]
] = MappingProxyType(
    {"sei.signals:load_genesys_hovering": load_genesys_hovering}
)


def main(argv: Iterable[str] | None = None) -> int:
    """Run one configured validation and write its two explicit artifacts."""

    parser = argparse.ArgumentParser(
        prog="sei-e2e",
        description="Run a configured public SEI pipeline validation.",
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and display a balanced evaluation without training",
    )
    parser.add_argument(
        "--fold",
        action="append",
        type=int,
        help="run one 1-based balanced fold; repeat to select several",
    )
    parser.add_argument(
        "--mode",
        action="append",
        help="run one available ablation; repeat to select several",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume a balanced grid from its cell checkpoint",
    )
    arguments = parser.parse_args(tuple(argv) if argv is not None else None)

    configuration = _read_config(arguments.config)
    scenario = configuration.get("scenario", "single")
    if scenario not in {"single", "balanced_rotations"}:
        raise ValueError(f"unsupported end-to-end scenario {scenario!r}")
    dataset_config = _mapping(configuration, "dataset")
    roles_config = _mapping(configuration, "roles")
    signals_config = _mapping(configuration, "signals")
    experiment_config = _mapping(configuration, "experiment")
    output_config = _mapping(configuration, "output")
    run_id = arguments.run_id or _default_run_id(configuration)
    _validate_run_slug(run_id, "run_id")
    artifact_root = arguments.artifact_root or Path(
        _string(output_config, "root")
    )

    loader_name = _string(dataset_config, "loader")
    loader = _public_loader(loader_name)
    dataset_root = arguments.dataset_root or Path(
        _string(dataset_config, "root")
    )
    corpus = loader(dataset_root)
    if not isinstance(corpus, SignalCorpus):
        raise TypeError(
            f"configured loader {loader_name!r} did not return SignalCorpus"
        )

    window_length = _positive_int(signals_config, "window_length")
    stride = _positive_int(signals_config, "stride")
    ratios = _ratios(signals_config)
    normalization = _string(signals_config, "normalization")
    seed = _integer(experiment_config, "seed")
    experiment_options = dict(experiment_config)
    experiment_options.pop("seed", None)
    dataset = DatasetIdentity(
        name=_string(dataset_config, "name"),
        version=_string(dataset_config, "version"),
        loader=loader_name,
        source=str(dataset_root),
    )
    limitations = _top_level_strings(configuration, "limitations")
    resume_checkpoint: Path | None = None

    if scenario == "balanced_rotations":
        if "subset" in configuration:
            raise ValueError(
                "balanced_rotations uses every eligible capture and cannot define "
                "[subset]"
            )
        base_count = _positive_int(roles_config, "base_count")
        incremental_count = _positive_int(roles_config, "incremental_count")
        unknown_count = _positive_int(roles_config, "unknown_count")
        effective_experiment = ExperimentConfig(
            seed=seed,
            base_emitter_count=base_count,
            incremental_emitter_count=incremental_count,
            unknown_emitter_count=unknown_count,
            **experiment_options,
        )
        splits = corpus.split(
            window_length=window_length,
            stride=stride,
            ratios=ratios,
            seed=seed,
            normalization=normalization,
        )
        emitters = {capture.emitter_id for capture in corpus.captures}
        schedule = ExperimentPlan.balanced_rotations(emitters, effective_experiment)
        configured_modes = _validated_evaluation_modes(configuration)
        selected_folds = _selected_fold_numbers(arguments.fold, len(schedule))
        selected_modes = _selected_modes(arguments.mode, configured_modes)
        selected_plans = tuple(schedule[index - 1] for index in selected_folds)
        preparation = {
            "window_length": window_length,
            "stride": stride,
            "ratios": list(ratios),
            "normalization": normalization,
            "capture_selection": "all",
            "capture_count": len(corpus.captures),
            "selected_fold_indices": list(selected_folds),
            "modes": list(selected_modes),
        }
        if arguments.dry_run:
            return _print_balanced_dry_run(
                splits=splits,
                capture_count=len(corpus.captures),
                schedule=schedule,
                selected_folds=selected_folds,
                selected_modes=selected_modes,
                resume_requested=arguments.resume,
                require_distinct_captures=(
                    effective_experiment.require_distinct_enrollment_captures
                ),
            )
        result_options: dict[str, object] = {}
        if arguments.resume:
            resume_checkpoint = _resume_checkpoint_path(artifact_root, run_id)
            result_options["resume_path"] = resume_checkpoint
        result = run_end_to_end(
            splits,
            effective_experiment,
            dataset=dataset,
            run_id=run_id,
            plans=selected_plans,
            fold_indices=selected_folds,
            modes=selected_modes,
            limitations=limitations,
            signal_preparation=preparation,
            **result_options,
        )
    else:
        if arguments.dry_run or arguments.fold or arguments.mode or arguments.resume:
            raise ValueError(
                "--dry-run, --fold, --mode, and --resume require "
                "scenario='balanced_rotations'"
            )
        subset_config = _mapping(configuration, "subset")
        base_emitters = _strings(roles_config, "base")
        incremental_emitters = _strings(roles_config, "incremental")
        unknown_emitters = _strings(roles_config, "unknown")
        all_emitters = base_emitters + incremental_emitters + unknown_emitters
        groups_per_emitter = _positive_int(subset_config, "groups_per_emitter")
        captures_per_group = _positive_int(subset_config, "captures_per_group")
        windows_per_capture = _positive_int(subset_config, "windows_per_capture")
        capped = SignalCorpus(
            _capped_captures(
                corpus,
                emitter_ids=all_emitters,
                groups_per_emitter=groups_per_emitter,
                captures_per_group=captures_per_group,
                samples_per_capture=(
                    window_length + (windows_per_capture - 1) * stride
                ),
            )
        )
        splits = capped.split(
            window_length=window_length,
            stride=stride,
            ratios=ratios,
            seed=seed,
            normalization=normalization,
        )
        effective_experiment = ExperimentConfig(
            seed=seed,
            base_emitter_count=len(base_emitters),
            incremental_emitter_count=len(incremental_emitters),
            unknown_emitter_count=len(unknown_emitters),
            **experiment_options,
        )
        plan = ExperimentPlan(
            seed=seed,
            base_emitters=base_emitters,
            incremental_emitters=incremental_emitters,
            unknown_emitters=unknown_emitters,
        )
        preparation = {
            "window_length": window_length,
            "stride": stride,
            "ratios": list(ratios),
            "normalization": normalization,
            "groups_per_emitter": groups_per_emitter,
            "captures_per_group": captures_per_group,
            "windows_per_capture": windows_per_capture,
        }
        result = run_end_to_end(
            splits,
            effective_experiment,
            dataset=dataset,
            run_id=run_id,
            plan=plan,
            limitations=limitations,
            signal_preparation=preparation,
        )

    run_directory = write_end_to_end_report(
        result,
        artifact_root,
        resume_path=resume_checkpoint,
    )
    print(f"{result.status} {run_directory}")
    return 0 if result.status == "PASS" else 1


def _print_balanced_dry_run(
    *,
    splits: SignalSplits,
    capture_count: int,
    schedule: tuple[ExperimentPlan, ...],
    selected_folds: tuple[int, ...],
    selected_modes: tuple[str, ...],
    resume_requested: bool,
    require_distinct_captures: bool,
) -> int:
    enrollment_capture_ids: list[dict[str, object]] = []
    selected_enrollment_ids: set[str] = set()
    for fold_number in selected_folds:
        plan = schedule[fold_number - 1]
        by_emitter = {
            emitter_id: [
                sample.capture_id
                for sample in plan.support_samples(
                    splits,
                    emitter_id,
                    require_distinct_captures=require_distinct_captures,
                )
            ]
            for emitter_id in plan.incremental_emitters
        }
        selected_enrollment_ids.update(
            capture_id
            for capture_ids in by_emitter.values()
            for capture_id in capture_ids
        )
        enrollment_capture_ids.append(
            {"fold_index": fold_number, "emitters": by_emitter}
        )

    partition_groups_disjoint = _partition_capture_groups_disjoint(splits)
    partition_ranges_disjoint = _partition_source_ranges_disjoint(splits)
    test_capture_ids = set(splits.test.capture_ids)
    roles_disjoint = all(
        len(plan.all_emitters) == len(set(plan.all_emitters)) for plan in schedule
    )
    leakage_checks = {
        "capture_groups_disjoint": partition_groups_disjoint,
        "source_ranges_disjoint": partition_ranges_disjoint,
        "enrollment_test_captures_disjoint": selected_enrollment_ids.isdisjoint(
            test_capture_ids
        ),
        "roles_disjoint": roles_disjoint,
    }
    document = {
        "status": "PASS" if all(leakage_checks.values()) else "FAIL",
        "dry_run": True,
        "capture_count": capture_count,
        "window_counts": {
            "train": len(splits.train),
            "validation": len(splits.validation),
            "test": len(splits.test),
        },
        "selected_folds": list(selected_folds),
        "selected_modes": list(selected_modes),
        "resume_requested": resume_requested,
        "role_schedule": [
            {
                "fold_index": fold_index,
                "base": list(plan.base_emitters),
                "incremental": list(plan.incremental_emitters),
                "unknown": list(plan.unknown_emitters),
            }
            for fold_index, plan in enumerate(schedule, start=1)
        ],
        "enrollment_capture_ids": enrollment_capture_ids,
        "ablation_availability": ablation_availability(),
        "leakage_checks": leakage_checks,
    }
    print(json.dumps(document, sort_keys=True))
    return 0 if document["status"] == "PASS" else 1


def _validated_evaluation_modes(
    configuration: Mapping[str, object],
) -> tuple[str, ...]:
    evaluation = _mapping(configuration, "evaluation")
    configured = _strings(evaluation, "modes")
    if configured != ABLATION_PRESET_NAMES:
        raise ValueError(
            "evaluation.modes must list every currently available ablation once"
        )
    availability = ablation_availability()
    deferred = _strings(evaluation, "deferred_modes")
    expected_deferred = tuple(availability["deferred"])
    if deferred != expected_deferred:
        raise ValueError(
            "evaluation.deferred_modes must list multi_feature, reciprocal_osr, "
            "and full_combined"
        )
    if _string(evaluation, "strongest_current") != availability["strongest_current"]:
        raise ValueError(
            "evaluation.strongest_current must name full_current_phase"
        )
    return configured


def _selected_fold_numbers(
    requested: list[int] | None,
    fold_count: int,
) -> tuple[int, ...]:
    selected = tuple(requested or range(1, fold_count + 1))
    if len(selected) != len(set(selected)):
        raise ValueError("selected folds must be unique")
    invalid = tuple(fold for fold in selected if not 1 <= fold <= fold_count)
    if invalid:
        raise ValueError(
            f"selected fold indices must be between 1 and {fold_count}: {invalid!r}"
        )
    return selected


def _selected_modes(
    requested: list[str] | None,
    configured: tuple[str, ...],
) -> tuple[str, ...]:
    selected = tuple(requested or configured)
    if len(selected) != len(set(selected)):
        raise ValueError("selected modes must be unique")
    unavailable = tuple(mode for mode in selected if mode not in configured)
    if unavailable:
        raise ValueError(f"selected modes are unavailable: {unavailable!r}")
    return selected


def _partition_capture_groups_disjoint(splits: SignalSplits) -> bool:
    owners: dict[tuple[str, ...], str] = {}
    for partition, dataset in (
        ("train", splits.train),
        ("validation", splits.validation),
        ("test", splits.test),
    ):
        for capture in dataset.captures:
            owner = owners.setdefault(capture.split_group_id, partition)
            if owner != partition:
                return False
    return True


def _partition_source_ranges_disjoint(splits: SignalSplits) -> bool:
    by_source: dict[Path, list[tuple[int, int, str]]] = defaultdict(list)
    for partition, dataset in (
        ("train", splits.train),
        ("validation", splits.validation),
        ("test", splits.test),
    ):
        for capture in dataset.captures:
            path, start, stop = capture.source_range
            by_source[path].append((start, stop, partition))
    for ranges in by_source.values():
        ordered = sorted(ranges)
        for left_index, (left_start, left_stop, left_partition) in enumerate(ordered):
            for right_start, right_stop, right_partition in ordered[left_index + 1 :]:
                if right_start >= left_stop:
                    break
                if (
                    left_partition != right_partition
                    and max(left_start, right_start) < min(left_stop, right_stop)
                ):
                    return False
    return True


def _read_config(path: Path) -> dict[str, object]:
    with path.open("rb") as stream:
        configuration = tomllib.load(stream)
    if configuration.get("schema_version") != 1:
        raise ValueError("end-to-end config schema_version must be 1")
    return configuration


def _public_loader(name: str) -> Callable[[str | Path], SignalCorpus]:
    try:
        return _APPROVED_DATASET_LOADERS[name]
    except KeyError:
        approved = ", ".join(sorted(_APPROVED_DATASET_LOADERS))
        raise ValueError(
            f"dataset loader {name!r} is not approved; approved loaders: {approved}"
        ) from None


def _capped_captures(
    corpus: SignalCorpus,
    *,
    emitter_ids: tuple[str, ...],
    groups_per_emitter: int,
    captures_per_group: int,
    samples_per_capture: int,
) -> tuple[CaptureRecord, ...]:
    selected: list[CaptureRecord] = []
    for emitter_id in emitter_ids:
        groups: dict[tuple[str, ...], list[CaptureRecord]] = defaultdict(list)
        for capture in corpus.captures:
            if (
                capture.emitter_id == emitter_id
                and capture.sample_count >= samples_per_capture
            ):
                groups[capture.split_group_id].append(capture)
        eligible_groups = [
            (group_id, sorted(captures, key=lambda capture: capture.capture_id))
            for group_id, captures in sorted(groups.items())
            if len(captures) >= captures_per_group
        ]
        if len(eligible_groups) < groups_per_emitter:
            raise ValueError(
                f"emitter {emitter_id!r} provides {len(eligible_groups)} eligible "
                f"groups; {groups_per_emitter} required"
            )
        for _, captures in eligible_groups[:groups_per_emitter]:
            selected.extend(
                replace(capture, sample_count=samples_per_capture)
                for capture in captures[:captures_per_group]
            )
    return tuple(selected)


def _mapping(configuration: Mapping[str, object], name: str) -> Mapping[str, object]:
    value = configuration.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"config section [{name}] is required")
    return value


def _string(configuration: Mapping[str, object], name: str) -> str:
    value = configuration.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _strings(configuration: Mapping[str, object], name: str) -> tuple[str, ...]:
    value = configuration.get(name)
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item for item in value)
    ):
        raise ValueError(f"{name} must be a non-empty list of strings")
    return tuple(value)


def _top_level_strings(
    configuration: Mapping[str, object],
    name: str,
) -> tuple[str, ...]:
    value = configuration.get(name, [])
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{name} must be a list of strings")
    return tuple(value)


def _integer(configuration: Mapping[str, object], name: str) -> int:
    value = configuration.get(name)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    return value


def _positive_int(configuration: Mapping[str, object], name: str) -> int:
    value = _integer(configuration, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _ratios(configuration: Mapping[str, object]) -> tuple[float, float, float]:
    value = configuration.get("ratios")
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("ratios must contain train, validation, and test values")
    return tuple(float(item) for item in value)  # type: ignore[return-value]


def _default_run_id(configuration: Mapping[str, object]) -> str:
    prefix = configuration.get("run_prefix", "e2e")
    _validate_run_slug(prefix, "run_prefix")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    candidate = f"{prefix}-{timestamp}"
    if len(candidate) > _RUN_SLUG_MAX_LENGTH:
        digest = hashlib.sha256(prefix.encode("ascii")).hexdigest()
        visible_prefix_length = (
            _RUN_SLUG_MAX_LENGTH - len(timestamp) - len(digest) - 2
        )
        candidate = f"{prefix[:visible_prefix_length]}-{digest}-{timestamp}"
    return _validate_run_slug(candidate, "run_id")


def _resume_checkpoint_path(artifact_root: Path, run_id: str) -> Path:
    """Return a checkpoint path that cannot escape the configured artifact root."""

    _validate_run_slug(run_id, "run_id")
    resolved_root = artifact_root.expanduser().resolve()
    checkpoint = resolved_root / f".{run_id}.checkpoint.json"
    if checkpoint.resolve().parent != resolved_root:
        raise ValueError("resume checkpoint must resolve inside artifact_root")
    return checkpoint


if __name__ == "__main__":
    raise SystemExit(main())
