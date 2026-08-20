from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from sei.experiments import __main__ as experiments_cli
from sei.experiments import ABLATION_PRESET_NAMES
from sei.experiments.__main__ import main as run_e2e_command


_EMITTERS = (
    "m1001",
    "m1005",
    "m1007",
    "m1008",
    "m1009",
    "m10010",
    "m10011",
)
_DISTANCES = ("6ft", "9ft", "12ft", "15ft")


def test_hovering_uav_configuration_declares_the_complete_current_protocol() -> None:
    path = Path(__file__).resolve().parents[1] / "configs/e2e/hovering-uav.toml"

    with path.open("rb") as stream:
        configuration = tomllib.load(stream)

    assert configuration["scenario"] == "balanced_rotations"
    assert configuration["roles"] == {
        "base_count": 4,
        "incremental_count": 2,
        "unknown_count": 1,
    }
    assert configuration["experiment"]["epochs"] == 200
    assert configuration["experiment"]["patience"] == 12
    assert configuration["experiment"]["batch_size"] == 256
    assert configuration["experiment"]["require_distinct_enrollment_captures"]
    assert tuple(configuration["evaluation"]["modes"]) == ABLATION_PRESET_NAMES
    assert configuration["evaluation"]["deferred_modes"] == [
        "multi_feature",
        "reciprocal_osr",
        "full_combined",
    ]
    assert "subset" not in configuration


def test_cli_rejects_an_unapproved_loader_without_invoking_it(
    tmp_path: Path,
) -> None:
    repository_root = Path(__file__).resolve().parents[1]
    source_config = repository_root / "configs/e2e/hovering-uav.toml"
    test_config = tmp_path / "unapproved-loader.toml"
    test_config.write_text(
        source_config.read_text(encoding="utf-8").replace(
            'loader = "sei.signals:load_genesys_hovering"',
            'loader = "os:remove"',
        ),
        encoding="utf-8",
    )
    sentinel = tmp_path / "must-not-be-removed"
    sentinel.write_text("keep\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"loader 'os:remove' is not approved"):
        run_e2e_command(
            [
                "--config",
                str(test_config),
                "--dataset-root",
                str(sentinel),
                "--dry-run",
            ]
        )

    assert sentinel.read_text(encoding="utf-8") == "keep\n"


def test_balanced_uav_dry_run_uses_all_captures_and_writes_no_artifacts(
    tmp_path: Path,
    capsys,
) -> None:
    dataset_root = tmp_path / "uav"
    _write_balanced_uav_fixture(dataset_root)
    repository_root = Path(__file__).resolve().parents[1]
    source_config = repository_root / "configs/e2e/hovering-uav.toml"
    test_config = tmp_path / "hovering-uav.toml"
    test_config.write_text(
        source_config.read_text(encoding="utf-8").replace(
            "window_length = 2048", "window_length = 2"
        ),
        encoding="utf-8",
    )
    artifact_root = tmp_path / "artifacts" / "evaluation"

    exit_code = run_e2e_command(
        [
            "--config",
            str(test_config),
            "--dataset-root",
            str(dataset_root),
            "--artifact-root",
            str(artifact_root),
            "--run-id",
            "dry-uav",
            "--dry-run",
            "--fold",
            "2",
            "--mode",
            "baseline",
            "--resume",
        ]
    )

    document = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert document["status"] == "PASS"
    assert document["capture_count"] == 112
    assert document["selected_folds"] == [2]
    assert document["selected_modes"] == ["baseline"]
    assert document["resume_requested"] is True
    assert len(document["role_schedule"]) == 7
    assert document["leakage_checks"] == {
        "capture_groups_disjoint": True,
        "source_ranges_disjoint": True,
        "enrollment_test_captures_disjoint": True,
        "roles_disjoint": True,
    }
    enrollment = document["enrollment_capture_ids"][0]["emitters"]
    assert len(enrollment) == 2
    for capture_ids in enrollment.values():
        assert len(capture_ids) == 5
        assert len(set(capture_ids)) == 5
    assert not artifact_root.exists()


def test_balanced_uav_cli_rejects_unsafe_run_id_before_resume_can_write(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "uav"
    _write_balanced_uav_fixture(dataset_root)
    repository_root = Path(__file__).resolve().parents[1]
    source_config = repository_root / "configs/e2e/hovering-uav.toml"
    test_config = tmp_path / "hovering-uav.toml"
    test_config.write_text(
        source_config.read_text(encoding="utf-8").replace(
            "window_length = 2048", "window_length = 2"
        ),
        encoding="utf-8",
    )
    artifact_root = tmp_path / "artifacts" / "evaluation"

    with pytest.raises(ValueError, match="run_id must be a conservative slug"):
        run_e2e_command(
            [
                "--config",
                str(test_config),
                "--dataset-root",
                str(dataset_root),
                "--artifact-root",
                str(artifact_root),
                "--run-id",
                "./escaped",
                "--dry-run",
                "--resume",
            ]
        )

    assert not artifact_root.parent.exists()


def test_resume_checkpoint_must_resolve_inside_artifact_root(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("keep\n", encoding="utf-8")
    (artifact_root / ".safe.checkpoint.json").symlink_to(outside)

    with pytest.raises(ValueError, match="inside artifact_root"):
        experiments_cli._resume_checkpoint_path(artifact_root, "safe")

    assert outside.read_text(encoding="utf-8") == "keep\n"


def test_default_run_id_rejects_unsafe_run_prefix() -> None:
    with pytest.raises(ValueError, match="run_prefix must be a conservative slug"):
        experiments_cli._default_run_id({"run_prefix": "./escaped"})


def test_default_run_id_accepts_a_maximum_length_safe_prefix() -> None:
    run_id = experiments_cli._default_run_id({"run_prefix": "p" * 96})

    assert len(run_id) <= 96
    assert run_id.startswith("p")
    assert run_id.endswith("Z")


@pytest.mark.parametrize(
    "run_id",
    ("ansi-\x1b[31m", "x" * 97, "-leading", "trailing-", "contains space"),
)
def test_cli_rejects_non_slug_run_id_before_loading_dataset(
    tmp_path: Path,
    run_id: str,
) -> None:
    config = Path(__file__).resolve().parents[1] / "configs/e2e/hovering-uav.toml"

    with pytest.raises(ValueError, match="run_id must be a conservative slug"):
        run_e2e_command(
            [
                "--config",
                str(config),
                "--dataset-root",
                str(tmp_path / "missing-dataset"),
                f"--run-id={run_id}",
                "--dry-run",
            ]
        )


@pytest.mark.parametrize("prefix", ("ansi-\x1b[31m", "x" * 97, "-leading"))
def test_default_run_id_rejects_non_slug_prefix(prefix: str) -> None:
    with pytest.raises(ValueError, match="run_prefix must be a conservative slug"):
        experiments_cli._default_run_id({"run_prefix": prefix})


def _write_balanced_uav_fixture(root: Path) -> None:
    root.mkdir()
    transmission = 0
    for uav_index, emitter_id in enumerate(_EMITTERS, start=1):
        for burst in range(1, 5):
            for distance in _DISTANCES:
                transmission += 1
                stem = f"uav{uav_index}_{distance}_burst{burst}_{transmission}"
                (root / f"{stem}.bin").write_bytes(b"\0" * 8)
                metadata = {
                    "captures": {
                        "core:center_frequency": 2_406_500_000,
                        "core:sample_start": 0,
                        "core:transmission_number": transmission,
                    },
                    "global": {
                        "core:version": "0.0.1",
                        "core:sample_rate": 10_000_000,
                        "core:total_transmissions": 112,
                        "core:description": "CLI dry-run fixture",
                        "core:record_date": "March 11, 2020",
                        "core:datatype": "cf16_le",
                    },
                    "annotations": {
                        "transmitter": {
                            "core:device_id_genesys_lab": emitter_id,
                            "core:antenna": "M100 proprietary",
                            "core:UAV": f"uav{uav_index}",
                            "core:make_and_model": "DJI M100",
                        },
                        "core:sample_start": 0,
                        "core:distance": distance,
                        "core:sample_count": 2,
                        "core:protocol": "Lightbridge",
                        "receiver": {
                            "core:radio": "Ettus USRP X310",
                            "core:antenna_model": "3181 Broadband Mini-Bicon",
                            "core:antenna_make": "ETS-Lindgren",
                            "core:daughter_board": "UBX 160 USRP",
                        },
                        "core:environment": "RF anechoic chamber",
                    },
                }
                (root / f"{stem}.json").write_text(
                    json.dumps(metadata), encoding="utf-8"
                )
