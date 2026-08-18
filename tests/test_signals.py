from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from sei.signals import (
    CaptureRecord,
    IQEncoding,
    SignalCorpus,
    SignalValidationError,
    WindowDataset,
    load_genesys_hovering,
)


def _write_capture(
    root: Path,
    *,
    uav: str = "uav3",
    emitter_id: str = "m1007",
    distance: str = "12ft",
    burst: int = 2,
    transmission: int = 14,
    iq: tuple[tuple[float, float], ...] = ((1.0, -1.0), (2.0, -2.0)),
) -> Path:
    stem = f"{uav}_{distance}_burst{burst}_{transmission}"
    binary_path = root / f"{stem}.bin"
    binary_path.write_bytes(struct.pack(f"<{len(iq) * 2}e", *(v for pair in iq for v in pair)))
    metadata = {
        "captures": {
            "core:center_frequency": 2_406_500_000,
            "core:sample_start": 0,
            "core:transmission_number": transmission,
        },
        "global": {
            "core:version": "0.0.1",
            "core:sample_rate": 10_000_000,
            "core:total_transmissions": 13_893,
            "core:description": "test capture",
            "core:record_date": "March 11, 2020",
            "core:datatype": "cf16_le",
        },
        "annotations": {
            "transmitter": {
                "core:device_id_genesys_lab": emitter_id,
                "core:antenna": "M100 proprietary",
                "core:UAV": uav,
                "core:make_and_model": "DJI M100",
            },
            "core:sample_start": 0,
            "core:distance": distance,
            "core:sample_count": len(iq),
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
    (root / f"{stem}.json").write_text(json.dumps(metadata), encoding="utf-8")
    return binary_path


def test_corpus_indexes_a_capture_and_preserves_metadata(tmp_path: Path) -> None:
    capture_path = _write_capture(tmp_path)

    corpus = load_genesys_hovering(tmp_path)

    assert len(corpus) == 1
    capture = corpus.captures[0]
    assert capture.capture_path == capture_path.resolve()
    assert capture.emitter_id == "m1007"
    assert capture.split_group_id == ("uav3", "12ft", "burst2")
    assert capture.sample_count == 2
    assert capture.sample_rate == 10_000_000
    assert capture.center_frequency == 2_406_500_000
    assert capture.metadata["uav"] == "uav3"
    assert capture.metadata["distance"] == "12ft"
    assert capture.metadata["burst"] == 2
    assert capture.metadata["transmission_number"] == 14
    assert capture.metadata["protocol"] == "Lightbridge"
    assert capture.metadata["receiver"] == {
        "radio": "Ettus USRP X310",
        "antenna_model": "3181 Broadband Mini-Bicon",
        "antenna_make": "ETS-Lindgren",
        "daughter_board": "UBX 160 USRP",
    }


def test_window_decodes_interleaved_little_endian_float16_as_i_then_q(tmp_path: Path) -> None:
    _write_capture(
        tmp_path,
        iq=((1.5, -2.0), (3.25, 4.5), (-5.0, 6.75)),
    )
    corpus = load_genesys_hovering(tmp_path)

    window = corpus.split(
        window_length=3,
        stride=3,
        ratios=(1.0, 0.0, 0.0),
        normalization="none",
    ).train[0]

    assert isinstance(window.iq, torch.Tensor)
    assert window.iq.dtype is torch.float32
    assert window.iq.shape == (2, 3)
    assert torch.equal(
        window.iq,
        torch.tensor([[1.5, 3.25, -5.0], [-2.0, 4.5, 6.75]], dtype=torch.float32),
    )
    assert window.emitter_id == "m1007"


def test_corpus_rejects_a_binary_whose_size_does_not_match_sample_count(
    tmp_path: Path,
) -> None:
    capture_path = _write_capture(tmp_path)
    with capture_path.open("ab") as binary:
        binary.write(b"\x00\x00")

    with pytest.raises(SignalValidationError) as error:
        load_genesys_hovering(tmp_path)

    message = str(error.value)
    assert capture_path.name in message
    assert "expected 8 bytes" in message
    assert "got 10 bytes" in message


def test_corpus_rejects_an_unpaired_capture_file(tmp_path: Path) -> None:
    orphan = tmp_path / "uav1_6ft_burst1_1.bin"
    orphan.write_bytes(b"\x00\x00\x00\x00")

    with pytest.raises(SignalValidationError) as error:
        load_genesys_hovering(tmp_path)

    assert str(error.value) == f"{orphan.resolve()}: missing matching .json metadata file"


def test_window_length_stride_shapes_and_half_open_ranges(tmp_path: Path) -> None:
    _write_capture(
        tmp_path,
        iq=tuple((float(index), -float(index)) for index in range(10)),
    )

    train = load_genesys_hovering(tmp_path).split(
        window_length=4,
        stride=3,
        ratios=(1.0, 0.0, 0.0),
        normalization="none",
    ).train

    assert len(train) == 3
    windows = [train[index] for index in range(len(train))]
    assert [window.iq.shape for window in windows] == [(2, 4), (2, 4), (2, 4)]
    assert [window.window_range for window in windows] == [(0, 4), (3, 7), (6, 10)]
    assert windows[-1].iq.tolist() == [
        [6.0, 7.0, 8.0, 9.0],
        [-6.0, -7.0, -8.0, -9.0],
    ]


def test_unit_power_normalization_scales_each_window_and_keeps_zero_finite(
    tmp_path: Path,
) -> None:
    _write_capture(tmp_path, transmission=14, iq=((3.0, 4.0), (0.0, 0.0)))
    _write_capture(tmp_path, transmission=15, iq=((0.0, 0.0), (0.0, 0.0)))

    train = load_genesys_hovering(tmp_path).split(
        window_length=2,
        ratios=(1.0, 0.0, 0.0),
        normalization="unit_power",
    ).train
    signal, silence = train[0], train[1]

    power = signal.iq.square().sum(dim=0).mean()
    torch.testing.assert_close(power, torch.tensor(1.0))
    assert torch.isfinite(signal.iq).all()
    assert torch.equal(silence.iq, torch.zeros((2, 2), dtype=torch.float32))


def test_burst_grouped_splits_are_deterministic_for_a_seed(tmp_path: Path) -> None:
    for distance in ("6ft", "9ft", "12ft"):
        for burst in range(1, 5):
            _write_capture(
                tmp_path,
                uav="uav1",
                emitter_id="m1001",
                distance=distance,
                burst=burst,
                transmission=1,
            )
    corpus = load_genesys_hovering(tmp_path)

    first = corpus.split(
        window_length=2,
        ratios=(0.5, 0.25, 0.25),
        seed=37,
        normalization="none",
    )
    second = corpus.split(
        window_length=2,
        ratios=(0.5, 0.25, 0.25),
        seed=37,
        normalization="none",
    )

    first_membership = tuple(
        tuple(path.name for path in dataset.capture_paths)
        for dataset in (first.train, first.validation, first.test)
    )
    second_membership = tuple(
        tuple(path.name for path in dataset.capture_paths)
        for dataset in (second.train, second.validation, second.test)
    )
    assert first_membership == second_membership
    assert tuple(map(len, first_membership)) == (6, 3, 3)


def test_splits_share_no_captures_bursts_or_source_ranges(tmp_path: Path) -> None:
    for distance in ("6ft", "9ft", "12ft"):
        for burst in range(1, 5):
            for transmission in (1, 2):
                _write_capture(
                    tmp_path,
                    uav="uav1",
                    emitter_id="m1001",
                    distance=distance,
                    burst=burst,
                    transmission=transmission,
                    iq=tuple((float(index), float(-index)) for index in range(6)),
                )
    splits = load_genesys_hovering(tmp_path).split(
        window_length=4,
        stride=2,
        ratios=(0.5, 0.25, 0.25),
        seed=11,
        normalization="none",
    )
    datasets = (splits.train, splits.validation, splits.test)

    capture_sets = [set(dataset.capture_ids) for dataset in datasets]
    burst_sets = [set(dataset.split_group_ids) for dataset in datasets]
    source_sets = [
        {window.source_range for window in dataset}
        for dataset in datasets
    ]

    for collections in (capture_sets, burst_sets, source_sets):
        assert collections[0].isdisjoint(collections[1])
        assert collections[0].isdisjoint(collections[2])
        assert collections[1].isdisjoint(collections[2])


def test_capture_membership_is_independent_of_window_configuration(tmp_path: Path) -> None:
    for distance in ("6ft", "9ft", "12ft"):
        for burst in range(1, 5):
            _write_capture(
                tmp_path,
                uav="uav1",
                emitter_id="m1001",
                distance=distance,
                burst=burst,
                transmission=1,
                iq=tuple((float(index), float(index)) for index in range(12)),
            )
    corpus = load_genesys_hovering(tmp_path)

    short = corpus.split(
        window_length=2,
        stride=1,
        ratios=(0.5, 0.25, 0.25),
        seed=91,
        normalization="none",
    )
    long = corpus.split(
        window_length=8,
        stride=8,
        ratios=(0.5, 0.25, 0.25),
        seed=91,
        normalization="unit_power",
    )

    assert tuple(
        dataset.capture_paths for dataset in (short.train, short.validation, short.test)
    ) == tuple(dataset.capture_paths for dataset in (long.train, long.validation, long.test))


def test_corpus_rejects_filename_metadata_identity_mismatches(tmp_path: Path) -> None:
    capture_path = _write_capture(tmp_path, uav="uav3", emitter_id="m1007")
    metadata_path = capture_path.with_suffix(".json")
    document = json.loads(metadata_path.read_text(encoding="utf-8"))
    document["annotations"]["transmitter"]["core:UAV"] = "uav4"
    metadata_path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(SignalValidationError) as error:
        load_genesys_hovering(tmp_path)

    message = str(error.value)
    assert metadata_path.name in message
    assert "filename UAV 'uav3' does not match metadata UAV 'uav4'" in message


def test_corpus_rejects_metadata_with_the_wrong_iq_datatype(tmp_path: Path) -> None:
    capture_path = _write_capture(tmp_path)
    metadata_path = capture_path.with_suffix(".json")
    document = json.loads(metadata_path.read_text(encoding="utf-8"))
    document["global"]["core:datatype"] = "cf32_le"
    metadata_path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(SignalValidationError) as error:
        load_genesys_hovering(tmp_path)

    assert str(error.value) == (
        f"{metadata_path.resolve()}: global.core:datatype must be 'cf16_le', got 'cf32_le'"
    )


def test_corpus_reports_missing_required_metadata_fields(tmp_path: Path) -> None:
    capture_path = _write_capture(tmp_path)
    metadata_path = capture_path.with_suffix(".json")
    document = json.loads(metadata_path.read_text(encoding="utf-8"))
    del document["annotations"]["transmitter"]["core:device_id_genesys_lab"]
    metadata_path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(SignalValidationError) as error:
        load_genesys_hovering(tmp_path)

    assert str(error.value) == (
        f"{metadata_path.resolve()}: missing required metadata field "
        "'core:device_id_genesys_lab'"
    )


def test_inspection_command_prints_metadata_and_writes_signal_plot(tmp_path: Path) -> None:
    capture_path = _write_capture(
        tmp_path,
        iq=((1.0, -1.0), (2.0, -2.0), (3.0, -3.0), (4.0, -4.0)),
    )
    output_path = tmp_path / "inspection.png"
    environment = os.environ.copy()
    environment["MPLCONFIGDIR"] = str(tmp_path / "matplotlib")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "sei.signals",
            "inspect",
            str(capture_path),
            "--start",
            "1",
            "--length",
            "2",
            "--normalization",
            "none",
            "--output",
            str(output_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert result.returncode == 0, result.stderr
    metadata = json.loads(result.stdout)
    assert metadata["capture_path"] == str(capture_path.resolve())
    assert metadata["emitter_id"] == "m1007"
    assert metadata["label"] == "m1007"
    assert metadata["window_range"] == [1, 3]
    assert output_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_corpus_rejects_invalid_typed_metadata_values(tmp_path: Path) -> None:
    capture_path = _write_capture(tmp_path)
    metadata_path = capture_path.with_suffix(".json")
    document = json.loads(metadata_path.read_text(encoding="utf-8"))
    document["global"]["core:sample_rate"] = 0
    metadata_path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(SignalValidationError) as error:
        load_genesys_hovering(tmp_path)

    assert str(error.value) == (
        f"{metadata_path.resolve()}: global.core:sample_rate must be a positive integer, got 0"
    )


def test_corpus_rejects_a_directory_without_capture_pairs(tmp_path: Path) -> None:
    with pytest.raises(SignalValidationError) as error:
        load_genesys_hovering(tmp_path)

    assert str(error.value) == f"{tmp_path.resolve()}: no paired .json/.bin captures found"


def test_project_installs_the_inspection_command() -> None:
    command = Path(sys.executable).with_name("sei-signals")

    assert command.is_file()
    result = subprocess.run(
        [str(command), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "inspect" in result.stdout


def test_corpus_rejects_inconsistent_uav_to_physical_emitter_mapping(
    tmp_path: Path,
) -> None:
    first_path = _write_capture(
        tmp_path,
        uav="uav1",
        emitter_id="m1001",
        transmission=1,
    )
    second_path = _write_capture(
        tmp_path,
        uav="uav1",
        emitter_id="m1002",
        transmission=2,
    )

    with pytest.raises(SignalValidationError) as error:
        load_genesys_hovering(tmp_path)

    assert str(error.value) == (
        f"{second_path.resolve()}: UAV 'uav1' maps to emitter 'm1002', but "
        f"{first_path.resolve()} maps it to emitter 'm1001'"
    )


def test_generic_corpus_decodes_a_manifest_described_float32_raw_iq_file(
    tmp_path: Path,
) -> None:
    capture_path = tmp_path / "device-a-session-1.raw"
    capture_path.write_bytes(
        struct.pack("<8f", 99.0, 99.0, 1.25, -2.5, 3.75, 4.5, -5.25, 6.0)
    )
    record = CaptureRecord(
        capture_id="device-a/session-1/capture-1",
        capture_path=capture_path,
        emitter_id="device-a",
        split_group_id=("device-a", "session-1"),
        sample_count=3,
        sample_rate=2_000_000,
        center_frequency=None,
        encoding=IQEncoding(component_dtype="<f4", component_order="IQ"),
        source_sample_start=1,
        metadata={"format": "raw-iq", "receiver": {"radio": "test-radio"}},
    )

    window = SignalCorpus([record]).split(
        window_length=3,
        ratios=(1.0, 0.0, 0.0),
        normalization="none",
    ).train[0]

    assert window.capture_id == "device-a/session-1/capture-1"
    assert window.label == "device-a"
    assert window.metadata["format"] == "raw-iq"
    assert window.source_range == (capture_path.resolve(), 1, 4)
    assert torch.equal(
        window.iq,
        torch.tensor(
            [[1.25, 3.75, -5.25], [-2.5, 4.5, 6.0]], dtype=torch.float32
        ),
    )


def test_grouped_split_ratios_balance_uneven_source_lengths(tmp_path: Path) -> None:
    weights = (1000, 900, 800, 700, 10, 10, 10, 10)
    capture_path = tmp_path / "uneven-groups.raw"
    capture_path.write_bytes(bytes(sum(weights) * 4))
    encoding = IQEncoding(component_dtype="<f2")
    records: list[CaptureRecord] = []
    source_start = 0
    for index, sample_count in enumerate(weights):
        records.append(
            CaptureRecord(
                capture_id=f"capture-{index}",
                capture_path=capture_path,
                emitter_id="device-a",
                split_group_id=("device-a", f"session-{index}"),
                sample_count=sample_count,
                sample_rate=1_000_000,
                center_frequency=None,
                encoding=encoding,
                source_sample_start=source_start,
            )
        )
        source_start += sample_count

    splits = SignalCorpus(records).split(
        window_length=1,
        ratios=(0.5, 0.25, 0.25),
        seed=1,
        normalization="none",
    )

    total = sum(weights)
    loads = [
        sum(capture.sample_count for capture in dataset.captures)
        for dataset in (splits.train, splits.validation, splits.test)
    ]
    targets = (total * 0.5, total * 0.25, total * 0.25)
    assert all(abs(load - target) / target <= 0.20 for load, target in zip(loads, targets))


def test_grouped_split_refines_an_avoidable_greedy_ratio_miss(tmp_path: Path) -> None:
    weights = (29, 53, 92, 79, 48, 19)
    capture_path = tmp_path / "exact-groups.raw"
    capture_path.write_bytes(bytes(sum(weights) * 4))
    records: list[CaptureRecord] = []
    source_start = 0
    for index, sample_count in enumerate(weights):
        records.append(
            CaptureRecord(
                capture_id=f"capture-{index}",
                capture_path=capture_path,
                emitter_id="device-a",
                split_group_id=("device-a", f"session-{index}"),
                sample_count=sample_count,
                sample_rate=1_000_000,
                center_frequency=None,
                encoding=IQEncoding("<f2"),
                source_sample_start=source_start,
            )
        )
        source_start += sample_count

    splits = SignalCorpus(records).split(
        window_length=1,
        ratios=(0.7, 0.15, 0.15),
        seed=0,
        normalization="none",
    )

    assert tuple(
        sum(capture.sample_count for capture in dataset.captures)
        for dataset in (splits.train, splits.validation, splits.test)
    ) == (224, 48, 48)


def test_corpus_rejects_overlapping_source_ranges_in_different_split_groups(
    tmp_path: Path,
) -> None:
    capture_path = tmp_path / "shared.raw"
    capture_path.write_bytes(bytes(4 * 4))
    encoding = IQEncoding(component_dtype="<f2")
    common = {
        "capture_path": capture_path,
        "emitter_id": "device-a",
        "sample_rate": 1_000_000,
        "center_frequency": None,
        "encoding": encoding,
    }
    first = CaptureRecord(
        capture_id="first",
        split_group_id=("session-1",),
        sample_count=3,
        source_sample_start=0,
        **common,
    )
    second = CaptureRecord(
        capture_id="second",
        split_group_id=("session-2",),
        sample_count=2,
        source_sample_start=2,
        **common,
    )

    with pytest.raises(SignalValidationError) as error:
        SignalCorpus([first, second])

    assert "overlap but use different split groups" in str(error.value)


def test_generic_encoding_supports_qi_integer_components_and_scaling(
    tmp_path: Path,
) -> None:
    capture_path = tmp_path / "qi-int16.raw"
    capture_path.write_bytes(struct.pack("<2h", 2, 4))  # Q, then I
    record = CaptureRecord(
        capture_id="qi-capture",
        capture_path=capture_path,
        emitter_id="device-a",
        split_group_id=("session-1",),
        sample_count=1,
        sample_rate=1_000_000,
        center_frequency=None,
        encoding=IQEncoding(
            component_dtype="<i2", component_order="QI", scale=0.5
        ),
    )

    window = SignalCorpus([record]).split(
        window_length=1,
        ratios=(1.0, 0.0, 0.0),
        normalization="none",
    ).train[0]

    assert torch.equal(window.iq, torch.tensor([[2.0], [1.0]], dtype=torch.float32))


def test_lazy_window_index_skips_short_captures_at_capture_boundaries(
    tmp_path: Path,
) -> None:
    _write_capture(tmp_path, transmission=14, iq=((1.0, 1.0), (2.0, 2.0)))
    _write_capture(
        tmp_path,
        transmission=15,
        iq=((3.0, 3.0), (4.0, 4.0), (5.0, 5.0), (6.0, 6.0)),
    )
    _write_capture(
        tmp_path,
        transmission=16,
        iq=((7.0, 7.0), (8.0, 8.0), (9.0, 9.0), (10.0, 10.0), (11.0, 11.0)),
    )

    train = load_genesys_hovering(tmp_path).split(
        window_length=4,
        stride=2,
        ratios=(1.0, 0.0, 0.0),
        normalization="none",
    ).train

    assert len(train) == 2
    assert train[0].metadata["transmission_number"] == 15
    assert train[1].metadata["transmission_number"] == 16
    assert train[-1].capture_id == train[1].capture_id


@pytest.mark.parametrize("amplitude", [2.0e20, 1.0e-30])
def test_unit_power_normalization_is_stable_for_extreme_float32_values(
    tmp_path: Path,
    amplitude: float,
) -> None:
    capture_path = tmp_path / "extreme.raw"
    capture_path.write_bytes(
        struct.pack("<4f", amplitude, -amplitude, -amplitude, amplitude)
    )
    record = CaptureRecord(
        capture_id="extreme",
        capture_path=capture_path,
        emitter_id="device-a",
        split_group_id=("session-1",),
        sample_count=2,
        sample_rate=1_000_000,
        center_frequency=None,
        encoding=IQEncoding("<f4"),
    )

    window = SignalCorpus([record]).split(
        window_length=2,
        ratios=(1.0, 0.0, 0.0),
        normalization="unit_power",
    ).train[0]

    assert torch.isfinite(window.iq).all()
    assert torch.count_nonzero(window.iq) == 4
    power = window.iq.to(torch.float64).square().sum(dim=0).mean()
    torch.testing.assert_close(power, torch.tensor(1.0, dtype=torch.float64))


def test_corpus_treats_hard_linked_paths_as_one_payload(tmp_path: Path) -> None:
    first_path = tmp_path / "first.raw"
    second_path = tmp_path / "alias.raw"
    first_path.write_bytes(bytes(16))
    try:
        os.link(first_path, second_path)
    except OSError as error:
        pytest.skip(f"hard links are unavailable: {error}")

    common = {
        "emitter_id": "device-a",
        "sample_count": 4,
        "sample_rate": 1_000_000,
        "center_frequency": None,
        "encoding": IQEncoding("<f2"),
    }
    records = [
        CaptureRecord(
            capture_id="first",
            capture_path=first_path,
            split_group_id=("session-1",),
            **common,
        ),
        CaptureRecord(
            capture_id="alias",
            capture_path=second_path,
            split_group_id=("session-2",),
            **common,
        ),
    ]

    with pytest.raises(SignalValidationError, match="overlap.*different split groups"):
        SignalCorpus(records)


@pytest.mark.parametrize(
    ("window_length", "stride"),
    [(0, 1), (-1, 1), (True, 1), (1, 0), (1, -1), (1, True)],
)
def test_window_dataset_validates_direct_construction(
    tmp_path: Path,
    window_length: int,
    stride: int,
) -> None:
    capture_path = tmp_path / "capture.raw"
    capture_path.write_bytes(bytes(4))
    record = CaptureRecord(
        capture_id="capture",
        capture_path=capture_path,
        emitter_id="device-a",
        split_group_id=("session-1",),
        sample_count=1,
        sample_rate=1_000_000,
        center_frequency=None,
        encoding=IQEncoding("<f2"),
    )

    with pytest.raises(SignalValidationError):
        WindowDataset(
            [record],
            window_length=window_length,
            stride=stride,
            normalization="none",
        )


def test_window_dataset_copies_capture_membership(tmp_path: Path) -> None:
    capture_path = tmp_path / "capture.raw"
    capture_path.write_bytes(bytes(4))
    record = CaptureRecord(
        capture_id="capture",
        capture_path=capture_path,
        emitter_id="device-a",
        split_group_id=("session-1",),
        sample_count=1,
        sample_rate=1_000_000,
        center_frequency=None,
        encoding=IQEncoding("<f2"),
    )
    captures = [record]

    dataset = WindowDataset(
        captures,
        window_length=1,
        stride=1,
        normalization="none",
    )
    captures.clear()

    assert dataset.captures == (record,)
    assert len(dataset) == 1
    assert dataset[0].capture_id == "capture"


def test_split_rejects_an_emitter_without_usable_windows(tmp_path: Path) -> None:
    capture_path = tmp_path / "shared.raw"
    capture_path.write_bytes(bytes(12))
    records = [
        CaptureRecord(
            capture_id="short",
            capture_path=capture_path,
            emitter_id="device-a",
            split_group_id=("device-a", "session-1"),
            sample_count=1,
            sample_rate=1_000_000,
            center_frequency=None,
            encoding=IQEncoding("<f2"),
            source_sample_start=0,
        ),
        CaptureRecord(
            capture_id="usable",
            capture_path=capture_path,
            emitter_id="device-b",
            split_group_id=("device-b", "session-1"),
            sample_count=2,
            sample_rate=1_000_000,
            center_frequency=None,
            encoding=IQEncoding("<f2"),
            source_sample_start=1,
        ),
    ]

    with pytest.raises(SignalValidationError) as error:
        SignalCorpus(records).split(
            window_length=2,
            ratios=(1.0, 0.0, 0.0),
            normalization="none",
        )

    assert "emitter 'device-a'" in str(error.value)
    assert "usable" in str(error.value)


def test_split_reserves_usable_groups_for_every_requested_split(tmp_path: Path) -> None:
    weights = (181, 40, 122, 58, 24, 170)
    capture_path = tmp_path / "mixed-length-groups.raw"
    capture_path.write_bytes(bytes(sum(weights) * 4))
    records: list[CaptureRecord] = []
    source_start = 0
    for index, sample_count in enumerate(weights):
        records.append(
            CaptureRecord(
                capture_id=f"capture-{index}",
                capture_path=capture_path,
                emitter_id="device-a",
                split_group_id=("device-a", f"session-{index}"),
                sample_count=sample_count,
                sample_rate=1_000_000,
                center_frequency=None,
                encoding=IQEncoding("<f2"),
                source_sample_start=source_start,
            )
        )
        source_start += sample_count

    splits = SignalCorpus(records).split(
        window_length=100,
        ratios=(0.7, 0.15, 0.15),
        seed=0,
        normalization="none",
    )

    for dataset in (splits.train, splits.validation, splits.test):
        assert any(capture.sample_count >= 100 for capture in dataset.captures)
        assert len(dataset) > 0


@pytest.mark.parametrize("num_workers", [0, 2])
def test_signal_windows_have_a_supported_pytorch_collator(
    tmp_path: Path,
    num_workers: int,
) -> None:
    from sei.signals import SignalBatch, collate_signal_windows

    _write_capture(
        tmp_path,
        iq=((1.0, -1.0), (2.0, -2.0), (3.0, -3.0), (4.0, -4.0)),
    )
    dataset = load_genesys_hovering(tmp_path).split(
        window_length=2,
        stride=2,
        ratios=(1.0, 0.0, 0.0),
        normalization="none",
    ).train

    batch = next(
        iter(
            torch.utils.data.DataLoader(
                dataset,
                batch_size=2,
                collate_fn=collate_signal_windows,
                num_workers=num_workers,
            )
        )
    )

    assert isinstance(batch, SignalBatch)
    assert batch.iq.shape == (2, 2, 2)
    assert batch.emitter_ids == ("m1007", "m1007")
    assert batch.capture_ids == (
        "uav3_12ft_burst2_14",
        "uav3_12ft_burst2_14",
    )
    assert batch.window_ranges == ((0, 2), (2, 4))


@pytest.mark.parametrize(
    "invalid_document",
    [
        pytest.param(b"\xff", id="invalid-utf8"),
        pytest.param(
            b'{"captures":{"core:center_frequency":' + b"1" * 5000 + b"}}",
            id="oversized-integer",
        ),
        pytest.param(
            b'{"nested":' * 10_000 + b"0" + b"}" * 10_000,
            id="deeply-nested",
        ),
    ],
)
def test_genesys_loader_wraps_all_invalid_json_values(
    tmp_path: Path,
    invalid_document: bytes,
) -> None:
    capture_path = _write_capture(tmp_path)
    metadata_path = capture_path.with_suffix(".json")
    metadata_path.write_bytes(invalid_document)

    with pytest.raises(SignalValidationError) as error:
        load_genesys_hovering(tmp_path)

    assert str(metadata_path.resolve()) in str(error.value)


def test_inspection_rejects_invalid_ranges_before_indexing(tmp_path: Path) -> None:
    missing_capture = tmp_path / "missing" / "capture.bin"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "sei.signals",
            "inspect",
            str(missing_capture),
            "--start",
            "-1",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "--start must be non-negative" in result.stderr
    assert "dataset directory does not exist" not in result.stderr

    oversized = subprocess.run(
        [
            sys.executable,
            "-m",
            "sei.signals",
            "inspect",
            str(missing_capture),
            "--length",
            "1000001",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert oversized.returncode == 2
    assert "--length cannot exceed 1000000" in oversized.stderr
    assert "dataset directory does not exist" not in oversized.stderr


def test_unsigned_iq_encoding_supports_zero_point_conversion(tmp_path: Path) -> None:
    capture_path = tmp_path / "unsigned.raw"
    capture_path.write_bytes(bytes((0, 255)))
    record = CaptureRecord(
        capture_id="unsigned",
        capture_path=capture_path,
        emitter_id="device-a",
        split_group_id=("session-1",),
        sample_count=1,
        sample_rate=1_000_000,
        center_frequency=None,
        encoding=IQEncoding("u1", zero_point=127.5, scale=1.0 / 127.5),
    )

    window = SignalCorpus([record]).split(
        window_length=1,
        ratios=(1.0, 0.0, 0.0),
        normalization="none",
    ).train[0]

    torch.testing.assert_close(window.iq, torch.tensor([[-1.0], [1.0]]))


def test_affine_conversion_happens_before_float32_narrowing(tmp_path: Path) -> None:
    unsigned_path = tmp_path / "centered-u32.raw"
    unsigned_path.write_bytes(struct.pack("<2I", 2**31, 2**31 + 1))
    unsigned_record = CaptureRecord(
        capture_id="centered-u32",
        capture_path=unsigned_path,
        emitter_id="device-a",
        split_group_id=("session-1",),
        sample_count=1,
        sample_rate=1_000_000,
        center_frequency=None,
        encoding=IQEncoding("<u4", zero_point=2**31),
    )
    float_path = tmp_path / "scaled-float64.raw"
    float_path.write_bytes(struct.pack("<2d", 1.0e300, -1.0e300))
    float_record = CaptureRecord(
        capture_id="scaled-float64",
        capture_path=float_path,
        emitter_id="device-a",
        split_group_id=("session-2",),
        sample_count=1,
        sample_rate=1_000_000,
        center_frequency=None,
        encoding=IQEncoding("<f8", scale=1.0e-300),
    )

    unsigned_window = SignalCorpus([unsigned_record]).split(
        window_length=1,
        ratios=(1.0, 0.0, 0.0),
        normalization="none",
    ).train[0]
    float_window = SignalCorpus([float_record]).split(
        window_length=1,
        ratios=(1.0, 0.0, 0.0),
        normalization="none",
    ).train[0]

    assert torch.equal(unsigned_window.iq, torch.tensor([[0.0], [1.0]]))
    assert torch.equal(float_window.iq, torch.tensor([[1.0], [-1.0]]))
