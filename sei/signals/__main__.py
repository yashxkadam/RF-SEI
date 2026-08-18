"""Command-line inspection for GENESYS hovering-UAV signal captures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from . import SignalValidationError, SignalWindow, _decode_window, load_genesys_hovering

_MAX_INSPECTION_SAMPLES = 1_000_000


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sei-signals")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser(
        "inspect",
        help="print metadata and plot I/Q, magnitude, and spectrum",
    )
    inspect.add_argument("capture", type=Path, help="capture .bin, .json, or stem")
    inspect.add_argument("--start", type=int, default=0, help="first complex sample")
    inspect.add_argument(
        "--length",
        type=int,
        default=4096,
        help=f"number of complex samples (maximum {_MAX_INSPECTION_SAMPLES})",
    )
    inspect.add_argument(
        "--normalization",
        choices=("none", "unit_power"),
        default="none",
        help="per-window power normalization",
    )
    inspect.add_argument("--output", type=Path, help="save the plot instead of opening it")
    return parser


def _capture_path(value: Path) -> Path:
    path = value.expanduser()
    if path.suffix == ".json":
        path = path.with_suffix(".bin")
    elif path.suffix == "":
        path = path.with_suffix(".bin")
    elif path.suffix != ".bin":
        raise SignalValidationError(
            f"{value}: capture must be a .bin file, .json file, or extensionless stem"
        )
    return path.resolve()


def _inspect(args: argparse.Namespace) -> int:
    if args.start < 0:
        raise SignalValidationError(f"--start must be non-negative, got {args.start}")
    if args.length <= 0:
        raise SignalValidationError(f"--length must be positive, got {args.length}")
    if args.length > _MAX_INSPECTION_SAMPLES:
        raise SignalValidationError(
            f"--length cannot exceed {_MAX_INSPECTION_SAMPLES}, got {args.length}"
        )
    capture_path = _capture_path(args.capture)
    corpus = load_genesys_hovering(capture_path.parent)
    try:
        capture = next(
            metadata
            for metadata in corpus.captures
            if metadata.capture_path == capture_path
        )
    except StopIteration as error:
        raise SignalValidationError(f"{capture_path}: capture pair was not found") from error

    window = _decode_window(
        capture,
        start=args.start,
        stop=args.start + args.length,
        normalization=args.normalization,
    )

    print(json.dumps(_metadata_document(window), indent=2, sort_keys=True))
    _plot(window, args.output)
    return 0


def _metadata_document(window: SignalWindow) -> dict[str, object]:
    return {
        "capture_id": window.capture_id,
        "capture_path": str(window.capture_path),
        "center_frequency": window.center_frequency,
        "emitter_id": window.emitter_id,
        "label": window.label,
        "metadata": dict(window.metadata),
        "sample_rate": window.sample_rate,
        "split_group_id": list(window.split_group_id),
        "source_range": [
            str(window.source_range[0]),
            window.source_range[1],
            window.source_range[2],
        ],
        "window_range": list(window.window_range),
    }


def _plot(window: SignalWindow, output: Path | None) -> None:
    if output is not None:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    iq = window.iq.numpy()
    complex_iq = iq[0].astype(np.float64) + 1j * iq[1].astype(np.float64)
    sample_axis = np.arange(window.window_start, window.window_stop)
    magnitude = np.abs(complex_iq)
    frequencies_mhz = np.fft.fftshift(
        np.fft.fftfreq(complex_iq.size, d=1.0 / window.sample_rate)
    ) / 1e6
    spectrum = np.fft.fftshift(np.fft.fft(complex_iq))
    spectrum_db = 20.0 * np.log10(np.maximum(np.abs(spectrum), np.finfo(float).tiny))

    figure, axes = plt.subplots(3, 1, figsize=(11, 9), constrained_layout=True)
    axes[0].plot(sample_axis, iq[0], label="I", linewidth=0.9)
    axes[0].plot(sample_axis, iq[1], label="Q", linewidth=0.9)
    axes[0].set(ylabel="Amplitude", title="I/Q waveform")
    axes[0].legend()
    axes[1].plot(sample_axis, magnitude, linewidth=0.9)
    axes[1].set(ylabel="Magnitude", title="Signal magnitude")
    axes[2].plot(frequencies_mhz, spectrum_db, linewidth=0.9)
    axes[2].set(
        xlabel="Baseband frequency (MHz)",
        ylabel="Magnitude (dB)",
        title="FFT spectrum",
    )
    figure.suptitle(
        f"{window.label} · {window.capture_id} · group "
        f"{' / '.join(window.split_group_id)}"
    )
    try:
        if output is None:
            plt.show()
        else:
            destination = output.expanduser().resolve()
            try:
                figure.savefig(destination, dpi=150)
            except (OSError, ValueError) as error:
                raise SignalValidationError(
                    f"{destination}: cannot write inspection plot: {error}"
                ) from error
    finally:
        plt.close(figure)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            return _inspect(args)
    except SignalValidationError as error:
        parser.error(str(error))
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
