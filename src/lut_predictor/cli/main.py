"""CLI entry point for reference analysis and LUT operations."""

from __future__ import annotations

import argparse
import json


def _read_image(path: str):
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError(
            "image commands require Pillow; install lut-predictor[dev] or Pillow"
        ) from error
    import numpy as np

    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def _write_image(path: str, image) -> None:
    import numpy as np
    from PIL import Image

    Image.fromarray(
        np.round(np.clip(image, 0, 1) * 255).astype(np.uint8), mode="RGB"
    ).save(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="lut-predictor")
    commands = parser.add_subparsers(dest="command", required=True)

    analyze = commands.add_parser("analyze-reference", help="Print reference stats as JSON")
    analyze.add_argument("reference")

    build = commands.add_parser("build-lut", help="Build a .cube LUT from a reference image")
    build.add_argument("reference")
    build.add_argument("--size", type=int, choices=(17, 33, 65), default=33)
    build.add_argument("--strength", type=float, default=1.0)
    build.add_argument("--output", required=True)

    apply = commands.add_parser("apply-lut", help="Apply a .cube LUT to an image")
    apply.add_argument("input")
    apply.add_argument("lut")
    apply.add_argument("--output", required=True)

    train = commands.add_parser(
        "train",
        help="Research neural training smoke (synthetic data; not production weights)",
    )
    train.add_argument("--epochs", type=int, default=2)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--device", default="cpu")
    train.add_argument("--output-dir", default="runs/neural_research")

    args = parser.parse_args(argv)

    if args.command == "train":
        from ..neural_train import TrainConfig
        from ..neural_train import train as run_train

        summary = run_train(
            TrainConfig(
                epochs=args.epochs,
                batch_size=args.batch_size,
                device=args.device,
                output_dir=args.output_dir,
            )
        )
        print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
        return 0

    from ..lut import LUT3D, apply_lut
    from ..reference import analyze_reference, build_lut

    if args.command == "analyze-reference":
        stats = analyze_reference(_read_image(args.reference))
        print(json.dumps(stats.__dict__, indent=2, default=str))
    elif args.command == "build-lut":
        stats = analyze_reference(_read_image(args.reference))
        build_lut(stats, args.size, args.strength).to_cube(args.output)
    elif args.command == "apply-lut":
        _write_image(
            args.output,
            apply_lut(_read_image(args.input), LUT3D.from_cube(args.lut)),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
