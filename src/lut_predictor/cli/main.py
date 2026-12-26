"""CLI entry point for reference analysis and LUT operations."""
import argparse
import json


def _read_image(path):
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError("image commands require Pillow; install lut-predictor[dev]") from error
    import numpy as np
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def _write_image(path, image):
    from PIL import Image
    import numpy as np
    Image.fromarray(np.round(np.clip(image, 0, 1) * 255).astype(np.uint8), mode="RGB").save(path)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="lut-predictor")
    commands = parser.add_subparsers(dest="command", required=True)
    analyze = commands.add_parser("analyze-reference")
    analyze.add_argument("reference")
    build = commands.add_parser("build-lut")
    build.add_argument("reference")
    build.add_argument("--size", type=int, choices=(17, 33, 65), default=33)
    build.add_argument("--strength", type=float, default=1.0)
    build.add_argument("--output", required=True)
    apply = commands.add_parser("apply-lut")
    apply.add_argument("input")
    apply.add_argument("lut")
    apply.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    from ..lut import LUT3D, apply_lut
    from ..reference import analyze_reference, build_lut
    if args.command == "analyze-reference":
        print(json.dumps(analyze_reference(_read_image(args.reference)).__dict__, indent=2))
    elif args.command == "build-lut":
        stats = analyze_reference(_read_image(args.reference))
        build_lut(stats, args.size, args.strength).to_cube(args.output)
    elif args.command == "apply-lut":
        _write_image(args.output, apply_lut(_read_image(args.input), LUT3D.from_cube(args.lut)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
