"""Run the MT, KSDD1 or KSDD2 experiments on a CUDA GPU."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Extracted dataset root")
    parser.add_argument("--name", default=None, help="New run ID or the same ID to resume")
    parser.add_argument("--smoke", action="store_true", help="Reduced pipeline test only")
    parser.add_argument(
        "--dataset", dest="source", choices=["mt", "ksdd1", "ksdd2"], default="ksdd2"
    )
    parser.add_argument("--fold", choices=["all", "0", "1", "2"], default="all")
    args = parser.parse_args()
    if args.source != "ksdd1" and args.fold != "all":
        parser.error("--fold requires ksdd1")
    args.name = args.name or args.source
    if not args.name.isidentifier():
        parser.error("Use a simple run ID such as ksdd2_01")
    data = args.dataset.resolve()
    if args.source == "ksdd2" and not all(
        (data / subset).is_dir() for subset in ("train", "test")
    ):
        parser.error("Expected train/ and test/ under the supplied path")
    target = ROOT / "generated" / args.name / ("smoke" if args.smoke else "full")
    if not target.resolve().is_relative_to(ROOT) or target.resolve().is_relative_to(data):
        parser.error("Use a separate dataset directory")
    if not __debug__:
        parser.error("Keep protocol assertions enabled. Do not use -O")
    sys.path.insert(0, str(ROOT / "detectors"))
    import run as engine

    if args.source == "ksdd1":
        for i in (range(3) if args.fold == "all" else [int(args.fold)]):
            engine.run(data, target / f"fold{i}", args.smoke, args.source, i)
        if args.fold == "all" and not args.smoke:
            engine.splits.pool(target, engine)
    else:
        engine.run(data, target, args.smoke, args.source)


if __name__ == "__main__":
    main()
