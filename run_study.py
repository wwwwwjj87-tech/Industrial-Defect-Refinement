"""All three main pipelines and the auxiliary experiments. Defaults to dry run."""

import argparse
from pathlib import Path
import subprocess
import sys
import json

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mt", "ksdd1", "ksdd2", "sam-weight", "pni-source"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--mode", choices=("plan", "smoke", "full"), default="plan")
    a = parser.parse_args()
    smoke = ["--smoke"] if a.mode == "smoke" else []
    mode = "smoke" if smoke else "full"
    if a.mode != "plan":
        for path in (
            a.mt / "MT_Free",
            a.ksdd1 / "kos01",
            a.ksdd2 / "train",
            a.ksdd2 / "test",
            a.sam_weight,
            a.pni_source / "refinement/model.py",
        ):
            if not path.exists():
                parser.error(f"Missing {path}")

    def call(script, *args):
        cmd = [sys.executable, "-B", str(ROOT / script), *map(str, args)]
        print(subprocess.list2cmdline(cmd), flush=True)
        if a.mode != "plan":
            subprocess.run(cmd, check=True)

    for ds in ("mt", "ksdd1", "ksdd2"):
        data = getattr(a, ds)
        call("train.py", data, "--dataset", ds, *smoke)
        folder = ROOT / "generated" / ds / mode
        if ds == "ksdd2":
            continue
        if ds == "mt":
            call(
                "auxiliary.py",
                data,
                "--run",
                folder,
                "--sam-weight",
                a.sam_weight,
                "--pni-source",
                a.pni_source,
            )
            if a.mode != "plan":
                ctl = Path(
                    json.loads(
                        (
                            ROOT
                            / "generated"
                            / "controls"
                            / "mt"
                            / mode
                            / "fold0"
                            / "location.json"
                        ).read_text()
                    )["relative"]
                )
                ctl = ROOT / ctl
            else:
                ctl = "<generated control directory>"
            call(
                "benchmark.py",
                data,
                "--run",
                folder,
                "--controls",
                ctl,
                "--pni-source",
                a.pni_source,
            )
        else:
            for fold in range(3):
                call("auxiliary.py", data, "--run", folder / f"fold{fold}")
        call("patchcore_audit.py", data, "--dataset", ds, *smoke)

    call("summarize_controls.py", "--mode", mode)


if __name__ == "__main__":
    main()
