"""Optional post-experiment audit. Reads test labels, never called by training."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"detectors"))
from splits import samples, binary_mask


def counts(s):
    with Image.open(s.mask_path) as im:
        mask = np.asarray(binary_mask(im)) > 0
        return int(mask.sum()), float(mask.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",choices=["mt","ksdd1"])
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    tag="MT" if args.dataset=="mt" else "KSDD1"
    with (ROOT/"results/defect_per_image.csv").open(encoding="utf-8-sig") as f:
        expected={r["id"]:(int(r["gt"]),r["small"]=="True") for r in csv.DictReader(f)
                  if r["dataset"]==tag and r["upstream"]=="SuperSimpleNet" and r["refiner"]=="None"}
    observed={}
    for index in range(1 if tag=="MT" else 3):
        sets=samples(args.root,args.dataset,index)
        test=samples(args.root,args.dataset,index,test=True)["test"]
        cut=np.quantile([counts(s)[1] for s in sets["train"] if s.is_positive],0.25)
        prefix="MT" if tag=="MT" else str(index)
        for s in test:
            if s.is_positive:
                area,ratio=counts(s)
                observed[f"{prefix}/{s.name}"]=(area,bool(ratio<=cut))
        print(prefix, "train/dev/test",len(sets["train"]),len(sets["dev"]),len(test),"cutoff",cut)
    diff=[k for k in expected.keys() | observed.keys() if expected.get(k)!=observed.get(k)]
    if diff or not observed:
        raise ValueError(f"Mismatch in image IDs, areas or small-defect labels: {diff[:10]}")
    print(tag,"verified",len(observed),"defects including",sum(s for _,s in observed.values()),"small")


if __name__=="__main__":
    main()
