# A modular framework for defect localization and area estimation in industrial inspection

A frozen detector supplies an image score and a spatially aligned coarse map. On an alarm, R1 or Tiny U-Net refines the mask. An image that does not trigger the detector receives an empty mask. Each refiner is trained separately for its detector.

[Full experiment guide](REPRODUCE.md) · [中文使用说明](START_HERE_CN.md) · [Third-party notices](NOTICE.md)

## Check the reported results

Use Python 3.11 or later. The first two commands need only the standard library. Run them from the repository root.

```bash
python verify_package.py
python run_results.py
python check_controls.py
python -m pip install -r requirements.txt
python run_statistics.py
python plot_results.py
```

The first command verifies the packaged files before editing. The second recomputes per-image Dice and absolute percentage area errors from stored counts for Magnetic Tile, KSDD1 and KSDD2. The remaining commands reproduce paired statistics (S8, S12 and S13) and two diagnostic plots. Outputs go to `generated/`. The plots show the data, without reproducing publication typography.

| Folder | Contents |
|---|---|
| models | R1, unit dilation, Tiny U-Net and a single-image alarm gate |
| detectors | SuperSimpleNet and PatchCore integrations, three-dataset experiment runner |
| datasets | Split manifests only. Obtain the images separately. |
| evaluation | Area error, Dice, alarm coverage and subgroup calculations |
| data | Derived statistics, threshold grid and reference tables |
| results | Per-image counts and summary tables for independent checks |

The checks cover 20 configurations including two KSDD2 input ablations. Only defective images enter the reported means. Records are joined by image identifier within each dataset and pipeline. For a missed defect, Dice is zero and absolute percentage area error is 100%. Conditional Dice averages over flagged defects only. The overall Dice deficit is the missed fraction plus the sum of localization deficits on flagged defects divided by the total defect count. KSDD1 results pool the three outer test folds.

## Train from raw data

Python 3.11+ and a CUDA GPU are required for the training workflow. Use a compatible PyTorch/torchvision pair. The first run may download the torchvision ImageNet backbone. Use an L4-class GPU with enough memory for resident full-resolution maps. No trained weights, images, or memory banks are distributed.

| Dataset | Root directory contents | Train / development / test | Canvas H x W |
|---|---|---|---|
| Magnetic Tile | MT_Free, MT_Blowhole and the other MT_* folders | 856 / 217 / 271 | 416 x 640 |
| KSDD1 | kos01, kos02, ... with Part*.jpg and Part*_label.bmp | 216/48/135, 216/47/136, 223/48/128 | 1408 x 512 |
| KSDD2 | train and test with PNG images and *_GT.png masks | 1865 / 466 / 1004 | 640 x 256 |

Use the official sources below. Extract the files without renaming the images. Supply the parent of the folders in the table. The following commands use example paths.

```bash
python -m pip install -r requirements-training.txt
python check_models.py
python train.py /data/MagneticTile --dataset mt
python train.py /data/KolektorSDD --dataset ksdd1 --fold all
python train.py /data/KolektorSDD2 --dataset ksdd2
```

Append --smoke for a two-epoch wiring check with a 256 x 256 canvas, two positive and two negative samples per split, and development images in place of test images. Never report these scores. A single KSDD1 fold can be selected with --fold 0, 1 or 2. Repeating the command resumes the same run. Use --name NEW_ID for changed inputs or settings. Never mix checkpoints across runs. For KSDD1, --fold all skips completed folds and pools the 399 outer-test images into pooled.csv after all full runs finish.

Each run includes both detectors, two refiners and input controls. Seed 43, 300 supervised detector epochs, 30 epochs per head. Model selection and alarm calibration use development data. The KSDD1 upstream is selected every four epochs by development Dice. MT uses the study's epoch-300 reference recipe. KSDD2 uses its final checkpoint. Training uses a 7 x 7 dilation for the supervised detector and undilated masks for refiners. Mask positivity comes from the annotation, including four empty annotations under defect categories on Magnetic Tile. PatchCore uses normal training images and five-fold cross-fitting for normal training maps. Each refiner trains against its own detector.

| Tags | Detector | Outputs in order |
|---|---|---|
| A1, A2, A3 | SuperSimpleNet | Direct, R1, Tiny U-Net |
| A4, A5, A6 | PatchCore | Direct, R1, Tiny U-Net |
| B1, B2 | SuperSimpleNet | RGB-only, coarse-only |

## Evaluate and inspect

Training automatically writes development locks, test results, per-image counts and timings into generated/NAME/full/ with a fold0, fold1 or fold2 subfolder for KSDD1. Inference reads the corresponding locked run. Example commands follow.

```bash
python inference.py /data/image.jpg --run generated/mt/full --tag A2
python inference.py /data/image.jpg --run generated/ksdd1/full/fold0 --tag A5
python inference.py /data/image.png --run generated/ksdd2/full --tag A3
```

The optional checks below read test labels to compare image IDs, defect areas and small-defect membership with the published-study records. They are independent of training and never choose thresholds.

```bash
python check_splits.py mt /data/MagneticTile
python check_splits.py ksdd1 /data/KolektorSDD
```

## Reproduction scope

This portable implementation rebuilds the three main experiments from raw images. MT and KSDD1 are ports of the historical workflows. The runner regenerates upstream predictions, rather than using the archived scores or private caches. Random draws, numerical precision, GPU kernels and checkpoint selection can affect new scores. The included reference checks read measured results and do not substitute for a retraining run. Reduced runs on an RTX 4060 Laptop GPU used the previous implementation. Full retraining parity has not been established. The auxiliary runner adds PNI, SAM, PPAC, structural and morphological controls, repeated seeds and the PatchCore bank audit. See REPRODUCE.md for exact inputs, archived checks, and the distinction between measured and regenerated results.

See [Magnetic Tile](https://github.com/abin24/Magnetic-tile-defect-datasets.), [KSDD1](https://www.vicos.si/resources/kolektorsdd/) and [KSDD2](https://www.vicos.si/resources/kolektorsdd2/) for dataset access and terms.
