# Reproducing the experiments

## Offline checks

Run these commands inside the project root. The first three need Python 3.11+ only. The other commands use NumPy and Matplotlib.

```bash
python verify_package.py
python run_results.py
python check_controls.py
python -m pip install -r requirements.txt
python workpiece_ci.py
python run_statistics.py
python plot_results.py
```

The first audit joins the frozen per-image main results. The second reads 13,549 observations across 45 groups in results/controls/observations.csv. It verifies common alarm decisions, verifies Dice from counts where available and writes generated/control_scores.csv and generated/control_seeds.csv. Blank fields are unavailable counts. The supplementary analysis uses the archived data. Training outputs are kept separate.

## New runs from raw images

Use the dataset links and directory conventions in README.md. Install requirements-training.txt with a compatible CUDA PyTorch pair. The local checks used Python 3.12.7, PyTorch 2.13.0+cu126 and torchvision 0.28.0+cu126. For full runs use a GPU with sufficient memory for full-resolution maps and reserve space for three image datasets, banks, caches and optimizer states. Keep the external inputs outside this repository.

1. Obtain [PNI](https://github.com/wogur110/PNI_anomaly_detection/tree/958626a3408fc3b1561751abfd1ce534f66603f6) at commit 958626a3408fc3b1561751abfd1ce534f66603f6. Pass its root containing refinement/model.py and refinement/timm. The upstream model and gradient operators are loaded from this directory. No PNI source is redistributed.
2. Obtain the official [SAM ViT-B checkpoint](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) from the [SAM project](https://github.com/facebookresearch/segment-anything). Supply the file explicitly. Only load trusted model files and source trees.
3. The backbone and PNI encoder use ImageNet initialization. The libraries can fetch WideResNet50-2 and DenseNet-161 weights on first use. No weights or dataset images ship here.

```bash
python -m pip install -r requirements-training.txt
python run_study.py --mt /data/MT --ksdd1 /data/KolektorSDD --ksdd2 /data/KolektorSDD2 --pni-source /external/PNI_anomaly_detection --sam-weight /external/sam_vit_b_01ec64.pth --mode plan
```

The default plan prints the full commands. Use --mode smoke to perform a reduced development-only check or --mode full to launch the study. Smoke labels and scores must never be used as test results. The driver first runs train.py for each dataset, then the applicable controls. Repeating a command reuses compatible main and auxiliary checkpoints. Use a fresh checkout for changed raw data, code, PNI implementations or SAM weights. Keep the intermediate SSN/cache, dev.pt, held.pt, final.pt and their sidecars until controls finish. Never share generated/ as part of a code release.

### Individual controls

Use these after the corresponding main training has completed. The auxiliary runner reads the main run and writes to a separate generated/controls directory. Replace full with smoke to target a reduced run.

```bash
python auxiliary.py /data/MT --run generated/mt/full --groups seeds architecture ppac erosion noblur
python auxiliary.py /data/MT --run generated/mt/full --groups pni --pni-source /external/PNI_anomaly_detection
python auxiliary.py /data/MT --run generated/mt/full --groups sam --sam-weight /external/sam_vit_b_01ec64.pth
python auxiliary.py /data/KolektorSDD --run generated/ksdd1/full/fold0 --groups seeds erosion
python patchcore_audit.py /data/MT --dataset mt
python patchcore_audit.py /data/KolektorSDD --dataset ksdd1
```

Repeat the KSDD1 auxiliary command on fold1 and fold2. Run python summarize_controls.py --mode full after all four auxiliary runs to pool KSDD1 images and compute MT sample SD. Only configurations present in every KSDD1 fold are pooled. For focused reruns, use the individual result CSVs. The end-to-end benchmark reads RGB files and applies the locked gate. See benchmark.py --help. The training runner's separate resident-input timing excludes disk input.

## Study map

| Evidence | Runner | Scope |
|---|---|---|
| Three datasets, two detectors, two heads, RGB and coarse controls | train.py | A1–A6 and B1–B2 per split |
| Plain CNN, unit dilation, no GN, three blocks and half width | auxiliary.py --groups architecture | MT, seed 43 |
| Paired R1 and unit dilation | auxiliary.py --groups seeds | MT 43/44/45 and all KSDD1 folds at 43, identical initial parameters and order per pair |
| Tiny U-Net repetitions | same seeds group | MT 43/44/45 |
| Matched and author-example PPAC | ppac | MT. Weighted AdamW vs grouped Adam with unweighted CE |
| PNI | pni | Supervised MT development comparison only, residual DenseNet-161, masked L2 and gradients, Adam, batch 4 accumulated twice |
| SAM | sam | MT. Up to eight 8-connected components, peak point plus two-pixel box expansion, mask union |
| Erosion | erosion | MT and KSDD1. Fixed and jointly selected thresholds, eight elliptical radii |
| R0 without smoothing | noblur | MT. Same alarm decisions, original and reselected pixel thresholds |
| Threshold sensitivity | seeds, ppac, grid.csv and data/S5_grid.csv | Selected checkpoints at 0.60 and development grids |
| PatchCore bank ablation | patchcore_audit.py | MT and KSDD1 dev only, legacy 1% and nested 1/5/10% |
| Main timing and auxiliary timing | benchmark.py and train.py | New timings depend on hardware. Historical timings are in results/controls and data |
| Tables S1–S5 | check_controls.py, controls and archived grids | Development and held-out subsets kept distinct |
| S6–S11 | run_results.py, run_statistics.py, data/KSDD2_grid.csv, data/KSDD2_latency_dev.csv | Test scores, threshold grids, intervals, area and timing |
| S12–S13 and KSDD1 Dice intervals | run_statistics.py and workpiece_ci.py | Area sensitivity, alarm subsets, workpiece bootstrap |

### V4 protocol details

The Magnetic Tile split uses CRLF to match the supplementary SHA-256 digest
`56820c38b5c6e82fda5ef5b67934b80e401fa9d219182af5455c5e8602482494`.
The LF representation has digest `906a0f5a3cec922f7539646c4acfd4c500bbec4bb69b79c09fd4990f553b3c27`.
Git preserves this CSV byte for byte. Use a fresh output directory.

MT validates the upstream model every fourth epoch with batches of four and records the best development Dice. The downstream study uses epoch 300 with SSN inference batches of eight. KSDD1 A3, A5 and A6 use two microbatches of four per optimizer update with a shared weighted pixel denominator.

For the paired runs, SSN regenerates maps in image-major flip order with batches of eight on MT and one on KSDD1. Alarm decisions come from the current main run. Compare paired_R1 with paired_Unit and Tiny on MT, and paired_R1 with Unit on KSDD1. Unprefixed MT R1 and Unit use the main cache. The two timing tables use separate baselines. timing.csv uses six alternating passes per detector. auxiliary_timing.csv uses synchronized per-image measurements in two mode orders with three sweeps each.

### Interpretation

The paper's original MT seeds and the later paired checks used different coarse-map caches. The reference CSV distinguishes R1_prim and paired_R1. New paired runs share one newly computed set of SSN maps and locked alarms. They do not reconstruct the private historical GPU caches. The full runner trains the models and selects thresholds anew. The historical training runs are not guaranteed to match bit for bit. Timing scripts implement the comparisons on the current hardware. The included diagnostic plots do not reproduce every typeset illustration.
