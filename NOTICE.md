# Source acknowledgments

- SuperSimpleNet by Blaž Rolih and collaborators. Adapted components in detectors/model and detectors/common. See [MIT terms](detectors/SSN_LICENSE).
- PatchCore by Amazon and collaborators. Adapted code in detectors/patchcore uses a supplied torchvision backbone and the study's exact PyTorch nearest-neighbor backend. See [Apache 2.0](detectors/patchcore/LICENSE) and [NOTICE](detectors/patchcore/NOTICE).
- Dataset terms remain with their providers. No dataset images or model weights are included.

These notices apply to the respective components. No new license is assigned to the authors' original code.

- SAM components under controls/vendor/segment_anything come from Meta's Segment Anything repository, revision dca509fe793f601edb92606367a655c15ac00fdf. See controls/vendor/SAM_LICENSE (Apache 2.0).
- PPAC source in controls/upstream_ppac is by Wannenwetsch and collaborators. Retained Apache 2.0 terms in controls/upstream_ppac/LICENSE. The local adapter applies compatibility changes at import for modern PyTorch.
- PAC code under controls/upstream_pacnet is copyright NVIDIA Corporation, licensed under CC BY-NC-SA 4.0. See controls/upstream_pacnet/LICENSE.md. The compatibility layer replaces legacy im2col backward and view operations at runtime. Retain attribution and observe noncommercial and share-alike conditions for covered materials.
- PNI is externally supplied. The study-specific adapter, objective and runner call its upstream model and loss functions. See REPRODUCE.md for the exact commit.
