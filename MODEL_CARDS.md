# Model cards

One card per family: the encoders of one project, or, for FOMO300K, those trained on one dataset. The registry (`frozenmri/registry.csv`) has one row per encoder with its architecture, input, readout, pretraining data, weight file, SHA-256 and terms.

**What holds for all of them.** The encoders are frozen feature extractors for research on brain MRI. They were compared by how well a linear probe predicts age at held-out sites, in participants aged 5 to 22. The comparison says nothing about segmentation, lesions, adults or fine-tuned models. None of the encoders is validated here for diagnosis or any other use with patients. Every encoder receives whole heads in native space at 1.0 mm. Several were trained on scans without skull or in a template space, and may do better on such input.

Terms were read on the pages of the weights in December 2026. Check them again before use.

**Measured in the benchmark.** Time is the median per scan on an NVIDIA A100. Rescan SD is the spread of the predicted age within a person, from people of CoRR who were scanned repeatedly. Most of them are adults, outside the age range of the probes, so these values only compare encoders. The rows are in the order of the main ranking.

<!-- measured -->
| Encoder | Parameters (millions) | Time per scan (s) | Rescan SD (y) |
|---|---:|---:|---:|
| nnFoundation CNN | 24.4 | 0.22 | 0.47 |
| nnFoundation ViT | 417.3 | 0.49 | 0.53 |
| Primus-M MAE | 151.0 | 0.12 | 0.65 |
| Primus-M SimCLR | 151.0 | 0.12 | 0.58 |
| Primus-M SimMIM | 151.0 | 0.12 | 0.97 |
| ResEnc-L SimCLR | 90.3 | 0.16 | 0.58 |
| Primus-M VoCo | 151.0 | 0.12 | 0.74 |
| Primus-M MG | 151.0 | 0.12 | 0.73 |
| DINOv3D-Neuro | 93.7 | 0.11 | 0.53 |
| Untrained CNN | 0.7 | 0.42 | 0.97 |
| AMAES ResEnc-B | 90.3 | 0.15 | 0.94 |
| ResEnc-L VoCo | 90.3 | 0.15 | 0.56 |
| MedicalNet-18 | 33.0 | 0.10 | 1.91 |
| MedicalNet-34 | 63.3 | 0.11 | 1.35 |
| SwinBrain | 15.7 | 0.09 | 0.90 |
| ResEnc-L MG | 90.3 | 0.15 | 0.57 |
| ResEnc-L MAE | 90.3 | 0.15 | 0.71 |
| MedicalNet-50 | 46.2 | 0.12 | 1.14 |
| 3D-Neuro-SimCLR | 33.2 | 0.15 | 1.01 |
| BrainIAC | 88.3 | 0.08 | 0.93 |
<!-- end of measured -->

## nnFoundation (CNN, ViT)

- **Network.** A residual CNN (ResEnc-L) and a transformer of 40 blocks with patches of 8 voxels, both trained by masked autoencoding.
- **Pretraining data.** 125 CT, MRI and PET datasets. They include ABCD and, by the authors' leaderboard entry, NKI. None of the cohorts of this benchmark.
- **Input and readout.** Crop of 192 voxels, z-score. CNN: stages 2 to 4, each averaged over the head in the eight octants of the crop. ViT: block 30, mean of the tokens that touch the head.
- **Note.** The readouts are those of the authors' BrainFMBench entries. The authors chose the stages and the pooling of the CNN by comparing options on some tasks of that benchmark, which includes HBN, so its score on HBN may be favourable. Read alike, three of the five other networks with its layers match it (`published/hbn_common_readout.csv`). The model pages ask for scans without resampling.
- **Weights.** CC BY-SA 4.0.

## OpenMind (Primus-M, ResEnc-L)

- **Network.** Primus-M is a transformer of 16 blocks with patches of 8 voxels, trained with MAE, SimCLR, SimMIM, VoCo or Models Genesis. ResEnc-L is a residual CNN of six stages, trained with MAE, SimCLR, VoCo or Models Genesis.
- **Pretraining data.** 800 OpenNeuro datasets. None of the cohorts of this benchmark.
- **Input and readout.** Crop of 160 voxels, z-score. Primus-M: last block, mean of the tokens that touch the head. ResEnc-L: mean of the last stage.
- **Note.** The SimCLR and VoCo versions of Primus-M were trained on crops of 64 voxels. Their position embeddings are interpolated to the larger grid.
- **Weights.** CC BY 4.0.

## FOMO300K (DINOv3D-Neuro, AMAES ResEnc-B)

- **Networks.** DINOv3D-Neuro is a ViT-B with patches of 16 voxels, trained by self-distillation. AMAES ResEnc-B is a residual CNN, trained by augmented masked autoencoding. Its encoder has the same stages, blocks and channels as ResEnc-L.
- **Pretraining data.** FOMO300K, which contains HBN, ADHD-200 and CoRR. AMAES used an earlier release.
- **Input and readout.** DINOv3D-Neuro: crop of 192 voxels, z-score of the non-zero voxels; class token. AMAES: z-score of the whole volume, then a crop of 160 voxels; mean of the last stage.
- **Note.** The two come from different groups and share only the data.
- **Weights.** CC BY-NC-SA 4.0.

## MedicalNet (ResNet-18, -34, -50)

- **Network.** 3D ResNets, trained on supervised segmentation.
- **Pretraining data.** 23 CT and MRI segmentation datasets. None of the cohorts of this benchmark.
- **Input and readout.** Whole volume resized to 128 voxels per side, z-score above the 5th percentile, zero below; mean of layer 4.
- **Weights.** MIT.

## SwinBrain

- **Network.** Swin transformer, trained to recover context across MRI contrasts.
- **Pretraining data.** 75,861 clinical head MRI scans of one centre. None of the cohorts of this benchmark.
- **Input and readout.** Whole volume resized to 128 x 128 x 64 voxels, z-score, copied to three channels; mean after the convolution block that follows the last stage.
- **Note.** Needs MONAI below 1.5.
- **Weights.** Linked from the project's repository. No terms are stated.

## BrainIAC

- **Network.** ViT-B with patches of 16 voxels, trained with a contrastive objective.
- **Pretraining data.** Pooled brain MRI with ABIDE-I and possibly ABIDE-II. Leave it out of comparisons on these cohorts.
- **Input and readout.** Whole volume resized to 96 voxels per side, z-score; first output token.
- **Note.** The network has no class token. The first token belongs to the patch in one corner of the volume. The project's code reads it, and so does the wrapper. The mean of all tokens on a crop around the head works better.
- **Weights.** Non-commercial academic research. The evaluated file is a safetensors copy of the encoder. The wrapper can also read the layout of the project's own checkpoint (`state_dict` with names that start with `backbone.`), but this was not tested with that file.

## 3D-Neuro-SimCLR

- **Network.** 3D ResNet-18, trained with SimCLR.
- **Pretraining data.** 11 public cohorts, with CoRR.
- **Input and readout.** Grid of 150 x 192 x 192 voxels, z-score inside the head, zero outside; mean of layer 4.
- **Note.** The encoder was trained on a fixed box of a template grid. The wrapper keeps this box for volumes that are large enough and resizes all others.
- **Weights.** The code is MIT. No terms are stated for the weights.

## Untrained CNN

- **Network.** Four convolution blocks with random weights from seed 0. It shows what the probe reaches without any pretraining.
- **Input and readout.** Whole volume resized to 91 x 109 x 91 voxels in three channels (scaled, median-filtered, edge strength). From each block, the channel means on a grid of 2 x 2 x 2 and the covariances of the first 32 channels.
- **Weights.** None.
