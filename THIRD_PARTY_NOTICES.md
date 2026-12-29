# Third-party code

Some networks in `frozenmri/encoders/` are adapted from the projects in this table, which are under the MIT licence. Its text is the same as in [LICENSE](LICENSE), with these copyright lines:

| Project | Used in | Copyright |
|---|---|---|
| [BrainFMBench](https://github.com/epics-lab/BrainFMBench) | `simclr.py`, `brainiac.py`, `untrained.py`: networks and readouts of its entries. `eva.py`, `resenc.py`: readouts of its nnFoundation entries | Copyright (c) 2026 epics-lab |
| [untrained-cnn](https://github.com/epics-lab/untrained-cnn) | `untrained.py` | Copyright (c) 2026 epics-lab |
| [MedicalNet](https://github.com/Tencent/MedicalNet) | `medicalnet.py` | Copyright (C) 2019 THL A29 Limited, a Tencent company. All rights reserved. |
| [3D-ResNets-PyTorch](https://github.com/kenshohara/3D-ResNets-PyTorch), on which MedicalNet builds | `medicalnet.py` | Copyright (c) 2017 Kensho Hara |

The networks of nnFoundation and OpenMind were published in [nnssl](https://github.com/MIC-DKFZ/nnssl), whose repository is under CC BY-SA 4.0. None of its code is used here: `eva.py` and `resenc.py` were written from the names and shapes of the tensors in the released weight files.

[MONAI](https://github.com/Project-MONAI/MONAI) and [timm](https://github.com/huggingface/pytorch-image-models), both under Apache-2.0, are installed as dependencies. None of their code is copied.

The weights are not part of this package. Their terms are listed in `frozenmri/registry.csv`.
