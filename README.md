# frozen-mri-bench

Compare frozen 3D encoders of T1-weighted brain MRI at hospitals that their probe has not seen.

The encoder stays frozen. A linear probe on its features learns age from the scans of some sites and is tested at another site. Every encoder gets the same scans by the same route: native space, 1.0 mm voxels, no skull stripping. The error is given for every site, as deployed and after ten labelled scans have corrected the offset there.

The package holds the input code, wrappers for 20 encoders, a registry with their pretraining data, overlap with the test cohorts and terms, the probes and statistics, and the scores of the 20. It contains no scans and no weights, and it downloads nothing.

## Install

```bash
pip install -e ".[monai]"
```

Python 3.10 or later. Install [PyTorch](https://pytorch.org) for your GPU first. MONAI must be older than 1.5, because SwinBrain was trained with a layer that this release changed.

## Try it without scans

`demo` writes 24 made-up heads on which every command can be tried without a GPU. This takes a few minutes.

```bash
frozenmri demo trial
frozenmri splits own trial/scans.csv --out trial/table.csv
frozenmri extract --table trial/table.csv --encoder un-cnn examples/new_encoder.py:SmallCNN --out trial/features
frozenmri score --table trial/table.csv --features trial/features --out trial/scores.csv
```

## Rank encoders on real scans

The scans come from the owners of the cohorts ([DATASHEET.md](DATASHEET.md) has the pages and the expected folders), the weights from the pages in `frozenmri/registry.csv`. Store each weight file under the name of its encoder, for example `weights/medicalnet-18.pth`.

```bash
# one row per person: site, age, file, and whether the scan passes the checks
frozenmri splits hbn data/hbn --out tables/hbn.csv

# features, one file per encoder
frozenmri extract --table tables/hbn.csv --encoder medicalnet-18 un-cnn --weights weights --out features/hbn

# error at every held-out site, with intervals and ranks
frozenmri score --table tables/hbn.csv --features features/hbn --out scores/hbn.csv

# agreement with the published ranking
frozenmri agree scores/hbn.csv published/hbn_more_children.csv
```

`frozenmri encoders` lists the names, and `--encoder all` runs all of them, which takes about 12 GB on the GPU. `extract` says so if a weight file is not the one that was scored here. An interrupted run continues where it stopped.

For ABIDE-I and ADHD-200, use `splits abide1` or `splits adhd200`, and `score --max-age 22 --min-site 10`. With `--fit-table` and `--fit-features`, a probe is fitted on one cohort and moved to another.

**Tables and features can identify a person. Keep both private.** Only the score files hold group results.

## Add an encoder

Write one class that turns a scan into a vector. This is [examples/new_encoder.py](examples/new_encoder.py):

```python
import torch
from torch import nn

from frozenmri.encoders.base import Encoder, read_weights, zscore
from frozenmri.inputs import crop, head_centre


class SmallCNN(Encoder):
    dim = 64  # length of the feature vector

    def build(self, weights):
        """Return the network. The base class freezes it and moves it to the device."""
        torch.manual_seed(0)
        network = nn.Sequential(nn.Conv3d(1, 16, 5, stride=4), nn.GELU(), nn.Conv3d(16, self.dim, 3, stride=2), nn.GELU())
        if weights:
            network.load_state_dict(read_weights(weights))
        return network

    def features(self, volume, mask):
        """Turn one scan into one vector. The volume has 1.0 mm voxels and the axes right, anterior, superior."""
        image = zscore(self.tensor(crop(volume, head_centre(mask), size=160)))
        with self.bfloat16():
            maps = self.network(image[None, None])[0]
        return maps.float().mean(dim=(1, 2, 3))
```

```bash
frozenmri extract --table tables/hbn.csv --encoder examples/new_encoder.py:SmallCNN --out features/hbn
frozenmri score --table tables/hbn.csv --features features/hbn --encoder SmallCNN \
    --beside published/hbn.csv --out scores/hbn_beside.csv
```

`--beside` ranks it among the published encoders.  An entry for the ranking should state its input, its readout, its pretraining data and the cohorts it has seen.

## Published scores

| File in `published/` | Tested on | Voxels | Probe fitted on |
|---|---|---|---|
| `hbn.csv` | HBN, 4 sites, 3,119 scans | 1.0 mm | the other sites of HBN |
| `hbn_more_children.csv` | HBN, 4 sites, 3,804 scans | 1.0 mm | the other sites of HBN |
| `hbn_stored.csv` | HBN, 4 sites | as stored | the other sites of HBN |
| `abide1.csv` | ABIDE-I up to 22 years, 18 sites | 1.0 mm | the other sites of ABIDE-I |
| `abide1_by_institution.csv` | ABIDE-I up to 22 years, 18 sites | 1.0 mm | the sites of other institutions |
| `adhd200.csv` | ADHD-200 up to 22 years, 8 sites | 1.0 mm | the other sites of ADHD-200 |
| `abide1_moved.csv` | ABIDE-I up to 22 years, 18 sites | 1.0 mm | HBN |
| `abide1_moved_stored.csv` | ABIDE-I up to 22 years, 18 sites | as stored | HBN |
| `hbn_common_readout.csv`, `abide1_common_readout.csv`, `adhd200_common_readout.csv` | as `hbn.csv`, `abide1.csv` and `adhd200.csv` | 1.0 mm | as there |

`agree` gives the rank correlation of two score files, with a 95% interval over the sites. BrainIAC is left out where another cohort is compared, because it was pretrained on ABIDE.

```bash
frozenmri agree published/hbn.csv published/abide1.csv published/abide1_moved.csv --leave-out brainiac
```

```text
second table  compared  encoders  sites  rho  low  high
      abide1 as scored        19     18 0.75 0.59  0.83
abide1_moved as scored        19     18 0.41 0.19  0.63
```

**One readout for all.** Most files use the readout of each encoder's public entry, so they compare readouts as well as networks. In the files that end in `common_readout`, every encoder is read at three middle depths, each averaged over the head in eight octants; the untrained network keeps its own. With `@octants` after its name, for example `openmind-resencl-simclr@octants`, `extract` reads a ResEnc-L or AMAES encoder in this way. Compare networks of one architecture only when they are read alike.

**After ten scans.** At every site with at least 25 scans, `score` adds a second error, `after_ten`: the mean signed error of ten labelled scans is subtracted from the predictions, and the error is read on the other scans. It is the mean of 20 draws. `frozenmri.stats.after_ten_scans` does the same in Python, also for fewer scans or a single draw.

## Options

| Option | Effect |
|---|---|
| `extract --stored-voxels` | skips the resampling to 1.0 mm |
| `extract --intensity field+quantile` | adds an intensity step before the encoder's own; `frozenmri/intensity.py` lists six |
| `score --probe` | `ridge` (default), `neighbours` or `perceptron` |
| `score --target` | `age` (default), `sex`, `diagnosis` or `site` |
| `score --groups 10 14` | adds the error for females, for males, and for the age groups under 10, 10 to 14, and 14 and over |
| `score --by-institution` | fits no probe on another collection of the institution where it is tested |
| `score --drop-duplicates` | leaves out scans with identical voxels |

## Method

- **Input.** A scan is resampled to 1.0 mm if a voxel dimension differs from it by more than 0.02 mm. The head mask comes from Otsu's threshold. Crops are centred 82 mm below the top of the head.
- **Probe.** Ridge regression on standardised features. Each site is predicted by a probe fitted on all other sites, with the penalty chosen on those. Every site counts the same in the mean.
- **Intervals.** With fewer than six sites, scans are resampled within each site; otherwise the sites are resampled.

`pip install -e ".[monai,test]"` and `pytest` run the tests, which need no download and take up to eleven minutes on one core.

## Licence and citation

The code is under the [MIT licence](LICENSE). `registry.csv`, `published/`, the [datasheet](DATASHEET.md), the [model cards](MODEL_CARDS.md) and `croissant.json` are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Weights and cohorts keep the terms of their owners. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) names the projects whose code is used here.

Please cite the software, https://doi.org/10.5281/zenodo.25735549, and the encoders and cohorts that you use. The source data are at https://doi.org/10.6084/m9.figshare.35508178.
