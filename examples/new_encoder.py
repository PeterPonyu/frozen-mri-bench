"""An encoder of your own, in one class.

    frozenmri extract --table trial/table.csv --encoder examples/new_encoder.py:SmallCNN --out trial/features
    frozenmri score --table trial/table.csv --features trial/features --out trial/scores.csv

This network is small and has random weights, so the example runs without a download. Put yours into `build`, and give its
file with `--weights`.
"""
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
