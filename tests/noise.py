"""An encoder that has learnt nothing: its features do not depend on the person."""
import numpy as np
import torch

from frozenmri.encoders import Encoder


class Noise(Encoder):
    dim = 8

    def build(self, weights):
        return torch.nn.Identity()

    def features(self, volume, mask):
        return torch.from_numpy(np.random.default_rng(int(mask.sum()) % 97).normal(size=self.dim))
