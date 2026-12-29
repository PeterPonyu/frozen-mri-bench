"""The networks run here with random weights, so these tests need no download."""
import importlib
import warnings

import numpy as np
import pytest
import torch

from frozenmri import intensity, registry
from frozenmri.encoders import eva, resenc
from frozenmri.encoders.base import zscore
from frozenmri.inputs import head_mask
from frozenmri.synthetic import head

NAMES = list(registry.table().index)
# one encoder per kind of network, with a smaller input than the real one so that a CPU is enough
KINDS = {"nnfoundation-cnn": 64, "nnfoundation-vit": 48, "openmind-primusm-mae": 64, "openmind-resencl-mae": 64, "fomo26-amaes": 64,
         "dinov3d-neuro": 64, "medicalnet-18": (64, 64, 64), "medicalnet-50": (64, 64, 64),
         "swinbrain": (64, 64, 64), "brainiac": (48, 48, 48), "3d-neuro-simclr": (48, 64, 64), "un-cnn": None}
SWIN = ["swinbrain"]
MONAI = {*SWIN, "brainiac", "3d-neuro-simclr"}


def wrapper(name):
    module, _, cls = registry.table().loc[name, "encoder"].partition(":")
    return getattr(importlib.import_module(f"frozenmri.encoders.{module}"), cls)


@pytest.fixture(scope="module")
def scan():
    volume = head(seed=1)
    return volume, head_mask(volume)


def monai_below_1_5():
    monai = pytest.importorskip("monai")
    return tuple(int(n) for n in monai.__version__.split(".")[:2]) < (1, 5)


def test_registry():
    table = registry.table()
    assert len(table) == 20 and table.index.is_unique
    assert all(wrapper(name).dim == table.loc[name, "dim"] for name in NAMES)
    assert all((table.loc[n, "weights_sha256"] == "") == (n == "un-cnn") for n in NAMES)


@pytest.mark.parametrize("name", KINDS)
def test_encoder_returns_one_vector(name, scan, monkeypatch):
    if name in MONAI and not monai_below_1_5() and name in SWIN:
        pytest.skip("needs MONAI below 1.5")
    if KINDS[name]:
        monkeypatch.setattr(wrapper(name), "size", KINDS[name])
    encoder = wrapper(name)(weights=None)
    vector = encoder(*scan)
    assert vector.shape == (encoder.dim,) and vector.dtype == np.float32 and np.isfinite(vector).all() and vector.std() > 0
    assert np.array_equal(vector, encoder(*scan))


def test_weights_must_be_given(tmp_path):
    with pytest.raises(FileNotFoundError, match="huggingface.co"):
        registry.build("nnfoundation-vit")
    with pytest.raises(KeyError):
        registry.build("no-such-encoder")
    with pytest.raises(FileNotFoundError, match="found 0"):
        registry.weights_file("brainiac", tmp_path)
    (tmp_path / "brainiac.safetensors").write_bytes(b"x")
    assert registry.weights_file("brainiac", tmp_path) == str(tmp_path / "brainiac.safetensors")
    assert registry.sha256(tmp_path / "brainiac.safetensors") == "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"


@pytest.mark.parametrize("prefix", ("", "encoder."))  # the SimCLR and VoCo files have the longer names
def test_transformer_reads_the_released_layouts(prefix, tmp_path):
    network = eva.PatchTransformer(side=4, width=48, heads=2, depth=2)
    torch.nn.init.normal_(network.position)
    names = {"embed": "down_projection.proj", "blocks": "eva.blocks", "position": "eva.pos_embed"}
    saved = {prefix + names[k.split(".")[0]] + k[len(k.split(".")[0]):]: v for k, v in network.state_dict().items()}
    torch.save({"network_weights": saved | {prefix + "eva.blocks.2.gamma_1": torch.ones(48), "decoder.norm.weight": torch.ones(48)}},
               tmp_path / "file.pth")
    same, larger = eva.PatchTransformer(4, 48, 2, 2), eva.PatchTransformer(8, 48, 2, 2)
    same.load(tmp_path / "file.pth")
    cube = torch.randn(32, 32, 32)
    assert torch.equal(same(cube), network(cube))
    larger.load(tmp_path / "file.pth")  # trained on a smaller cube
    assert larger.position.shape == (1, 8**3, 48) and torch.isfinite(larger(torch.randn(64, 64, 64))).all()
    assert torch.allclose(larger.turn.view(8, 8, 8, -1)[::2, ::2, ::2], same.turn.view(4, 4, 4, -1))  # the same angles, in half steps


def test_stretched_positions_keep_a_linear_trend():
    x, y, z = torch.meshgrid(*[torch.arange(4.0)] * 3, indexing="ij")
    out = eva.stretch(torch.stack([x, y, z], dim=-1).reshape(1, 64, 3), 4, 8).view(8, 8, 8, 3)
    assert torch.allclose(out[1:-1, 0, 0, 0].diff(), torch.tensor(0.5)) and torch.allclose(out[0, 0, 1:-1, 2].diff(), torch.tensor(0.5))
    assert not out[:, 0, 0, 1:].any()


def test_residual_encoder_reads_the_released_layouts():
    network = resenc.ResidualEncoder(stages=3)
    tensors = network.state_dict()
    twins = {"encoder." + k.replace(".conv.", ".all_modules.0."): v for k, v in tensors.items()}  # second names of the same tensors
    openmind = resenc.ResEncL.saved({"network_weights": twins | {"encoder." + k: v for k, v in tensors.items()} | {"decoder.x": torch.ones(1)}})
    renamed = {"model.encoder." + k.replace(".norm.", ".norm_op.").replace("stem.convs.0", "stem.conv1"): v for k, v in tensors.items()}
    amaes = resenc.AMAES.saved({"state_dict": renamed | {"model.decoder.x": torch.ones(1)}})
    cube = torch.randn(32, 32, 32)
    for saved in (openmind, amaes):
        other = resenc.ResidualEncoder(stages=3)
        other.load(saved)
        assert all(torch.equal(a, b) for a, b in zip(other(cube), network(cube)))


def test_octant_means_count_only_the_head():
    maps, head = torch.zeros(1, 4, 4, 4), torch.zeros(8, 8, 8)
    maps[0, :2, :2, :2], maps[0, 2:, :2, :2] = 5.0, torch.arange(8.0).view(2, 2, 2)
    head[:4, :4, :4] = 1
    head[4:6, :2, :2] = 1  # one voxel of the map
    assert resenc.octant_means(maps, head).tolist() == [5, 0, 0, 0, 0, 0, 0, 0]
    head[4:6, 2:3, :2] = 1  # half of its neighbour, whose value is 2
    assert np.isclose(resenc.octant_means(maps, head)[1].item(), 2 / 3)


@pytest.mark.parametrize("name", ("openmind-resencl-mae", "fomo26-amaes"))
def test_the_second_readout_is_that_of_the_nnfoundation_cnn(name, scan, monkeypatch, tmp_path):
    (tmp_path / f"{name}.pth").write_bytes(b"x")
    assert registry.weights_file(name + registry.OCTANTS, tmp_path) == str(tmp_path / f"{name}.pth")
    monkeypatch.setattr(registry, "weights_file", lambda *_: None)
    encoder, cnn = (registry.build(n, device="cpu") for n in (name + registry.OCTANTS, "nnfoundation-cnn"))
    encoder.size = cnn.size = 64
    cnn.network.load_state_dict({k: v for k, v in encoder.network.state_dict().items() if k in cnn.network.state_dict()})
    vector = encoder(*scan)
    assert vector.shape == (3584,)
    if name != "fomo26-amaes":  # its z-score covers the whole volume, not the crop
        assert np.array_equal(vector, cnn(*scan))
    with pytest.raises(KeyError, match="no second readout"):
        registry.build("nnfoundation-vit" + registry.OCTANTS)


@pytest.mark.parametrize("name", SWIN)
def test_swin_encoders_refuse_the_corrected_layer(name, monkeypatch):
    monai = pytest.importorskip("monai")
    monkeypatch.setattr(monai, "__version__", "1.5.0")
    with pytest.raises(RuntimeError, match="below 1.5"):
        wrapper(name)(weights=None, device="cpu")


@pytest.mark.skipif("not __import__('importlib').util.find_spec('monai')")
def test_the_old_merging_layer_takes_two_patches_twice():
    """What sets MONAI below 1.5 apart. If this fails, the two Swin encoders do not get the network they were trained with."""
    if not monai_below_1_5():
        pytest.skip("needs MONAI below 1.5")
    from frozenmri.encoders.swin import swin_unetr

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        merge = swin_unetr((128, 128, 128), 1, 48).swinViT.layers1[0].downsample
    merge.norm, merge.reduction = torch.nn.Identity(), torch.nn.Identity()
    cube = torch.arange(8.0).reshape(1, 2, 2, 2, 1)  # value = 4 x + 2 y + z
    assert merge(cube).flatten().tolist() == [0, 4, 2, 1, 5, 2, 1, 7]


def test_untrained_weights_do_not_change():
    """The reference without pretraining depends on PyTorch's default initialisation with seed 0."""
    torch.manual_seed(5)
    before = torch.random.get_rng_state()
    weights = wrapper("un-cnn")(device="cpu").network.blocks[0][0].weight.flatten()[:4]
    assert torch.equal(before, torch.random.get_rng_state())
    assert torch.allclose(weights, torch.tensor([-0.00083187, 0.05960484, -0.09144946, -0.08177100]), atol=1e-6)


def test_simclr_box_is_kept_for_large_volumes():
    from frozenmri.encoders.simclr import BOX, NeuroSimCLR

    assert tuple(b.stop - b.start for b in BOX) == NeuroSimCLR.size


def test_zscore_inside_a_region():
    x = torch.tensor([0.0, 2.0, 4.0, 0.0])
    assert zscore(x, x != 0).tolist() == [0, -1, 1, 0]
    assert abs(float(zscore(x).mean())) < 1e-7


@pytest.mark.parametrize("step", intensity.STEPS)
def test_intensity_steps_remove_scale_and_offsets(step, scan):
    volume, mask = scan
    out = intensity.apply(step, volume, mask)
    assert out.dtype == np.float32 and not out[~mask].any()
    assert np.abs(out - intensity.apply(step, 3 * volume, mask)).max() < 0.02


def test_dividing_the_field_reduces_a_slow_trend(scan):
    volume, mask = scan
    trend = np.exp(np.linspace(-0.5, 0.5, volume.shape[1]))[None, :, None].astype(np.float32)

    def shift(correct):
        a, b = (correct(v) for v in (volume, volume * trend))
        return np.abs(a - b)[mask].mean() / a[mask].std()

    assert shift(lambda v: intensity.divide_field(v, mask, "cpu")) < 0.35 * shift(lambda v: v / v[mask].mean())
