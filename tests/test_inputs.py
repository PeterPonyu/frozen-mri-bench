import numpy as np
import pytest

from frozenmri.inputs import UnusableScan, crop, head_centre, load_scan
from frozenmri.synthetic import head, save


def test_scan_is_reoriented_and_resampled(tmp_path):
    spacing = (0.9, 1.0, 1.2)
    save(tmp_path / "a.nii.gz", head(shape=(200, 220, 190), spacing=spacing), spacing, axes="PIR")
    volume, mask = load_scan(tmp_path / "a.nii.gz")
    assert volume.shape == (181, 220, 228) and volume.dtype == np.float32 and volume.min() == 0
    top = np.flatnonzero(mask.any(axis=(0, 1)))[-1]
    assert abs(top - (190 * 1.2 / 2 + 14 + 88)) <= 2  # the phantom's skin is 102 mm above its middle
    assert 0.9 < mask.sum() / (4 / 3 * np.pi * 74 * 93 * 88) < 1.2


def test_stored_voxels_are_kept(tmp_path):
    original = head(shape=(200, 220, 190), spacing=(0.9, 1.0, 1.2))
    save(tmp_path / "a.nii.gz", original, (0.9, 1.0, 1.2), axes="LAS")
    volume, _ = load_scan(tmp_path / "a.nii.gz", resample=False)
    assert np.array_equal(volume, np.round(original))


def test_one_millimetre_scans_are_not_interpolated(tmp_path):
    original = head()
    save(tmp_path / "a.nii.gz", original, (1.01, 1.0, 0.99))
    assert np.array_equal(load_scan(tmp_path / "a.nii.gz")[0], np.round(original))


def test_scans_that_miss_part_of_the_head_are_refused(tmp_path):
    save(tmp_path / "slab.nii.gz", head(shape=(180, 220, 139)))
    with pytest.raises(UnusableScan) as refused:
        load_scan(tmp_path / "slab.nii.gz")
    assert refused.value.reason == "coverage"
    save(tmp_path / "empty.nii.gz", np.zeros((180, 220, 180)))
    with pytest.raises(UnusableScan) as refused:
        load_scan(tmp_path / "empty.nii.gz")
    assert refused.value.reason == "mask"


def test_centre_ignores_the_neck():
    mask = np.zeros((100, 120, 220), dtype=bool)
    mask[20:80, 30:90, 100:200] = True  # head
    mask[60:100, 80:120, :100] = True  # neck, off to one side
    assert head_centre(mask).tolist() == [49.5, 59.5, 199 - 82]


def test_crop_is_padded_with_zeros():
    volume = np.arange(1, 1 + 10 * 12 * 14, dtype=np.float32).reshape(10, 12, 14)
    out = crop(volume, np.array([2, 6, 13]), 8)
    assert out.shape == (8, 8, 8)
    assert np.array_equal(out[2:, :, :5], volume[0:6, 2:10, 9:14])
    assert not out[:2].any() and not out[:, :, 5:].any()
