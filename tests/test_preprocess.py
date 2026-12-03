import numpy as np
import pytest
from PIL import Image

from paiscan.preprocess import NORMALIZATIONS, load_gray, to_batch, window_grid, window_px


def test_window_px():
    assert window_px(0.04) == 300
    assert window_px(0.052) == 231
    with pytest.raises(ValueError):
        window_px(0)


GRIDS = [(440, 690, 231, 115), (440, 692, 300, 150), (100, 100, 40, 40), (50, 80, 200, 100)]


@pytest.mark.parametrize("h,w,win,stride", GRIDS)
def test_grid_covers_image(h, w, win, stride):
    boxes = window_grid(h, w, win, stride)
    cover = np.zeros((h, w), bool)
    for t, left, bh, bw in boxes:
        assert t >= 0 and left >= 0 and t + bh <= h and left + bw <= w
        cover[t : t + bh, left : left + bw] = True
    assert cover.all()
    assert len(set(boxes)) == len(boxes)


def test_grid_errors():
    with pytest.raises(ValueError):
        window_grid(10, 10, 0)


def test_to_batch_shape_and_norm():
    g = np.full((60, 80), 0.378, np.float32)
    x = to_batch(g, [(0, 0, 40, 40), (20, 40, 40, 40)], 32, "pai_dataset")
    assert x.shape == (2, 3, 32, 32)
    assert float(x.abs().max()) < 1e-5
    with pytest.raises(KeyError):
        to_batch(g, [(0, 0, 10, 10)], 8, "nope")
    assert set(NORMALIZATIONS) == {"pai_dataset", "imagenet"}


def test_load_gray_8_and_16_bit(tmp_path):
    a8 = np.arange(100, dtype=np.uint8).reshape(10, 10) * 2
    Image.fromarray(a8).save(tmp_path / "a.tif")
    g = load_gray(str(tmp_path / "a.tif"))
    assert g.max() == pytest.approx(198 / 255)
    a16 = np.arange(100, dtype=np.uint16).reshape(10, 10) * 600
    Image.fromarray(a16).save(tmp_path / "b.png")
    g16 = load_gray(str(tmp_path / "b.png"))
    assert 0 <= g16.min() and g16.max() == pytest.approx(1.0)
    Image.fromarray(np.stack([a8] * 3, -1)).save(tmp_path / "c.png")
    assert load_gray(str(tmp_path / "c.png")).shape == (10, 10)


def test_load_gray_palette_1bit_float(tmp_path):
    base = np.arange(64, dtype=np.uint8).reshape(8, 8) * 4
    Image.fromarray(base).convert("P").save(tmp_path / "p.png")
    gp = load_gray(str(tmp_path / "p.png"))
    assert abs(gp.mean() - base.mean() / 255) < 0.02
    Image.fromarray(base > 100).save(tmp_path / "b.png")
    assert load_gray(str(tmp_path / "b.png")).max() == pytest.approx(1.0)
    Image.fromarray(base.astype(np.float32) * 10).save(tmp_path / "f.tif")
    gf = load_gray(str(tmp_path / "f.tif"))
    assert gf.min() == 0 and gf.max() == pytest.approx(1.0)
    Image.fromarray(np.full((4, 4), 7, np.uint16)).save(tmp_path / "flat.png")
    assert load_gray(str(tmp_path / "flat.png")).max() == 0


def test_stride_larger_than_window_rejected():
    with pytest.raises(ValueError):
        window_grid(100, 100, 20, 30)
    with pytest.raises(ValueError):
        window_px(float("nan"))
