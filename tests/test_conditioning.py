import numpy as np
from PIL import Image

from worldgen.conditioning import auto_canny, canny_edges, depth_to_image, edge_density, normalize_depth, resize_square


def test_canny_edges_three_channel_binary(rgb_image):
    edges = canny_edges(rgb_image)
    arr = np.asarray(edges)
    assert arr.shape == (64, 64, 3)
    assert set(np.unique(arr)).issubset({0, 255})
    assert (arr[..., 0] == arr[..., 1]).all()
    # the bright square's border must be detected
    assert arr[16, 16:48, 0].sum() > 0 or arr[15, 16:48, 0].sum() > 0


def test_edge_density_in_unit_range(rgb_image):
    d = edge_density(canny_edges(rgb_image))
    assert 0.0 < d < 0.5
    assert edge_density(Image.new("RGB", (8, 8))) == 0.0


def test_auto_canny_runs_on_flat_image():
    flat = Image.new("RGB", (32, 32), (128, 128, 128))
    assert edge_density(auto_canny(flat)) == 0.0


def test_resize_square_center_crops():
    img = Image.fromarray(np.arange(40 * 20 * 3, dtype=np.uint8).reshape(20, 40, 3))
    out = resize_square(img, 16)
    assert out.size == (16, 16)


def test_normalize_depth_scales_to_uint8():
    d = np.array([[0.0, 1.0], [2.0, 4.0]], np.float32)
    n = normalize_depth(d)
    assert n.dtype == np.uint8 and n.min() == 0 and n.max() == 255
    assert normalize_depth(np.ones((2, 2))).sum() == 0
    assert depth_to_image(d).size == (2, 2)
