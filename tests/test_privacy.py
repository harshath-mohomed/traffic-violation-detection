import numpy as np
import pytest

from tvd.detector import select_ids
from tvd.privacy import blur_regions


def noisy():
    return np.random.default_rng(0).integers(0, 255, (100, 100, 3), dtype=np.uint8)


def test_blur_changes_box_only():
    img = noisy()
    orig = img.copy()
    blur_regions(img, [(40, 40, 60, 60)], pad=0)
    assert not np.array_equal(img[40:60, 40:60], orig[40:60, 40:60])
    assert np.array_equal(img[:30], orig[:30])          # far outside the box: untouched


def test_blur_handles_edges_and_bad_boxes():
    img = noisy()
    blur_regions(img, [(-20, -20, 10, 10), (90, 90, 200, 200), (50, 50, 50, 50)])


def test_select_ids():
    assert set(select_ids(["car"]).values()) == {"car", "person"}
    assert "bicycle" in select_ids(["car", "bicycle"]).values()
    with pytest.raises(ValueError):
        select_ids(["spaceship"])
