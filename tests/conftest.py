import numpy as np
import pytest


@pytest.fixture
def scene():
    frame = np.full((60, 80, 3), 200, np.uint8)
    bg = np.full((60, 80, 3), 30, np.uint8)
    mask = np.zeros((60, 80), np.float32)
    mask[10:50, 25:45] = 1
    return frame, mask, bg
