import numpy as np
import pytest

from purecut.analyzers.tiling import find_small, merge_boxes, tiles


def squares(img):
    h, w = img.shape[:2]
    out = []
    for channel in range(3):
        y, x = np.where(img[:, :, channel] > 0)
        if not len(x):
            continue
        dx, dy = int(x.max() - x.min() + 1), int(y.max() - y.min() + 1)
        if max(dx / w, dy / h) >= 0.1:
            score = 0.8 if dx == dy else 0.95  # even a confident fragment should lose to the complete square
            out.append((score, (int(x.min()) / w, int(y.min()) / h, dx / w, dy / h)))
    return out


@pytest.mark.parametrize("width,height,grid,overlap", [(321, 181, 2, 0.15), (103, 67, 3, 0), (19, 21, 4, 0.25), (1, 5, 3, 0.15)])
def test_odd_frame_coverage(width, height, grid, overlap):
    covered = np.zeros((height, width), bool)
    for x, y, w, h in tiles(width, height, grid, overlap):
        assert 0 <= x < x + w <= width and 0 <= y < y + h <= height
        covered[y : y + h, x : x + w] = True
    assert covered.all()


@pytest.mark.parametrize("x,y", [(155, 120), (93, 93), (110, 40), (0, 0)])
def test_small_square_and_seams(x, y):
    img = np.zeros((200, 200, 3), np.uint8)
    img[y : y + 14, x : x + 14, 0] = 255
    assert squares(img) == []
    (score, box), = find_small(squares, img)
    assert score == 0.8
    assert box == pytest.approx((x / 200, y / 200, 0.07, 0.07))


def test_keep_only_sighting_even_at_inner_edge():
    img = np.zeros((200, 200, 3), np.uint8)
    img[20:34, 86:100, 1] = 255
    (_, box), = find_small(squares, img, overlap=0)
    assert box == pytest.approx((0.43, 0.1, 0.07, 0.07))


def test_whole_frame_and_tiles():
    img = np.zeros((200, 200, 3), np.uint8)
    img[70:130, 70:130, 1] = 255
    img[135:149, 145:159, 2] = 255
    detections = find_small(squares, img)
    assert len(detections) == 2
    assert detections[0][1] == pytest.approx((0.35, 0.35, 0.3, 0.3))
    assert detections[1][1] == pytest.approx((0.725, 0.675, 0.07, 0.07))
    assert find_small(squares, img, grid=1) == squares(img)


def test_score_order_and_suppression():
    boxes = [(0, 0, 0.2, 0.2), (0.01, 0, 0.2, 0.2), (0.7, 0.7, 0.2, 0.2)]
    assert merge_boxes(boxes, [0.6, 0.9, 0.7]) == [1, 2]
    assert merge_boxes([], []) == []
