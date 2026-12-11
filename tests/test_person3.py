"""Edge cases for the geometry/consistency/overlay work assigned to person 3."""
import math

import pytest
from PIL import Image

from lab25.geometry import box_errors, iou, prediction_errors, wilson_ci
from lab25.overlay import draw_overlay
from lab25.pipeline import enforce_consistency


@pytest.mark.parametrize('box', [
    None, [], [0, 0, 100], [False, 0, 500, 500],
    [0, 0, math.nan, 500], [0, 0, math.inf, 500],
    [0, 0, 40, 50], [0, 0, 900, 1000],
    [100, 100, 100, 500], [500, 100, 100, 500],
])
def test_invalid_box_boundaries(box):
    assert box_errors(box)


@pytest.mark.parametrize('box', [None, [], [1, 1, 1, 2], [0, 0, math.nan, 100]])
def test_iou_invalid_box_is_zero(box):
    assert iou(box, [0, 0, 100, 100]) == 0


@pytest.mark.parametrize('fields,box', [
    ({'decision': 'APPROVE', 'abstain': True}, [100, 100, 500, 500]),
    ({'decision': 'abstain', 'abstain': False, 'abstain_reason': 'blur'}, None),
    ({'decision': 'REJECT', 'abstain': False}, [0, 0, 40.01, 50]),
    ({'decision': 'APPROVE'}, [0, 0, 899.99, 1000]),
    ({'decision': 'APPROVE'}, [0, 0, math.nan, 500]),
    ({'decision': 'maybe'}, [100, 100, 500, 500]),
    (None, None),
])
def test_consistency_produces_valid_abstention(fields, box):
    result = enforce_consistency(fields, box)
    assert result['decision'] == 'ABSTAIN'
    assert result['box_norm1000'] is None
    assert result['consistency_fix']
    assert prediction_errors({**result, 'image_id': 'test', 'category': 'damage',
                              'model_name': 'test', 'latency_ms': 1}) == []


@pytest.mark.parametrize('latency', [True, '1', 0, -1, math.nan, math.inf])
def test_prediction_rejects_invalid_latency(latency):
    result = enforce_consistency({'decision': 'REJECT', 'abstain': False},
                                 [100, 100, 500, 500])
    assert prediction_errors({**result, 'image_id': 'test', 'category': 'damage',
                              'model_name': 'test', 'latency_ms': latency})


def test_consistency_does_not_mutate_input():
    fields = {'decision': 'reject', 'abstain': False, 'rationale': 'Intact item'}
    box = [100.2, 100, 500, 500]
    result = enforce_consistency(fields, box)
    assert fields['decision'] == 'reject' and box[0] == 100.2
    assert result['box_norm1000'] == [100, 100, 500, 500]
    assert result['consistency_fix'] is None


def test_wilson_all_counts_are_probabilities():
    for n in (1, 3, 10):
        for k in range(n + 1):
            lo, hi = wilson_ci(k, n)
            assert 0 <= lo <= k / n <= hi <= 1


def test_overlay_without_boxes_keeps_source(tmp_path):
    source = tmp_path / 'source.png'
    Image.new('RGB', (100, 80), 'white').save(source)
    before = source.read_bytes()
    target = draw_overlay(source, None, None, tmp_path / 'nested' / 'overlay.png')
    assert source.read_bytes() == before
    with Image.open(target) as image:
        assert image.format == 'PNG' and image.size == (100, 80)
        assert image.getpixel((50, 40)) == (255, 255, 255)
