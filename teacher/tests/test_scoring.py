import math

from teacher.scoring import (
    box_distance_px,
    grid_to_pixels,
    logprob_payload,
    sample_stats,
    score_point,
    target_of,
)


class FakeLogprob:
    def __init__(self, logprob):
        self.logprob = logprob


class FakeCompletion:
    def __init__(self, text, token_ids, logprobs):
        self.text = text
        self.token_ids = token_ids
        self.logprobs = logprobs


def test_target_of_prefers_bbox_then_point():
    assert target_of({"bbox_xyxy": [1, 2, 3, 4], "point": [5, 6]}) == (
        "bbox",
        [1.0, 2.0, 3.0, 4.0],
    )
    assert target_of({"bbox_xyxy": None, "point": [5, 6]}) == ("point", [5.0, 6.0])
    assert target_of({"bbox_xyxy": None, "point": None}) is None
    assert target_of({"drag_start": [1, 2], "drag_end": [3, 4]}) is None


def test_grid_to_pixels_uses_image_size():
    assert grid_to_pixels((500, 250), (800, 600)) == (400.0, 150.0)


def test_box_distance_is_zero_inside_and_positive_outside():
    bbox = [100.0, 200.0, 300.0, 600.0]
    assert box_distance_px((200.0, 400.0), bbox) == 0.0
    assert box_distance_px((100.0, 200.0), bbox) == 0.0
    assert box_distance_px((310.0, 400.0), bbox) == 10.0
    assert box_distance_px((90.0, 190.0), bbox) == math.hypot(10.0, 10.0)


def test_score_point_bbox_hit_rule_matches_harness():
    target = ("bbox", [100.0, 200.0, 300.0, 600.0])
    image_wh = [1000, 800]
    # grid (200, 500) -> pixel (200, 400), inside
    assert score_point((200, 500), target, image_wh, 20.0) == (True, 0.0)
    # grid (100, 250) -> pixel (100, 200), the inclusive top-left corner
    assert score_point((100, 250), target, image_wh, 20.0) == (True, 0.0)
    hit, distance = score_point((310, 500), target, image_wh, 20.0)
    assert not hit
    assert distance == 10.0
    assert score_point(None, target, image_wh, 20.0) == (False, None)


def test_score_point_point_target_uses_tolerance():
    target = ("point", [400.0, 300.0])
    image_wh = [800, 600]
    # grid (500, 500) -> pixel (400, 300), exact
    assert score_point((500, 500), target, image_wh, 20.0) == (True, 0.0)
    # grid (525, 500) -> pixel (420, 300), 20 px away
    hit, distance = score_point((525, 500), target, image_wh, 20.0)
    assert hit
    assert distance == 20.0
    hit, distance = score_point((526, 500), target, image_wh, 20.0)
    assert not hit
    assert distance > 20.0


def test_sample_stats_counts_pass_at_k_and_share():
    assert sample_stats([True, False, False]) == (True, 1 / 3)
    assert sample_stats([False, False, False]) == (False, 0.0)
    assert sample_stats([True, True]) == (True, 1.0)
    assert sample_stats([]) == (False, 0.0)


def test_logprob_payload_keeps_token_order_and_sorts_topk():
    completion = FakeCompletion(
        text='{"x": 1, "y": 2}',
        token_ids=[10, 11, 12],
        logprobs=[
            {10: FakeLogprob(-0.1), 99: FakeLogprob(-1.0), 98: FakeLogprob(-2.0)},
            {97: FakeLogprob(-0.5), 11: FakeLogprob(-0.2)},
            {12: FakeLogprob(-0.05)},
        ],
    )
    payload = logprob_payload(completion)
    assert payload["answer_token_ids"] == [10, 11, 12]
    assert payload["topk_token_ids"] == [[10, 99, 98], [11, 97], [12]]
    assert payload["topk_logprobs"] == [[-0.1, -1.0, -2.0], [-0.2, -0.5], [-0.05]]


def test_logprob_payload_caps_topk_and_handles_missing_logprobs():
    completion = FakeCompletion(
        text="x",
        token_ids=[1],
        logprobs=[{index: FakeLogprob(-float(index)) for index in range(5)}],
    )
    payload = logprob_payload(completion, top_k=2)
    assert payload["topk_token_ids"] == [[0, 1]]
    assert payload["topk_logprobs"] == [[0.0, -1.0]]

    bare = FakeCompletion(text="x", token_ids=[1, 2], logprobs=None)
    payload = logprob_payload(bare)
    assert payload["answer_token_ids"] == [1, 2]
    assert payload["topk_token_ids"] == []
    assert payload["topk_logprobs"] == []
