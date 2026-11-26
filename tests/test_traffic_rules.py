"""Unit tests for experimental traffic rules (wrong-way, stop-line, signal state, congestion)."""

import numpy as np

from core.tracker import Track
from core.traffic_rules import (
    LaneConfig,
    SignalRegionConfig,
    StopLineConfig,
    TrafficRuleEvaluator,
    estimate_signal_state,
)


def _veh_track(tid: int, cls_name: str, pts: list[tuple[float, float]]) -> Track:
    cx, cy = pts[-1]
    return Track(
        track_id=tid,
        bbox=(cx - 15.0, cy - 30.0, cx + 15.0, cy),
        class_id=2,
        class_name=cls_name,
        confidence=0.9,
        trajectory=pts,
        age_frames=len(pts),
    )


def test_wrong_way_requires_temporal_confirmation_and_ignores_normal_flow() -> None:
    lane = LaneConfig(
        lane_id="l1",
        name="Southbound",
        polygon=((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)),
        expected_direction=(0.0, 1.0),  # moving downward (+y) is valid
        normalized=True,
    )
    evaluator = TrafficRuleEvaluator(
        lanes=[lane],
        temporal_confirm_frames=2,
        min_displacement_norm=0.03,
    )

    # Track 1 moves downward (valid direction) -> no wrong-way candidate
    r_ok = evaluator.evaluate(
        [_veh_track(1, "car", [(500.0, 200.0), (500.0, 320.0)])],
        frame=None,
        frame_width=1000,
        frame_height=1000,
        timestamp_sec=1.0,
    )
    assert r_ok.candidates == []

    # Track 2 moves upward (wrong-way) -> needs 2 consecutive frames
    r_w1 = evaluator.evaluate(
        [_veh_track(2, "car", [(500.0, 600.0), (500.0, 500.0)])],
        frame=None,
        frame_width=1000,
        frame_height=1000,
        timestamp_sec=2.0,
    )
    assert r_w1.candidates == []

    r_w2 = evaluator.evaluate(
        [_veh_track(2, "car", [(500.0, 600.0), (500.0, 500.0), (500.0, 420.0)])],
        frame=None,
        frame_width=1000,
        frame_height=1000,
        timestamp_sec=3.0,
    )
    assert len(r_w2.candidates) == 1
    assert r_w2.candidates[0].event_type == "wrong_way_candidate"
    assert r_w2.candidates[0].track_id == 2


def test_stop_line_and_signal_state_gating() -> None:
    sline = StopLineConfig(
        line_id="stop1",
        name="Main Stop",
        start=(0.1, 0.6),
        end=(0.9, 0.6),
        normalized=True,
    )
    # 1. Unvalidated or uncertain signal -> emits stop_line_candidate, NEVER red_light_candidate
    sig_unval = SignalRegionConfig(
        region_id="sig",
        name="Signal",
        bbox=(0.8, 0.05, 0.9, 0.2),
        enabled=True,
        validated=False,
    )
    frame_red = np.zeros((1000, 1000, 3), dtype=np.uint8)
    frame_red[50:200, 800:900] = (0, 0, 255)  # BGR pure red in ROI

    assert estimate_signal_state(frame_red, sig_unval) == "unvalidated"
    ev_unval = TrafficRuleEvaluator(stop_lines=[sline], signal_region=sig_unval)
    res_unval = ev_unval.evaluate(
        [_veh_track(10, "car", [(500.0, 550.0), (500.0, 650.0)])],
        frame=frame_red,
        frame_width=1000,
        frame_height=1000,
        timestamp_sec=1.0,
    )
    assert len(res_unval.candidates) == 1
    assert res_unval.candidates[0].event_type == "stop_line_candidate"

    # 2. Uncertain signal (ambiguous/black frame) -> emits stop_line_candidate, NEVER red_light_candidate
    sig_val = SignalRegionConfig(
        region_id="sig",
        name="Signal",
        bbox=(0.8, 0.05, 0.9, 0.2),
        enabled=True,
        validated=True,
    )
    frame_dark = np.zeros((1000, 1000, 3), dtype=np.uint8)
    assert estimate_signal_state(frame_dark, sig_val) == "uncertain"

    # 3. Validated + clear RED signal -> emits red_light_candidate
    assert estimate_signal_state(frame_red, sig_val) == "red"
    ev_val = TrafficRuleEvaluator(stop_lines=[sline], signal_region=sig_val)
    res_red = ev_val.evaluate(
        [_veh_track(11, "truck", [(500.0, 550.0), (500.0, 650.0)])],
        frame=frame_red,
        frame_width=1000,
        frame_height=1000,
        timestamp_sec=2.0,
    )
    assert len(res_red.candidates) == 1
    assert res_red.candidates[0].event_type == "red_light_candidate"


def test_congestion_proxy_candidate() -> None:
    lane = LaneConfig(
        lane_id="l_cong",
        name="Approach Lane",
        polygon=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
        expected_direction=(0.0, 1.0),
        congestion_threshold=2,
    )
    evaluator = TrafficRuleEvaluator(
        lanes=[lane],
        temporal_confirm_frames=2,
        enable_wrong_way=False,
        enable_stop_line=False,
        enable_congestion=True,
    )
    tracks = [_veh_track(1, "car", [(200.0, 200.0)]), _veh_track(2, "bus", [(400.0, 300.0)])]

    r1 = evaluator.evaluate(tracks, None, 1000, 1000, 1.0)
    assert r1.candidates == []
    r2 = evaluator.evaluate(tracks, None, 1000, 1000, 2.0)
    assert len(r2.candidates) == 1
    assert r2.candidates[0].event_type == "congestion_candidate"
