"""Unit tests for polygon zones, occupancy levels, class filters, and cooldowns."""

from core.tracker import Track
from core.zone_manager import PolygonZone, ZoneManager


def _trk(tid: int, cls_name: str, x: float, y: float) -> Track:
    return Track(
        track_id=tid,
        bbox=(x - 10.0, y - 30.0, x + 10.0, y),
        class_id=0 if cls_name == "person" else 2,
        class_name=cls_name,
        confidence=0.9,
        trajectory=[(x, y)],
    )


def test_zone_enter_exit_temporal_confirmation_and_class_filter() -> None:
    zone = PolygonZone(
        zone_id="z1",
        name="Lobby",
        points=((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)),
        normalized=True,
        allowed_classes=("person",),
        occupancy_warn_threshold=1,
        occupancy_high_threshold=2,
        min_confirm_frames=2,
        cooldown_sec=5.0,
    )
    mgr = ZoneManager(zones=[zone])

    # Frame 1 (t=1.0): person #1 inside, car #2 inside (car filtered out)
    s1 = mgr.update([_trk(1, "person", 500, 500), _trk(2, "car", 500, 500)], 1000, 1000, 1.0)
    assert s1.transitions == []  # needs 2 consecutive frames to confirm
    assert s1.zone_occupancy["z1"] == 0

    # Frame 2 (t=2.0): person #1 confirmed inside
    s2 = mgr.update([_trk(1, "person", 510, 500), _trk(2, "car", 510, 500)], 1000, 1000, 2.0)
    assert len(s2.transitions) == 1
    assert s2.transitions[0].event_type == "zone_enter"
    assert s2.transitions[0].track_id == 1
    assert s2.zone_occupancy["z1"] == 1
    assert s2.zone_levels["z1"] == "warning"

    # Frame 3 & 4 (t=3.0, 4.0): person #1 exits -> needs 2 frames outside
    s3 = mgr.update([_trk(1, "person", 50, 50)], 1000, 1000, 3.0)
    assert s3.transitions == []
    s4 = mgr.update([_trk(1, "person", 40, 40)], 1000, 1000, 4.0)
    assert len(s4.transitions) == 1
    assert s4.transitions[0].event_type == "zone_exit"
    assert s4.zone_occupancy["z1"] == 0
    assert s4.zone_levels["z1"] == "normal"


def test_zone_cooldown_suppresses_rapid_reentry_events() -> None:
    zone = PolygonZone(
        zone_id="z2",
        name="Entry",
        points=((0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)),
        normalized=True,
        min_confirm_frames=1,
        cooldown_sec=10.0,
    )
    mgr = ZoneManager(zones=[zone])

    # Enter at t=1.0 -> emitted
    s1 = mgr.update([_trk(7, "person", 100, 100)], 1000, 1000, 1.0)
    assert len(s1.transitions) == 1

    # Exit at t=2.0 -> emitted
    s2 = mgr.update([_trk(7, "person", 900, 900)], 1000, 1000, 2.0)
    assert len(s2.transitions) == 1

    # Re-enter at t=4.0 (< cooldown 10s since t=1.0) -> suppressed
    s3 = mgr.update([_trk(7, "person", 100, 100)], 1000, 1000, 4.0)
    assert s3.transitions == []
    assert s3.zone_occupancy["z2"] == 1
