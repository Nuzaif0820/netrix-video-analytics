"""Unit tests for 2D geometry helpers (inside, outside, boundary, crossings)."""

import math

from core.geometry import (
    normalized_to_pixel,
    pixel_to_normalized,
    point_in_polygon,
    segment_crosses_line,
    segments_intersect,
    vector_alignment,
)


def test_point_in_polygon_inside_outside_and_boundary() -> None:
    square = [(10.0, 10.0), (110.0, 10.0), (110.0, 110.0), (10.0, 110.0)]

    assert point_in_polygon((50.0, 50.0), square) is True
    assert point_in_polygon((5.0, 50.0), square) is False
    assert point_in_polygon((150.0, 150.0), square) is False

    # Boundary points (edge and vertex)
    assert point_in_polygon((10.0, 60.0), square, include_boundary=True) is True
    assert point_in_polygon((10.0, 60.0), square, include_boundary=False) is False
    assert point_in_polygon((10.0, 10.0), square, include_boundary=True) is True


def test_segment_intersection_and_line_crossing_direction() -> None:
    line_a = (0.0, 100.0)
    line_b = (200.0, 100.0)

    assert segments_intersect((100.0, 50.0), (100.0, 150.0), line_a, line_b) is True
    assert segments_intersect((100.0, 20.0), (100.0, 80.0), line_a, line_b) is False

    # Directed line (0,100)->(200,100): y=50 has negative cross, y=150 has positive cross
    assert segment_crosses_line((100.0, 50.0), (100.0, 150.0), line_a, line_b) == "positive"
    assert segment_crosses_line((100.0, 150.0), (100.0, 50.0), line_a, line_b) == "negative"
    # Zero movement does not cross
    assert segment_crosses_line((100.0, 100.0), (100.0, 100.0), line_a, line_b) is None


def test_coordinate_normalization_and_vector_alignment() -> None:
    px = normalized_to_pixel((0.5, 0.25), 1280, 720)
    assert px == (640.0, 180.0)
    assert pixel_to_normalized(px, 1280, 720) == (0.5, 0.25)

    assert math.isclose(vector_alignment((0.0, 10.0), (0.0, 5.0)), 1.0)
    assert math.isclose(vector_alignment((0.0, 10.0), (0.0, -5.0)), -1.0)
    assert math.isclose(vector_alignment((10.0, 0.0), (0.0, 10.0)), 0.0)
