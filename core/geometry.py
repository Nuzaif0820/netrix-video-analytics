"""2D geometry helpers for frame-relative polygons, virtual lines, and direction math."""

import math
from typing import Iterable, List, Optional, Sequence, Tuple

Point = Tuple[float, float]


def normalized_to_pixel(point: Point, width: int, height: int) -> Point:
    """Convert normalized [0, 1] coordinates to pixel coordinates."""
    return (float(point[0]) * float(width), float(point[1]) * float(height))


def pixel_to_normalized(point: Point, width: int, height: int) -> Point:
    """Convert pixel coordinates to normalized [0, 1] coordinates."""
    if width <= 0 or height <= 0:
        return (0.0, 0.0)
    return (float(point[0]) / float(width), float(point[1]) / float(height))


def resolve_points(
    points: Sequence[Point],
    width: int,
    height: int,
    normalized: bool = True,
) -> List[Point]:
    """Resolve a sequence of points into pixel coordinates."""
    if not normalized:
        return [(float(x), float(y)) for x, y in points]
    return [normalized_to_pixel(pt, width, height) for pt in points]


def cross_product(o: Point, a: Point, b: Point) -> float:
    """Compute 2D cross product (OA x OB)."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def point_on_segment(point: Point, seg_a: Point, seg_b: Point, eps: float = 1e-6) -> bool:
    """Return True if point lies on closed segment [seg_a, seg_b] within tolerance."""
    if abs(cross_product(seg_a, seg_b, point)) > eps * max(1.0, math.hypot(seg_b[0] - seg_a[0], seg_b[1] - seg_a[1])):
        return False
    min_x = min(seg_a[0], seg_b[0]) - eps
    max_x = max(seg_a[0], seg_b[0]) + eps
    min_y = min(seg_a[1], seg_b[1]) - eps
    max_y = max(seg_a[1], seg_b[1]) + eps
    return min_x <= point[0] <= max_x and min_y <= point[1] <= max_y


def point_in_polygon(point: Point, polygon: Sequence[Point], include_boundary: bool = True) -> bool:
    """Determine if a point lies inside (or optionally on the boundary of) a polygon."""
    n = len(polygon)
    if n < 3:
        return False

    for i in range(n):
        a = polygon[i]
        b = polygon[(i + 1) % n]
        if point_on_segment(point, a, b):
            return include_boundary

    px, py = point
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = (yi > py) != (yj > py)
        if intersects:
            x_intersect = (xj - xi) * (py - yi) / (yj - yi) + xi
            if px < x_intersect:
                inside = not inside
        j = i
    return inside


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point, eps: float = 1e-6) -> bool:
    """Return True if closed segments [p1, p2] and [q1, q2] intersect."""
    d1 = cross_product(q1, q2, p1)
    d2 = cross_product(q1, q2, p2)
    d3 = cross_product(p1, p2, q1)
    d4 = cross_product(p1, p2, q2)

    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and (
        (d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)
    ):
        return True

    if abs(d1) <= eps and point_on_segment(p1, q1, q2, eps):
        return True
    if abs(d2) <= eps and point_on_segment(p2, q1, q2, eps):
        return True
    if abs(d3) <= eps and point_on_segment(q1, p1, p2, eps):
        return True
    if abs(d4) <= eps and point_on_segment(q2, p1, p2, eps):
        return True
    return False


def line_side(point: Point, line_start: Point, line_end: Point) -> float:
    """Return signed orientation value relative to directed line (line_start -> line_end)."""
    return cross_product(line_start, line_end, point)


def segment_crosses_line(
    prev_point: Point,
    curr_point: Point,
    line_start: Point,
    line_end: Point,
    eps: float = 1e-6,
) -> Optional[str]:
    """Detect whether movement from prev_point to curr_point crosses the virtual line.

    Returns:
        'positive' if crossing from negative side to positive side of directed line,
        'negative' if crossing from positive side to negative side,
        None if no strict crossing occurred.
    """
    if math.hypot(curr_point[0] - prev_point[0], curr_point[1] - prev_point[1]) <= eps:
        return None

    if not segments_intersect(prev_point, curr_point, line_start, line_end, eps=eps):
        return None

    side_prev = line_side(prev_point, line_start, line_end)
    side_curr = line_side(curr_point, line_start, line_end)

    if side_prev < -eps and side_curr >= -eps and side_curr > eps:
        return "positive"
    if side_prev > eps and side_curr <= eps and side_curr < -eps:
        return "negative"
    # Handle cases starting exactly on the line and moving distinctly to one side
    if abs(side_prev) <= eps:
        if side_curr > eps:
            return "positive"
        if side_curr < -eps:
            return "negative"
    return None


def vector_alignment(vec_a: Point, vec_b: Point) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two 2D vectors."""
    mag_a = math.hypot(vec_a[0], vec_a[1])
    mag_b = math.hypot(vec_b[0], vec_b[1])
    if mag_a <= 1e-9 or mag_b <= 1e-9:
        return 0.0
    dot = vec_a[0] * vec_b[0] + vec_a[1] * vec_b[1]
    return max(-1.0, min(1.0, dot / (mag_a * mag_b)))


def displacement_vector(points: Iterable[Point]) -> Optional[Point]:
    """Return net (dx, dy) from the first to last point in a trajectory."""
    pts = list(points)
    if len(pts) < 2:
        return None
    return (pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
