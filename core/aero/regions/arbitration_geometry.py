"""Source-coordinate polygon measurements using installed Shapely (no raster/bbox IoU).

Invalid polygons are retained and deferred, never silently repaired. Major-axis
alignment is a geometric proxy, not a text baseline. Nearly square rectangles
have no reliable major axis and return null orientation/alignment.
"""
from dataclasses import dataclass
import math

import numpy as np
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree
from shapely.errors import GEOSException

from core.aero.regions.arbitration import PolygonRelation


class HardLimit(Exception):
    pass


class GeometryBudget:
    """Counts calls into polygon geometry: construction, validation, area,
    bounds, centroid, MRR, intersection, union, equality. No hidden repair.
    STRtree/bbox query work has separate pair/candidate limits.
    """
    def __init__(self, limit):
        self.limit = limit
        self.operations = 0

    def call(self, fn, *args):
        if self.operations >= self.limit:
            raise HardLimit('max_polygon_operations')
        self.operations += 1
        return fn(*args)


@dataclass
class PreparedPolygon:
    polygon: object
    area: float
    bounds: tuple
    centroid: tuple
    angle: float | None
    width: float
    height: float
    points: np.ndarray


def prepare_polygon(points, config, budget):
    if len(points) > config.max_vertices_per_candidate:
        raise HardLimit('max_vertices_per_candidate')
    try:
        arr = np.asarray(points, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 3 or not np.isfinite(arr).all():
            return None, 'malformed_or_nonfinite'
        p = budget.call(Polygon, arr)
        if not budget.call(lambda: p.is_valid):
            return None, 'invalid_or_self_intersecting'
        area = budget.call(lambda: p.area)
        if area <= 0:
            return None, 'zero_area'
        bounds = budget.call(lambda: p.bounds)
        center = budget.call(lambda: p.centroid)
        rect = budget.call(lambda: p.minimum_rotated_rectangle)
        corners = np.asarray(rect.exterior.coords)[:4]
        edges = np.roll(corners, -1, axis=0) - corners
        lengths = np.linalg.norm(edges, axis=1)
        long = int(np.argmax(lengths))
        width, height = float(max(lengths)), float(min(lengths))
        angle = math.degrees(math.atan2(edges[long, 1], edges[long, 0])) % 180
        if width / height < config.axis_min_aspect:
            angle = None
        return PreparedPolygon(p, area, bounds, (center.x, center.y), angle, width, height, arr), None
    except (ValueError, TypeError, GEOSException):
        return None, 'geometry_error'


def spatial_pairs(prepared, partitions, proximity_ratio, stats):
    """STRtree per image/frame. Bbox expansion is broad-phase only.

    One query at a time limits temporary hits to O(N), instead of allocating the
    full pair matrix. Rows and hits are sorted for deterministic iteration.
    """
    for partition in sorted(partitions):
        refs = sorted(r for r in partitions[partition] if r in prepared)
        if not refs:
            continue
        tree = STRtree([prepared[r].polygon for r in refs])
        for i, ref in enumerate(refs):
            p = prepared[ref]
            margin = proximity_ratio * p.height
            x0, y0, x1, y1 = p.bounds
            hits = sorted(int(j) for j in tree.query(box(x0-margin, y0-margin, x1+margin, y1+margin)))
            stats['spatial_hits'] += len(hits)
            for j in hits:
                if j <= i:
                    continue
                yield ref, refs[j]


def polygon_measurements(a, b, budget):
    intersection = budget.call(a.polygon.intersection, b.polygon)
    union = budget.call(a.polygon.union, b.polygon)
    inter_area = budget.call(lambda: intersection.area)
    union_area = budget.call(lambda: union.area)
    exact = budget.call(a.polygon.equals, b.polygon)
    distance = math.dist(a.centroid, b.centroid)
    delta = None
    projected = None
    alignment = None
    gap = None
    if a.angle is not None and b.angle is not None:
        delta = abs(a.angle-b.angle)
        delta = min(delta, 180-delta)
        theta = math.radians(a.angle)
        u = np.array((math.cos(theta), math.sin(theta)))
        v = np.array((-u[1], u[0]))
        au, bu = a.points @ u, b.points @ u
        av, bv = a.points @ v, b.points @ v
        overlap = max(0., min(max(au),max(bu))-max(min(au),min(bu)))
        projected = float(overlap / min(max(au)-min(au),max(bu)-min(bu)))
        alignment = float(abs(np.dot(np.subtract(a.centroid,b.centroid),v))/min(a.height,b.height))
        gap = float(max(0., max(min(au),min(bu))-min(max(au),max(bu)))/min(a.height,b.height))
        cross_overlap = float(max(0.,min(max(av),max(bv))-max(min(av),min(bv))) /
                              min(max(av)-min(av),max(bv)-min(bv)))
    else:
        cross_overlap = None
    return {'intersection_area': inter_area, 'union_area': union_area,
            'iou': inter_area/union_area if union_area else 0.,
            'ios': inter_area/min(a.area,b.area),
            'area_ratio': min(a.area,b.area)/max(a.area,b.area),
            'containment_a': inter_area/a.area, 'containment_b': inter_area/b.area,
            'centroid_distance': distance, 'orientation_difference_deg': delta,
            'projected_overlap': projected, 'cross_axis_overlap': cross_overlap,
            'major_axis_alignment_height_ratio': alignment, 'gap_height_ratio': gap,
            'relative_height': min(a.height,b.height)/max(a.height,b.height),
            'relative_width': min(a.width,b.width)/max(a.width,b.width),
            'exact_geometry': bool(exact), 'axis_is_baseline_proxy': True}


def classify_relation(m, ca, cb, boundaries, config):
    ba, bb = boundaries
    clipped = ba['potentially_clipped'] or bb['potentially_clipped']
    padded = ba['candidate_intersects_padding'] or bb['candidate_intersects_padding']
    aligned = (m['orientation_difference_deg'] is not None
               and m['orientation_difference_deg'] <= config.orientation_tolerance_deg
               and m['major_axis_alignment_height_ratio'] <= config.alignment_height_ratio)
    if m['exact_geometry']:
        return PolygonRelation('exact_duplicate', m, ('equal_source_polygons',), False, False)
    if (m['iou'] >= config.near_iou and m['area_ratio'] >= config.near_area_ratio
            and aligned and not clipped and not padded):
        return PolygonRelation('near_duplicate', m, ('high_polygon_overlap_and_consistent_axes',), False, False)
    if m['ios'] >= config.containment_ios:
        if m['area_ratio'] < config.granularity_area_ratio:
            kind, reason = 'granularity_conflict', 'suspected_overmerge_or_fragment; no semantic conclusion'
        else:
            kind, reason = 'containment', 'containment_does_not_establish_redundancy'
        return PolygonRelation(kind, m, (reason,), True, True)
    # Complement is only a hypothesis at different tile boundaries, never grouped.
    if (ca.tile_id != cb.tile_id and clipped and aligned
            and m['gap_height_ratio'] <= config.proximity_height_ratio
            and m['relative_height'] >= config.near_area_ratio):
        return PolygonRelation('complementary_fragments', m, ('cross_tile_boundary_alignment_hypothesis',), True, True)
    if m['intersection_area'] > 0:
        kind = 'ambiguous' if m['iou'] >= config.near_iou else 'partial_overlap'
        return PolygonRelation(kind, m, ('overlap_without_complete_duplicate_evidence',), True, True)
    return PolygonRelation('independent', m, ('no_polygon_intersection_or_complement_evidence',), False, False)
