"""Phase 04 contracts. Geometry policy is provisional, not OCR calibration."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from typing import Protocol

from core.aero.regions.detection import DetectionCandidate, sha256_json

ARBITRATION_VERSION = 'aero-arbitration-04'
THRESHOLD_SOURCE = 'synthetic-policy-v1; uncalibrated; no GT accuracy claim'


class ConfidenceCalibrator(Protocol):
    """Future Phase 07 interface. Phase 04 never invokes or invents calibration."""
    def calibrate(self, detector_identity: dict, task: str, raw_score: float) -> float: ...


class Serializable:
    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class ArbitrationConfig(Serializable):
    near_iou: float = 0.90
    near_area_ratio: float = 0.90
    containment_ios: float = 0.98
    granularity_area_ratio: float = 0.65
    orientation_tolerance_deg: float = 5.0
    alignment_height_ratio: float = 0.25
    proximity_height_ratio: float = 0.5
    axis_min_aspect: float = 1.2
    max_candidates: int = 10000
    max_pairs: int = 100000
    max_polygon_operations: int = 300000
    max_vertices_per_candidate: int = 256
    max_group_size: int = 64
    advisory_seconds: float | None = 5.0
    threshold_provenance: str = THRESHOLD_SOURCE

    def __post_init__(self):
        for name in ('near_iou', 'near_area_ratio', 'containment_ios', 'granularity_area_ratio'):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(name)
        for name in ('orientation_tolerance_deg', 'alignment_height_ratio', 'proximity_height_ratio'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(name)
        if not math.isfinite(self.axis_min_aspect) or self.axis_min_aspect <= 1:
            raise ValueError('axis_min_aspect')
        for name in ('max_candidates', 'max_pairs', 'max_polygon_operations', 'max_vertices_per_candidate', 'max_group_size'):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(name)
        if self.max_group_size < 1:
            raise ValueError('max_group_size')
        if self.advisory_seconds is not None and (not math.isfinite(self.advisory_seconds) or self.advisory_seconds < 0):
            raise ValueError('advisory_seconds')

    @property
    def config_hash(self):
        return sha256_json(self.to_dict())


@dataclass(frozen=True)
class PolygonRelation(Serializable):
    relationship: str
    measurements: dict
    reasons: tuple
    uncertain: bool
    conflict: bool


@dataclass(frozen=True)
class CandidatePairEvidence(Serializable):
    pair_id: str
    a: str                         # scoped occurrence reference, not just candidate_id
    b: str
    original_candidate_ids: tuple
    image_sha256: str
    frame_id: int
    provenance: tuple
    relation: PolygonRelation
    evidence_refs: tuple


@dataclass(frozen=True)
class ArbitrationDecision(Serializable):
    decision_id: str
    candidate_refs: tuple
    original_candidate_ids: tuple
    image_sha256: str
    frame_id: int
    action: str
    representative: str | None
    alternatives: tuple
    pair_evidence_ids: tuple
    reasons: tuple
    uncertain: bool
    conflict: bool
    config_hash: str
    threshold_provenance: str
    provenance: tuple
    evidence_refs: tuple


@dataclass(frozen=True)
class CandidateGroup(Serializable):
    group_id: str
    members: tuple
    representative: str | None
    alternatives: tuple
    pair_evidence_ids: tuple
    confidence_pool: tuple
    uncertain: bool
    conflict_group_ids: tuple


@dataclass(frozen=True)
class ArbitrationExecutionReport(Serializable):
    state: str
    input_candidates: int
    prepared_candidates: int
    theoretical_pairs: int
    candidate_pairs_considered: int
    spatial_hits: int
    polygon_operations: int
    groups_produced: int
    duplicate_groups: int
    duplicate_members: int
    representative_count: int
    conflicts_preserved: int
    unresolved_candidates: int
    invalid_geometries: int
    relationship_counts: dict
    candidate_conservation: bool
    original_evidence_preserved: bool
    limiting_budgets: tuple
    advisory_exceeded: tuple
    seconds: float
    rss_before_bytes: int | None
    rss_after_bytes: int | None
    memory_note: str = 'process RSS snapshots, not peak or arbitration-only allocation'
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None


@dataclass(frozen=True)
class ArbitrationResult:
    state: str
    originals: tuple              # {ref, candidate: original serialized snapshot}
    groups: tuple
    pairs: tuple
    decisions: tuple
    unresolved_regions: tuple
    deferred_secondary_requests: tuple
    geometry_diagnostics: tuple
    config: ArbitrationConfig
    report: ArbitrationExecutionReport
    input_provenance: dict

    def to_dict(self):
        return deepcopy({'arbitration_version': ARBITRATION_VERSION, 'state': self.state,
                         'originals': list(self.originals),
                         'groups': [g.to_dict() for g in self.groups],
                         'pairs': [p.to_dict() for p in self.pairs],
                         'decisions': [d.to_dict() for d in self.decisions],
                         'unresolved_regions': list(self.unresolved_regions),
                         'deferred_secondary_requests': list(self.deferred_secondary_requests),
                         'geometry_diagnostics': list(self.geometry_diagnostics),
                         'config': self.config.to_dict(), 'config_hash': self.config.config_hash,
                         'report': self.report.to_dict(), 'input_provenance': self.input_provenance,
                         'calibration': {'interface': 'ConfidenceCalibrator', 'applied': False},
                         'dropped': []})

    def to_json(self, **kwargs):
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, **kwargs)


def candidate_from_dict(data):
    """Offline contract reader; no adapter/model imports."""
    d = deepcopy(data)
    for name in ('engine_polygon', 'normalized_polygon', 'source_polygon'):
        d[name] = tuple(tuple(p) for p in d[name])
    for name in ('engine_input_size', 'tile_output_size', 'evidence_refs', 'warnings'):
        d[name] = tuple(d.get(name, ()))
    for name in ('engine_bbox', 'source_bbox'):
        d[name] = tuple(d[name]) if d[name] is not None else None
    return DetectionCandidate(**{k: v for k, v in d.items() if k in DetectionCandidate.__dataclass_fields__})
