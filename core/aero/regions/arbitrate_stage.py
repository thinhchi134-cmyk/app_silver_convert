"""Deterministic complete-link arbitration of Phase 03 observations."""
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
from time import perf_counter
import math

from shapely.errors import GEOSException

from core.aero.regions.arbitration import (ArbitrationConfig, ArbitrationDecision, ArbitrationResult,
    ArbitrationExecutionReport, CandidateGroup, CandidatePairEvidence, candidate_from_dict)
from core.aero.regions.arbitration_geometry import (GeometryBudget, HardLimit, prepare_polygon,
    spatial_pairs, polygon_measurements, classify_relation)
from core.aero.regions.detection import candidate_boundary, sha256_json
from core.aero.regions.residual import boundary_candidates, unprocessed_regions


def rss():
    try:
        import psutil
        return psutil.Process().memory_info().rss
    except (ImportError, OSError):
        return None


def safe(v):
    if isinstance(v, float) and not math.isfinite(v):
        return {'nonfinite': str(v)}
    if isinstance(v, dict):
        return {k: safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [safe(x) for x in v]
    return v


def boundary(c):
    b = c.boundary
    if 'potentially_clipped' in b:
        return b
    edges = {e: b.get('touches_'+e) for e in ('left','right','top','bottom')}
    result = candidate_boundary(c.engine_polygon, c.engine_input_size, tile_edges=edges)
    if c.padded:
        result.update(potentially_clipped=True, padding_unknown=True)
    return result


def arbitrate(candidates, config=None, *, provenance=None, regions=()):
    cfg = config or ArbitrationConfig()
    source = deepcopy(provenance or {})
    before = rss()
    start = perf_counter()
    budget = GeometryBudget(cfg.max_polygon_operations)
    parts = defaultdict(list)
    items, shapes, edges, meta = {}, {}, {}, {}
    originals, diagnostics, pairs, decisions, groups = [], [], [], [], []
    unresolved = defaultdict(set)
    limits = set()
    stats = Counter()
    rows = [(c.candidate_id, sha256_json(asdict(c)), c) for c in candidates]
    occurrences = Counter()
    for cid, digest, c in sorted(rows, key=lambda x: x[:2]):
        occurrences[cid] += 1
        ref = f'{cid}:{occurrences[cid]}'
        items[ref] = c
        originals.append(dict(ref=ref, candidate=safe(asdict(c)), digest=digest))
        parts[c.image_sha256, c.frame_id].append(ref)
        edges[ref] = boundary(c)
        meta[ref] = dict(ref=ref, detector=deepcopy(c.detector), tile=c.tile_id,
                         scale=c.scale_id, pass_role=c.pass_role, boundary=deepcopy(edges[ref]))
        if edges[ref]['potentially_clipped'] or edges[ref]['candidate_intersects_padding']:
            unresolved[ref].add('boundary_or_padding_hypothesis')
        if len(items) > cfg.max_candidates:
            limits.add('max_candidates')
            unresolved[ref].add('max_candidates')
            continue
        try:
            shape, error = prepare_polygon(c.source_polygon, cfg, budget)
        except HardLimit as exc:
            limits.add(str(exc))
            unresolved[ref].add(str(exc))
            continue
        if error or c.status != 'accepted':
            diagnostics.append(dict(ref=ref, reason=error or c.rejection_reason, repaired=False))
            unresolved[ref].add('invalid_or_rejected')
        else:
            shapes[ref] = shape

    adjacent = defaultdict(set)
    incident = defaultdict(list)
    def evidence(refs):
        return tuple(dict(original_ref=r, evidence_refs=deepcopy(items[r].evidence_refs)) for r in refs)

    try:
        for a,b in spatial_pairs(shapes, parts, cfg.proximity_height_ratio, stats):
            if stats['considered'] >= cfg.max_pairs:
                raise HardLimit('max_pairs')
            stats['considered'] += 1
            m = polygon_measurements(shapes[a], shapes[b], budget)
            ca, cb = items[a], items[b]
            rel = classify_relation(m, ca, cb, (edges[a],edges[b]), cfg)
            pid = f'p{len(pairs)}'
            pairs.append(CandidatePairEvidence(pid,a,b,(ca.candidate_id,cb.candidate_id),
                ca.image_sha256,ca.frame_id,(meta[a],meta[b]),rel,evidence((a,b))))
            for r in (a,b):
                incident[r].append(pid)
                if rel.uncertain:
                    unresolved[r].add(rel.relationship)
            if rel.relationship in ('exact_duplicate','near_duplicate'):
                adjacent[a].add(b)
                adjacent[b].add(a)
    except (HardLimit, GEOSException, ArithmeticError) as exc:
        limits.add(str(exc) if isinstance(exc, HardLimit) else 'geometry_failure')

    # Only join groups adjacent to this observation, requiring every pair to agree.
    owner, clusters = {}, {}
    for r in items:
        options = sorted({owner[n] for n in adjacent[r] if n in owner})
        for g in options:
            if not adjacent[r].issuperset(clusters[g]):
                continue
            if len(clusters[g]) >= cfg.max_group_size:
                limits.add('max_group_size')
                continue
            clusters[g].append(r)
            owner[r] = g
            break
        else:
            owner[r] = r
            clusters[r] = [r]
    conflicts = defaultdict(set)
    conflict_count = 0
    for p in pairs:
        a,b = p.a,p.b
        if owner[a] != owner[b] and (p.relation.conflict or b in adjacent[a]):
            conflict_count += 1
            for r,s in ((a,b),(b,a)):
                conflicts[owner[r]].add(owner[s])
                if s in adjacent[r]:
                    unresolved[r].add('duplicate_group_inconsistent_or_limited')
    if limits:
        for r in items:
            unresolved[r].add('incomplete_arbitration')
    config_hash = cfg.config_hash
    for g, members in clusters.items():
        refs = tuple(members)
        c = items[g]
        reasons = sorted({reason for r in refs for reason in unresolved.get(r,())})
        uncertain = bool(reasons)
        if uncertain:
            for r in refs:
                unresolved[r].update(reasons)
        rep = min(refs,key=lambda r: (edges[r]['potentially_clipped'],
            edges[r]['candidate_intersects_padding'], items[r].scale_id != 'native',r)) if g in shapes else None
        alts = tuple(r for r in refs if r != rep)
        ids = tuple(sorted({pid for r in refs for pid in incident[r]}))
        pool = tuple(dict(ref=r, score=safe(items[r].score), semantics=items[r].score_semantics,
                          calibrated=False) for r in refs)
        groups.append(CandidateGroup(g,refs,rep,alts,ids,pool,uncertain,tuple(sorted(conflicts[g]))))
        action = 'group_duplicates' if len(refs)>1 else ('defer' if uncertain else 'preserve')
        if len(refs)>1:
            reasons.append('all_pairs_duplicate; prefer complete then native then stable ID')
        decisions.append(ArbitrationDecision('d:'+g,refs,tuple(items[r].candidate_id for r in refs),
            c.image_sha256,c.frame_id,action,rep,alts,ids,tuple(reasons or ['no_duplicate_evidence']),
            uncertain,bool(conflicts[g]),config_hash,cfg.threshold_provenance,
            tuple(meta[r] for r in refs),evidence(refs)))
    pending = list(deepcopy(regions))
    for r in sorted(unresolved):
        pending.append(dict(ref=r, source_bbox=items[r].source_bbox, reasons=sorted(unresolved[r]),
                            missing_text_confirmed=False))
    requests = tuple(dict(region=i,status='deferred',executed=False) for i in range(len(pending)))
    duplicates = [g for g in groups if len(g.members)>1]
    state = source.get('state','success')
    if limits or (regions and state=='success'):
        state = 'partial'
    conserved = Counter(r for g in groups for r in g.members)==Counter(items.keys())
    preserved = all(o['candidate']==safe(asdict(items[o['ref']])) for o in originals)
    seconds = perf_counter()-start
    advisory = ('advisory_seconds',) if cfg.advisory_seconds is not None and seconds>cfg.advisory_seconds else ()
    report = ArbitrationExecutionReport(state,len(items),len(shapes),
        sum(len(v)*(len(v)-1)//2 for v in parts.values()),stats['considered'],stats['spatial_hits'],
        budget.operations,len(groups),len(duplicates),sum(len(g.members) for g in duplicates),
        sum(g.representative is not None for g in groups),conflict_count,len(unresolved),
        len(diagnostics),dict(Counter(p.relation.relationship for p in pairs)),conserved,preserved,
        tuple(sorted(limits)),advisory,seconds,before,rss())
    return ArbitrationResult(state,tuple(originals),tuple(groups),tuple(pairs),tuple(decisions),
        tuple(pending),requests,tuple(diagnostics),cfg,report,source)


def replay(data, config=None):
    d = data.get('detection',data)
    regions = data.get('residual',{}).get('unprocessed_regions') or [
        dict(tile_id=t, reason='detection_unprocessed') for t in d['report']['unprocessed_tiles']]
    return arbitrate([candidate_from_dict(x) for x in d['candidates']+d['rejected']],config,
        provenance={k:d.get(k) for k in ('state','image_sha256','frame_id','detection_version','derived_metadata')},
        regions=regions)


def after_detection(result, config=None, plan=None):
    regions = unprocessed_regions(plan,result) if plan else tuple(
        dict(tile_id=t,reason='detection_unprocessed') for t in result.report.unprocessed_tiles)
    return arbitrate(result.candidates+result.rejected,config,regions=regions,
        provenance=dict(state=result.state,image_sha256=result.image_sha256,frame_id=result.frame_id,
                        boundary_candidates=boundary_candidates(result)))

