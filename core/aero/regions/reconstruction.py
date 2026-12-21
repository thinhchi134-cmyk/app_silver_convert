"""Phase 05. References resolve inside the embedded, unchanged arbitration snapshot."""
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, asdict
from pathlib import Path
from time import perf_counter
import hashlib
import math

import cv2
import numpy as np
from PIL import Image
from shapely.errors import GEOSException

from core.aero.regions.arbitrate_stage import rss, boundary
from core.aero.regions.arbitration import candidate_from_dict
from core.aero.regions.arbitration_geometry import (GeometryBudget, HardLimit, prepare_polygon,
                                            spatial_pairs, polygon_measurements)
from core.aero.regions.detection import sha256_json
from core.aero.imaging.transforms import TransformChain


@dataclass(frozen=True)
class ReconstructionConfig:
    policy: str = 'synthetic-05-uncalibrated'
    axis_min_aspect: float = 1.2
    angle: float = 6
    transverse: float = .25
    height_ratio: float = .8
    gap: float = .5
    overlap: float = .3
    containment: float = .98
    contrast: float = 24
    min_occupancy: float = .12
    max_occupancy: float = .88
    max_observations: int = 10000
    max_nodes: int = 5000
    max_edges: int = 20000
    max_relationships: int = 40000
    max_hypotheses: int = 64
    max_group_size: int = 2
    max_vertices_per_candidate: int = 256
    max_polygon_operations: int = 200000
    max_pixels: int = 4000000
    max_pixel_ops: int = 500
    max_extension: int = 12
    advisory_seconds: float = 5

    def __post_init__(self):
        for k,v in asdict(self).items():
            if k == 'policy':
                continue
            if not math.isfinite(v) or v < 0 or (k.startswith('max_') and k!='max_occupancy' and type(v) != int):
                raise ValueError(k)
        if self.axis_min_aspect <= 1 or not 0 < self.min_occupancy < self.max_occupancy < 1:
            raise ValueError('invalid axis or occupancy')


@dataclass(frozen=True)
class ReconstructionNode:
    ref: str
    group: str
    members: tuple
    boundary: dict
    conflict_groups: tuple


@dataclass(frozen=True)
class ReconstructionEdge:
    refs: tuple
    kind: str
    measurements: dict
    pair_ids: tuple


@dataclass(frozen=True)
class ReconstructedRegion:
    operation: str
    parts: tuple
    crop_envelope: tuple
    origin: str = 'derived_hypothesis'


@dataclass(frozen=True)
class ReconstructionHypothesis:
    id: int
    image_sha256: str
    frame_id: int
    refs: tuple
    groups: tuple
    pair_ids: tuple
    operation: str
    measurements: dict
    pixels: dict
    region: ReconstructedRegion | None
    config_hash: str
    alternatives: tuple
    uncertain: bool
    conflict: bool


@dataclass(frozen=True)
class ReconstructionDecision:
    hypothesis: int
    status: str
    reason: str


@dataclass(frozen=True)
class ReconstructionExecutionReport:
    state: str
    source: str
    counts: dict
    limits: tuple
    seconds: float
    advisory_exceeded: bool
    rss_bytes: int | None


@dataclass(frozen=True)
class ReconstructionResult:
    arbitration: dict
    config: dict
    nodes: tuple
    edges: tuple
    hypotheses: tuple
    decisions: tuple
    unresolved: dict
    report: ReconstructionExecutionReport

    def to_dict(self):
        return asdict(self)


def verified(path, identities):
    if path is None:
        return None,'geometry_only'
    if len(identities)!=1:
        return None,'identity_unavailable'
    sha,frame = next(iter(identities))
    try:
        with Path(path).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=sha:
                return None,'hash_mismatch'
            f.seek(0)
            with Image.open(f) as im:
                im.seek(frame)
                orientation = im.getexif().get(274,1)
                chain = TransformChain.exif_normalize(*im.size,orientation)
                return (im.convert('L'),chain),'verified'
    except (OSError,EOFError,ValueError,Image.DecompressionBombError):
        return None,'unavailable'


def probe(im, box, axis, cfg, cost):
    """Local bidirectional contrast and projection. Count one analysis per ROI."""
    x,y,X,Y = box
    area = (X-x)*(Y-y)
    if X<=x or Y<=y:
        return {}
    if cost['pixels']+area > cfg.max_pixels:
        raise HardLimit('max_pixels')
    if cost['pixel_ops'] >= cfg.max_pixel_ops:
        raise HardLimit('max_pixel_ops')
    cost['pixels'] += area
    cost['pixel_ops'] += 1
    a = np.asarray(im.crop(box))
    contrast = int(np.ptp(a))
    _,mask = cv2.threshold(a,0,1,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    if mask.mean()>.5:
        mask = 1-mask
    profile = mask.mean(axis=axis)
    return dict(box=box,contrast=contrast,occupancy=float(mask.mean()),
                blank=bool(contrast<cfg.contrast or profile.min()==0),
                line_suspect=bool(profile.max()>=cfg.max_occupancy),
                continuous=bool(contrast>=cfg.contrast and profile.min()>=cfg.min_occupancy
                                and profile.max()<cfg.max_occupancy))


def extend(shape, side, source, cfg, cost):
    im,chain = source
    x,y,X,Y = shape.bounds
    base = [math.floor(x),math.floor(y),math.ceil(X),math.ceil(Y)]
    u,v = chain.point_inverse(0,0)
    a,b = chain.point_inverse(*dict(left=(-1,0),right=(1,0),top=(0,-1),bottom=(0,1))[side])
    dx,dy = int(a-u),int(b-v)
    axis = int(bool(dy))
    index = axis + (2 if dx+dy>0 else 0)
    limit = im.size[axis] if index>=2 else 0
    if base[index]==limit:
        return {},None,'source_perimeter'
    if not cfg.max_extension:
        raise HardLimit('max_extension')
    if min(x,y)<0 or X>im.width or Y>im.height:
        return {},None,'outside_source'
    end = base[index]+(dx+dy)*min(cfg.max_extension,abs(limit-base[index]))
    roi = base.copy()
    roi[index] = end
    roi[(index+2)%4] = base[index]-(dx+dy)*min(2,base[axis+2]-base[axis])
    pixels = probe(im,tuple(roi),axis,cfg,cost)
    base[index] = end
    return pixels,tuple(base),'bounded_strip'


def faces(c, other, evidence):
    # Normalized positions share the tile axes even when EXIF rotates the source.
    delta = np.mean(other['normalized_polygon'],axis=0)-np.mean(c['normalized_polygon'],axis=0)
    side = ('right' if delta[0]>0 else 'left') if abs(delta[0])>=abs(delta[1]) else ('bottom' if delta[1]>0 else 'top')
    return side in evidence['clipped_edges']


def reconstruct(arbitration, config=None, path=None):
    cfg = config or ReconstructionConfig()
    start = perf_counter()
    data = deepcopy(arbitration) if isinstance(arbitration,dict) else arbitration.to_dict()
    original = {o['ref']:o['candidate'] for o in data['originals']}
    identities = {(c['image_sha256'],c['frame_id']) for c in original.values()}
    upstream = data.get('input_provenance',{})
    if upstream.get('image_sha256'):
        identities.add((upstream['image_sha256'],upstream['frame_id']))
    source,mode = verified(path,identities)
    ch = sha256_json(asdict(cfg))
    cost = Counter(inputs=len(original),representatives=sum(g['representative'] is not None for g in data['groups']))
    budget = GeometryBudget(cfg.max_polygon_operations)
    limits, pending = set(),defaultdict(list)
    shapes, nodes, parts = {},{},defaultdict(list)
    edges, proposals, decisions, hypotheses = [],[],[],[]
    lookup, incident = defaultdict(list),defaultdict(list)
    for pair in data['pairs']:
        lookup[frozenset((pair['a'],pair['b']))].append(pair['pair_id'])
    for i,g in enumerate(data['groups']):
        r = g['representative']
        if not r:
            pending[g['group_id']].append('invalid_or_rejected')
            continue
        if len(original)>cfg.max_observations or i>=cfg.max_nodes:
            limits.add('max_observations' if len(original)>cfg.max_observations else 'max_nodes')
            pending[r].append('budget')
            continue
        c = original[r]
        try:
            shape,error = prepare_polygon(c['source_polygon'],cfg,budget)
        except HardLimit as exc:
            limits.add(str(exc))
            pending[r].append('budget')
            continue
        if error:
            pending[r].append(error)
            continue
        shapes[r] = shape
        parts[c['image_sha256'],c['frame_id']].append(r)
        nodes[r] = ReconstructionNode(r,g['group_id'],tuple(g['members']),boundary(candidate_from_dict(c)),
                                      tuple(g['conflict_group_ids']))
    def propose(op,refs,m,status,reason,pixels=None,region=None):
        if any(len(incident[r])>=cfg.max_hypotheses for r in refs):
            limits.add('max_hypotheses')
            for r in refs:
                pending[r].append('budget')
            return
        for r in refs:
            incident[r].append(len(proposals))
        proposals.append((op,refs,m,status,reason,pixels or {},region))

    def multipart(refs,op):
        boxes = [shapes[r].bounds for r in refs]
        crop = tuple(fn(vals) for fn,vals in zip((min,min,max,max),zip(*boxes)))
        return ReconstructedRegion(op,tuple(original[r]['source_polygon'] for r in refs),crop)

    for r,node in nodes.items():
        b = node.boundary
        if b['candidate_intersects_padding'] and not b['clipped_edges']:
            propose('boundary',(r,),{},'rejected','padding')
            continue
        for side in ('left','top','right','bottom'):
            internal = side in b['clipped_edges']
            if not internal and not b['touches_'+side]:
                continue
            px,region = {},None
            if b['candidate_intersects_padding']:
                status,reason = 'rejected','padding'
            elif not internal:
                status,reason = 'rejected','source_perimeter'
            elif source is None:
                status,reason = 'deferred_pixels',mode
            else:
                try:
                    px,box,reason = extend(shapes[r],side,source,cfg,cost)
                    status = 'deferred_evidence'
                    if px.get('continuous'):
                        region = ReconstructedRegion('extended_crop_only',(original[r]['source_polygon'],),box)
                        status = 'alternative' if node.conflict_groups else 'accepted'
                        reason = 'contrast_continues_across_tile_edge'
                except HardLimit as exc:
                    limits.add(str(exc))
                    status,reason = 'deferred_budget',str(exc)
            propose('boundary',(r,),dict(side=side),status,reason,px,region)

    children = defaultdict(list)
    competition = Counter()
    try:
        for a,b in spatial_pairs(shapes,parts,cfg.gap,cost):
            if cost['relationships']>=cfg.max_relationships:
                raise HardLimit('max_relationships')
            if len(edges)>=cfg.max_edges:
                raise HardLimit('max_edges')
            cost['relationships']+=1
            m = polygon_measurements(shapes[a],shapes[b],budget)
            refs = (a,b)
            ca,cb = original[a],original[b]
            ba,bb = nodes[a].boundary,nodes[b].boundary
            cross = ca['tile_id']!=cb['tile_id']
            clip = ba['potentially_clipped'] or bb['potentially_clipped']
            m.update(cross_tile=cross,clipped=clip,cross_scale=ca['scale_id']!=cb['scale_id'])
            if m['ios']>=cfg.containment:
                parent,child = sorted(refs,key=lambda r:-shapes[r].area)
                children[parent].append(child)
                kind = 'containment'
                propose('granularity',refs,m,'alternative','possible_overmerge',region=multipart(refs,'observed_parts'))
            else:
                angle = m['orientation_difference_deg']
                status = 'rejected'
                if angle is None or angle>cfg.angle:
                    kind = 'incompatible_orientation'
                elif m['relative_height']<cfg.height_ratio or m['major_axis_alignment_height_ratio']>cfg.transverse:
                    kind = 'distinct_lines_or_heights'
                elif m['gap_height_ratio']>cfg.gap or m['projected_overlap']>cfg.overlap:
                    kind = 'separation_or_competing_overlap'
                elif ba['candidate_intersects_padding'] or bb['candidate_intersects_padding']:
                    kind = 'padding'
                elif not (cross and clip and (faces(ca,cb,ba) or faces(cb,ca,bb))):
                    kind,status = 'adjacent_possible_cells','deferred_layout'
                else:
                    kind = 'overlapping_continuation' if m['intersection_area'] else 'collinear_continuation'
                    status = 'accepted'
                    competition.update(refs)
                px = {}
                if status=='accepted' and source:
                    axis = int(abs(math.sin(math.radians(shapes[a].angle)))>.7071)
                    l,h = sorted((shapes[a].bounds,shapes[b].bounds),key=lambda x:x[axis])
                    box = [max(l[0],h[0]),max(l[1],h[1]),min(l[2],h[2]),min(l[3],h[3])]
                    box[axis],box[axis+2] = l[axis+2],h[axis]
                    if min(box)>=0 and box[2]<=source[0].width and box[3]<=source[0].height:
                        px = probe(source[0],tuple(map(round,box)),axis,cfg,cost)
                    if px.get('blank') or px.get('line_suspect'):
                        status = 'deferred_layout'
                region = multipart(refs,'multipart') if status!='rejected' else None
                propose('fragment',refs,m,status,kind,px,region)
            edges.append(ReconstructionEdge(refs,kind,m,tuple(lookup[frozenset(refs)])))
    except (HardLimit,GEOSException) as exc:
        limits.add(str(exc))
    for parent,small in children.items():
        if len(small)>=2:
            # Keep the first separated child pair as an alternative, never cut the parent.
            first = small[0]
            for other in small[1:]:
                x,y,X,Y = shapes[first].bounds
                u,v,U,V = shapes[other].bounds
                if X<=u or U<=x or Y<=v or V<=y:
                    propose('split',(parent,first,other),dict(children=len(small)),'alternative',
                            'separated_contained_observations',region=multipart((first,other),'separate_parts'))
                    break
    if cfg.max_group_size<2 and competition:
        limits.add('max_group_size')
    if limits:
        pending['budget_scope'] = list(original)
    for i,(op,refs,m,status,reason,px,region) in enumerate(proposals):
        c = original[refs[0]]
        own_groups = {nodes[r].group for r in refs}
        conflict = any(set(nodes[r].conflict_groups)-own_groups for r in refs)
        alternatives = tuple(sorted({j for r in refs for j in incident[r]}-{i}))
        if op=='fragment' and status=='accepted':
            if cfg.max_group_size<2:
                limits.add('max_group_size')
                status,reason = 'deferred_budget','max_group_size'
            elif conflict or any(competition[r]>1 for r in refs):
                status,reason = 'alternative','competing_assemblies'
                conflict = True
        if limits and status=='accepted':
            status,reason = 'deferred_budget','incomplete_graph'
        if status!='accepted':
            for r in refs:
                pending[r].append(i)
        ids = tuple(pid for r in refs[1:] for pid in lookup[frozenset((refs[0],r))])
        hypotheses.append(ReconstructionHypothesis(i,c['image_sha256'],c['frame_id'],refs,
            tuple(nodes[r].group for r in refs),ids,op,m,px,region,ch,alternatives,status!='accepted',conflict))
        decisions.append(ReconstructionDecision(i,status,reason))
        cost[op]+=1
        cost[status]+=1
    cost.update(nodes=len(nodes),edges=len(edges),geometry=budget.operations,hypotheses=len(hypotheses),
                decisions=len(decisions),upstream_unresolved=len(data['unresolved_regions']),
                pending_refs=len(set(pending)&original.keys()))
    seconds = perf_counter()-start
    report = ReconstructionExecutionReport('partial' if limits else data['state'],mode,dict(cost),
        tuple(sorted(limits)),seconds,seconds>cfg.advisory_seconds,rss())
    return ReconstructionResult(data,asdict(cfg),tuple(nodes.values()),tuple(edges),tuple(hypotheses),
                                tuple(decisions),dict(pending),report)
