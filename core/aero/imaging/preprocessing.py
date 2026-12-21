"""Phase 06. Source pixel edges -> variant pixel edges, using column vectors.
Pixels live only in the result's in-process buffer map. JSON contains metadata.
"""
from dataclasses import asdict, dataclass, field
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from shapely.errors import GEOSException

from core.aero.imaging.metrics import laplacian_variance, noise_estimate, to_luminance
from core.aero.regions.detection import sha256_json
from core.aero.imaging.transforms import TransformChain
from core.aero.imaging.restoration import measure, restore


@dataclass(frozen=True)
class PreprocessingConfig:
    max_variants: int = 4
    max_upscale: float = 4
    max_pixels: int = 32_000_000
    max_bytes: int = 512_000_000
    target_height: int = 48
    small_height: float = 24
    blank_range: float = 3
    low_contrast: float = 55
    blur_limit: float = 90
    noise_limit: float = 10
    impulse_fraction: float = .025
    impulse_delta: int = 90
    illumination_range: float = 55
    skew_deg: float = 2
    perspective_ratio: float = .12
    max_distortion: float = 2.5
    min_contrast_retained: float = .35
    max_saturation_gain: float = .55
    clahe_clip: float = 2
    sharpen_gain: float = .35
    sharpen: bool = False
    denoise: bool = False
    drawing_like: bool = True
    normalize_polarity: bool = False
    binarize: bool = False
    include_alternatives: bool = False
    small_text_context: bool = False

    def __post_init__(self):
        for k,v in asdict(self).items():
            if not math.isfinite(v) or v < 0:
                raise ValueError(k)
        for k in ('max_variants','max_pixels','max_bytes','target_height'):
            if type(getattr(self,k)) is not int:
                raise ValueError(k)
        if self.max_variants<1 or self.max_upscale<1 or self.max_distortion<1:
            raise ValueError('invalid preprocessing bounds')


@dataclass(frozen=True)
class RegionQualityMetrics:
    laplacian_variance: float | None
    contrast: float
    noise_mad: float | None
    impulse_fraction: float
    polarity: str
    illumination: float
    orientation_deg: float
    scale_px: float
    perspective: float
    saturation: float
    blank: bool


@dataclass(frozen=True)
class PreprocessingDecision:
    region: str
    operation: str
    status: str
    reason: str


@dataclass(frozen=True)
class PreprocessingVariant:
    variant_id: str
    region: str
    operation: str
    params: dict
    size: tuple
    image_sha256: str
    forward: list
    inverse: list
    quality: RegionQualityMetrics
    is_evidence_of_text: bool = False


@dataclass(frozen=True)
class PreprocessingExecutionReport:
    state: str
    source: str
    regions: int
    pixels: int
    estimated_peak_bytes: int
    limits: tuple


@dataclass
class PreprocessingResult:
    provenance: dict
    regions: dict
    variants: list
    decisions: list
    report: PreprocessingExecutionReport
    buffers: dict = field(repr=False)

    def to_dict(self):
        return dict(provenance=self.provenance, regions=self.regions,
                    variants=[asdict(v) for v in self.variants],
                    decisions=[asdict(d) for d in self.decisions], report=asdict(self.report))


def geometry(parts):
    polygons = [Polygon(p) for p in parts]
    if not polygons or any(not p.is_valid or not math.isfinite(p.area) or p.area<=0 for p in polygons):
        raise ValueError('invalid_polygon')
    p = polygons[0]
    rect = p.minimum_rotated_rectangle
    pts = np.asarray(rect.exterior.coords)[:4]
    vectors = np.roll(pts,-1,axis=0)-pts
    lengths = np.linalg.norm(vectors,axis=1)
    dx,dy = vectors[np.argmax(lengths)]
    angle = math.degrees(math.atan2(dy,dx))
    angle = (angle+90)%180-90
    quad,ratio = None,0.
    if len(parts)==1 and len(p.exterior.coords)==5 and p.equals(p.convex_hull):
        q = np.asarray(p.exterior.coords)[:4].copy()
        if not p.exterior.is_ccw:
            q = q[::-1]
        sides = np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1)
        q = np.roll(q,-int(np.argmax(sides)),axis=0)
        if q[1,0]<q[0,0]:
            q = np.roll(q,2,axis=0)
        ratio = float(max(abs(sides[:2]-sides[2:])/np.maximum(sides[:2],sides[2:])))
        quad = q
    return angle,float(min(lengths)),ratio,quad


def quality(rgb,cfg,angle=0.,height=None,perspective=0.):
    gray = to_luminance(rgb)
    g = np.rint(gray).astype(np.uint8)
    med = cv2.medianBlur(g,3)
    residual = cv2.absdiff(g,med)
    impulses = (residual>cfg.impulse_delta) & ((g==0)|(g==255))
    # Local background levels in strips, robust to sparse foreground strokes.
    dark = np.median(g)<128
    levels = [np.percentile(strip,10 if dark else 90) for axis in (0,1)
              for strip in np.array_split(g,min(6,g.shape[axis]),axis=axis)]
    return RegionQualityMetrics(laplacian_variance(gray),float(np.std(gray)),noise_estimate(gray),
        float(impulses.mean()),'light_on_dark' if dark else 'dark_on_light',
        float(np.ptp(levels)),angle,height if height is not None else float(min(g.shape)),
        perspective,float(((g==0)|(g==255)).mean()),bool(np.ptp(g)<=cfg.blank_range))


def route(q,cfg,global_quality):
    if q.blank:
        return
    if q.perspective>=cfg.perspective_ratio:
        yield 'rectify','opposite_edge_mismatch'
    elif abs(q.orientation_deg)>=cfg.skew_deg:
        yield 'deskew','inclined_major_axis'
    if q.scale_px<cfg.small_height and cfg.max_upscale>1:
        yield 'upscale','small_region_height'
    noisy = (q.noise_mad or 0)>cfg.noise_limit
    impulse = q.impulse_fraction>cfg.impulse_fraction
    if cfg.denoise and not cfg.drawing_like and (impulse or noisy):
        yield ('median' if impulse else 'bilateral'),'local_noise'
    if q.illumination>cfg.illumination_range:
        yield 'illumination','background_variation'
    if q.contrast<cfg.low_contrast and (q.illumination<=cfg.illumination_range
                                       or global_quality.contrast<cfg.low_contrast):
        yield 'clahe','low_local_contrast'
    if cfg.sharpen and not noisy and not impulse and (q.laplacian_variance or 0)<cfg.blur_limit:
        yield 'sharpen','low_laplacian_variance'
    if cfg.normalize_polarity and q.polarity=='light_on_dark':
        yield 'invert','dark_background'
    if cfg.binarize and q.contrast<cfg.low_contrast and not noisy:
        yield 'binary','low_contrast_threshold_trial'


def shift(x,y):
    return np.array([[1.,0.,x],[0.,1.,y],[0.,0.,1.]])


def plan(op,w,h,q,quad,cfg):
    matrix = np.eye(3)
    size = (w,h)
    if op=='upscale':
        factor = min(cfg.max_upscale,cfg.target_height/q.scale_px)
        W,H = max(w,int(w*factor)),max(h,int(h*factor))
        size = W,H
        matrix = np.diag([W/w,H/h,1.])
    elif op=='deskew':
        matrix[:2] = cv2.getRotationMatrix2D((0,0),q.orientation_deg,1)
        corners = np.array([[0,0,1],[w,0,1],[w,h,1],[0,h,1]]) @ matrix.T
        matrix = shift(*(-corners[:,:2].min(axis=0))) @ matrix
        size = tuple(map(math.ceil,np.ptp(corners[:,:2],axis=0)))
    elif op=='rectify':
        lengths = np.linalg.norm(np.roll(quad,-1,axis=0)-quad,axis=1)
        W,H = map(math.ceil,np.maximum(lengths[:2],lengths[2:]))
        size = W,H
        matrix = cv2.getPerspectiveTransform(quad.astype('float32'),
            np.array([[0,0],[W,0],[W,H],[0,H]],dtype='float32'))
        # Check local stretch at all corners, including projective foreshortening.
        for x,y in quad:
            u,v,z = matrix @ [x,y,1]
            if abs(z)<1e-9:
                raise ValueError('singular_projection')
            jac = (matrix[:2,:2]-np.outer([u/z,v/z],matrix[2,:2]))/z
            hi,lo = np.linalg.svd(jac,compute_uv=False)
            if lo<=0 or hi/lo>cfg.max_distortion or hi>cfg.max_upscale:
                raise ValueError('excessive_distortion')
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix))<1e-12:
        raise ValueError('invalid_transform')
    return matrix,size


def render(rgb,op,matrix,size,cfg):
    if op=='upscale':
        return cv2.resize(rgb,size,interpolation=cv2.INTER_CUBIC)
    if op in ('deskew','rectify'):
        # OpenCV indexes pixel centers at integers.
        return cv2.warpPerspective(rgb,shift(-.5,-.5)@matrix@shift(.5,.5),size,
            flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    if op=='invert':
        return 255-rgb
    if op=='median':
        return cv2.medianBlur(rgb,3)
    if op=='bilateral':
        return cv2.bilateralFilter(rgb,5,30,3)
    if op=='sharpen':
        return cv2.addWeighted(rgb,1+cfg.sharpen_gain,cv2.GaussianBlur(rgb,(5,5),1),-cfg.sharpen_gain,0)
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    if op=='binary':
        gray = cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
    elif op=='clahe':
        gray = cv2.createCLAHE(cfg.clahe_clip,(4,4)).apply(gray)
    elif op=='illumination':
        background = cv2.GaussianBlur(gray,(0,0),max(1,min(gray.shape)/4))
        gray = np.clip(gray.astype('float32')-background+np.median(background),0,255).astype('uint8')
    else:
        raise ValueError('unknown_operation')
    return cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)


def regions(data,cfg):
    for row in data['arbitration']['originals']:
        c = row['candidate']
        yield 'original:'+row['ref'],dict(refs=[row['ref']],origin='original',
            detector=c['detector'],tile=c['tile_id'],scale=c['scale_id'],boundary=c['boundary'],
            parts=[c['source_polygon']],box=None,status=c['status'])
    decisions = {d['hypothesis']:d for d in data['decisions']}
    for hyp in data['hypotheses']:
        decision = decisions[hyp['id']]
        if decision['status']!='accepted' and not (cfg.include_alternatives and decision['status']=='alternative'):
            continue
        r = hyp['region']
        if r:
            yield 'hypothesis:'+str(hyp['id']),dict(refs=hyp['refs'],origin=r['origin'],
                groups=hyp['groups'],pair_ids=hyp['pair_ids'],operation=hyp['operation'],
                config_hash=hyp['config_hash'],decision=decision,parts=r['parts'],
                box=r['crop_envelope'],status='accepted')


def preprocess(result,path,config=None,*,retain_buffers=True):
    """Keep immutable RGB buffers for API consumers. Metadata replay may release
    them after hashing. The original crop stays live for all of its variants.
    """
    cfg = config or PreprocessingConfig()
    data = result if isinstance(result,dict) else result.to_dict()
    info = dict(version='aero-preprocessing-06',policy='provisional_uncalibrated',
                config=asdict(cfg),config_hash=sha256_json(asdict(cfg)),opencv=cv2.__version__,
                reconstruction_hash=sha256_json(data),coordinates='source pixel edges to variant pixel edges',
                memory_scope='estimated decoded frame, retained buffers and working arrays')
    info['retain_buffers']=retain_buffers
    records = dict(regions(data,cfg))
    variants,decisions,buffers,limits = [],[],{},set()
    pixels = retained = peak = 0
    def finish(state,source):
        if limits and state=='success':
            state='partial'
        return PreprocessingResult(info,records,variants,decisions,
            PreprocessingExecutionReport(state,source,len(records),pixels,peak,tuple(sorted(limits))),buffers)

    arb = data['arbitration']
    if data['report']['state']=='not_applicable':
        return finish('not_applicable','not_applicable')
    ids = {(o['candidate']['image_sha256'],o['candidate']['frame_id']) for o in arb['originals']}
    ids.update((h['image_sha256'],h['frame_id']) for h in data['hypotheses'])
    upstream = arb.get('input_provenance',{})
    if upstream.get('image_sha256'):
        ids.add((upstream['image_sha256'],upstream['frame_id']))
    if len(ids)!=1 or path is None:
        return finish('failed','missing_or_mixed_identity')
    sha,frame = next(iter(ids))
    info.update(image_sha256=sha,frame_id=frame)
    try:
        with Path(path).open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=sha:
                return finish('failed','hash_mismatch')
            stream.seek(0)
            with Image.open(stream) as im:
                im.seek(frame)
                # Pillow stores RGB internally in four-byte slots. Conversion
                # temporarily holds two frames, only one survives this block.
                retained = im.width*im.height*4
                decode_bytes = retained*(1 if im.mode=='RGB' else 2)
                thumb_bytes = 128*min(im.width,128)*min(im.height,128)
                info.update(decode_bytes=decode_bytes,frame_bytes=retained)
                if max(decode_bytes,retained+thumb_bytes)>cfg.max_bytes:
                    limits.add('max_bytes')
                    return finish('partial','verified_decode_skipped')
                info['source_mode']=im.mode
                # Source coordinates precede EXIF normalization. Preserve raw RGB samples.
                if im.mode=='RGB':
                    im.load()
                    image=im
                else:
                    image = im.convert('RGB')
                    im.close()
    except (OSError,ValueError,EOFError,Image.DecompressionBombError):
        return finish('failed','source_unavailable')
    thumb = image.resize((min(image.width,128),min(image.height,128)))
    peak = max(decode_bytes,retained+thumb_bytes)
    global_q = quality(np.asarray(thumb),cfg)
    thumb.close()
    info['global_thumbnail']=asdict(global_q)
    info['source_size']=image.size

    def reserve(area):
        nonlocal pixels,peak
        projected = retained+area*128
        if pixels+area>cfg.max_pixels or projected>cfg.max_bytes:
            key = 'max_pixels' if pixels+area>cfg.max_pixels else 'max_bytes'
            limits.add(key)
            raise ValueError(key)
        pixels+=area
        peak=max(peak,projected)

    def keep(key,op,arr,matrix,q,reason):
        nonlocal retained
        vid=key+'/'+op
        arr.setflags(write=False)
        if retain_buffers:
            buffers[vid]=arr
            retained+=arr.nbytes
        variants.append(PreprocessingVariant(vid,key,op,dict(config_hash=info['config_hash'],
            derived_from=key if op=='original' else key+'/original'),arr.shape[1::-1],
            hashlib.sha256(memoryview(np.ascontiguousarray(arr))).hexdigest(),
            matrix.tolist(),np.linalg.inv(matrix).tolist(),q))
        decisions.append(PreprocessingDecision(key,op,'kept',reason))

    for key,r in records.items():
        crop=None
        try:
            if r['status']!='accepted':
                raise ValueError('upstream_rejection')
            angle,height,ratio,quad=geometry(r['parts'])
            pts=np.concatenate(r['parts']).astype(float)
            bounds=(*pts.min(axis=0),*pts.max(axis=0))
            box=TransformChain.export_box_raster(r['box'] or bounds)
            x,y,X,Y=max(0,box[0]),max(0,box[1]),min(image.width,box[2]),min(image.height,box[3])
            w,h=X-x,Y-y
            if min(w,h)<=0:
                raise ValueError('outside_source')
            clipped=box!=(x,y,X,Y) or any((bounds[0]<x,bounds[1]<y,bounds[2]>X,bounds[3]>Y))
            r.update(crop=[x,y,X,Y],clipped=clipped)
            reserve(w*h)
            crop=np.array(image.crop((x,y,X,Y)))
            base=shift(-x,-y)
            q=quality(crop,cfg,angle,height,ratio)
            keep(key,'original',crop,base,q,'source_crop')
            if not retain_buffers:
                retained+=crop.nbytes
        except (ValueError,TypeError,OverflowError,GEOSException,cv2.error) as e:
            decisions.append(PreprocessingDecision(key,'original','skipped',str(e)))
            continue
        count=1
        for op,reason in route(q,cfg,global_q):
            if count>=cfg.max_variants:
                limits.add('max_variants')
                decisions.append(PreprocessingDecision(key,op,'skipped','max_variants'))
                continue
            try:
                if op in ('rectify','deskew') and (clipped or r['box'] is not None):
                    raise ValueError('preserve_clipped_or_reconstructed_envelope')
                matrix,size=plan(op,w,h,q,None if quad is None else quad-[x,y],cfg)
                forward=matrix@base
                if op in ('deskew','rectify'):
                    mapped=cv2.perspectiveTransform(pts.reshape(-1,1,2),forward).reshape(-1,2)
                    if np.any(mapped<-.001) or np.any(mapped>np.array(size)+.001):
                        raise ValueError('geometry_clipping')
                reserve(math.prod(size))
                arr=render(crop,op,matrix,size,cfg)
                if np.array_equal(arr,crop):
                    raise ValueError('unchanged')
                after=quality(arr,cfg,0 if op in ('deskew','rectify') else angle,
                              height*size[1]/h if op=='upscale' else height,
                              0 if op=='rectify' else ratio)
                if after.blank or after.contrast<q.contrast*cfg.min_contrast_retained:
                    raise ValueError('contrast_loss')
                if op!='binary' and after.saturation-q.saturation>cfg.max_saturation_gain:
                    raise ValueError('saturation_gain')
                keep(key,op,arr,forward,after,reason)
                count+=1
            except (ValueError,cv2.error,np.linalg.LinAlgError) as e:
                status='skipped' if str(e) in limits else 'rejected'
                decisions.append(PreprocessingDecision(key,op,status,str(e)))
            finally:
                arr=None
        # Keep source geometry and the original pixels for normal recognition.
        # Only the optional language probe uses the padded context.
        if (cfg.small_text_context and not q.blank and 0 < h <= cfg.small_height
                and w >= 2*h and abs(angle) < cfg.skew_deg and cfg.max_upscale >= 2):
            pad = min(6, max(4, round(h * .35)))
            left, top = max(0, x-pad), max(0, y-pad)
            right, bottom = min(image.width, X+pad), min(image.height, Y+pad)
            factor = min(4, int(cfg.max_upscale))
            size = ((right-left)*factor, (bottom-top)*factor)
            forward = np.diag([factor, factor, 1.]) @ shift(-left, -top)
            enlarged = None
            for op in ("context", "context_thin", "context_light"):
                if count >= cfg.max_variants:
                    break
                try:
                    reserve(math.prod(size))
                    if enlarged is None:
                        source = np.asarray(image.crop((left, top, right, bottom)))
                        enlarged = cv2.resize(source, size, interpolation=cv2.INTER_CUBIC)
                        profile = measure(enlarged)
                    arr = enlarged
                    if op != "context":
                        arr = restore(enlarged, profile, strong=op == "context_light")
                        if np.array_equal(arr, enlarged):
                            continue
                    after = quality(arr, cfg, angle, height*factor, ratio)
                    if not after.blank:
                        keep(key, op, arr, forward, after, "small_text_context")
                        count += 1
                except (ValueError, cv2.error) as exc:
                    decisions.append(PreprocessingDecision(key, op, "skipped", str(exc)))
                    break
            enlarged = arr = None
        if not retain_buffers:
            retained-=crop.nbytes
    image.close()
    state=data['report']['state']
    if state=='success' and any(d.operation=='original' and d.status=='skipped' for d in decisions):
        state='partial'
    return finish(state,'verified')


def focused_view(original, numeric):
    """Return original grayscale pixels, enlarged view, scale and padded OCR input."""
    import cv2
    import numpy as np

    if not isinstance(original, np.ndarray) or original.dtype != np.uint8:
        return None
    h, w = original.shape[:2]
    if min(h, w) < 4 or h > 128 or w > 2048:
        return None
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY) if original.ndim == 3 else original
    if gray.max().item() - gray.min().item() < 12:
        return None
    scale = min(4, max(1, 80 / h))
    view = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if numeric:
        _, view = cv2.threshold(view, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        if view.mean() < 127:
            view = 255 - view
    else:
        view = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 2)).apply(view)
    view = cv2.cvtColor(view, cv2.COLOR_GRAY2RGB)

    padded = cv2.copyMakeBorder(view, 12, 12, 12, 12, cv2.BORDER_CONSTANT,
                                value=(255, 255, 255))
    return gray, view, scale, padded
