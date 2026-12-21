"""Offline replay, synthetic fixtures and Phase 05 manifest benchmark."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.aero.imaging.preprocessing import preprocess,PreprocessingConfig
from tools.aero_arbitrate import save


CASES=('clean','contrast','blur','gaussian','impulse','inverse','illumination',
       'skew','rotation','perspective','small','large','clip','invalid','blank')


def fixture(folder,case):
    """Known source geometry with deterministic degradation, no model calls."""
    a=np.full((64,200),240,np.uint8)
    cv2.putText(a,'AERO 06',(8,47),cv2.FONT_HERSHEY_SIMPLEX,1.4,20,3,cv2.LINE_8)
    rng=np.random.default_rng(6)
    if case=='contrast':
        a=np.where(a==20,125,160).astype('uint8')
    elif case=='blur':
        a=cv2.GaussianBlur(a,(15,15),3)
    elif case=='gaussian':
        a=np.clip(a.astype(float)+rng.normal(0,22,a.shape),0,255).astype('uint8')
    elif case=='impulse':
        mask=rng.random(a.shape)
        a[mask<.06]=0
        a[mask>.94]=255
    elif case=='inverse':
        a=255-a
    elif case=='illumination':
        a=np.clip(a.astype(float)-np.linspace(0,155,200),0,255).astype('uint8')
    elif case=='blank':
        a.fill(240)
    elif case in ('small','large'):
        a=cv2.resize(a,(60,18) if case=='small' else (400,128))
    elif case=='rotation':
        a=cv2.rotate(a,cv2.ROTATE_90_CLOCKWISE)
    h,w=a.shape
    poly=np.array([[0,0],[w,0],[w,h],[0,h]],np.float32)
    if case in ('skew','perspective'):
        dst=np.float32([[5,8],[205,38],[195,102],[0,72]] if case=='skew'
                       else [[25,12],[190,5],[210,90],[5,75]])
        a=cv2.warpPerspective(a,cv2.getPerspectiveTransform(poly,dst),(220,110),borderValue=240)
        poly=dst
    if case=='clip':
        poly[0,0]=-10
    if case=='invalid':
        poly=poly[[0,2,1,3]]
    path=Path(folder)/(case+'.png')
    Image.fromarray(a).save(path)
    c=dict(image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),frame_id=0,
           detector={'detector':'synthetic'},tile_id='fixture',scale_id='native',
           boundary={},source_polygon=poly.tolist(),status='accepted')
    return dict(arbitration=dict(originals=[dict(ref='fixture',candidate=c)]),
                hypotheses=[],decisions=[],report=dict(state='success')),path


def overlay(result,path):
    """Paginate comparisons. Show unchanged originals once when no variant exists."""
    derived={v.region for v in result.variants if v.operation!='original'}
    rows=[v for v in result.variants if v.operation!='original' or v.region not in derived]
    pages=[]
    for start in range(0,len(rows),8):
        chunk=rows[start:start+8]
        sheet=Image.new('RGB',(1000,190*len(chunk)),'white')
        draw=ImageDraw.Draw(sheet)
        for i,v in enumerate(chunk):
            top=i*190
            draw.text((8,top+4),v.region+'   original',fill='black')
            draw.text((508,top+4),v.operation if v.operation!='original' else 'No derived variant',fill='black')
            ids=[v.region+'/original']
            if v.operation!='original':
                ids.append(v.variant_id)
            for column,vid in enumerate(ids):
                with Image.fromarray(result.buffers[vid]) as image:
                    image.thumbnail((480,155))
                    sheet.paste(image,(8+column*500,top+25))
        target=path.with_name(hashlib.sha256(path.name.encode()).hexdigest()[:16]+f'-{start//8:03}.png')
        with target.open('xb') as stream:
            sheet.save(stream,format='PNG')
        pages.append(target.name)
    return pages


def memory_sample():
    try:
        import psutil
        sample=psutil.Process().memory_info()
        return dict(rss_bytes=sample.rss,process_lifetime_peak_wset_bytes=getattr(sample,'peak_wset',None))
    except (ImportError,OSError):
        return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['replay','benchmark','synthetic','detect'])
    parser.add_argument('input',type=Path,nargs='?')
    parser.add_argument('--source',type=Path)
    parser.add_argument('--manifest',type=Path,default=Path('data/benchmarks/sanity-20/manifest.json'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--overlays',action='store_true')
    args=parser.parse_args()
    cfg=PreprocessingConfig(**json.loads(args.config.read_bytes())) if args.config else PreprocessingConfig()
    if args.mode!='synthetic' and not args.input:
        parser.error('input required')
    if args.mode=='replay' and not args.source:
        parser.error('--source required')
    args.out.mkdir(parents=True,exist_ok=False)
    entries={}
    def record(name,result,start):
        target=args.out/(name+'.json')
        elapsed=perf_counter()-start
        payload=result.to_dict()
        save(target,payload)
        entries[name]=dict(report=payload['report'],seconds=elapsed,memory=memory_sample(),
                           missing_originals=sum(d.operation=='original' and d.status=='skipped'
                                                 for d in result.decisions),
                           operations=dict(Counter(v.operation for v in result.variants)),
                           decisions=dict(Counter(d.status for d in result.decisions)))
        if args.overlays:
            entries[name]['review_pages']=overlay(result,target.with_suffix('.png'))
    if args.mode=='benchmark':
        paths={e['sha256']:e['path'] for e in json.loads(args.manifest.read_bytes())['entries']}
        files=sorted(args.input.glob('mode_*/*.json'))
        if not files:
            parser.error('no Phase 05 mode artifacts')
        for path in files:
            data=json.loads(path.read_bytes())
            sha=data['arbitration']['input_provenance']['image_sha256']
            start=perf_counter()
            record(path.parent.name+'/'+path.stem,
                   preprocess(data,paths.get(sha),cfg,retain_buffers=args.overlays),start)
    elif args.mode=='synthetic':
        with tempfile.TemporaryDirectory() as folder:
            for case in CASES:
                data,path=fixture(folder,case)
                start=perf_counter()
                record(case,preprocess(data,path,cfg),start)
    else:
        start=perf_counter()
        if args.mode=='detect':
            from core.aero.controller import detect_and_preprocess
            result=detect_and_preprocess(args.input,cfg)
        else:
            result=preprocess(json.loads(args.input.read_bytes()),args.source,cfg)
        record('result',result,start)
    summary=dict(states=dict(Counter(e['report']['state'] for e in entries.values())),
                 missing_originals=sum(e['missing_originals'] for e in entries.values()),
                 operations=dict(sum((Counter(e['operations']) for e in entries.values()),Counter())))
    save(args.out/'report.json',dict(entries=entries,**summary))
    print(json.dumps(summary))


if __name__=='__main__':
    main()
