"""Phase 05 standalone replay and controlled benchmark."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from PIL import Image, ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.aero.regions.reconstruction import reconstruct, ReconstructionConfig
from core.aero.regions.arbitrate_stage import arbitrate
from core.aero.regions.detection import DetectionCandidate, candidate_boundary, polygon_bbox
from tools.aero_arbitrate import save


def fixture(path, variant):
    bg = 0 if variant=='inverse' else 255
    im = Image.new('L',(160,80),bg)
    pen = ImageDraw.Draw(im)
    pen.rectangle((20,34,130,37),fill=255-bg)
    if variant=='blank':
        pen.rectangle((70,30,73,41),fill=bg)
    if variant=='line':
        pen.line((72,10,72,60),fill=255-bg)
    im.save(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = []
    for i,(x,X) in enumerate(((20,70),(74,130))):
        poly = ((x,30),(X,30),(X,42),(x,42))
        size = (70 if not i else 160,80)
        b = candidate_boundary(poly,size,tile_edges=dict(left=True,right=bool(i),top=True,bottom=True))
        rows.append(DetectionCandidate(str(i),'det','accepted',None,sha,0,{'detector':'synthetic'},
            'native',str(i),'primary',poly,size,polygon_bbox(poly),None,None,'synthetic',
            poly,poly,polygon_bbox(poly),{},size,b,False))
    return arbitrate(rows)


def run(args):
    cfg = ReconstructionConfig(**json.loads(args.config.read_bytes())) if args.config else ReconstructionConfig()
    if args.mode=='detect':
        from core.aero.controller import detect_and_reconstruct
        return save(args.out,detect_and_reconstruct(args.input,cfg).to_dict())
    if args.mode=='replay':
        return save(args.out,reconstruct(json.loads(args.input.read_bytes()),cfg,args.source).to_dict())
    args.out.mkdir(parents=True,exist_ok=False)
    report = {}
    if args.mode=='controlled':
        for name in ('normal','inverse','blank','line'):
            path = args.out/(name+'.png')
            arb = fixture(path,name)
            result = reconstruct(arb,cfg,path)
            save(args.out/(name+'.json'),result.to_dict())
            report[name]=asdict(result.report)
            with Image.open(path) as image:
                review=image.convert('RGB')
            draw=ImageDraw.Draw(review)
            for o in result.arbitration['originals']:
                draw.rectangle(o['candidate']['source_bbox'],outline='blue')
            for h,d in zip(result.hypotheses,result.decisions):
                if d.status=='accepted':
                    draw.rectangle(h.region.crop_envelope,outline='orange')
            review.save(args.out/(name+'-overlay.png'))
    else:
        paths={e['sha256']:e['path'] for e in json.loads(args.manifest.read_bytes())['entries']}
        for folder in sorted(args.input.glob('mode_*')):
            for use in (False,True):
                key=folder.name+('_pixel' if use else '_geometry')
                counts=Counter()
                entries={}
                for p in sorted(folder.glob('*.json')):
                    data=json.loads(p.read_bytes())
                    sha=data['input_provenance']['image_sha256']
                    path=paths.get(sha,'') if use and sha else None
                    r=reconstruct(data,cfg,path)
                    out=r.to_dict()
                    assert json.loads(json.dumps(out['arbitration']))==data
                    assert [h.id for h in r.hypotheses]==[d.hypothesis for d in r.decisions]
                    save(args.out/key/p.name,out)
                    entries[p.name]=asdict(r.report)
                    counts.update(r.report.counts)
                    counts[r.report.source]+=1
                    counts[r.report.state]+=1
                    counts['seconds']+=r.report.seconds
                    counts['rss_max']=max(counts['rss_max'],r.report.rss_bytes or 0)
                report[key]=dict(totals=dict(counts),entries=entries)
                print(key,dict(counts),flush=True)
    save(args.out/'report.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['replay','detect','benchmark','controlled'])
    parser.add_argument('input',type=Path,nargs='?')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--manifest',type=Path,default=Path('data/benchmarks/sanity-20/manifest.json'))
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args())
