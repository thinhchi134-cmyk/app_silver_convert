"""Offline Phase 04 replay, benchmark and explicit detection flow."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.aero.regions.arbitrate_stage import replay
from core.aero.regions.arbitration import ArbitrationConfig


def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False)


def benchmark(root,out,cfg):
    out.mkdir(parents=True,exist_ok=False)
    report = {}
    for folder in sorted(root.glob('mode_*')):
        rows = {}
        for path in sorted(folder.glob('*.json')):
            result = replay(json.loads(path.read_bytes()),cfg)
            save(out/folder.name/path.name,result.to_dict())
            rows[path.name] = result.report.to_dict()
        active = [r for r in rows.values() if r['state']!='not_applicable']
        totals = {k:sum(r[k] for r in active) for k in (
            'input_candidates','representative_count','duplicate_groups','duplicate_members',
            'candidate_pairs_considered','theoretical_pairs','polygon_operations','conflicts_preserved',
            'unresolved_candidates','invalid_geometries','seconds')}
        rel = Counter()
        for r in active:
            rel.update(r['relationship_counts'])
        totals.update(relations=dict(rel),states=dict(Counter(r['state'] for r in rows.values())),
            conserved=all(r['candidate_conservation'] and r['original_evidence_preserved'] for r in active),
            exhausted=sum(bool(r['limiting_budgets']) for r in active),
            median_ms=statistics.median(r['seconds']*1000 for r in active),
            rss_sample_max=max((r['rss_after_bytes'] or 0 for r in active),default=0) or None,
            precision=None,recall=None,f1=None)
        report[folder.name]=dict(totals=totals,entries=rows)
        print(folder.name,totals)
    save(out/'report.json',dict(modes=report,config=cfg.to_dict(),inference=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['replay','benchmark','detect'])
    p.add_argument('source',type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--config',type=Path)
    args=p.parse_args()
    cfg=ArbitrationConfig(**json.loads(args.config.read_bytes())) if args.config else ArbitrationConfig()
    if args.mode=='benchmark':
        return benchmark(args.source,args.out,cfg)
    if args.mode=='detect':
        from core.aero.controller import detect_and_arbitrate
        _,result=detect_and_arbitrate(args.source,cfg)
    else:
        result=replay(json.loads(args.source.read_bytes()),cfg)
    save(args.out,result.to_dict())


if __name__=='__main__':
    main()
