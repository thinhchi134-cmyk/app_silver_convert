"""Derive corrected Phase 03 boundary metadata without inference or overwriting evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.aero.regions.detection import candidate_boundary


def migrate(source, target):
    source, target = Path(source), Path(target)
    target.mkdir(parents=True, exist_ok=False)
    entries = []
    for p in sorted(source.glob('mode_*/*.json')):
        raw = p.read_bytes()
        d = json.loads(raw)
        changed = 0
        for c in d['candidates'] + d['rejected']:
            if c['padded']:
                raise ValueError('Old padded artifact needs original plan; padding size is not recorded')
            old = c['boundary']
            edges = {e: old.get('touches_'+e) for e in ('left','top','right','bottom')}
            c['boundary'] = candidate_boundary(c['engine_polygon'], c['engine_input_size'], tile_edges=edges)
            c['boundary'].update(overlap_left=old.get('overlap_left'), overlap_top=old.get('overlap_top'))
            c['boundary']['legacy_tile_edge_inference'] = True
            c['boundary']['original_boundary'] = old
            changed += 1
        d['derived_metadata'] = {'operation': 'boundary-only-03.1',
                                 'source_artifact': p.relative_to(source).as_posix(),
                                 'source_sha256': hashlib.sha256(raw).hexdigest(),
                                 'inference_rerun': False,
                                 'checkpoint_identity': 'historical-null-preserved; cannot retroactively attest weights'}
        out = target / p.relative_to(source); out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
        entries.append({'artifact': out.relative_to(target).as_posix(), 'candidates': changed,
                        'source_sha256': d['derived_metadata']['source_sha256']})
    report = {'operation': 'metadata-only', 'entries': entries, 'candidate_count': sum(e['candidates'] for e in entries),
              'original_artifacts_unchanged': True, 'new_inference': False}
    (target/'preflight.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source'); parser.add_argument('target')
    args = parser.parse_args()
    print(json.dumps(migrate(args.source, args.target)))
