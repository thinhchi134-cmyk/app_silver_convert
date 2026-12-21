"""Synthetic geometry and mock cross-detector tests. No secondary inference."""
from dataclasses import replace
import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from shapely.affinity import rotate
from shapely.geometry import Polygon
from PIL import Image

from core.aero.regions.arbitration import ArbitrationConfig
from core.aero.regions.arbitrate_stage import arbitrate, replay
from core.aero.controller import detect_and_arbitrate
from core.aero.regions.detection import build_candidate, candidate_boundary, DetectionBudget
from test_aero_detection import make_engine, make_tile_dict, IDENT_DICT
from test_aero_detect_stage import FakeDetectorAdapter


def rect(x=20,y=20,w=100,h=10):
    return ((x,y),(x+w,y),(x+w,y+h),(x,y+h))


def obs(name,points=None,**kw):
    c=build_candidate(make_engine(),0,.8,None,make_tile_dict(),IDENT_DICT,3000,2000,1)
    points=rect() if points is None else points
    return replace(c,candidate_id=name,source_polygon=points,source_bbox=None,**kw)


class ArbitrationTests(unittest.TestCase):
    def relation(self,a,b):
        return arbitrate([a,b]).pairs[0].relation

    def test_exact_reversed_vertices(self):
        r=self.relation(obs('a'),obs('b',rect()[::-1]))
        self.assertEqual(r.relationship,'exact_duplicate')
        self.assertEqual(r.measurements['intersection_area'],1000)

    def test_near_cross_scale_tile_pass(self):
        r=arbitrate([obs('a',scale_id='ctx'),obs('b',rect(22),tile_id='other',pass_role='secondary')])
        self.assertEqual(r.pairs[0].relation.relationship,'near_duplicate')
        self.assertEqual(r.groups[0].representative,'b:1')
        self.assertEqual(len(r.groups[0].alternatives),1)

    def test_mock_secondary_score_isolation(self):
        a=obs('a',score=.01)
        b=obs('b',score=.99,detector={'detector':'mock_other'})
        for pair in ([a,b],[replace(a,score=.99),replace(b,score=.01)]):
            self.assertEqual(arbitrate(pair).groups[0].representative,'a:1')

    def test_containment(self):
        r=self.relation(obs('a'),obs('b',rect(w=80)))
        self.assertEqual(r.relationship,'containment')
        self.assertEqual(r.measurements['containment_b'],1)

    def test_two_lines_in_parent(self):
        r=arbitrate([obs('a',rect(h=30)),obs('b'),obs('c',rect(y=40))])
        self.assertEqual(r.report.relationship_counts['granularity_conflict'],2)
        self.assertEqual(len(r.groups),3)
        self.assertEqual(len(r.groups[0].conflict_group_ids),2)

    def test_partial_polygon_area(self):
        rel=self.relation(obs('a'),obs('b',rect(70)))
        self.assertEqual(rel.relationship,'partial_overlap')
        self.assertAlmostEqual(rel.measurements['iou'],1/3)
        self.assertAlmostEqual(rel.measurements['union_area'],1500)
        self.assertAlmostEqual(rel.measurements['projected_overlap'],.5)

    def test_fragments_remain_separate(self):
        boundary=candidate_boundary(rect(x=0),(200,100))
        r=arbitrate([obs('a',boundary=boundary),obs('b',rect(122),tile_id='second')])
        self.assertEqual(r.pairs[0].relation.relationship,'complementary_fragments')
        self.assertEqual(len(r.groups),2)
        self.assertTrue(r.deferred_secondary_requests)

    def test_rotated_crossing_same_bbox(self):
        def tilted(deg):
            return tuple(rotate(Polygon(rect()),deg).exterior.coords)[:-1]
        rel=self.relation(obs('a',tilted(45)),obs('b',tilted(-45)))
        self.assertAlmostEqual(rel.measurements['orientation_difference_deg'],90)
        self.assertAlmostEqual(rel.measurements['intersection_area'],100)
        self.assertLess(rel.measurements['iou'],.1)

    def test_invalid_preserved(self):
        for points in ((),((1,1),(2,2),(3,3)),((0,0),(4,4),(4,0),(0,4)),
                       ((0,0),(1,1),(float('nan'),2))):
            r=arbitrate([obs('a',points)])
            self.assertEqual(r.report.invalid_geometries,1)
            self.assertIsNone(r.groups[0].representative)
            self.assertEqual(len(json.loads(r.to_json())['originals']),1)

    def test_separate_lines(self):
        self.assertEqual(self.relation(obs('a'),obs('b',rect(y=32))).relationship,'independent')

    def test_adjacent_cells(self):
        self.assertEqual(self.relation(obs('a'),obs('b',rect(120))).relationship,'independent')

    def test_ambiguous_square(self):
        r=self.relation(obs('a',rect(h=100)),obs('b',rect(24,h=100)))
        self.assertEqual(r.relationship,'ambiguous')
        self.assertIsNone(r.measurements['orientation_difference_deg'])

    def test_non_transitive(self):
        rows=[obs('a'),obs('b',rect(25)),obs('c',rect(30))]
        for order in itertools.permutations(rows):
            r=arbitrate(order)
            self.assertEqual([g.members for g in r.groups],[('a:1','b:1'),('c:1',)])
            self.assertTrue(all(g.uncertain for g in r.groups))

    def test_immutability_and_links(self):
        a,b=obs('a'),obs('b')
        snapshot=json.dumps(a.to_dict())
        r=arbitrate([a,b])
        payload=r.to_dict()
        payload['originals'][0]['candidate']['detector'].clear()
        self.assertEqual(snapshot,json.dumps(a.to_dict()))
        self.assertEqual(r.decisions[0].pair_evidence_ids,(r.pairs[0].pair_id,))
        self.assertTrue(r.report.original_evidence_preserved)

    def test_frame_image_and_repeated_id_isolation(self):
        r=arbitrate([obs('a'),obs('a',image_sha256='z'),obs('a',frame_id=1)])
        self.assertEqual(len(r.pairs),0)
        self.assertEqual(len(r.originals),3)

    def test_strtree_matches_exhaustive_overlap(self):
        rows=[obs(str(i),rect(i*13,i%4*9)) for i in range(45)]
        actual={frozenset(p.original_candidate_ids) for p in arbitrate(rows).pairs
                if p.relation.measurements['intersection_area']>0}
        expected={frozenset((a.candidate_id,b.candidate_id)) for a,b in itertools.combinations(rows,2)
                  if Polygon(a.source_polygon).intersection(Polygon(b.source_polygon)).area>0}
        self.assertEqual(actual,expected)

    def test_limits(self):
        for k,v in [('max_pairs',1),('max_candidates',2),('max_polygon_operations',19),
                    ('max_vertices_per_candidate',3),('max_group_size',2)]:
            r=arbitrate([obs(x) for x in 'abc'],ArbitrationConfig(**{k:v}))
            self.assertEqual(r.state,'partial')
            self.assertIn(k,r.report.limiting_budgets)
            self.assertTrue(r.report.candidate_conservation)
            self.assertEqual(r.report.unresolved_candidates,3)
            self.assertLessEqual(r.report.polygon_operations,r.config.max_polygon_operations)
            self.assertLessEqual(r.report.candidate_pairs_considered,r.config.max_pairs)

    def test_advisory(self):
        r=arbitrate([obs('a')],ArbitrationConfig(advisory_seconds=0))
        self.assertEqual(r.state,'success')
        self.assertTrue(r.report.advisory_exceeded)

    def test_controller_partial_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'image.png'
            Image.new('RGB',(200,200)).save(path)
            d,r=detect_and_arbitrate(path,adapter=FakeDetectorAdapter(),budget=DetectionBudget(max_tiles_per_image=0))
            self.assertTrue(r.unresolved_regions)
            self.assertEqual(r.state,d.state)
            self.assertEqual(replay(json.loads(d.to_json())).state,d.state)

    def test_offline_without_model_import(self):
        data=dict(state='success',candidates=[obs('a').to_dict()],rejected=[],report=dict(unprocessed_tiles=[]))
        code="""import json,sys
from core.aero.regions.arbitrate_stage import replay
r=replay(json.load(sys.stdin))
assert not any(x in sys.modules for x in ('paddle','paddleocr','core.ocr'))
print(r.to_json())"""
        out=subprocess.run([sys.executable,'-X','utf8','-c',code],input=json.dumps(data),
                           capture_output=True,encoding='utf8',check=True)
        self.assertEqual(json.loads(out.stdout)['originals'][0]['candidate'],data['candidates'][0])

