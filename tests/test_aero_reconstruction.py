"""Synthetic controlled geometry. No real secondary model or text recognition."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from shapely.affinity import rotate
from shapely.geometry import Polygon
from test_aero_arbitration import obs,rect
from core.aero.regions.arbitrate_stage import arbitrate
from core.aero.regions.detection import candidate_boundary
from core.aero.regions.reconstruction import reconstruct,ReconstructionConfig
from tools.aero_reconstruct import fixture


def piece(name,x,y=20,angle=0,clip=True,w=50,h=10):
    poly=tuple(rotate(Polygon(rect(x,y,w,h)),angle,origin=(0,0)).exterior.coords)[:-1]
    b=candidate_boundary(rect(20,20,w,h),(20+w if clip else 500,500),
                         tile_edges=dict(left=False,right=False,top=False,bottom=False))
    return obs(name,poly,normalized_polygon=poly,boundary=b,tile_id=name)


def outcomes(r,op):
    return [d.status for h,d in zip(r.hypotheses,r.decisions) if h.operation==op]


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'test.png'
        self.arb=fixture(self.path,'normal')

    def test_horizontal_and_geometry_only(self):
        r=reconstruct(self.arb)
        self.assertEqual(outcomes(r,'fragment'),['accepted'])
        self.assertEqual(outcomes(r,'boundary'),['deferred_pixels'])
        self.assertEqual(len(r.hypotheses[-1].region.parts),2)

    def test_vertical_rotated(self):
        for deg in (90,30):
            a=piece('a',20,angle=deg)
            if deg==90:
                a=replace(a,boundary=candidate_boundary(rect(20,20,10,50),(200,70)))
            b=piece('b',73,angle=deg,clip=False)
            self.assertEqual(outcomes(reconstruct(arbitrate([a,b])),'fragment'),['accepted'])

    def test_overlap(self):
        r=reconstruct(arbitrate([piece('a',20),piece('b',65)]))
        self.assertEqual(r.edges[0].kind,'overlapping_continuation')

    def test_competing_transitive(self):
        r=reconstruct(arbitrate([piece(str(i),i) for i in (20,73,126)]))
        self.assertEqual(outcomes(r,'fragment'),['alternative','alternative'])
        self.assertTrue(all(len(h.refs)<=2 for h in r.hypotheses))

    def test_source_edge_and_padding(self):
        for pad in (0,4):
            b=candidate_boundary(rect(20,20,50,10),(70,100),{'px':pad},{'right':True})
            r=reconstruct(arbitrate([replace(piece('a',20),boundary=b)]))
            self.assertEqual(r.decisions[0].reason,'padding' if pad else 'source_perimeter')

    def test_cells_lines_and_height(self):
        for b in (piece('b',73),piece('b',20,32),piece('b',73,h=18)):
            r=reconstruct(arbitrate([piece('a',20,clip=False),replace(b,boundary=piece('z',20,clip=False).boundary)]))
            self.assertNotIn('accepted',outcomes(r,'fragment'))

    def test_split_retains_parent(self):
        r=reconstruct(arbitrate([obs('p',rect(h=35)),obs('a'),obs('b',rect(y=40))]))
        self.assertEqual(outcomes(r,'split'),['alternative'])
        self.assertEqual(len(r.arbitration['originals']),3)

    def test_verified_polarities(self):
        for name in ('inverse','normal'):
            r=reconstruct(fixture(self.path,name),path=self.path)
            self.assertEqual(r.report.source,'verified')
            self.assertTrue(r.hypotheses[0].pixels['continuous'])
            self.assertEqual(outcomes(r,'fragment'),['accepted'])

    def test_boundary_alone(self):
        c=self.arb.originals[0]['candidate']
        from core.aero.regions.arbitration import candidate_from_dict
        r=reconstruct(arbitrate([candidate_from_dict(c)]),path=self.path)
        self.assertEqual(outcomes(r,'boundary'),['accepted'])
        self.assertEqual(r.hypotheses[0].region.crop_envelope[2],82)

    def test_gap_and_drawing_line(self):
        for name in ('blank','line'):
            r=reconstruct(fixture(self.path,name),path=self.path)
            self.assertEqual(outcomes(r,'fragment'),['deferred_layout'])

    def test_missing_mismatch(self):
        self.path.write_bytes(b'wrong')
        self.assertEqual(reconstruct(self.arb,path=self.path).report.source,'hash_mismatch')
        self.assertEqual(reconstruct(self.arb,path=self.path.parent/'missing').report.source,'unavailable')

    def test_immutable_and_repeatable(self):
        d=self.arb.to_dict()
        snap=deepcopy(d)
        a=reconstruct(d)
        b=reconstruct(d)
        self.assertEqual(a.hypotheses,b.hypotheses)
        self.assertEqual(d,snap)
        self.assertEqual(len(a.hypotheses),len(a.decisions))

    def test_invalid_and_identity(self):
        r=reconstruct(arbitrate([obs('x',()),piece('a',20),replace(piece('b',73),frame_id=1)]))
        self.assertFalse(r.edges)
        self.assertTrue(r.unresolved)
        self.assertEqual(len(r.arbitration['originals']),3)

    def test_budget_fallback(self):
        for name in ('max_polygon_operations','max_group_size','max_nodes','max_observations','max_hypotheses',
                     'max_edges','max_relationships','max_pixels','max_pixel_ops','max_extension'):
            r=reconstruct(self.arb,ReconstructionConfig(**{name:0}),self.path)
            self.assertIn(name,r.report.limits)
            self.assertEqual(r.report.state,'partial')
            self.assertEqual(len(r.arbitration['originals']),2)

    def test_offline_isolated(self):
        cmd="""import sys,json
from core.aero.regions.reconstruction import reconstruct
r=reconstruct(json.load(sys.stdin))
assert 'paddle' not in sys.modules and 'paddleocr' not in sys.modules and 'core.ocr' not in sys.modules
assert r.report.counts['inputs']==2"""
        subprocess.run([sys.executable,'-X','utf8','-c',cmd],input=self.arb.to_json(),encoding='utf8',check=True)
