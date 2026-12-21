"""PRE-01 through PRE-20. Synthetic quality routing, no detector imports."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from core.aero.imaging.preprocessing import PreprocessingConfig,preprocess
from tools.aero_preprocess import fixture
from core.aero.imaging.restoration import measure, restore


class RestorationTests(unittest.TestCase):
    def test_dense_strokes_and_isolated_marks(self):
        image = np.full((48, 120, 3), 255, dtype=np.uint8)
        for x in range(5, 115, 15):
            image[10:44, x:x+12] = 0
        image[3:6, 20:23] = 0
        for rgb in (image, 255-image):
            profile = measure(rgb)
            self.assertEqual(profile.dark_ink, rgb[0, 0, 0] == 255)
            result = restore(rgb, profile, strong=True)
            self.assertTrue(np.array_equal(result[3:6, 20:23], rgb[3:6, 20:23]))
            self.assertLess(np.sum(result != rgb[0, 0, 0]), np.sum(rgb != rgb[0, 0, 0]))

    def test_fine_strokes_not_eroded(self):
        image = np.full((32, 100, 3), 255, dtype=np.uint8)
        image[5:26, 4::7] = 0
        self.assertTrue(np.array_equal(restore(image, measure(image), strong=True), image))


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)

    def case(self,name,*,expected_source='verified',**kwargs):
        data,path=fixture(self.folder,name)
        r=preprocess(data,path,PreprocessingConfig(**kwargs))
        self.assertEqual(r.report.source,expected_source)
        return r

    def routed(self,result,op):
        self.assertTrue(any(d.operation==op and d.status=='kept' for d in result.decisions),
                        result.decisions)

    def test_PRE_01_clean(self):
        self.assertEqual([v.operation for v in self.case('clean').variants],['original'])

    def test_small_context_keeps_inverse_and_budget(self):
        result = self.case('small', small_text_context=True, max_variants=5)
        for op in ('context', 'context_thin'):
            self.routed(result, op)
            v = next(item for item in result.variants if item.operation == op)
            np.testing.assert_allclose(np.array(v.inverse) @ v.forward, np.eye(3))
        capped = self.case('small', small_text_context=True, max_variants=1)
        self.assertEqual([v.operation for v in capped.variants], ['original'])

    def test_PRE_02_contrast(self):
        self.routed(self.case('contrast'),'clahe')

    def test_PRE_03_blur(self):
        self.routed(self.case('blur',sharpen=True),'sharpen')
        self.assertNotIn('sharpen',[v.operation for v in self.case('blur').variants])

    def test_PRE_04_gaussian(self):
        self.routed(self.case('gaussian',denoise=True,drawing_like=False),'bilateral')

    def test_PRE_05_impulse(self):
        self.routed(self.case('impulse',denoise=True,drawing_like=False),'median')

    def test_PRE_06_polarity(self):
        r=self.case('inverse',normalize_polarity=True)
        self.routed(r,'invert')
        self.assertEqual(r.variants[0].quality.polarity,'light_on_dark')

    def test_PRE_07_illumination(self):
        self.routed(self.case('illumination'),'illumination')

    def test_PRE_08_skew(self):
        self.routed(self.case('skew'),'deskew')

    def test_PRE_09_rotation(self):
        r=self.case('rotation')
        self.routed(r,'deskew')
        w,h=r.variants[1].size
        self.assertGreater(w,h)

    def test_PRE_10_perspective(self):
        self.routed(self.case('perspective'),'rectify')
        self.assertTrue(any(d.reason=='excessive_distortion' for d in
                            self.case('perspective',max_distortion=1).decisions))

    def test_PRE_11_small(self):
        r=self.case('small',target_height=200)
        self.routed(r,'upscale')
        self.assertEqual(r.variants[1].size,(240,72))

    def test_PRE_12_large(self):
        self.assertNotIn('upscale',[v.operation for v in self.case('large').variants])

    def test_PRE_13_clip(self):
        r=self.case('clip')
        self.assertTrue(r.regions['original:fixture']['clipped'])
        self.assertEqual(r.variants[0].size,(200,64))

    def test_PRE_14_invalid(self):
        r=self.case('invalid')
        self.assertFalse(r.variants)
        self.assertEqual(r.decisions[0].reason,'invalid_polygon')

    def test_PRE_15_blank(self):
        r=self.case('blank',sharpen=True,binarize=True)
        self.assertTrue(r.variants[0].quality.blank)
        self.assertEqual(len(r.variants),1)

    def test_PRE_16_identity(self):
        data,path=fixture(self.folder,'clean')
        path.write_bytes(b'changed')
        r=preprocess(data,path)
        self.assertEqual(r.report.source,'hash_mismatch')
        self.assertFalse(r.buffers)

    def test_PRE_17_immutable(self):
        data,path=fixture(self.folder,'inverse')
        raw=path.read_bytes()
        r=preprocess(data,path,PreprocessingConfig(normalize_polarity=True))
        buf=r.buffers[r.variants[0].variant_id]
        with Image.open(path) as im:
            np.testing.assert_array_equal(buf,np.asarray(im.convert('RGB')))
        self.assertFalse(buf.flags.writeable)
        self.assertEqual(raw,path.read_bytes())
        json.dumps(r.to_dict(),allow_nan=False)

    def test_PRE_18_limits(self):
        for key,value in [('max_pixels',1080),('max_bytes',1),('max_variants',1)]:
            source='verified_decode_skipped' if key=='max_bytes' else 'verified'
            r=self.case('small',expected_source=source,**{key:value})
            self.assertEqual(r.report.state,'partial')
            self.assertIn(key,r.report.limits)
            if key!='max_bytes':
                self.assertEqual(r.variants[0].operation,'original')
            else:
                self.assertFalse(r.buffers)
                self.assertEqual(r.report.pixels,0)
                self.assertFalse(r.variants)

    def test_decode_scratch_is_released_before_crop(self):
        data,path=fixture(self.folder,'large')
        # 400x128 grayscale: conversion needs 409600 bytes. One RGB
        # frame plus crop workspace fits 6.8 MB, two frames would not.
        cfg=PreprocessingConfig(max_bytes=6_800_000)
        r=preprocess(data,path,cfg)
        self.assertEqual(r.report.state,'success')
        self.assertIn('original:fixture/original',r.buffers)
        self.assertLessEqual(r.report.estimated_peak_bytes,cfg.max_bytes)

    def test_metadata_replay_releases_buffers_without_changing_hashes(self):
        data,path=fixture(self.folder,'contrast')
        full=preprocess(data,path)
        streamed=preprocess(data,path,retain_buffers=False)
        self.assertFalse(streamed.buffers)
        self.assertEqual(streamed.variants,full.variants)
        self.assertEqual(streamed.decisions,full.decisions)

    def test_crop_workspace_can_exhaust_budget_after_decode(self):
        r=self.case('large',max_bytes=3_000_000)
        self.assertEqual(r.report.state,'partial')
        self.assertIn('max_bytes',r.report.limits)
        self.assertFalse(r.variants)

    def test_PRE_19_roundtrip(self):
        for case in ('skew','perspective','small','rotation'):
            r=self.case(case)
            for v in r.variants:
                p=np.array([15.25,8.5,1.])
                q=np.array(v.forward)@p
                back=np.array(v.inverse)@(q/q[2])
                np.testing.assert_allclose(back/back[2],p,atol=1e-7)

    def test_PRE_20_repeatable(self):
        self.assertEqual(self.case('contrast').to_dict(),self.case('contrast').to_dict())

    def test_reconstruction_envelope_and_refs(self):
        data,path=fixture(self.folder,'clean')
        data['hypotheses']=[dict(id=3,image_sha256=data['arbitration']['originals'][0]['candidate']['image_sha256'],
            frame_id=0,refs=['fixture'],groups=['g'],pair_ids=[],operation='boundary',config_hash='r',
            region=dict(origin='derived_hypothesis',parts=[[[20,10],[90,10],[90,50],[20,50]]],
                        crop_envelope=[15,10,100,50]))]
        data['decisions']=[dict(hypothesis=3,status='accepted')]
        r=preprocess(data,path)
        v=next(v for v in r.variants if v.region=='hypothesis:3')
        self.assertEqual(v.size,(85,40))
        self.assertEqual(v.forward[0][2],-15)
        self.assertEqual(r.regions[v.region]['refs'],['fixture'])

