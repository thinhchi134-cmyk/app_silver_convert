"""Phase 03 review regressions; synthetic inputs, no model initialization."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from core.aero.regions.detection import candidate_boundary, DetectionBudget, DetectorConfig
from core.aero.regions.det_paddle_ppocr import checkpoint_digest, PaddlePPDetAdapter
from core.aero.regions.detectors import DetectorInferenceError, DetectorInput, create_detector
from core.aero.regions.detect_stage import run_detection
from core.aero.recognizers.inference_cache import InferenceCache
from core.aero.types import AeroConfig
from test_aero_detect_stage import FakeDetectorAdapter


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'test.png'
        Image.new('RGB', (240, 320), 'white').save(self.path)
        self.cfg = AeroConfig(tile_size=160, tile_overlap=32, context_enabled=False)

    def test_failed_call_spends_hard_budget(self):
        for budget in (DetectionBudget(max_inference_calls=1), DetectionBudget(max_tiles_per_image=1)):
            ad = FakeDetectorAdapter(fail_on_call=1)
            result = run_detection(self.path, config=self.cfg, adapter=ad, budget=budget)
            self.assertEqual(ad.calls, 1)
            self.assertEqual(result.state, 'failed')
            self.assertEqual(len(result.report.unprocessed_tiles), 6)

    def test_empty_scale_filter_structured(self):
        r = run_detection(self.path, config=self.cfg, scale_ids=('missing',))
        self.assertEqual(r.state, 'failed')
        self.assertIn('plan_empty_scale_filter', r.report.partial_reasons)

    def test_default_registry_and_missing_checkpoint(self):
        with patch('core.aero.regions.detectors._ADAPTER_REGISTRY', {}):
            self.assertIsInstance(create_detector('paddle_ppocr_det'), PaddlePPDetAdapter)
            adapter = PaddlePPDetAdapter(DetectorConfig(model_dir=str(self.path / 'missing')))
        r = run_detection(self.path,
                          detector_config=DetectorConfig(model_dir=str(self.path / 'missing')),
                          adapter=adapter)
        self.assertEqual(r.state, 'failed')

    def test_logo_boundary(self):
        b = candidate_boundary(((138,80),(170,80),(170,90),(138,90)), (186,126),
                               tile_edges=dict.fromkeys(('left','right','top','bottom'), True))
        self.assertFalse(any(b['touches_'+e] for e in ('left','right','top','bottom')))
        self.assertFalse(b['potentially_clipped'])
        self.assertTrue(all(b['tile_touches_image_boundary'].values()))

    def test_padding_and_clipping_are_separate(self):
        b = candidate_boundary(((4,20),(40,20),(40,30),(4,30)), (100,100), {'px':10},
                               dict.fromkeys(('left','right','top','bottom'), False))
        self.assertTrue(b['candidate_intersects_padding'])
        self.assertTrue(b['potentially_clipped'])
        self.assertFalse(b['touches_left'])

    def test_checkpoint_bytes_invalidate_identity(self):
        root = Path(self.tmp.name) / 'model'; root.mkdir()
        p = root / 'weights'; p.write_bytes(b'aaa')
        first = checkpoint_digest(root)
        p.write_bytes(b'bbb')
        self.assertNotEqual(first, checkpoint_digest(root))
        self.assertNotEqual(DetectorConfig(model_dir='a').config_hash(), DetectorConfig(model_dir='b').config_hash())

    def test_unknown_checkpoint_is_adapter_session_scoped(self):
        cache = InferenceCache()
        a, b = FakeDetectorAdapter(), FakeDetectorAdapter()
        run_detection(self.path, config=self.cfg, adapter=a, cache=cache)
        run_detection(self.path, config=self.cfg, adapter=b, cache=cache)
        self.assertEqual(b.calls, 6)

    def test_actual_pixels_participate_in_key(self):
        from dataclasses import replace
        from core.aero.imaging.tile_provider import TileProvider
        cache = InferenceCache(); ad = FakeDetectorAdapter()
        run_detection(self.path, config=self.cfg, adapter=ad, cache=cache)
        original = TileProvider.materialize
        def changed(provider, tile, scale):
            mat = original(provider, tile, scale)
            return replace(mat, array=np.zeros_like(mat.array))
        with patch.object(TileProvider, 'materialize', changed):
            run_detection(self.path, config=self.cfg, adapter=ad, cache=cache)
        self.assertEqual(ad.calls, 12)

    def test_generator_failure_is_structured(self):
        class Engine:
            def predict(self, arrays):
                yield from ()
                raise RuntimeError('generator failure')
        ad = PaddlePPDetAdapter(); ad._model = Engine()
        with self.assertRaises(DetectorInferenceError):
            ad.run_batch([DetectorInput('x', np.zeros((10,10,3),dtype=np.uint8))])

    def test_tile_transform_origin_matches_actual_raster_crop(self):
        from core.aero.imaging.resolution import PlannerInput, plan_resolution
        from core.aero.imaging.transforms import TransformChain
        plan = plan_resolution(PlannerInput(image_sha256='x', normalized_size=(10503,6000)),
                               AeroConfig()).plan
        for tile in plan.tiles:
            chain = TransformChain.from_dict(tile.transform_chain)
            scale = next(s for s in plan.scales if s.scale_id == tile.scale_id)
            rx, ry = tile.raster_box[:2]
            point = chain.point(rx * 10503 / scale.target_size[0], ry * 6000 / scale.target_size[1])
            self.assertAlmostEqual(point[0], tile.padding['px'])
            self.assertAlmostEqual(point[1], tile.padding['px'])


if __name__ == '__main__':
    unittest.main()
