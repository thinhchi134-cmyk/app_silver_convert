import json
import os
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from core.readers.registry import extract
from core.processing.content_cleaner import split_chunks
from core.converters.archives.archive_summary import finished


class ModelTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def sample(self, ext, data, encoding="utf8"):
        p = self.root / ("sample" + ext)
        p.write_text(data, encoding=encoding)
        return p

    def test_large(self):
        for ext in (".e2k", ".$et", ".s2k", ".$2k", ".f2k"):
            with self.subTest(ext=ext):
                data = ('PROGRAM "ETABS" VERSION "20"\n$ POINT COORDINATES\n' +
                        ''.join(f'POINT "{i}" {i} 0 0\n' for i in range(10000))
                        if ext in (".e2k", ".$et") else
                        'TABLE: "JOINT COORDINATES"\n' +
                        ''.join(f'Joint={i} XorR={i} Y=0 Z=0\n' for i in range(10000)))
                cs, _, d, status, complete = extract(self.sample(ext, data+'WARNING unstable floor\n'))
                self.assertEqual((status, complete), ("PARTIAL", False))
                self.assertTrue(finished(ext, cs, status, complete, d))
                out = json.dumps(split_chunks(cs), ensure_ascii=False)
                self.assertIn("10000 ", out)
                self.assertNotIn("9999", out)
                self.assertIn("unstable floor", out)
                self.assertLess(len(out.encode()), 2000)

    def test_fields(self):
        p = self.sample(".F2K", 'TABLE: "PROGRAM CONTROL"\nProgramName=SAFE Version=21 _\n CurrUnits="kN, m"\n'
                        'TABLE: "NEW FIELD"\nName="Móng bè"\nTABLE: "FRAME SECTION ASSIGNMENTS"\nFrame=123 Section="B 200"\n', "utf-16")
        out = str(extract(p)[0])
        for term in ("SAFE", "Móng bè", "kN, m", "B 200"):
            self.assertIn(term, out)
        self.assertNotIn("Frame=123", out)

    def test_invalid(self):
        for data in ("unrelated text", "TABLE: sales\nA=1", 'PROGRAM "ETABS"\x00', ""):
            self.assertFalse(extract(self.sample(".e2k", data))[0])

    def test_etabs_search_terms(self):
        data = ('PROGRAM "ETABS" VERSION "21"\nUNITS "kN" "m"\n'
                '$ STORIES\nSTORY "Tầng mái" HEIGHT 3\n$ MATERIAL PROPERTIES\n'
                'MATERIAL "B35" FC 20\n$ LOAD COMBINATIONS\nCOMBO "CB1" TYPE "Linear Add"')
        out = str(extract(self.sample(".$et", data))[0])
        for term in ("Tầng mái", "HEIGHT 3", "B35", "FC 20", "CB1", "kN"):
            self.assertIn(term, out)

    def test_companion(self):
        for ext, export, program in ((".edb",".e2k","ETABS"),(".sdb",".s2k","SAP2000"),(".fdb",".f2k","SAFE")):
            with self.subTest(ext=ext):
                p = self.sample(ext,"opaque")
                src = self.sample(export, f'PROGRAM "{program}"\n$ STORIES\nSTORY "Roof" HEIGHT 3')
                self.assertIn("Roof", str(extract(p)[0]))
                os.utime(src,(1_600_000_000,)*2)
                self.assertNotIn("Roof", str(extract(p)[0]))
                src.write_text('PROGRAM "OTHER"\nSTORY "Roof" HEIGHT 3')
                self.assertNotIn("Roof", str(extract(p)[0]))

    def test_budget(self):
        data = 'PROGRAM "ETABS"\n' + ''.join(f'$ EXTRA {i}\n'+('建'*200)+'\n' for i in range(400))
        cs, _, d, *_ = extract(self.sample(".e2k",data))
        self.assertTrue(0 < len(cs) <= 30)
        self.assertLess(len(json.dumps([split_chunks(cs),d],ensure_ascii=False).encode()),50000)

    def test_zip(self):
        p = self.root / "sample.zip"
        with ZipFile(p,"w") as z:
            z.writestr("model.e2k",'PROGRAM "ETABS"\nSTORY "TopFloor" HEIGHT 3\n$ POINT COORDINATES\nPOINT "9999" 1 2')
        result = str(extract(p, archive_temp_dir=self.root)[0])
        self.assertIn("TopFloor", result)
        self.assertNotIn("9999", result)
