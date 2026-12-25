import argparse
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from silver_transfer import semantic_images as app


from silver_transfer import image_observations as obs, image_context as context


def fact(field="main_subject", value="ngôi nhà mái đỏ", certainty="clear"):
    return dict(field=field, value=value, evidence="Mái tam giác màu đỏ phía trên", certainty=certainty)


def sample():
    return obs.prepare(dict(category="other", observations=[fact()]))


class CaptionHintTests(unittest.TestCase):
    def test_raw_folder_hints_only_reach_first_visual_read(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "Viet Capital Center" / "raw"
            root.mkdir(parents=True)
            path = root / "1.jpg"
            path.touch()
            row = dict(source_path=path.name, file_name=path.name, provenance={})
            metadata = {"1.jpg": {"floor": "Tang-03", "captured_at": "invalid"}}
            with patch.object(obs, "request", return_value={
                    "category": "other", "observations": [fact()]}) as request:
                app.describe_with_context(row, object(), path, root, metadata, "4b", None)
            prompt = request.call_args_list[0].args[2]
            hints = json.loads(prompt.splitlines()[-1])
            self.assertEqual(hints, {"folders": ["Viet Capital Center"], "floor": "Tang-03", "project_name": "Viet Capital Center"})
            for call in request.call_args_list[1:]:
                self.assertNotIn("Tang-03", call.args[2])
            self.assertTrue(row["requires_review"])


    def test_original_server_folder(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "a.jpg"
            photo.touch()
            row = dict(source_path="a.jpg", file_name="a.jpg", provenance={}, description="Mặt nước.")
            context.attach(row, photo, root, {"a.jpg": {
                "file_path": "//server/files/Project/P100-P051/P100-Hoa Binh Complex/180118_Ho boi khu B/a.jpg"}})
            context.combine(row, "model")
            self.assertEqual(row["description"], "Mặt nước. Ảnh thuộc hồ sơ hồ bơi khu B của dự án Hoa Binh Complex (P100).")
            self.assertEqual(row["metadata"]["sources"]["project_name"], "file_path")
            self.assertNotIn("server", row["description"])

    def test_link_and_manifest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "b.jpg"
            photo.touch()
            row = dict(source_path="b.jpg", file_name="b.jpg", provenance={}, description="Ảnh.",
                       folder_hint="https://example.org/Forms/view.aspx?id=%2FP100-Hoa%20Binh%20Complex%2F160402_Hinh%20anh%20san%20tang%205%20khu%20B&token=private")
            context.attach(row, photo, root, {"b.jpg": {"metadata":{"floor":"6"}}})
            context.combine(row, "model")
            self.assertIn("sàn tầng 6 khu B", row["description"])
            self.assertEqual(row["metadata"]["project_code"], "P100")
            self.assertTrue(row["requires_review"])
            self.assertNotIn("private", json.dumps(row))

    def test_work_item_check_adds_without_replacing(self):
        row = sample()
        row["work_item"] = "hồ bơi"
        before = row["visual_sentences"].copy()
        with patch.object(obs, "request", return_value=dict(visible=False)):
            obs.inspect_work_item(row, object(), "9b")
        self.assertEqual(before, row["visual_sentences"])
        with patch.object(obs, "request", return_value=dict(visible=True,
                value="hồ bơi có thang inox", evidence="bậc thang cong sát thành bể bên phải")):
            obs.inspect_work_item(row, object(), "9b")
        self.assertEqual(row["visual_sentences"][:-1], before)
        self.assertIn("thang inox", row["visual_sentences"][-1])

    def test_capture_templates(self):
        self.assertEqual(context.camera_name("SONY", "Xperia M2"), "SONY Xperia M2")
        self.assertEqual(context.camera_name("Canon", "Canon EOS R"), "Canon EOS R")
        self.assertEqual(context.source_caption(dict(camera="Canon EOS R")), "Ảnh được chụp bằng Canon EOS R.")
        self.assertEqual(context.source_caption(dict(exif_artist="Studio A")), "EXIF ghi nhận tác giả là Studio A.")
        self.assertEqual(context.source_caption(dict(uploaded_by="B", modified_at="2026-01-01")), "")
        self.assertEqual(context.source_caption(dict(uploaded_at="2026-01-01")), "Ảnh được tải lên ngày 01/01/2026.")

    def test_capture_with_exif_and_upload(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "a.jpg"
            exif = Image.Exif()
            exif[271], exif[272], exif[315] = "SONY", "Xperia M2", "Studio"
            Image.new("RGB", (8, 8)).save(path, exif=exif)
            _, info = app.inspect_image(path)
            row = dict(info, provenance={}, source_path="a.jpg", file_name="a.jpg", description="Ảnh mẫu.")
            context.attach(row, path, root, {"a.jpg": dict(photographer="Nguyễn A", uploaded_by="B",
                           uploaded_at="2026-12-22T09:30:45+07:00")})
            context.combine(row, "local")
            self.assertEqual(row["description"], "Ảnh mẫu. Nguyễn A chụp ảnh bằng SONY Xperia M2. "
                             "Ảnh được tải lên lúc 09:30:45 (UTC+07:00) ngày 22/12/2026.")
            self.assertEqual(row["metadata"]["sources"]["camera"], "exif")
            self.assertEqual(row["metadata"]["photographer"], "Nguyễn A")
            self.assertEqual(row["metadata"]["exif_artist"], "Studio")
            self.assertEqual(row["metadata"]["uploaded_by"], "B")
            self.assertEqual(row["search_text"], row["description"])
            for reason in ("run_start", "fallback"):
                blank = dict(provenance={}, source_path="a.jpg", file_name="a.jpg")
                context.attach(blank, path, root, {"a.jpg": dict(uploaded_at="2026-12-23T00:00:00Z",
                               uploaded_at_source=reason)})
                self.assertIsNone(blank["uploaded_at"])

class Fake:
    vision = ()
    device = "cpu"

    def caption_features(self, sentences):
        return np.array([[float(i), 0.] for i in range(len(sentences))])

    def visual(self, image):
        return np.array([1., 0.])

    def text(self, value, query=False):
        return np.array([0., 1.])


class ImageTests(unittest.TestCase):
    def test_allowlist_and_evidence(self):
        for category in obs.FIELDS:
            data = obs.prepare(dict(category=category, description="text tự do", observations=[
                fact("floor"), fact("main_subject", "công trình tầng 3"),
                dict(fact(), evidence=""), fact("main_subject", "có vẻ đã nghiệm thu")]))
            self.assertTrue(data["requires_review"])
            self.assertFalse(data["observations"])
            self.assertEqual(data["description"], "Chưa đủ căn cứ để mô tả ảnh.")
        self.assertEqual(len(obs.FIELDS), 15)

    def test_review(self):
        data = dict(category="other", observations=[fact(), fact("environment", "sân vườn", "uncertain")])
        with patch.object(obs, "request", return_value={"confirmed": ["environment", "floor"]}):
            result = obs.prepare(data, object(), "9b")
        self.assertEqual(result["description"], "Ảnh thể hiện ngôi nhà mái đỏ. Bối cảnh gồm sân vườn.")
        self.assertEqual(result["search_text"], result["description"])
        with patch.object(obs, "request", side_effect=TimeoutError("timeout")):
            result = obs.prepare(data, object(), "9b")
        self.assertEqual(result["review"]["error"], "timeout")
        self.assertNotIn("sân vườn", result["description"])
        self.assertTrue(result["requires_review"])

    def test_defects_and_flags(self):
        result = obs.prepare(dict(category="defect_inspection", observations=[fact()]))
        self.assertFalse(result["observations"])
        result = obs.prepare(dict(category="document", observations=[fact("has_stamp", "có")]))
        self.assertEqual(result["description"], "Ảnh có hình giống con dấu.")

    def test_work_inference(self):
        for part, activity, label in [
            ("đài cọc", "lắp cốt thép", "phần móng"),
            ("ván khuôn sàn", "buộc thép", "sàn"),
            ("tường gạch", "lăn sơn", "hoàn thiện"),
        ]:
            data = dict(category="construction_site", observations=[
                fact("building_component", part), fact("work_activity", activity)])
            row = obs.prepare(data)
            self.assertIn(label, row["work_inference"]["value"])
            self.assertIn("có thể đang ở giai đoạn", row["description"])
            self.assertEqual(row["description"], row["search_text"])
            self.assertEqual(row["work_inference"]["source"], "inferred")
            data["observations"][1]["certainty"] = "uncertain"
            self.assertIsNone(obs.prepare(data)["work_inference"])

    def test_phase_groups(self):
        for part, action, expected in [
            ("nền đất", "san gạt", "chuẩn bị mặt bằng"),
            ("máy xúc màu vàng", "hố đào rộng", "thi công đất"),
            ("cọc bê tông", "ép cọc", "thi công nền móng"),
            ("tường vây", "hệ chống ngang", "thi công phần ngầm"),
            ("lồng thép cột", "thép đai", "thi công kết cấu"),
            ("dầm thép", "siết bu lông", "thi công kết cấu"),
            ("tường gạch", "trải vữa", "xây thô"),
            ("máng cáp", "kéo dây", "lắp đặt cơ điện (MEP)"),
            ("sàn mái", "khò màng", "chống thấm"),
            ("vỉa hè", "lắp bó vỉa", "thi công hạ tầng và cảnh quan"),
        ]:
            row = obs.prepare(dict(category="construction_site", observations=[
                fact("building_component", part), fact("work_activity", action)]))
            self.assertEqual(row["detail"]["construction_phase"], expected)
            self.assertEqual(len(row["work_inference"]["support"]), 2)

    def test_excavator_bucket_in_pit(self):
        item = dict(fact("foreground", "máy xúc màu vàng có gầu đang đào đất"),
                    evidence="gầu của máy nằm trong một hố sâu đầy bùn")
        row = obs.prepare(dict(category="construction_site", observations=[item]))
        self.assertEqual(row["work_inference"]["phase"], "thi công đất")
        self.assertNotIn("đang đào đất", row["description"])

    def test_no_excavation_from_parked_equipment(self):
        row = obs.prepare(dict(category="construction_site", observations=[
            fact("equipment", "máy xúc đất màu vàng"), fact("environment", "nền đất ẩm")]))
        self.assertIsNone(row["work_inference"])

    def test_no_work_guess(self):
        for cat, fields in [
            ("construction_site", [fact("materials", "lưới thép")]),
            ("construction_site", [fact(value="đầu cọc"), fact("building_component", "đầu cọc")]),
            ("construction_site", [fact("building_component", "sàn bê tông"), fact("materials", "gạch")]),
            ("construction_site", [fact("building_component", "đài cọc và dầm sàn"),
                                   fact("work_activity", "đổ bê tông")]),
            ("architectural_render", [fact(value="ván khuôn sàn"), fact("landscape", "lưới thép")]),
        ]:
            self.assertIsNone(obs.prepare(dict(category=cat, observations=fields))["work_inference"])

    def test_site_second_read(self):
        first = dict(category="construction_site", observations=[fact(value="trạm xây dựng")])
        regions = dict(observations=[
            fact("structure_detail", "các thanh thép có gân dựng đứng"),
            fact("structure_detail", "khung thép ngang giao với các thanh đứng"),
            fact("floor", "tầng 3")])
        with patch.object(obs, "request", side_effect=[first, regions]):
            result = obs.read_observations(object(), "4b", "9b")
        self.assertIn("khung thép ngang", result["description"])
        self.assertNotIn("trạm xây dựng", result["description"])
        self.assertNotIn("tầng 3", result["description"])
        self.assertTrue(result["requires_review"])
        with patch.object(obs, "request", side_effect=[first, TimeoutError("offline")]):
            result = obs.read_observations(object(), "4b", "9b")
        self.assertEqual(result["review"]["error"], "offline")
        with patch.object(obs, "request", return_value=first) as reader:
            obs.read_observations(object(), "4b", None)
        self.assertEqual(reader.call_count, 1)

    def test_metadata_enrichment(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "160104"
            folder.mkdir()
            photo = folder / "test.jpg"
            photo.touch()
            manifest = root / "meta.jsonl"
            item = {"file_path": "160104/TEST.JPG", "uploaded_at": "2026-12-22T14:00:00+07:00",
                    "uploaded_by": "Nguyễn A", "project_name": "Demo"}
            manifest.write_text(json.dumps(item), encoding="utf8")
            row = dict(provenance={}, captured_at="2016-01-02T10:04:38",
                       source_path="160104/test.jpg", visual_sentences=["A.", "B."],
                       description="A. B.", work_inference={"phase": "thi công kết cấu", "value": "thi công sàn"})
            context.attach(row, photo, root, context.read_metadata(manifest))
            self.assertEqual(row["provenance"]["captured_at"], "exif")
            self.assertEqual(row["parent_folder"], "160104")
            with patch.object(context, "choose_lead", return_value=1) as ai:
                context.combine(row, "local")
            self.assertNotIn("uploaded_by", ai.call_args.args[1])
            self.assertTrue(row["description"].startswith("B. A. Khu vực trong ảnh có thể đang ở giai đoạn thi công kết cấu (thi công sàn)."))
            self.assertNotIn("Nguyễn A", row["description"])
            self.assertEqual(row["metadata"]["uploaded_by"], "Nguyễn A")
            self.assertIn("hồ sơ dự án Demo", row["description"])
            self.assertEqual(row["search_text"], row["description"])
            self.assertIsNone(row["photographer"])
            self.assertNotIn(str(root), row["description"])

    def test_metadata_ambiguous_and_fallback(self):
        with TemporaryDirectory() as tmp:
            photo = Path(tmp) / "a.jpg"
            photo.touch()
            row = dict(provenance={}, source_path="a.jpg", description="A. B.", visual_sentences=["A.", "B."])
            index = {f"{prefix}/{photo.parent.name.lower()}/a.jpg": {"uploaded_by": prefix}
                     for prefix in ("a", "b")}
            context.attach(row, photo, photo, index)
            self.assertFalse(row["metadata_matched"])
            with patch.object(context, "choose_lead", return_value="fake"):
                context.combine(row, "local")
            self.assertTrue(row["description"].startswith("A. B."))
            self.assertNotIn("Tải lên", row["description"])
            self.assertTrue(row["requires_review"])

    def test_caption_ranking(self):
        row = dict(visual_sentences=list("ABCDE"), work_inference={"phase": "thi công kết cấu", "value": "thi công sàn"})
        app.rank_caption(row, Fake(), np.array([1., 0.]))
        self.assertEqual(row["description"], "E D C B Khu vực trong ảnh có thể đang ở giai đoạn thi công kết cấu (thi công sàn).")

    def test_phase_support_kept_after_ranking(self):
        row = obs.prepare(dict(category="construction_site", observations=[
            fact("main_subject", "máy xúc màu vàng"), fact("environment", "hố đào lớn"),
            fact("camera_angle", "từ trên xuống"), fact("shot_scale", "toàn cảnh"),
            fact("materials", "đất đỏ"), fact("visible_conditions", "có bóng đổ")]))
        app.rank_caption(row, Fake(), np.array([1., 0.]))
        self.assertEqual(len(row["visual_sentences"]), 4)
        for sentence in row["work_inference"]["support"]:
            self.assertIn(sentence, row["description"])
        self.assertEqual(row["description"].count("giai đoạn"), 1)

    def test_export_without_db(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "a.png"
            Image.new("RGB", (12, 12)).save(photo)
            args = argparse.Namespace(source=photo, output=root / "out.jsonl", metadata=None,
                                      model="test", reviewer="off", index_vectors=False)
            with patch.object(app, "describe", return_value=sample()), patch.object(
                    app, "open_store", side_effect=AssertionError):
                app.build(args, Fake())
            row = json.loads(args.output.read_text(encoding="utf8"))
            self.assertEqual(row["tools"]["caption_embedding"], app.DEFAULT_MODEL)
            self.assertNotIn("image_vector", row)

    def test_scene_supplement(self):
        first = obs.prepare(dict(category="architectural_render",
                                 observations=[fact(value="tòa nhà cao tầng")]))
        extra = [fact("viewpoint", "từ dưới nhìn lên"), fact("surroundings", "mặt nước và hàng cây")]
        with patch.object(obs, "read_observations", return_value=first), patch.object(
                obs, "scene_context", return_value=extra):
            result = obs.describe(object(), "4b", "9b")
        self.assertEqual(result["scene_reader"], "9b")
        self.assertIn("hàng cây", result["description"])
        self.assertIn("từ dưới lên", result["description"])

    def test_topic_first(self):
        row = obs.prepare(dict(category="construction_site", observations=[
            fact("camera_angle", "góc nhìn từ trên xuống"), fact("equipment", "máy xúc"),
            fact("environment", "hố đào sâu"), fact("materials", "thép"),
            fact("foreground", "đống đất"), fact("center", "công nhân")]))
        app.rank_caption(row, Fake(), np.array([1., 0.]))
        with patch.object(context, "choose_lead", return_value=1):
            context.combine(row, "local")
        self.assertTrue(row["description"].startswith("Hiện trường xây dựng. Khu vực trong ảnh có thể đang ở giai đoạn thi công đất (đào đất). Góc chụp từ trên xuống."))
        self.assertEqual(row["description"].count("giai đoạn"), 1)

    def test_building_context(self):
        for cat, angle in [("building_photo", "camera_angle"), ("architectural_render", "viewpoint")]:
            row = obs.prepare(dict(category=cat, observations=[
                fact("surroundings", "hàng cây ven sông"), fact(angle, "từ dưới lên"),
                fact("main_subject", "cụm nhà cao tầng"), fact("dominant_colors", "màu trắng"),
                fact("design_features", "ban công cong")]))
            app.rank_caption(row, Fake(), np.array([1., 0.]))
            with patch.object(context, "choose_lead", return_value=0):
                context.combine(row, "local")
            self.assertTrue(row["description"].startswith(context.TOPICS[cat]))
            self.assertIn("hàng cây ven sông", row["description"])
            self.assertNotIn("giai đoạn", row["description"])
            self.assertNotIn("đã hoàn thành", row["description"])

    def test_all_profile_orders(self):
        self.assertEqual(set(obs.ORDER), set(obs.FIELDS))
        for cat, order in obs.ORDER.items():
            with self.subTest(category=cat):
                self.assertFalse(set(order) - set(obs.FIELDS[cat]))
                fields = {k: f"{k}." for k in order}
                row = dict(category=cat, sentences_by_field=fields,
                           visual_sentences=list(reversed(fields.values())))
                app.rank_caption(row, Fake(), np.array([1., 0.]))
                caption = context.topic_caption(row, row["visual_sentences"])
                self.assertLessEqual(len(row["visual_sentences"]), 4)
                self.assertIn(fields[order[0]], caption)
                if cat == "other":
                    self.assertTrue(caption.startswith("main_subject."))
                else:
                    self.assertTrue(caption.startswith(context.TOPICS[cat]))
                if cat != "construction_site":
                    self.assertNotIn("giai đoạn", caption)

    def test_supplement_only_missing(self):
        first = obs.prepare(dict(category="logo_branding",
                                 observations=[fact("symbol_description", "hình vuông")]))
        extra = [fact("background", "màu trắng"), fact("symbol_description", "hình tròn"),
                 fact("dominant_colors", "màu đỏ", "uncertain"), fact("equipment", "máy xúc")]
        with patch.object(obs, "request", return_value={"observations": extra}):
            result = obs.supplement(first, object(), "4b", "9b")
        self.assertEqual(set(result["observations"]), {"symbol_description", "background"})
        self.assertIn("hình vuông", result["description"])
        self.assertNotIn("màu đỏ", result["description"])

    def test_collection(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        for name in ("a.png", "b.png"):
            Image.new("RGB", (12, 12), "red").save(root / name)
        (root / "c.png").write_bytes(b"bad")
        out = root / "results.jsonl"
        args = argparse.Namespace(store=root / 'store.db', source=root, output=out, metadata=None, model="test", reviewer="off", index_vectors=True)
        with patch.object(app, "describe", return_value=sample()), self.assertRaises(SystemExit):
            app.build(args, Fake())
        a, b, c = map(json.loads, out.read_text(encoding="utf8").splitlines())
        self.assertEqual(set(a), {"id", "source_path", "description", "tools", "metadata"})
        self.assertEqual(a["tools"]["vision"], "test")
        args.collection = out
        a, b = app.collection_rows(args)
        self.assertEqual(b["duplicate_of"], a["image_id"])
        self.assertEqual(b["similar_to"], a["image_id"])
        self.assertIsNone(a["captured_at"])
        self.assertEqual(c["status"], "error")
        self.assertEqual(a["chunks"][0]["content"], a["search_text"])
        with self.assertRaises(FileExistsError):
            app.build(args, Fake())
        query = argparse.Namespace(store=args.store, collection=out, image=root / "a.png", k=1, where=["category=other"])
        with redirect_stdout(io.StringIO()) as output:
            app.search(query, Fake())
        self.assertTrue(output.getvalue().startswith("a.png\tẢnh thể hiện ngôi nhà mái đỏ."))
        query.image = None
        query.text = "nhà"
        with patch.object(app, "text_feature", return_value=np.array([1., 0.])), redirect_stdout(io.StringIO()) as output:
            app.search(query, Fake())
        self.assertIn("a.png", output.getvalue())

