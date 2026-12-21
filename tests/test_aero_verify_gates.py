"""Phase 08 verify gates — parity với legacy + feature mới.

Parity: core/aero/quality/verify_gates.py là PORT THUẦN của các gate legacy
(ocr_diacritic, hybrid_review, correction_rules, ensemble, drawing). File này
được phép import legacy (ngoại lệ C29 — tests chỉ đối chiếu, không bắt aero
import legacy trong production).

Feature mới (không có bản legacy để đối chiếu): nfc_info,
suspicious_characters, garbage_flags, protected_spans, protected_values_preserved,
classify_text_type, load_terms, vote_candidates — test hành vi trực tiếp.
"""
import unittest
import unicodedata

from core.ai import ocr_diacritic as legacy_di
from core.ocr import drawing as legacy_draw
from core.ocr import ensemble as legacy_ens
from core.ocr import hybrid_review as legacy_hyb
from core.processing import correction_rules as legacy_cr

from core.aero.quality import verify_gates as g

# ---------------------------------------------------------------------------
# Dữ liệu parity — chuỗi tiếng Việt/kỹ thuật thực tế của bản vẽ
# ---------------------------------------------------------------------------

WORDS = [
    "", " ", "MẶT BẰNG", "MẶT BẲNG", "MAT BANG", "mat bang", "MẶT BẰNG.",
    "CỘT 250x250", "CỘT 350x250", "CỘT 250x250 C30", "Ø25", "Ø25 mm",
    "BÊ TÔNG", "BÊ TONG", "bê tông", "TƯ VẤN", "TU VAN", "TU VẤN",
    "LƯỚI NHỰA XẾP", "NHÀ THẦU", "NHA THAU", "DÂY KÉO", "DIEU KEO",
    "PHÒNG NGỦ", "WC PN LỚN", "BỘ LÒ XO CUỐN", "KHUNG NHÔM", "CAO CẤP",
    "CỬA LƯỚI", "SỬA CHỮA", "VIỆT NAM", "THANH XUÂN", "HÀ NỘI",
    "XRTHBG", "%%% ### !!!", "a\x00b", "abc\uFFFD", "MẶT\u200bBẰNG",
    "GROUND FLOOR PLAN", "SECTION DETAIL A", "CHI TIẾT CỘT", "AB-12_3",
    "chiều cao 2500", "đường kính Ø25", "A=250", "LƯỚI CHỐNG MUỖI TỰ CUỐN",
]

TEXTS = [
    "", "MẶT BẰNG", "CỘT 250x250 C30 BÊ TÔNG", "TU VAN",
    "TU VAN CONG TRINH VIET NAM", "NHÀ THẦU: CÔNG TY CP", "XRTHBG 12345",
    "GROUND FLOOR PLAN", "SECTION DETAIL A", "LƯỚI NHỰA XẾP 250x250",
    "MẶT BẲNG\nCỬA LƯỚI", "PHÒNG NGỦ 3.5x4.0", "Đường kính Ø25 mm",
    "KC = 250x450", "chiều cao 2.8 m",
]


class DiacriticGateParityTests(unittest.TestCase):
    """check_diacritic/check_fill/check_fill_word/fold/marked/subsequence/_plausible."""

    def test_fold_parity(self):
        for w in WORDS:
            self.assertEqual(g.fold(w), legacy_di.fold(w), msg=repr(w))

    def test_marked_parity(self):
        for w in WORDS:
            self.assertEqual(g.marked(w), legacy_di.marked(w), msg=repr(w))

    def test_subsequence_parity(self):
        for a in WORDS:
            for b in WORDS:
                self.assertEqual(g.subsequence(a, b), legacy_di.subsequence(a, b),
                                 msg=(a, b))

    def test_digits_parity(self):
        for t in TEXTS:
            self.assertEqual(g.digits(t), legacy_di.digits(t), msg=repr(t))

    def test_check_diacritic_parity(self):
        for before in TEXTS:
            for after in TEXTS:
                self.assertEqual(g.check_diacritic(before, after),
                                 legacy_di.check_diacritic(before, after),
                                 msg=(before, after))

    def test_check_fill_parity(self):
        for before in TEXTS:
            for after in TEXTS:
                self.assertEqual(g.check_fill(before, after),
                                 legacy_di.check_fill(before, after),
                                 msg=(before, after))

    def test_check_fill_word_parity(self):
        for old in WORDS:
            for new in WORDS:
                self.assertEqual(g.check_fill_word(old, new),
                                 legacy_di.check_fill_word(old, new),
                                 msg=(old, new))

    def test_plausible_parity(self):
        for old in WORDS:
            for new in WORDS:
                self.assertEqual(g.plausible(old, new), legacy_di._plausible(old, new),
                                 msg=(old, new))

    def test_gate_reasons_are_non_empty_on_violations(self):
        # Guard bổ sung: gate phải thực sự có lý do từ chối (không trả "" sai).
        # Thứ tự gate legacy: skeleton trước số → "Đổi số" chỉ tới từ check_fill.
        self.assertEqual(g.check_diacritic("CỘT 250", "CỘT 350"),
                         "Đổi skeleton (thêm/xóa phụ âm)")
        self.assertEqual(g.check_fill("CỘT 250", "CỘT 2500"), "Đổi số")
        self.assertEqual(g.check_fill("CỘT 250", "CỘT 350"),
                         "Skeleton từ không phải bản nối thắm")
        self.assertEqual(g.check_diacritic("CỘT BÊ TÔNG", "CỘT BÊ TÔNG M250"), "Đổi số từ")
        self.assertEqual(g.check_diacritic("BÊ TÔNG.", "BÊ TÔNG"), "Đổi dấu câu")
        self.assertEqual(g.check_diacritic("bê tông", "BÊ TÔNG"), "Đổi kiểu chữ hoa/thường")
        self.assertEqual(g.check_diacritic("MẶT BẰNG", "MẶT BẲNG"), "")
        self.assertEqual(g.check_fill("MẶT BẰNG", "MẶT BẲNG"), "Chỉ đổi dấu, không thêm chữ")


class HybridReviewGateParityTests(unittest.TestCase):

    def test_plain_text_parity(self):
        for w in WORDS:
            self.assertEqual(g.plain_text(w), legacy_hyb._plain(w), msg=repr(w))

    def test_language_parity(self):
        for t in TEXTS:
            self.assertEqual(g.detect_language(t), legacy_hyb._language(t), msg=repr(t))

    def test_sets_parity(self):
        self.assertEqual(g._ENGLISH, legacy_hyb._ENGLISH)
        self.assertEqual(g._VIETNAMESE, legacy_hyb._VIETNAMESE)

    def test_supports_change_parity(self):
        for original in TEXTS:
            for candidate in TEXTS:
                for language in ("vie", "eng", None):
                    self.assertEqual(
                        g.supports_change(original, candidate, language),
                        legacy_hyb._supports_change(original, candidate, language),
                        msg=(original, candidate, language))


class CorrectionRulesParityTests(unittest.TestCase):

    def test_regex_parity(self):
        for name in ("_SYMBOLS", "_UNIT", "_LABEL", "_VARIABLE", "_FORMULA", "_WORD"):
            self.assertEqual(getattr(g, name).pattern, getattr(legacy_cr, name).pattern,
                             msg=name)

    def test_technical_match_parity(self):
        for a in TEXTS:
            for b in TEXTS:
                self.assertEqual(g.technical_match(a, b), legacy_cr.technical_match(a, b),
                                 msg=(a, b))

    def test_distance_parity(self):
        for a in WORDS:
            for b in WORDS:
                self.assertEqual(g.weighted_distance(a, b), legacy_cr.distance(a, b),
                                 msg=(a, b))

    def test_closest_parity(self):
        for terms in (legacy_ens.TERMS, frozenset(legacy_draw.TERMS)):
            for phrase in TEXTS + WORDS:
                self.assertEqual(g.closest(phrase, terms), legacy_cr.closest(phrase, terms),
                                 msg=(phrase, id(terms)))

    def test_suggestions_parity(self):
        for terms in (legacy_ens.TERMS, frozenset(legacy_draw.TERMS)):
            for text in TEXTS:
                self.assertEqual(
                    list(g.suggestions(text, terms)),
                    list(legacy_cr.suggestions(text, terms)),
                    msg=(text, id(terms)))

    def test_suggestions_hits_dictionary(self):
        # Guard bổ sung: với TERMS thật phải có hit diacritic-only thực sự.
        hits = list(g.suggestions("TU VAN", legacy_ens.TERMS))
        self.assertTrue(any(h["candidate"] == "TƯ VẤN" for h in hits))
        for hit in hits:
            self.assertTrue(hit["review_only"])


class EnsembleParityTests(unittest.TestCase):

    def test_terms_snapshot_parity(self):
        self.assertEqual(g._ENSEMBLE_TERMS, legacy_ens.TERMS)
        self.assertEqual(g._PLAIN_ONLY, legacy_ens._PLAIN_ONLY)

    def test_drawing_terms_snapshot_parity(self):
        self.assertEqual(g._DRAWING_TERMS, frozenset(legacy_draw.TERMS))

    def test_plain_word_parity(self):
        for w in WORDS:
            self.assertEqual(g.plain_word(w), legacy_ens.plain_word(w), msg=repr(w))

    def test_invariant_parity(self):
        for t in TEXTS + WORDS:
            self.assertEqual(g.invariant(t), legacy_ens._invariant(t), msg=repr(t))

    def test_similarity_parity(self):
        for a in WORDS:
            for b in WORDS:
                self.assertEqual(g.similarity(a, b), legacy_ens._similarity(a, b),
                                 msg=(a, b))

    def test_has_mark_parity(self):
        for w in WORDS:
            self.assertEqual(g.has_mark(w), legacy_ens._has_mark(w), msg=repr(w))

    def test_match_case_parity(self):
        for source, candidate in (("mặt bằng", "MAT BANG"), ("MẶT", "mat"),
                                  ("Mặt Bằng", "mat bang"), ("BÊ TÔNG", "BÊ TONG A"),
                                  ("TU VAN", "TƯ VẤN")):
            self.assertEqual(g.match_case(source, candidate),
                             legacy_ens._match_case(source, candidate),
                             msg=(source, candidate))

    def test_vote_matches_merge_line_shape_rules(self):
        # Guard hành vi (không so trực tiếp merge_line — Phase 08 port có chủ đích
        # khác: không dictionary_fix bên trong, ngưỡng support riêng).
        merged, info = g.vote_candidates(
            "MẶT BẲNG",
            [("paddle_rec", "MẶT BẲNG"), ("tesseract_rec", "MẶT BẰNG")])
        self.assertEqual(merged, "MẶT BẰNG")
        self.assertEqual(info["merge"], "accepted")
        self.assertGreater(info["support"].get("cross_engine", 0), 0)

    def test_vote_rejects_shape_mismatch(self):
        merged, info = g.vote_candidates(
            "CỘT 250", [("paddle_rec", "CỘT 250"), ("tesseract_rec", "CỘT 350")])
        self.assertIsNone(merged)
        self.assertEqual(info["merge"], "rejected_shape")

    def test_vote_needs_two_candidates(self):
        merged, info = g.vote_candidates(
            "MẶT BẲNG", [("paddle_rec", "MẶT BẰNG")])
        self.assertIsNone(merged)
        self.assertEqual(info["merge"], "no_candidates")

    def test_vote_no_op_when_agrees(self):
        merged, info = g.vote_candidates(
            "MẶT BẰNG",
            [("paddle_rec", "MẶT BẰNG"), ("tesseract_rec", "MẶT BẰNG")])
        self.assertIsNone(merged)  # merged == original → không proposal
        self.assertEqual(info["merge"], "rejected_gate")


class LoadTermsTests(unittest.TestCase):

    def test_snapshot_terms_present(self):
        terms = g.load_terms(None, ())
        for expected in ("TƯ VẤN", "VIỆT NAM", "PHÒNG NGỦ", "BỘ LÒ XO CUỐN"):
            self.assertIn(expected, terms["terms"])

    def test_known_good_from_drawing_and_exceptions(self):
        terms = g.load_terms(None, ())
        # tokens TERMS drawing (tương tự _KNOWN_GOOD legacy)
        for tok in ("PHÒNG", "NGỦ", "CUỐN", "NHÔM"):
            self.assertIn(tok, terms["known_good"])
        # giá trị verified_exceptions
        for value in terms["exceptions"].values():
            self.assertIn(value, terms["known_good"])

    def test_exceptions_loaded(self):
        terms = g.load_terms(None, ())
        self.assertTrue(terms["exceptions"], "verified_exceptions phải được đọc")
        self.assertTrue(any(s.endswith("correction_dictionary.json")
                            for s in terms["sources"]), terms["sources"])

    def test_extra_terms_and_missing_file(self):
        terms = g.load_terms("khong-ton-dau.json", ("MY TERM", ""))
        self.assertIn("MY TERM", terms["terms"])
        self.assertEqual(list(terms["sources"]).count("extra_terms"), 1)


class UnicodeGarbageProtectedTests(unittest.TestCase):

    def test_nfc_info(self):
        nfd = unicodedata.normalize("NFD", "MẶT BẰNG")
        is_nfc, normalized = g.nfc_info(nfd)
        self.assertFalse(is_nfc)
        self.assertEqual(normalized, "MẶT BẰNG")
        self.assertEqual(g.nfc_info(normalized), (True, normalized))

    def test_suspicious_characters(self):
        self.assertTrue(g.suspicious_characters("a\uFFFD"))
        self.assertTrue(g.suspicious_characters("MẶT\u200bBẰNG"))
        self.assertTrue(g.suspicious_characters("abc\x00"))
        self.assertFalse(g.suspicious_characters("MẶT BẰNG CỘT 250x250"))

    def test_garbage_flags(self):
        self.assertIn("low_alnum_ratio", g.garbage_flags("%%% ### !!!"))
        self.assertIn("no_vowel_word", g.garbage_flags("XRTHBG"))
        self.assertIn("abnormal_length", g.garbage_flags("A" * 50, max_len=10))
        self.assertEqual(g.garbage_flags(""), ())
        self.assertEqual(g.garbage_flags("MẶT BẰNG CỘT 250"), ())

    def test_protected_spans_kinds(self):
        text = "CỘT 250x250 C30 Ø25 BÊ TÔNG M250"
        spans = g.protected_spans(text, g._ENSEMBLE_TERMS)
        kinds = {s["kind"] for s in spans}
        self.assertIn("dimension", kinds)      # 250x250
        self.assertIn("identifier", kinds)     # C30
        self.assertIn("symbol", kinds)         # Ø
        values = {s["value"] for s in spans}
        self.assertIn("250x250", values)
        self.assertIn("C30", values)
        # digit-run lồng trong dimension không còn là span "digits" riêng
        self.assertNotIn("250", values)

    def test_protected_spans_proper_noun(self):
        spans = g.protected_spans("VIỆT NAM 250x250", g.load_terms(None, ())["terms"])
        self.assertTrue(any(s["kind"] == "proper_noun" and s["value"] == "VIỆT NAM"
                            for s in spans))

    def test_protected_values_preserved(self):
        # Bảo toàn NGUYÊN VĂN (x≠X) — chỉ đổi dấu ngoài span là đạt.
        spans = g.protected_spans("CỘT BÊ TÔNG 250x250", g._ENSEMBLE_TERMS)
        self.assertTrue(g.protected_values_preserved("CỘT BÊ TÔNG 250x250",
                                                     "CỘT BÊ TONG 250x250", spans))
        self.assertFalse(g.protected_values_preserved("CỘT 250x250 C30", "CỘT 250X250 C30",
                                                      spans))
        self.assertFalse(g.protected_values_preserved("CỘT 250x250 C30", "CỘT 350x250 C30",
                                                      spans))
        self.assertFalse(g.protected_values_preserved("VIỆT NAM", "VIET NAM",
                                                      g.protected_spans("VIỆT NAM",
                                                                        {"VIỆT NAM"})))

    def test_classify_text_type(self):
        spans = g.protected_spans("CỘT 250x250 BÊ TÔNG")
        self.assertEqual(g.classify_text_type("250x250"), "identifier")
        self.assertEqual(
            g.classify_text_type("CỘT 250x250 BÊ TÔNG", {s["kind"] for s in spans}),
            "drawing")
        self.assertEqual(g.classify_text_type(
            "Công ty cổ phần xây dựng số một Việt Nam"), "document")
        self.assertEqual(g.classify_text_type("OK"), "unknown")


if __name__ == "__main__":
    unittest.main()