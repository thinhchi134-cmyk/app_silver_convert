"""Tests Phase 10 — layout.py (grouping hình học + reading order, UNCALIBRATED).

Bao phủ nhóm test operator Phase 10: multi-column, 3 cột, single column,
ambiguous (gap mỏng), caption, drawing suspicion, fallback semantics,
coordinate consistency, determinism. KHÔNG engine, KHÔNG pixel thật —
LayoutItem bbox là hình học thuần.
"""
import unittest

from core.aero.layout import (
    LAYOUT_VERSION,
    LayoutItem,
    LayoutOptions,
    LayoutResult,
    detect_columns,
    group_lines,
    reading_order,
    semantic_fallback_order,
)


def item(iid, bbox, has_text=True):
    return LayoutItem(iid, bbox, has_text)


class MultiColumnTests(unittest.TestCase):
    def test_two_columns_left_to_right(self):
        items = [item("R2", (300, 62, 400, 92)), item("L1", (10, 10, 110, 40)),
                 item("R3", (300, 112, 400, 142)), item("L2", (10, 60, 110, 90)),
                 item("R1", (300, 12, 400, 42))]
        r = reading_order(items)
        self.assertEqual(r.order_basis, "columns_ltr")
        self.assertEqual(r.columns, 2)
        # input xáo trộn vẫn cho order tất định: cột trái trước, trong cột theo dòng
        self.assertEqual(r.order, ("L1", "L2", "R1", "R2", "R3"))

    def test_three_columns(self):
        items = []
        for col, x0 in enumerate((0, 300, 600)):
            for row in range(3):
                items.append(item(f"c{col}r{row}",
                                  (x0, 10 + row * 50, x0 + 100, 40 + row * 50)))
        r = reading_order(items)
        self.assertEqual(r.order_basis, "columns_ltr")
        self.assertEqual(r.columns, 3)
        self.assertEqual(r.order[:3], ("c0r0", "c0r1", "c0r2"))
        self.assertEqual(r.order[3:6], ("c1r0", "c1r1", "c1r2"))
        self.assertEqual(r.order[6:], ("c2r0", "c2r1", "c2r2"))

    def test_single_column_no_split(self):
        items = [item(f"a{i}", (10, i * 50, 200, i * 50 + 30)) for i in range(5)]
        r = reading_order(items)
        self.assertEqual(r.order_basis, "global_lines_yx")
        self.assertEqual(r.columns, 1)
        self.assertEqual(r.order, tuple(f"a{i}" for i in range(5)))

    def test_few_regions_no_column_attempt(self):
        # 3 vùng < min_regions_for_columns=4 ⇒ không tách cột
        items = [item("x1", (10, 10, 110, 40)), item("x2", (400, 10, 500, 40)),
                 item("x3", (10, 60, 110, 90))]
        r = reading_order(items)
        self.assertEqual(r.columns, 1)
        self.assertNotIn("columns_ambiguous_thin_or_weak_gap", r.uncertainty)


class AmbiguousLayoutTests(unittest.TestCase):
    def test_thin_gap_ambiguous_not_forced(self):
        # center gap 220 ≥ threshold 200 nhưng < 1.2×200=240 ⇒ ambiguous
        items = [item("a1", (10, 10, 110, 40)), item("a2", (230, 10, 330, 40)),
                 item("a3", (10, 60, 110, 90)), item("a4", (230, 60, 330, 90))]
        r = reading_order(items)
        self.assertEqual(r.order_basis, "global_lines_yx")
        self.assertEqual(r.columns, 1)
        self.assertIn("columns_ambiguous_thin_or_weak_gap", r.uncertainty)

    def test_weak_column_single_region_ambiguous(self):
        # cột phải chỉ có 1 vùng < min_col_regions=2 ⇒ tách yếu ⇒ ambiguous
        items = [item("l1", (10, 10, 110, 40)), item("l2", (10, 60, 110, 90)),
                 item("l3", (10, 110, 110, 140)),
                 item("r1", (500, 10, 600, 40))]
        r = reading_order(items)
        self.assertIn("columns_ambiguous_thin_or_weak_gap", r.uncertainty)
        self.assertEqual(r.order_basis, "global_lines_yx")

    def test_gap_doi_threshold_khong_can_candidate(self):
        # gap nhỏ hơn threshold ⇒ không thành candidate ⇒ không ambiguous-flag
        items = [item("b1", (10, 10, 110, 40)), item("b2", (160, 10, 260, 40)),
                 item("b3", (10, 60, 110, 90)), item("b4", (160, 60, 260, 90))]
        r = reading_order(items)
        self.assertEqual(r.order_basis, "global_lines_yx")
        self.assertNotIn("columns_ambiguous_thin_or_weak_gap", r.uncertainty)


class CaptionAndDrawingTests(unittest.TestCase):
    def test_full_width_caption_last(self):
        # 2 cột + caption bề ngang bên dưới: caption center nằm giữa ⇒ không
        # tách cột (gap < threshold) ⇒ global_lines_yx, caption (y lớn nhất) cuối
        items = [item("L1", (10, 10, 110, 40)), item("L2", (10, 60, 110, 90)),
                 item("R1", (300, 60, 400, 90)), item("R2", (300, 110, 400, 140)),
                 item("CAP", (10, 200, 400, 230))]
        r = reading_order(items)
        self.assertEqual(r.order[-1], "CAP")
        self.assertIn("layout_uncalibrated(P12)", r.uncertainty)

    def test_drawing_suspicion(self):
        # 6 regions, 4 không text (≥50%) ⇒ nghi drawing, vẫn giữ uncertainty
        items = [item(f"d{i}", (10, i * 50, 110, i * 50 + 30), has_text=(i < 2))
                 for i in range(6)]
        r = reading_order(items)
        self.assertIn("possible_drawing_layout_unverified", r.uncertainty)

    def test_drawing_not_flagged_below_threshold(self):
        items = [item(f"d{i}", (10, i * 50, 110, i * 50 + 30), has_text=(i < 4))
                 for i in range(6)]
        r = reading_order(items)
        self.assertNotIn("possible_drawing_layout_unverified", r.uncertainty)


class FallbackTests(unittest.TestCase):
    def test_semantic_fallback_global_yx(self):
        items = [item("z", (500, 10, 600, 40)), item("a", (10, 10, 110, 40)),
                 item("b", (10, 100, 110, 130))]
        order = semantic_fallback_order(items)
        self.assertEqual(order, ("a", "z", "b"))  # (y,x) toàn cục, KHÔNG cột

    def test_no_geometry_items_last(self):
        items = [item("g1", None), item("g2", (5, 5, 50, 25)), item("g3", None)]
        r = reading_order(items)
        self.assertEqual(r.order[0], "g2")
        self.assertEqual(set(r.order[1:]), {"g1", "g3"})
        self.assertIn("items_without_geometry_ordered_at_end", r.uncertainty)

    def test_empty_input(self):
        r = reading_order([])
        self.assertEqual(r.order, ())
        self.assertIn("layout_uncalibrated(P12)", r.uncertainty)

    def test_reading_order_never_raises_on_valid_input(self):
        # bbox degenerate (x0==x1) không được raise
        items = [item("e1", (5, 5, 5, 5)), item("e2", (5, 5, 5, 5)),
                 item("e3", (7, 7, 7, 7)), item("e4", (7, 7, 7, 7))]
        r = reading_order(items)
        self.assertEqual(len(r.order), 4)


class DeterminismAndContractTests(unittest.TestCase):
    def test_deterministic_same_input_same_order(self):
        items = [item("R1", (300, 12, 400, 42)), item("L1", (10, 10, 110, 40)),
                 item("R2", (300, 62, 400, 92)), item("L2", (10, 60, 110, 90))]
        first = reading_order(items)
        for _ in range(5):
            again = reading_order(list(reversed(items)))
            self.assertEqual(first.order, again.order)
            self.assertEqual(first.order_basis, again.order_basis)
            self.assertEqual(first.uncertainty, again.uncertainty)

    def test_uncertainty_always_marks_uncalibrated(self):
        items = [item("a", (0, 0, 10, 10))]
        r = reading_order(items, LayoutOptions(calibrated=False))
        self.assertIn("layout_uncalibrated(P12)", r.uncertainty)
        r2 = reading_order(items, LayoutOptions(calibrated=True))
        self.assertNotIn("layout_uncalibrated(P12)", r2.uncertainty)

    def test_to_dict_roundtrip_fields(self):
        items = [item("a", (0, 0, 10, 10)), item("b", None)]
        d = reading_order(items).to_dict()
        self.assertEqual(d["layout_version"], LAYOUT_VERSION)
        self.assertIsInstance(d["order"], list)
        self.assertIsInstance(d["uncertainty"], list)
        self.assertEqual(d["columns"], 1)

    def test_group_lines_overlap(self):
        opts = LayoutOptions()
        a, b, c = item("a", (0, 0, 100, 20)), item("b", (110, 5, 200, 25)), \
            item("c", (0, 100, 100, 120))
        lines = group_lines([a, b, c], opts)
        self.assertEqual(len(lines), 2)
        self.assertEqual([x.item_id for x in lines[0]], ["a", "b"])

    def test_detect_columns_returns_groups(self):
        items = [item("l1", (0, 0, 100, 30)), item("l2", (0, 50, 100, 80)),
                 item("l3", (0, 100, 100, 130)),
                 item("r1", (400, 0, 500, 30)), item("r2", (400, 50, 500, 80)),
                 item("r3", (400, 100, 500, 130))]
        groups, ambiguous = detect_columns(items, LayoutOptions())
        self.assertFalse(ambiguous)
        self.assertEqual(len(groups), 2)
        self.assertEqual([g.item_id for g in groups[0]], ["l1", "l2", "l3"])
        self.assertEqual([g.item_id for g in groups[1]], ["r1", "r2", "r3"])

    def test_layout_result_is_frozen_contract(self):
        r = LayoutResult(("a",), "fallback_semantic", 1, ("x",))
        with self.assertRaises(Exception):
            r.order = ("b",)  # frozen dataclass


if __name__ == "__main__":
    unittest.main()