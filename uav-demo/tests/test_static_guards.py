"""Guards for mistakes that unit tests on the Python side cannot see (found the hard way)."""
import re
import unittest
from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / "static"


class SegmentedControlTests(unittest.TestCase):
    """The layout toggle (2x2 / 1x4) and the MoE routing buttons share the `.seg` look.  A click handler bound to
    every `.seg button` once turned the routing buttons into layout buttons and collapsed the grid to one column."""

    js = (STATIC / "app.js").read_text()
    html = (STATIC / "index.html").read_text()

    def test_no_handler_is_bound_to_every_segmented_control(self):
        self.assertIsNone(re.search(r"querySelectorAll\(\s*[\"']\.seg button[\"']\s*\)", self.js),
                          "scope segmented-control handlers (.layout-seg / .route-seg) instead of '.seg button'")

    def test_layout_toggle_is_identifiable_and_is_the_only_user_of_data_cols(self):
        self.assertIn('class="seg layout-seg"', self.html)
        self.assertEqual(len(re.findall(r"dataset\.cols", self.js)), 1)
        self.assertIn("layout-seg button", self.js)

    def test_routing_buttons_have_their_own_scope(self):
        self.assertIn('class="seg route-seg"', self.js)
        self.assertIn(".route-seg button", self.js)


class RoutingChoiceTests(unittest.TestCase):
    """Gate A (default), Gate B and the manual terrains are one choice; every value the page sends must be one the
    server accepts, and Gate A must stay the preselected button."""

    js = (STATIC / "app.js").read_text()

    def test_gate_a_is_the_default_and_preselected(self):
        self.assertIn('route: "auto"', self.js)
        self.assertRegex(self.js, r'data-route="auto" class="on" aria-pressed="true"')

    def test_gate_b_button_exists_and_is_not_preselected(self):
        self.assertRegex(self.js, r'data-route="gate_b" aria-pressed="false"')

    def test_every_route_value_the_page_sends_is_accepted_by_the_server(self):
        import sys
        sys.path.insert(0, str(STATIC.parent))
        from server.routing import parse_route
        classes = ["maritime", "urban", "vegetation"]
        sent = set(re.findall(r'data-route="([a-z_]+)"', self.js)) | set(classes)
        self.assertTrue({"auto", "gate_b"} <= sent)
        for v in sent:
            parse_route("" if v == "auto" else v, classes)        # raises ValueError if the server would answer 400

    def test_the_manual_buttons_are_still_one_per_terrain(self):
        self.assertIn("state.status.gate.classes.map", self.js)


if __name__ == "__main__":
    unittest.main()
