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


if __name__ == "__main__":
    unittest.main()
