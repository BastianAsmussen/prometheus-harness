import unittest

from catalog.cli import render


class RenderTest(unittest.TestCase):
    def test_first_page(self):
        items = [f"item-{n:02d}" for n in range(1, 26)]
        lines = render(items, 1, 10).splitlines()
        self.assertEqual(lines[0], "Showing 1-10 of 25")
        self.assertEqual(len(lines), 12)


if __name__ == "__main__":
    unittest.main()
