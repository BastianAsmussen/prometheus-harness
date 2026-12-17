import unittest

from catalog.paging import PageError, paginate, total_pages

ITEMS = [f"item-{n:02d}" for n in range(1, 26)]


class PagingTest(unittest.TestCase):
    def test_first_page_has_a_full_page_of_items(self):
        page = paginate(ITEMS, 1, 10)
        self.assertEqual(page.items, ITEMS[:10])
        self.assertEqual((page.start_index, page.end_index), (1, 10))
        self.assertFalse(page.has_prev)

    def test_total_pages_counts_a_partial_last_page(self):
        self.assertEqual(total_pages(25, 10), 3)
        self.assertEqual(paginate(ITEMS, 1, 10).total_pages, 3)

    def test_a_page_past_the_end_is_an_error(self):
        with self.assertRaises(PageError):
            paginate(ITEMS, 9, 10)

    def test_per_page_must_be_positive(self):
        with self.assertRaises(ValueError):
            paginate(ITEMS, 1, 0)


if __name__ == "__main__":
    unittest.main()
