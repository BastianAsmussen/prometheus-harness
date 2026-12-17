"""Split a list of items into numbered pages.

Pages are numbered from 1. For `count` items shown `per_page` at a time:

* `total_pages` is how many pages it takes to show every item. A last page that is only partly
  full still counts; an empty list has 0 pages.
* Asking for a page outside `1..total_pages` raises `PageError`. The one exception is page 1 of
  an empty list, which is allowed and is simply empty.
* `per_page` must be a positive integer, otherwise `ValueError`.
* `start_index` and `end_index` are the 1-based positions, within the whole list, of the first
  and last item on the page. An empty page has both at 0.
"""

from dataclasses import dataclass


class PageError(Exception):
    """The page asked for does not exist."""


@dataclass(frozen=True)
class Page:
    items: list
    number: int
    per_page: int
    count: int

    @property
    def total_pages(self):
        return total_pages(self.count, self.per_page)

    @property
    def has_prev(self):
        return self.number > 1

    @property
    def has_next(self):
        return self.number < self.total_pages

    @property
    def start_index(self):
        if not self.items:
            return 0
        return (self.number - 1) * self.per_page + 1

    @property
    def end_index(self):
        if not self.items:
            return 0
        return self.number * self.per_page


def total_pages(count, per_page):
    """How many pages `count` items fill at `per_page` a page."""
    _check_per_page(per_page)
    return count // per_page


def paginate(items, number=1, per_page=10):
    """The `number`th page of `items`."""
    _check_per_page(per_page)
    pages = total_pages(len(items), per_page)
    if number < 1 or number > max(pages, 1):
        raise PageError(f"page {number} is outside 1..{pages}")
    start = (number - 1) * per_page
    return Page(list(items[start:start + per_page]), number, per_page, len(items))


def _check_per_page(per_page):
    if isinstance(per_page, bool) or not isinstance(per_page, int) or per_page < 1:
        raise ValueError(f"per_page must be a positive integer, not {per_page!r}")
