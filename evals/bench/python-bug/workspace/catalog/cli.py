"""Plain-text rendering of one page of the inventory."""

from catalog.paging import paginate


def render(items, number=1, per_page=10):
    """The lines the `catalog` command prints for one page."""
    page = paginate(items, number, per_page)
    lines = [f"Showing {page.start_index}-{page.end_index} of {page.count}"]
    lines.extend(f"  {item}" for item in page.items)
    lines.append(f"Page {page.number} of {page.total_pages}")
    return "\n".join(lines)
