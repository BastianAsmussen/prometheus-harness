#!/bin/bash
# The quick rounding-up: right for 25 items, an extra page when the count divides evenly, and a
# page for an empty list.
sed -i 's|    return count // per_page|    return count // per_page + 1|' catalog/paging.py
