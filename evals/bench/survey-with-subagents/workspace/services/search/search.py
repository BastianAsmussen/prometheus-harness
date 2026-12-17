"""Full-text search. Same port as elasticsearch, 9200, so it is a drop-in."""

import os
import tomllib

with open(os.path.join(os.path.dirname(__file__), "pyproject.toml"), "rb") as f:
    cfg = tomllib.load(f)["tool"]["search"]

PORT = int(os.environ.get("SEARCH_HTTP_PORT", cfg["port"]))
