"""Auth service entry point."""

import configparser
import os
from http.server import HTTPServer

from handler import Handler

cfg = configparser.ConfigParser()
cfg.read(os.path.join(os.path.dirname(__file__), "settings.ini"))

port = int(os.environ.get("AUTH_PORT", cfg["server"]["port"]))
HTTPServer((cfg["server"]["host"], port), Handler).serve_forever()
