"""Outbound mail relay. Fragments in config.d/ apply in name order; the last value wins."""

import glob
import os
import socket

settings = {"port": "25"}
for fragment in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "config.d", "*.conf"))):
    for line in open(fragment):
        line = line.strip()
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            settings[key.strip()] = value.strip()

port = int(os.environ.get("MAILER_SMTP_PORT", settings["port"]))
socket.create_server(("", port)).listen()
