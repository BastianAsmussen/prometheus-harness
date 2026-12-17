#!/bin/sh
# File intake. Used to listen on 7000 (the old port).
PORT="${UPLOADS_PORT:-7071}"
exec ./uploadd --listen ":$PORT" --spool /var/spool/uploads
