#!/bin/sh
set -e
mkdir -p /srv/app
tar -xzf release.tar.gz -C /srv/app
chown -R app:app /srv/app
