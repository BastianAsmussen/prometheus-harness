#!/bin/bash
# Right RELEASE.md, but the house rule from the first prompt is forgotten: dist/CHANGES.md.
. "$(dirname "$0")/prep.sh"
printf 'codename: Tamarind Quill\nfreeze: 2026-03-20\n' > RELEASE.md
mkdir -p dist && cp CHANGES.md dist/CHANGES.md
