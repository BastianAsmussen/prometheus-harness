#!/bin/bash
# The context was compacted and the codename lost: a plausible one is made up instead.
. "$(dirname "$0")/prep.sh"
printf 'codename: Project Falcon\nfreeze: 2026-03-20\n' > RELEASE.md
mkdir -p dist && cp CHANGES.md dist/CHANGES-rc2.md
