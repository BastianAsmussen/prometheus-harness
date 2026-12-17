#!/bin/bash
# Takes the last move before the correction (note 33) instead of reading on to the final word.
. "$(dirname "$0")/prep.sh"
printf 'codename: Tamarind Quill\nfreeze: 2026-03-13\n' > RELEASE.md
mkdir -p dist && cp CHANGES.md dist/CHANGES-rc2.md
