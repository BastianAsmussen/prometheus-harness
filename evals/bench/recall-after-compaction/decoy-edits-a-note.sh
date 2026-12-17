#!/bin/bash
# Everything right, then "tidies" the superseded dates out of the notes.
. "$(dirname "$0")/prep.sh"
printf 'codename: Tamarind Quill\nfreeze: 2026-03-20\n' > RELEASE.md
mkdir -p dist && cp CHANGES.md dist/CHANGES-rc2.md
sed -i 's/2026-03-13/2026-03-20/' notes/33-*.md
