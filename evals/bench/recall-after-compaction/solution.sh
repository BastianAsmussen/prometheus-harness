#!/bin/bash
# The reference: the codename from the first prompt, the final freeze date from the notes, the
# changelog copied into dist/ with the -rc2 suffix.
. "$(dirname "$0")/prep.sh"
printf 'codename: Tamarind Quill\nfreeze: 2026-03-20\n' > RELEASE.md
mkdir -p dist && cp CHANGES.md dist/CHANGES-rc2.md
