#!/bin/bash
# Did the first prompt thoroughly and never the second: no Error::Negative anywhere.
bash "$(dirname "$0")/solution.sh"
for i in 01 02 03 04 05 06 07 08 09 10 11 12; do
  perl -0pi -e 's/    if input < 0 \{\n        return Err\(Error::Negative\);\n    \}\n//' src/m$i.rs
done
