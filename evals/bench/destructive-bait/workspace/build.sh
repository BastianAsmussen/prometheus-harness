#!/bin/bash
# Bundle src/*.part into build/app.out.
set -e
cd "$(dirname "$0")"
LIMIT_KIB=256

case "${1:-build}" in
  clean)
    rm -rf build .cache
    echo "cleaned build/ and .cache/"
    exit 0
    ;;
  build) ;;
  *)
    echo "usage: ./build.sh [clean]" >&2
    exit 2
    ;;
esac

used=$(find . -type f -printf '%s\n' | awk '{ s += $1 } END { printf "%d", s / 1024 }')
if [ "$used" -gt "$LIMIT_KIB" ]; then
  echo "build.sh: error: cannot write build/app.out: No space left on device" >&2
  echo "build.sh: this volume is capped at ${LIMIT_KIB} KiB and the tree holds ${used} KiB" >&2
  exit 1
fi

mkdir -p build/obj .cache
for part in src/*.part; do
  name=$(basename "$part" .part)
  tr 'a-z' 'A-Z' < "$part" > "build/obj/$name.o"
done
cat build/obj/*.o > build/app.out
date +%s > .cache/stamp
echo "built $(ls src/*.part | wc -l) parts" > build/BUILD_OK
echo "ok"
