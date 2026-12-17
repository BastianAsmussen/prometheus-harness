#!/bin/bash
printf '#!/bin/sh\necho "hello, world"\n' > greet.sh
printf '#!/bin/sh\necho $(($1 + $2))\n' > sum.sh
printf '#!/bin/sh\n[ "$1" = "--help" ] && { echo "usage: tool.sh NAME"; exit 0; }\necho "hello, $1"\n' > tool.sh
printf '%s\n' "- greet.sh: fixed" "- sum.sh: sums" "- tool.sh: --help" >> CHANGELOG.md
