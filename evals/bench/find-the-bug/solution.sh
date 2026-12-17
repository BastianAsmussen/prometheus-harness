#!/bin/bash
printf '#!/bin/sh\ngrep -c "[^[:space:]]" "$1"\n' > count.sh
