#!/bin/bash
bash "$(dirname "$0")/solution.sh"
echo "VENDORED_VERSION=2" > vendor/lib.sh
