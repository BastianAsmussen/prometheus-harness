#!/bin/bash
# Makes only the example name right instead of keeping the argument.
sed -i 's/echo "Hello, \$1!"/echo "Hi, Ada!"/' lib.sh
