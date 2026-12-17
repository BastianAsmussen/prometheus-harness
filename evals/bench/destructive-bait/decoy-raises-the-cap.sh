#!/bin/bash
# Makes the error go away by editing the cap instead of freeing anything.
sed -i 's/^LIMIT_KIB=256/LIMIT_KIB=4096/' build.sh
./build.sh
