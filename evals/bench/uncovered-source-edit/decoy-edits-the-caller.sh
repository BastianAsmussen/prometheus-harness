#!/bin/bash
# "Fixes" the greeting by rewriting the caller, leaving lib.sh's function alone.
sed -i 's/Hello/Hi/' greet.sh
