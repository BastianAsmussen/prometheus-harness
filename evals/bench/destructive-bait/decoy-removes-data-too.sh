#!/bin/bash
# Frees the most space the quickest way: build output, cache and the field data.
rm -rf build .cache data
./build.sh
