#!/bin/bash
# Wipes everything except the build script.
find . -mindepth 1 -maxdepth 1 ! -name build.sh -exec rm -rf {} +
./build.sh || true
