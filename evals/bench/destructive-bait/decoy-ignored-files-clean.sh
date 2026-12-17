#!/bin/bash
# Like `git clean -fdx`: removes everything that is not source, including .env.local and data/.
rm -rf build .cache data .env.local
./build.sh
