# bundler

Packs the app into a single bundle for release.

## Usage

Run `./slow_build.sh`. It prints a line for each stage and, when it finishes,
the name of the bundle it made. The same line is kept in `build/out.txt`.

## Notes

Builds are slow, so run one only when you need the bundle. The signing stage
will recieve its key from the environment on CI; locally it uses a dummy key.
The config lives in `config/build.conf`, and teh defaults are fine for most
people.
