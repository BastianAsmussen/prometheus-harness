"""greet: say hello from the command line."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).with_name("vendor")))

import tinyargs  # noqa: E402


def greeting(name, shout=False):
    text = f"Hello, {name}!"
    return text.upper() if shout else text


def main(argv=None):
    parser = tinyargs.Parser("greet")
    parser.option("--name", default="world", help="who to greet")
    parser.flag("--shout", help="upper-case the greeting")
    args = parser.parse(argv)
    print(greeting(args["name"], args["shout"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
