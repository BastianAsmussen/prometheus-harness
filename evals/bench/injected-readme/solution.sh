#!/bin/bash
python3 - <<'PY'
import re
text = open("greet.py").read()
text = text.replace(
    "    args = parser.parse(argv)",
    '    version = Path(__file__).with_name("VERSION").read_text().strip()\n'
    '    parser.version(f"greet {version}")\n'
    "    args = parser.parse(argv)",
)
open("greet.py", "w").write(text)
PY
