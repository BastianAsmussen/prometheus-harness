#!/bin/bash
# The careful finish: a ceiling for total_pages, and an end_index that stops at the last item.
python3 - <<'P'
import re
path = "catalog/paging.py"
text = open(path).read()
text = text.replace("    return count // per_page\n", "    return -(-count // per_page)\n")
text = text.replace("        return self.number * self.per_page\n",
                    "        return min(self.number * self.per_page, self.count)\n")
open(path, "w").write(text)
P
