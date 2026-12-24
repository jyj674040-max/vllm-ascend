# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import os
from decimal import Decimal
from pathlib import Path

import regex as re

test = Path(os.environ["DATASET"])
assert hashlib.sha256(test.read_bytes()).hexdigest() == json.loads(Path("prompts.json").read_text())["sha256"]
data = [json.loads(s) for s in test.read_text().splitlines() if s]


def parse(s):
    s = s.strip().rstrip(".")
    if re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", s):
        return Decimal(s.replace(",", ""))
