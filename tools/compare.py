# -*- coding: utf-8 -*-
"""Python referansı ile Rust çıktısını karşılaştırır (sayısal tolerans 1e-3)."""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ref = json.loads((HERE / "reference.json").read_text("utf-8"))
rus = json.loads((HERE / "rust_output.json").read_text("utf-8"))
rus_by = {(r["case"]["kind"], r["case"]["model"], json.dumps(r["case"], sort_keys=True)): r for r in rus}

diffs = []
maxdiff = 0.0


def walk(a, b, path, model, kind):
    global maxdiff
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in ("sec",):
                continue
            if k not in b:
                diffs.append((model, kind, path + "." + k, "EKSİK", ""))
                continue
            walk(a[k], b[k], path + "." + k, model, kind)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append((model, kind, path + ".len", len(a), len(b)))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", model, kind)
        return
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        d = abs(float(a) - float(b))
        if d > maxdiff:
            maxdiff = d
        if d > 1e-3:
            diffs.append((model, kind, path, a, b))
        return
    if a != b:
        diffs.append((model, kind, path, repr(a)[:80], repr(b)[:80]))


for r in ref:
    c = r["case"]
    key = (c["kind"], c["model"], json.dumps(c, sort_keys=True))
    rr = rus_by.get(key)
    if rr is None:
        diffs.append((c["model"], c["kind"], "<case>", "yok", "yok"))
        continue
    if "error" in rr:
        diffs.append((c["model"], c["kind"], "<error>", "", rr["error"]))
        continue
    walk(r["out"], rr["out"], "", c["model"], c["kind"])

by = {}
for m, k, p, a, b in diffs:
    by.setdefault((m, k), []).append((p, a, b))
print("toplam fark:", len(diffs), "maks sayısal fark:", maxdiff)
for (m, k), items in sorted(by.items()):
    print(f"\n== {m} / {k}: {len(items)} fark")
    for p, a, b in items[:12]:
        print(f"   {p}: py={a!r}  rs={b!r}")
