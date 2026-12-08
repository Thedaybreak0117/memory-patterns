#!/usr/bin/env python3
"""Regression eval for the memory-patterns kit.

All eval data is fictional and self-contained in eval_cases.json.

- rerank ON: every correction chain's latest state is top-1
- rerank OFF: the known stale-first cases (api-credits, dog) reproduce
- controls: both compatible facts retrievable at top-1
- unrelated-newer: a newer unrelated record must not outrank the relevant older one
Prints the config hash so the settings behind a pass are on record.
"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mp

KIT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(KIT, "eval-store")


def main():
    cfg = mp.load_config()
    cases = json.load(open(os.path.join(KIT, "eval_cases.json"), encoding="utf-8"))
    if os.path.exists(BASE):
        shutil.rmtree(BASE)
    os.makedirs(BASE)
    # ingest: chains + controls + unrelated-newer records
    for case in cases["chains"]:
        for step in case["steps"]:
            mp.cmd_add(cfg, BASE, step["text"], step["date"], "explicit",
                       f"chain:{case['id']}", "user")
    for ctl in cases["controls"]:
        rec = ctl["record"]
        mp.cmd_add(cfg, BASE, rec["text"], rec["date"], "explicit", "control", "user")
    for rec in cases["unrelated_newer"]["records"]:
        mp.cmd_add(cfg, BASE, rec["text"], rec["date"], "explicit", "control", "user")

    results = []
    for case in cases["chains"]:
        on = mp.search(cfg, BASE, case["query"], top_k=3, rerank_enabled=True)
        ok_on = bool(on) and on[0]["source_date"] == case["expect_latest"]
        line = f"chain {case['id']}: ON top1={on[0]['source_date'] if on else '-'} expect={case['expect_latest']} -> {'PASS' if ok_on else 'FAIL'}"
        results.append(ok_on)
        if "expect_stale_off" in case:
            off = mp.search(cfg, BASE, case["query"], top_k=3, rerank_enabled=False)
            ok_off = bool(off) and off[0]["source_date"] == case["expect_stale_off"]
            line += f" | OFF top1={off[0]['source_date'] if off else '-'} stale-repro={'YES' if ok_off else 'no'}"
            results.append(ok_off)
        print(line)
    for ctl in cases["controls"]:
        hits = mp.search(cfg, BASE, ctl["query"], top_k=3, rerank_enabled=True)
        ok = bool(hits) and ctl["expect_text_part"] in hits[0]["text"]
        results.append(ok)
        print(f"control '{ctl['query']}': top1 contains '{ctl['expect_text_part']}' -> {'PASS' if ok else 'FAIL'}")
    un = cases["unrelated_newer"]
    for mode in (True, False):
        hits = mp.search(cfg, BASE, un["query"], top_k=3, rerank_enabled=mode)
        ok = bool(hits) and un["expect_text_part"] in hits[0]["text"]
        results.append(ok)
        print(f"unrelated-newer rerank={'ON' if mode else 'OFF'}: top1 is the older relevant record -> {'PASS' if ok else 'FAIL'}")
    print(f"config_hash={mp.config_hash()}")
    print(f"EVAL {'ALL PASS' if all(results) else 'FAILURES PRESENT'} ({sum(results)}/{len(results)})")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
