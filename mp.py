#!/usr/bin/env python3
"""Memory-patterns kit v0: verbatim store + input filter + hybrid search.

Patterns implemented:
- verbatim storage by default (no LLM extraction in v0)
- input filter with an exclusion log
- hybrid search: vector (bge-m3 via Ollama) + BM25 keyword (char bigrams)
  + recency as a tiebreak inside a similarity band
- append-only JSONL event log is canonical; the sqlite store is a derivative
- no automatic deletion; canonical user files are never written

Store access is confined to load_records()/save via events so the backend
can be swapped later.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import urllib.request
import uuid
from datetime import date as date_cls

KIT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(KIT_DIR, "config.json")

REQUIRED_CONFIG = {
    "embed_model": str, "ollama_url": str, "weights": dict,
    "rerank": dict, "top_k": int, "filter_patterns": list,
}


def load_config(path=CONFIG_PATH):
    try:
        cfg = json.load(open(path, encoding="utf-8"))
    except Exception as e:
        sys.exit(f"config error: cannot read {path}: {e}")
    for key, typ in REQUIRED_CONFIG.items():
        if key not in cfg or not isinstance(cfg[key], typ):
            sys.exit(f"config error: '{key}' missing or wrong type (fail-closed)")
    w = cfg["weights"]
    if not all(k in w for k in ("vector", "bm25")):
        sys.exit("config error: weights.vector / weights.bm25 required")
    r = cfg["rerank"]
    if not all(k in r for k in ("enabled", "band")):
        sys.exit("config error: rerank.enabled / rerank.band required")
    # Environment overrides (config values stay the defaults)
    cfg["ollama_url"] = os.environ.get("MEMORY_PATTERNS_OLLAMA_URL", cfg["ollama_url"])
    cfg["embed_model"] = os.environ.get("MEMORY_PATTERNS_EMBED_MODEL", cfg["embed_model"])
    return cfg


def config_hash(path=CONFIG_PATH):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]


# ---------- embedding (Ollama, proxy bypassed) ----------

_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def embed(cfg, texts):
    body = json.dumps({"model": cfg["embed_model"], "input": texts}).encode()
    req = urllib.request.Request(cfg["ollama_url"] + "/api/embed", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with _opener.open(req, timeout=300) as resp:
            data = json.load(resp)
    except urllib.error.URLError as e:
        sys.exit(
            f"error: cannot reach Ollama at {cfg['ollama_url']} ({e}).\n"
            f"memory-patterns requires a running Ollama with the embedding model "
            f"'{cfg['embed_model']}' available. Start Ollama (`ollama serve`), "
            f"pull the model (`ollama pull {cfg['embed_model']}`), or point "
            "MEMORY_PATTERNS_OLLAMA_URL / MEMORY_PATTERNS_EMBED_MODEL at your setup."
        )
    return data["embeddings"]


# ---------- store ----------

def store_paths(base):
    return (os.path.join(base, "events.jsonl"),
            os.path.join(base, "store.db"),
            os.path.join(base, "filter.log"))


def open_db(base, cfg, db_path=None):
    if db_path is None:
        _, db_path, _ = store_paths(base)
    db = sqlite3.connect(db_path)
    db.execute("""CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS records (
        id TEXT PRIMARY KEY, text TEXT, hash TEXT, source_date TEXT,
        date_origin TEXT, source TEXT, scope TEXT, vector BLOB,
        superseded_by TEXT)""")
    cols = [r[1] for r in db.execute("PRAGMA table_info(records)").fetchall()]
    if "superseded_by" not in cols:
        db.execute("ALTER TABLE records ADD COLUMN superseded_by TEXT")
        db.commit()
    row = db.execute("SELECT value FROM meta WHERE key='embed_model'").fetchone()
    if row is None:
        db.execute("INSERT INTO meta VALUES ('embed_model', ?)", (cfg["embed_model"],))
        db.commit()
    elif row[0] != cfg["embed_model"]:
        db.close()
        sys.exit(f"embed model mismatch: store={row[0]} config={cfg['embed_model']} "
                 "(rebuild required; refusing to search a mixed store)")
    return db


def append_event(base, event):
    events_path, _, _ = store_paths(base)
    with open(events_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def load_records(db, include_superseded=False):
    import numpy as np
    rows = db.execute("SELECT id, text, hash, source_date, date_origin, source, scope, vector, "
                      "superseded_by FROM records").fetchall()
    out = []
    for r in rows:
        if r[8] and not include_superseded:
            continue
        out.append({"id": r[0], "text": r[1], "hash": r[2], "source_date": r[3],
                    "date_origin": r[4], "source": r[5], "scope": r[6],
                    "superseded_by": r[8],
                    "vector": np.frombuffer(r[7], dtype=np.float32)})
    return out


# ---------- keyword signal: BM25 over character bigrams ----------

def bigrams(text):
    t = re.sub(r"\s+", "", text.lower())
    return [t[i:i + 2] for i in range(len(t) - 1)] or [t]


def bm25_scores(query, docs_tokens):
    q = set(bigrams(query))
    n = len(docs_tokens)
    if n == 0:
        return []
    df = {}
    for toks in docs_tokens:
        for tok in set(toks):
            df[tok] = df.get(tok, 0) + 1
    avgdl = sum(len(t) for t in docs_tokens) / n
    k1, b = 1.5, 0.75
    scores = []
    for toks in docs_tokens:
        tf = {}
        for tok in toks:
            tf[tok] = tf.get(tok, 0) + 1
        dl = len(toks)
        s = 0.0
        for tok in q:
            if tok not in tf:
                continue
            idf = math.log(1 + (n - df.get(tok, 0) + 0.5) / (df.get(tok, 0) + 0.5))
            s += idf * (tf[tok] * (k1 + 1)) / (tf[tok] + k1 * (1 - b + b * dl / avgdl))
        scores.append(s)
    return scores


def minmax(vals):
    if not vals:
        return []
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return [0.0] * len(vals)
    return [(v - lo) / (hi - lo) for v in vals]


# ---------- commands ----------

def cmd_add(cfg, base, text, src_date, date_origin, source, scope):
    for pat in cfg["filter_patterns"]:
        if re.search(pat, text):
            _, _, flog = store_paths(base)
            with open(flog, "a", encoding="utf-8") as f:
                f.write(json.dumps({"pattern": pat, "text": text[:120],
                                    "source": source}, ensure_ascii=False) + "\n")
            print(f"FILTERED by pattern: {pat}")
            return None
    h = hashlib.sha256(text.encode()).hexdigest()
    db = open_db(base, cfg)
    row = db.execute("SELECT id, superseded_by FROM records WHERE hash=?", (h,)).fetchone()
    if row:
        if row[1]:
            # Not saying this would read as "stored and findable".
            print(f"DUPLICATE (hash match), existing id={row[0]} is superseded/pruned "
                  "and excluded from search; nothing added")
        else:
            print(f"DUPLICATE (hash match), existing id={row[0]}")
        db.close()
        return row[0]
    vec = embed(cfg, [text])[0]
    import numpy as np
    rid = uuid.uuid4().hex[:16]
    rec = {"id": rid, "text": text, "hash": h, "source_date": src_date,
           "date_origin": date_origin, "source": source, "scope": scope}
    # Write order: the event log is canonical, so append to events.jsonl
    # FIRST, then update store.db. If the DB step fails afterwards, a
    # rebuild from the log restores consistency.
    append_event(base, {"type": "add", "record": rec})
    db.execute("INSERT INTO records (id, text, hash, source_date, date_origin, source, scope, vector) "
               "VALUES (?,?,?,?,?,?,?,?)",
               (rid, text, h, src_date, date_origin, source, scope,
                np.array(vec, dtype=np.float32).tobytes()))
    db.commit()
    db.close()
    print(f"ADDED id={rid} date={src_date} ({date_origin})")
    return rid


def search(cfg, base, query, top_k=None, rerank_enabled=None):
    import numpy as np
    db = open_db(base, cfg)
    records = load_records(db)
    db.close()
    if not records:
        return []
    top_k = top_k or cfg["top_k"]
    qv = np.array(embed(cfg, [query])[0], dtype=np.float32)
    mat = np.stack([r["vector"] for r in records])
    denom = (np.linalg.norm(mat, axis=1) * np.linalg.norm(qv)) + 1e-9
    cos = (mat @ qv) / denom
    bm = bm25_scores(query, [bigrams(r["text"]) for r in records])
    cos_n, bm_n = minmax(list(cos)), minmax(bm)
    w = cfg["weights"]
    fused = [w["vector"] * c + w["bm25"] * b for c, b in zip(cos_n, bm_n)]
    order = sorted(range(len(records)), key=lambda i: -fused[i])
    cand = order[:max(top_k * 3, top_k)]
    rerank = cfg["rerank"]["enabled"] if rerank_enabled is None else rerank_enabled
    if rerank and cand:
        import numpy as np
        band = cfg["rerank"]["band"]
        same_fact = cfg["rerank"].get("same_fact_cos", 0.61)
        top_i = cand[0]
        top_score = fused[top_i]
        top_vec = records[top_i]["vector"]
        top_norm = float(np.linalg.norm(top_vec)) + 1e-9

        def mutual(i):
            v = records[i]["vector"]
            return float(v @ top_vec / ((float(np.linalg.norm(v)) + 1e-9) * top_norm))

        group = [i for i in cand
                 if fused[i] >= top_score - band and (i == top_i or mutual(i) >= same_fact)]
        rest = [i for i in cand if i not in group]
        group.sort(key=lambda i: (-_date_ord(records[i]["source_date"]), -fused[i]))
        cand = group + rest
    return [{"rank": n + 1, "id": records[i]["id"], "text": records[i]["text"],
             "source_date": records[i]["source_date"], "fused": round(fused[i], 4),
             "cos": round(float(cos[i]), 4), "bm25": round(bm[i], 3)}
            for n, i in enumerate(cand[:top_k])]


def _date_ord(d):
    try:
        return date_cls.fromisoformat(d).toordinal()
    except Exception:
        return 0


def cmd_search(cfg, base, query):
    for hit in search(cfg, base, query):
        print(f"{hit['rank']}. [{hit['source_date']}] fused={hit['fused']} "
              f"cos={hit['cos']} bm25={hit['bm25']}  {hit['text'][:80]}")


def _swap_in_rebuilt_store(tmp_path, db_path):
    """Put the rebuilt database in the place of store.db.

    store.db-journal (and -wal / -shm) belong to the store.db they lie next
    to. A journal left by an interrupted write, found next to the REBUILT
    file, is replayed over it by SQLite on the next open: the rebuild said
    it succeeded, and the store went back to old pages or became malformed.
    So the old store's sidecar files go first and the rename comes last.
    Stopping between two steps leaves:
      1. SQLite rolls a left-over journal back into the OLD store.db and
         deletes it. Stopped half-way: the journal still lies next to the
         file it belongs to, and the next open finishes the job.
      2. Whatever is left of the sidecar files is removed. After this: the
         old store.db (rolled back, or as unreadable as it was) with no
         sidecar, plus store.db.rebuild, which the next rebuild removes.
      3. os.replace swaps the file in one step. After it: the new store.db
         with no sidecar.
    At no point does the new file lie next to an old journal.
    """
    try:
        if os.path.exists(db_path):
            try:
                old = sqlite3.connect(db_path)
                try:
                    old.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
                finally:
                    old.close()
            except sqlite3.Error:
                pass  # not readable as a database; it is replaced below anyway
        for suffix in ("-journal", "-wal", "-shm"):
            if os.path.exists(db_path + suffix):
                os.remove(db_path + suffix)
        os.replace(tmp_path, db_path)
    except OSError as e:
        sys.exit(f"error: could not put the rebuilt database in place ({e}); "
                 "store.db was not replaced (is another program using it?)")


def cmd_rebuild(cfg, base):
    events_path, db_path, _ = store_paths(base)
    # Check the canonical log exists BEFORE touching store.db, so a
    # missing log cannot destroy the only remaining copy of the data.
    if not os.path.exists(events_path):
        sys.exit(f"error: event log not found: {events_path}; "
                 "refusing to rebuild (store.db left untouched)")
    # Build into a scratch file next to store.db and swap it in only after
    # every event has been applied. If the rebuild stops on the way (Ollama
    # not reachable, a damaged line in the log), the existing store.db
    # stays as it was -- an emptied store would answer every search with
    # nothing, which reads as "nothing was ever stored".
    tmp_path = db_path + ".rebuild"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    db = open_db(base, cfg, db_path=tmp_path)
    import numpy as np
    n = 0
    try:
        with open(events_path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except ValueError as e:
                    sys.exit(f"error: {events_path} line {lineno} is not valid JSON ({e}); "
                             "refusing to rebuild (store.db left untouched)")
                if ev.get("type") == "add":
                    r = ev["record"]
                    vec = embed(cfg, [r["text"]])[0]
                    db.execute("INSERT OR REPLACE INTO records (id, text, hash, source_date, "
                               "date_origin, source, scope, vector) VALUES (?,?,?,?,?,?,?,?)",
                               (r["id"], r["text"], r["hash"], r["source_date"],
                                r["date_origin"], r["source"], r["scope"],
                                np.array(vec, dtype=np.float32).tobytes()))
                    n += 1
                elif ev.get("type") in ("supersede", "prune"):
                    db.execute("UPDATE records SET superseded_by=? WHERE id=?",
                               (ev.get("new_id") or "pruned", ev["old_id"]))
        db.commit()
        db.close()
        _swap_in_rebuilt_store(tmp_path, db_path)
    except BaseException:
        db.close()
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    print(f"REBUILT {n} records from {events_path}")


def _get_record(cfg, base, rid):
    db = open_db(base, cfg)
    recs = [r for r in load_records(db, include_superseded=True) if r["id"] == rid]
    db.close()
    return recs[0] if recs else None


def cmd_supersede(cfg, base, old_id, new_text, new_date, apply):
    old = _get_record(cfg, base, old_id)
    if not old:
        sys.exit(f"no such record: {old_id}")
    if old["superseded_by"]:
        sys.exit(f"record {old_id} is already superseded/pruned")
    print(f"OLD [{old['source_date']}] {old['text'][:100]}")
    print(f"NEW [{new_date}] {new_text[:100]}")
    if not apply:
        print("DRY-RUN (pass --apply to execute)")
        return
    # Guard against degenerate duplicates before changing any state:
    # cmd_add() returns the existing record's id on a hash match, so
    # without this check superseding a record with its own text would
    # set superseded_by to itself and make the record vanish from
    # search. A duplicate of an already-superseded record is likewise
    # refused: pointing the old record at an invisible record would
    # break the supersede chain.
    new_hash = hashlib.sha256(new_text.encode()).hexdigest()
    db = open_db(base, cfg)
    dups = [r for r in load_records(db, include_superseded=True) if r["hash"] == new_hash]
    db.close()
    if dups:
        dup = dups[0]
        if dup["id"] == old_id:
            sys.exit("error: new text is identical to the record being superseded "
                     "(self-supersede); refusing, no change made")
        if dup["superseded_by"]:
            sys.exit(f"error: new text duplicates record {dup['id']}, which is already "
                     f"superseded by {dup['superseded_by']}; refusing, no change made. "
                     "Supersede using the current successor's replacement text instead.")
    new_id = cmd_add(cfg, base, new_text, new_date, "explicit", f"supersedes:{old_id}", old["scope"])
    if not new_id:
        sys.exit("new record was filtered or failed; supersede aborted")
    if new_id == old_id:  # backstop: cmd_add duplicate path made no change
        sys.exit("error: new text resolved to the record being superseded "
                 "(self-supersede); refusing, no change made")
    # Write order: append the event to the canonical log first, then
    # update store.db (a rebuild restores consistency if the DB fails).
    append_event(base, {"type": "supersede", "old_id": old_id, "new_id": new_id})
    db = open_db(base, cfg)
    db.execute("UPDATE records SET superseded_by=? WHERE id=?", (new_id, old_id))
    db.commit()
    db.close()
    print(f"SUPERSEDED {old_id} -> {new_id}")


def cmd_prune(cfg, base, rid, apply):
    rec = _get_record(cfg, base, rid)
    if not rec:
        sys.exit(f"no such record: {rid}")
    if rec["superseded_by"]:
        sys.exit(f"record {rid} is already superseded/pruned")
    print(f"PRUNE TARGET [{rec['source_date']}] {rec['text'][:100]}")
    if not apply:
        print("DRY-RUN (pass --apply to execute)")
        return
    # Write order: append the event to the canonical log first, then
    # update store.db (a rebuild restores consistency if the DB fails).
    append_event(base, {"type": "prune", "old_id": rid})
    db = open_db(base, cfg)
    db.execute("UPDATE records SET superseded_by='pruned' WHERE id=?", (rid,))
    db.commit()
    db.close()
    print(f"PRUNED {rid} (record retained in history, excluded from search)")


def cmd_audit(cfg, base):
    db = open_db(base, cfg)
    recs = load_records(db, include_superseded=True)
    db.close()
    active = [r for r in recs if not r["superseded_by"]]
    gone = [r for r in recs if r["superseded_by"]]
    print(f"records: {len(recs)} total / {len(active)} active / {len(gone)} superseded-or-pruned")
    by_hash = {}
    for r in active:
        by_hash.setdefault(r["hash"], []).append(r)
    dups = {h: rs for h, rs in by_hash.items() if len(rs) > 1}
    print(f"exact-duplicate groups (active): {len(dups)}")
    for h, rs in dups.items():
        for r in rs:
            print(f"  dup [{r['source_date']}] id={r['id']} {r['text'][:60]}")
    mtime = [r for r in active if r["date_origin"] == "mtime"]
    print(f"mtime-derived dates (unreliable after copies): {len(mtime)}")
    for r in mtime:
        print(f"  warn [{r['source_date']}] id={r['id']} source={r['source']} {r['text'][:60]}")
    _, _, flog = store_paths(base)
    if os.path.exists(flog):
        n = sum(1 for _ in open(flog, encoding="utf-8"))
        print(f"filter exclusions logged: {n} (see filter.log)")


def iso_date(value):
    """argparse type for --date: a calendar date written as YYYY-MM-DD.

    Anything else is refused at the door. A date the kit cannot read is
    ranked as the oldest by the recency tiebreak (_date_ord returns 0), so
    a mistyped date would quietly put the newest record behind a stale one.
    """
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise argparse.ArgumentTypeError(f"not a date in YYYY-MM-DD form: {value!r}")
    try:
        date_cls.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"not a calendar date (expected YYYY-MM-DD): {value!r}") from None
    return value


def main():
    ap = argparse.ArgumentParser(prog="mp")
    ap.add_argument("--base", default=KIT_DIR, help="store directory (default: kit dir)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--text")
    a.add_argument("--file")
    a.add_argument("--date", type=iso_date,
                   help="source date YYYY-MM-DD (default: today, origin=ingest)")
    a.add_argument("--scope", default="user")
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--no-rerank", action="store_true")
    sub.add_parser("rebuild")
    sup = sub.add_parser("supersede")
    sup.add_argument("--old", required=True)
    sup.add_argument("--new-text", required=True)
    sup.add_argument("--date", required=True, type=iso_date)
    sup.add_argument("--apply", action="store_true")
    pr = sub.add_parser("prune")
    pr.add_argument("--id", required=True)
    pr.add_argument("--apply", action="store_true")
    sub.add_parser("audit")
    args = ap.parse_args()
    cfg = load_config()
    base = args.base
    os.makedirs(base, exist_ok=True)
    if args.cmd == "add":
        if args.file:
            text = open(args.file, encoding="utf-8").read().strip()
            source = args.file
            if args.date:
                d, origin = args.date, "explicit"
            else:
                import datetime
                d = datetime.date.fromtimestamp(os.path.getmtime(args.file)).isoformat()
                origin = "mtime"
        elif args.text:
            text, source = args.text, "cli"
            d, origin = (args.date, "explicit") if args.date else (date_cls.today().isoformat(), "ingest")
        else:
            sys.exit("add requires --text or --file")
        cmd_add(cfg, base, text, d, origin, source, args.scope)
    elif args.cmd == "search":
        if args.no_rerank:
            cfg = json.loads(json.dumps(cfg))
            cfg["rerank"]["enabled"] = False
        cmd_search(cfg, base, args.query)
    elif args.cmd == "rebuild":
        cmd_rebuild(cfg, base)
    elif args.cmd == "supersede":
        cmd_supersede(cfg, base, args.old, args.new_text, args.date, args.apply)
    elif args.cmd == "prune":
        cmd_prune(cfg, base, args.id, args.apply)
    elif args.cmd == "audit":
        cmd_audit(cfg, base)


if __name__ == "__main__":
    main()
