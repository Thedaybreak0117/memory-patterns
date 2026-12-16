"""Tests for mp.py that need no Ollama.

mp.embed is replaced by a small deterministic stand-in, so nothing here
talks to a model or to the network. Every text is made up. numpy is still
required (it is the kit's one dependency).

Run from the repository root:

    python3 -m unittest discover -s tests -v
"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import mp  # noqa: E402

DIM = 32


def hashed_vector(text):
    """A bag-of-bigrams vector: similar texts get similar vectors."""
    vec = [0.0] * DIM
    for gram in mp.bigrams(text):
        vec[int(hashlib.sha256(gram.encode("utf-8")).hexdigest(), 16) % DIM] += 1.0
    return vec


class KitTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = self._tmp.name
        self.vectors = {}       # text -> vector, for cases that need exact geometry
        self.embed_calls = []
        self.fail_embed_at = None  # 1-based call number at which "Ollama is down"
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("MEMORY_PATTERNS_OLLAMA_URL", None)
        os.environ.pop("MEMORY_PATTERNS_EMBED_MODEL", None)
        self.cfg = mp.load_config()
        patcher = mock.patch.object(mp, "embed", self.fake_embed)
        patcher.start()
        self.addCleanup(patcher.stop)

    def fake_embed(self, cfg, texts):
        self.embed_calls.append(list(texts))
        if self.fail_embed_at is not None and len(self.embed_calls) >= self.fail_embed_at:
            # the real embed() leaves through sys.exit when Ollama is unreachable
            sys.exit("error: cannot reach Ollama (simulated)")
        return [list(self.vectors.get(t) or hashed_vector(t)) for t in texts]

    def quiet(self, fn, *args, **kwargs):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = fn(*args, **kwargs)
        return result, out.getvalue()

    def add(self, text, date="2026-01-10", source="test", scope="user"):
        rid, _ = self.quiet(mp.cmd_add, self.cfg, self.base, text, date, "explicit", source, scope)
        return rid

    def events(self):
        path = os.path.join(self.base, "events.jsonl")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def rows(self):
        db = sqlite3.connect(os.path.join(self.base, "store.db"))
        try:
            return db.execute(
                "SELECT id, text, source_date, superseded_by FROM records ORDER BY id").fetchall()
        finally:
            db.close()

    def search_ids(self, query, **kwargs):
        return [hit["id"] for hit in mp.search(self.cfg, self.base, query, **kwargs)]

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        code = 0
        with mock.patch.object(sys, "argv", ["mp.py", "--base", self.base, *argv]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                mp.main()
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()


class AddTests(KitTestCase):
    def test_add_writes_the_log_and_the_store(self):
        rid = self.add("The garden club meets on the first Tuesday.", date="2026-01-09")
        events = self.events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "add")
        record = events[0]["record"]
        self.assertEqual(record["id"], rid)
        self.assertEqual(record["text"], "The garden club meets on the first Tuesday.")
        self.assertEqual(record["source_date"], "2026-01-09")
        self.assertEqual(self.rows(), [(rid, record["text"], "2026-01-09", None)])
        self.assertEqual(self.search_ids("When does the garden club meet?"), [rid])

    def test_text_is_stored_verbatim(self):
        text = "  Line one\n\tLine two あいう \U0001f600  "
        rid = self.add(text)
        self.assertEqual(self.events()[0]["record"]["text"], text)
        self.assertEqual(self.rows()[0][1], text)
        self.assertEqual(mp.search(self.cfg, self.base, "Line one")[0]["id"], rid)

    def test_exact_duplicate_is_not_stored_twice(self):
        first = self.add("The bakery opens at seven.")
        again, out = self.quiet(mp.cmd_add, self.cfg, self.base, "The bakery opens at seven.",
                                "2026-02-01", "explicit", "test", "user")
        self.assertEqual(again, first)
        self.assertIn("DUPLICATE", out)
        self.assertEqual(len(self.events()), 1)
        self.assertEqual(len(self.rows()), 1)

    def test_filtered_text_is_refused_and_logged(self):
        text = "BEGIN USER CONTEXT " + "x" * 200
        rid, out = self.quiet(mp.cmd_add, self.cfg, self.base, text, "2026-01-10",
                              "explicit", "test-source", "user")
        self.assertIsNone(rid)
        self.assertIn("FILTERED by pattern: BEGIN USER CONTEXT", out)
        self.assertEqual(self.events(), [])
        self.assertFalse(os.path.exists(os.path.join(self.base, "store.db")))
        with open(os.path.join(self.base, "filter.log"), encoding="utf-8") as f:
            logged = [json.loads(line) for line in f]
        self.assertEqual(logged, [{"pattern": "BEGIN USER CONTEXT", "text": text[:120],
                                   "source": "test-source"}])

    def test_nothing_is_logged_when_embedding_fails(self):
        self.fail_embed_at = 1
        with self.assertRaises(SystemExit):
            self.add("The ferry leaves at noon.")
        self.assertEqual(self.events(), [])
        self.assertEqual(self.rows(), [])

    def test_embed_model_mismatch_is_refused(self):
        self.add("The ferry leaves at noon.")
        other = dict(self.cfg, embed_model="another-model")
        with self.assertRaises(SystemExit) as caught:
            mp.search(other, self.base, "ferry")
        self.assertIn("embed model mismatch", str(caught.exception))

    def test_duplicate_of_a_pruned_record_says_it_is_not_searchable(self):
        rid = self.add("The old pier is closed.")
        self.quiet(mp.cmd_prune, self.cfg, self.base, rid, True)
        again, out = self.quiet(mp.cmd_add, self.cfg, self.base, "The old pier is closed.",
                                "2026-03-01", "explicit", "test", "user")
        self.assertEqual(again, rid)
        self.assertIn("DUPLICATE", out)
        self.assertIn("excluded from search", out)
        self.assertEqual(self.search_ids("old pier"), [])
        self.assertEqual(len(self.rows()), 1)


class SearchTests(KitTestCase):
    def setUp(self):
        super().setUp()
        self.old_text = "The reading room opens at nine."
        self.new_text = "Correction about hours: ten."
        self.other_text = "zzz qqq unrelated newer note"
        self.query = "The reading room opens at nine?"
        self.vectors.update({
            self.old_text: [1.0, 0.05, 0.0],
            self.new_text: [0.9, 0.3, 0.0],
            self.other_text: [0.0, 0.0, 1.0],
            self.query: [1.0, 0.0, 0.0],
        })
        self.old = self.add(self.old_text, date="2026-01-10")
        self.new = self.add(self.new_text, date="2026-01-11")
        self.other = self.add(self.other_text, date="2026-02-01")

    def test_without_rerank_the_stale_record_comes_first(self):
        self.assertEqual(self.search_ids(self.query, rerank_enabled=False),
                         [self.old, self.new, self.other])

    def test_rerank_puts_the_newer_same_fact_record_first(self):
        self.assertEqual(self.search_ids(self.query, rerank_enabled=True),
                         [self.new, self.old, self.other])

    def test_a_newer_unrelated_record_does_not_outrank(self):
        for mode in (True, False):
            with self.subTest(rerank=mode):
                self.assertEqual(self.search_ids(self.query, rerank_enabled=mode)[-1], self.other)

    def test_top_k_limits_the_result(self):
        hits = mp.search(self.cfg, self.base, self.query, top_k=1, rerank_enabled=True)
        self.assertEqual([h["rank"] for h in hits], [1])
        self.assertEqual(hits[0]["id"], self.new)

    def test_empty_store_returns_nothing(self):
        empty = tempfile.mkdtemp(dir=self.base)
        self.assertEqual(mp.search(self.cfg, empty, "anything"), [])


class SupersedeAndPruneTests(KitTestCase):
    def test_supersede_is_a_dry_run_by_default(self):
        old = self.add("The fund goal is 500 a month.")
        _, out = self.quiet(mp.cmd_supersede, self.cfg, self.base, old,
                            "The fund goal is 650 a month.", "2026-02-01", False)
        self.assertIn("DRY-RUN", out)
        self.assertEqual(len(self.events()), 1)
        self.assertEqual(self.search_ids("fund goal"), [old])

    def test_supersede_apply_hides_the_old_record_and_keeps_history(self):
        old = self.add("The fund goal is 500 a month.")
        self.quiet(mp.cmd_supersede, self.cfg, self.base, old,
                   "The fund goal is 650 a month.", "2026-02-01", True)
        events = self.events()
        self.assertEqual([e["type"] for e in events], ["add", "add", "supersede"])
        new = events[1]["record"]["id"]
        self.assertEqual(events[2], {"type": "supersede", "old_id": old, "new_id": new})
        self.assertEqual(self.search_ids("fund goal"), [new])
        by_id = {row[0]: row for row in self.rows()}
        self.assertEqual(by_id[old][3], new)          # still in the store, pointing forward
        self.assertEqual(by_id[old][1], "The fund goal is 500 a month.")

    def test_supersede_refusals_change_nothing(self):
        old = self.add("The fund goal is 500 a month.")
        with self.assertRaises(SystemExit):
            self.quiet(mp.cmd_supersede, self.cfg, self.base, "no-such-id", "x", "2026-02-01", True)
        with self.assertRaises(SystemExit) as caught:
            self.quiet(mp.cmd_supersede, self.cfg, self.base, old,
                       "The fund goal is 500 a month.", "2026-02-01", True)
        self.assertIn("self-supersede", str(caught.exception))
        self.assertEqual(len(self.events()), 1)
        self.assertEqual(self.search_ids("fund goal"), [old])

    def test_prune_is_a_dry_run_by_default_and_never_deletes(self):
        rid = self.add("The spare key is with the neighbour.")
        _, out = self.quiet(mp.cmd_prune, self.cfg, self.base, rid, False)
        self.assertIn("DRY-RUN", out)
        self.assertEqual(self.search_ids("spare key"), [rid])
        self.quiet(mp.cmd_prune, self.cfg, self.base, rid, True)
        self.assertEqual(self.search_ids("spare key"), [])
        self.assertEqual(self.rows()[0][3], "pruned")
        self.assertEqual(self.events()[-1], {"type": "prune", "old_id": rid})
        with self.assertRaises(SystemExit):
            self.quiet(mp.cmd_prune, self.cfg, self.base, rid, True)

    def test_audit_counts(self):
        keep = self.add("The spare key is with the neighbour.")
        gone = self.add("The gate code is on the fridge.")
        self.quiet(mp.cmd_prune, self.cfg, self.base, gone, True)
        self.quiet(mp.cmd_add, self.cfg, self.base, "Copied note.", "2026-01-05",
                   "mtime", "notes/copied.txt", "user")
        _, out = self.quiet(mp.cmd_audit, self.cfg, self.base)
        self.assertIn("records: 3 total / 2 active / 1 superseded-or-pruned", out)
        self.assertIn("exact-duplicate groups (active): 0", out)
        self.assertIn("mtime-derived dates (unreliable after copies): 1", out)
        self.assertIn("source=notes/copied.txt", out)
        self.assertNotIn(keep, out)


class RebuildTests(KitTestCase):
    def build_history(self):
        a = self.add("The fund goal is 500 a month.", date="2026-01-09")
        self.quiet(mp.cmd_supersede, self.cfg, self.base, a,
                   "The fund goal is 650 a month.", "2026-02-01", True)
        b = self.add("The gate code is on the fridge.", date="2026-01-12")
        self.quiet(mp.cmd_prune, self.cfg, self.base, b, True)
        self.add("The ferry leaves at noon.", date="2026-01-15")
        return self.rows()

    def test_rebuild_reproduces_the_store_from_the_log(self):
        before = self.build_history()
        os.remove(os.path.join(self.base, "store.db"))
        _, out = self.quiet(mp.cmd_rebuild, self.cfg, self.base)
        self.assertIn("REBUILT 4 records", out)
        self.assertEqual(self.rows(), before)
        self.assertEqual(os.listdir(self.base).count("store.db"), 1)
        self.assertEqual(sorted(os.listdir(self.base)), ["events.jsonl", "store.db"])

    def test_rebuild_without_a_log_leaves_the_store_alone(self):
        before = self.build_history()
        os.remove(os.path.join(self.base, "events.jsonl"))
        with self.assertRaises(SystemExit):
            self.quiet(mp.cmd_rebuild, self.cfg, self.base)
        self.assertEqual(self.rows(), before)

    def test_failed_rebuild_keeps_the_existing_store(self):
        # Ollama going away in the middle of a rebuild must not leave an
        # empty store behind: an empty store answers every search with
        # "nothing", which reads as "nothing was ever stored".
        before = self.build_history()
        self.fail_embed_at = len(self.embed_calls) + 3
        with self.assertRaises(SystemExit):
            self.quiet(mp.cmd_rebuild, self.cfg, self.base)
        self.fail_embed_at = None
        self.assertEqual(self.rows(), before)
        self.assertEqual(len(self.search_ids("ferry")), 2)
        self.assertEqual(sorted(os.listdir(self.base)), ["events.jsonl", "store.db"])

    def test_damaged_log_line_stops_the_rebuild_and_keeps_the_store(self):
        before = self.build_history()
        with open(os.path.join(self.base, "events.jsonl"), "a", encoding="utf-8") as f:
            f.write('{"type": "add", "record": {"id": "cut-off-in-the-mid')
        with self.assertRaises(SystemExit) as caught:
            self.quiet(mp.cmd_rebuild, self.cfg, self.base)
        self.assertIn("line 7", str(caught.exception))  # six events, then the cut-off line
        self.assertEqual(self.rows(), before)
        self.assertEqual(sorted(os.listdir(self.base)), ["events.jsonl", "store.db"])

    def test_blank_lines_in_the_log_are_skipped(self):
        before = self.build_history()
        with open(os.path.join(self.base, "events.jsonl"), "a", encoding="utf-8") as f:
            f.write("\n\n")
        _, out = self.quiet(mp.cmd_rebuild, self.cfg, self.base)
        self.assertIn("REBUILT 4 records", out)
        self.assertEqual(self.rows(), before)

    def test_rebuild_switches_the_embedding_model(self):
        self.build_history()
        other = dict(self.cfg, embed_model="another-model")
        self.quiet(mp.cmd_rebuild, other, self.base)
        self.assertEqual(len(mp.search(other, self.base, "ferry")), 2)
        with self.assertRaises(SystemExit):
            mp.search(self.cfg, self.base, "ferry")


    def test_rebuild_clears_what_an_interrupted_write_left_next_to_the_store(self):
        # store.db-journal (and -wal / -shm) belong to the store.db they lie
        # next to. Left in place, SQLite applies them to the rebuilt file
        # the next time it is opened.
        before = self.build_history()
        for suffix in ("-journal", "-wal", "-shm"):
            with open(os.path.join(self.base, "store.db" + suffix), "wb") as f:
                f.write(b"left behind by an interrupted write")
        _, out = self.quiet(mp.cmd_rebuild, self.cfg, self.base)
        self.assertIn("REBUILT 4 records", out)
        self.assertEqual(sorted(os.listdir(self.base)), ["events.jsonl", "store.db"])
        self.assertEqual(self.rows(), before)

    def test_rebuild_is_not_undone_by_the_journal_of_an_interrupted_write(self):
        # A write to store.db that died half-way leaves store.db-journal
        # behind, and SQLite replays that journal the next time store.db is
        # opened. Replayed over the REBUILT file it puts old pages back:
        # the rebuild reported success, and the store is stale or malformed.
        texts = [f"note {i:03d} " + "x" * 800 for i in range(120)]
        for text in texts:
            self.add(text)
        store = os.path.join(self.base, "store.db")
        journal = store + "-journal"
        snap = tempfile.TemporaryDirectory()
        self.addCleanup(snap.cleanup)
        # Freeze the two files as they are in the middle of a write (journal
        # synced, part of the new pages already in store.db), then put that
        # state back: this is what a killed process leaves on disk.
        db = sqlite3.connect(store, isolation_level=None)
        try:
            db.execute("PRAGMA cache_size=3")
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE records SET text = 'HALF-WRITTEN ' || text")
            shutil.copyfile(store, os.path.join(snap.name, "store.db"))
            shutil.copyfile(journal, os.path.join(snap.name, "store.db-journal"))
            db.execute("ROLLBACK")
        finally:
            db.close()
        for name in ("store.db", "store.db-journal"):
            shutil.copyfile(os.path.join(snap.name, name), os.path.join(self.base, name))
        with open(journal, "rb") as f:
            synced_records = int.from_bytes(f.read(12)[8:12], "big")
        self.assertGreater(synced_records, 0, "setup: the journal holds no synced page")
        with open(store, "rb") as f:
            self.assertIn(b"HALF-WRITTEN", f.read(), "setup: no half-written page in store.db")
        # The log is ahead of the store (the case rebuild exists for), by
        # enough records that the rebuilt file is larger than the old one:
        # replaying the old journal cuts the file back to the old size.
        newest = "The newest note, in the log but not in the store."
        ahead = [f"later note {i:03d} " + "y" * 800 for i in range(60)] + [newest]
        event = self.events()[-1]
        with open(os.path.join(self.base, "events.jsonl"), "a", encoding="utf-8") as f:
            for i, text in enumerate(ahead):
                event["record"].update(
                    id="f" * 32 if text == newest else f"{i:032x}", text=text,
                    hash=hashlib.sha256(text.encode("utf-8")).hexdigest())
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        _, out = self.quiet(mp.cmd_rebuild, self.cfg, self.base)
        self.assertIn("REBUILT 181 records", out)
        db = sqlite3.connect(store)
        try:
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchall(), [("ok",)])
        finally:
            db.close()
        self.assertEqual(sorted(row[1] for row in self.rows()), sorted(texts + ahead))
        self.assertEqual(self.search_ids(newest)[0], "f" * 32)
        self.assertEqual(sorted(os.listdir(self.base)), ["events.jsonl", "store.db"])

    def test_swap_that_fails_keeps_the_old_store_and_leaves_no_scratch_file(self):
        # On Windows the final rename fails while another program has
        # store.db open. That must not leave store.db.rebuild behind.
        before = self.build_history()
        with mock.patch.object(mp.os, "replace",
                               side_effect=PermissionError(13, "simulated: file in use")):
            with self.assertRaises(SystemExit) as caught:
                self.quiet(mp.cmd_rebuild, self.cfg, self.base)
        self.assertIn("store.db was not replaced", str(caught.exception))
        self.assertEqual(sorted(os.listdir(self.base)), ["events.jsonl", "store.db"])
        self.assertEqual(self.rows(), before)


class CommandLineTests(KitTestCase):
    def test_add_and_search_round_trip(self):
        code, out, _ = self.run_cli("add", "--text", "The ferry leaves at noon.",
                                    "--date", "2026-01-09")
        self.assertEqual(code, 0)
        self.assertIn("date=2026-01-09 (explicit)", out)
        code, out, _ = self.run_cli("search", "When does the ferry leave?")
        self.assertEqual(code, 0)
        self.assertIn("1. [2026-01-09]", out)
        self.assertIn("The ferry leaves at noon.", out)

    def test_add_file_without_date_uses_mtime_and_audit_flags_it(self):
        path = os.path.join(self.base, "note.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("The spare key is with the neighbour.\n")
        os.utime(path, (1767268800, 1767268800))  # 2026-01-01 12:00 UTC
        code, out, _ = self.run_cli("add", "--file", path)
        self.assertEqual(code, 0)
        self.assertIn("(mtime)", out)
        code, out, _ = self.run_cli("audit")
        self.assertIn("mtime-derived dates (unreliable after copies): 1", out)

    def test_dates_that_are_not_yyyy_mm_dd_are_rejected(self):
        # An unreadable date is treated as "oldest" by the recency
        # tiebreak, so a mistyped date would quietly push the newest
        # record behind the stale one.
        for bad in ("2026/01/09", "2026-1-9", "20260109", "2026-02-30", "yesterday",
                    "２０２６-01-09"):
            with self.subTest(date=bad):
                code, _, err = self.run_cli("add", "--text", "The ferry leaves at noon.",
                                            "--date", bad)
                self.assertEqual(code, 2)
                self.assertIn("YYYY-MM-DD", err)
                self.assertEqual(self.events(), [])

    def test_supersede_rejects_a_bad_date_before_doing_anything(self):
        rid = self.add("The fund goal is 500 a month.")
        code, _, err = self.run_cli("supersede", "--old", rid, "--new-text",
                                    "The fund goal is 650 a month.", "--date", "2026/02/01",
                                    "--apply")
        self.assertEqual(code, 2)
        self.assertIn("YYYY-MM-DD", err)
        self.assertEqual(len(self.events()), 1)

    def test_add_needs_text_or_file(self):
        code, _, _ = self.run_cli("add")
        self.assertEqual(code, "add requires --text or --file")


class ScoringTests(unittest.TestCase):
    def test_bigrams(self):
        self.assertEqual(mp.bigrams("Ab c"), ["ab", "bc"])
        self.assertEqual(mp.bigrams("a"), ["a"])
        self.assertEqual(mp.bigrams("東京都"), ["東京", "京都"])

    def test_minmax(self):
        self.assertEqual(mp.minmax([]), [])
        self.assertEqual(mp.minmax([3.0, 3.0]), [0.0, 0.0])
        self.assertEqual(mp.minmax([1.0, 2.0, 3.0]), [0.0, 0.5, 1.0])

    def test_bm25_prefers_the_document_that_shares_terms(self):
        docs = [mp.bigrams("the ferry leaves at noon"), mp.bigrams("zzz qqq")]
        scores = mp.bm25_scores("ferry noon", docs)
        self.assertGreater(scores[0], 0.0)
        self.assertEqual(scores[1], 0.0)
        self.assertEqual(mp.bm25_scores("anything", []), [])


if __name__ == "__main__":
    unittest.main()
