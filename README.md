# memory-patterns

A small, dependency-light kit that implements memory-operation patterns for
AI agents: store facts **verbatim**, search them with a hybrid of semantic,
keyword, and date signals, and replace a fact only through an **explicit**
supersede command — never by silent overwrite.

It is a pattern kit, not a product replacement: the append-only
`events.jsonl` log is canonical, and the SQLite store (`store.db`) is a
derivative that can be rebuilt from the log at any time.

## Requirements

- Python 3 (developed on 3.12)
- [numpy](https://numpy.org/)
- A running [Ollama](https://ollama.com/) with the embedding model pulled:

  ```bash
  ollama pull bge-m3
  ollama serve
  ```

  Without Ollama the kit exits with a message explaining this, instead of a
  raw connection traceback.

## Usage

```bash
python3 mp.py add --text "The workshop fund goal is 500 dollars a month" --date 2026-01-09
python3 mp.py add --file <path> [--date YYYY-MM-DD]   # no --date: file mtime is used (audit flags these)
python3 mp.py search "What is the workshop fund goal?" [--no-rerank]
python3 mp.py supersede --old <id> --new-text "..." --date YYYY-MM-DD [--apply]  # dry-run by default
python3 mp.py prune --id <id> [--apply]               # dry-run by default; never physically deletes
python3 mp.py audit                                   # counts, exact duplicates, mtime-derived dates
python3 mp.py rebuild                                 # rebuild store.db from events.jsonl
python3 eval.py                                       # regression eval (fictional data, see below)
```

`--date` must be a real calendar date written as `YYYY-MM-DD`; anything
else is rejected before any change is made (a date the kit cannot read
would be ranked as the oldest by the date signal).

The store lives in the kit directory by default; pass `--base <dir>` to use
another directory. Runtime files (`events.jsonl`, `store.db`, `filter.log`,
`eval-store/`) are git-ignored and are not part of the package.

## The patterns implemented

- **Verbatim storage** — no LLM extraction. What was said is what is stored,
  so extraction errors (fabricated facts, flipped negations) cannot enter
  the store.
- **Input filter** — records matching `filter_patterns` in the config are
  refused and logged to `filter.log` instead of being saved. Note that
  `filter.log` stores the matched pattern, the source, and the first 120
  characters of the filtered-out text, so treat it as potentially
  sensitive.
- **Write order** — mutations append their event to `events.jsonl`
  first and only then update `store.db`. If the DB update fails, a
  `rebuild` from the canonical log restores consistency; the log never
  lacks a record that the DB holds.
- **Rebuild keeps the old store until it succeeds** — `rebuild` builds
  the new database in a scratch file (`store.db.rebuild`) and swaps it in
  only after the whole log has been applied. If it stops on the way
  (Ollama not reachable, a damaged line in the log), the existing
  `store.db` is left as it was. Just before the swap it clears what an
  interrupted write may have left next to the old file
  (`store.db-journal`, `-wal`, `-shm`), so SQLite cannot apply an old
  journal to the rebuilt database.
- **Three-signal search** — semantic similarity (bge-m3 vectors via Ollama)
  + keyword score (BM25 over character bigrams) + date.
- **How the date signal works** — recency is only a tiebreak: records that
  fall inside a fused-score band around the top hit *and* are close enough
  to that hit to be "the same fact" (mutual cosine ≥ `same_fact_cos`) are
  re-sorted newest-first. A newer but unrelated record cannot outrank a
  relevant older one.
- **Explicit replacement** — corrections go through `supersede`. The old
  record stays in the history and is excluded from search results.
- **Embedding-model fingerprint** — the store records which embedding model
  built it and refuses to search if the configured model differs, so a
  store is never silently searched with mixed embeddings.

## Configuration (`config.json`)

- `weights.vector` / `weights.bm25` — fusion ratio of the semantic and
  keyword signals (default 0.7 / 0.3).
- `rerank.band` — the fused-score band inside which date reranking applies
  (default 0.4; measured: 0.3 loses some correction chains, 0.5 lets
  unrelated newer records intrude).
- `rerank.same_fact_cos` — mutual-cosine threshold for "same fact"
  (default 0.61; measured correction pairs score 0.62–0.83, different-fact
  pairs 0.43–0.60, so the margin is thin — retune if you change models).
  Note: those cosine ranges and the `rerank.band` values above were
  measured on the author's local data; the bundled fictional eval data
  does not reproduce them.
- `top_k`, `filter_patterns`, `near_dup_threshold` (reserved for a future
  audit extension).
- `negative_list` — reserved; currently unused by the code.

`ollama_url` and `embed_model` can be overridden without editing the file:

```bash
MEMORY_PATTERNS_OLLAMA_URL=http://127.0.0.1:11434 \
MEMORY_PATTERNS_EMBED_MODEL=bge-m3 \
python3 mp.py search "..."
```

## Eval

`eval.py` builds a throwaway store from `eval_cases.json` — **entirely
fictional** data with the same structure as real use: six correction chains
(a newer fact superseding an older one on the same topic, one of them in
three steps), two control questions, and an unrelated-newer-record case.

```bash
python3 eval.py
# ... chain/control lines ...
# EVAL ALL PASS (12/12)
```

With reranking on, every chain's latest state must be top-1; with it off,
two known stale-first cases must reproduce (that is what the date rerank
exists to fix).

## Tests

```bash
python3 -m unittest discover -s tests -v
```

`tests/` replaces the embedding call with a small deterministic stand-in,
so it runs without Ollama (numpy is still needed). It covers the store
mechanics: write order, duplicates, the input filter, supersede and prune,
rebuild (including a rebuild that fails half-way, a journal left behind by
an interrupted write, and a swap that fails), the date tiebreak on
hand-made vectors, and `--date` validation. It does not measure retrieval
quality with the real embedding model — that is what `eval.py` is for.

## Not implemented (by design, for now)

- Near-duplicate / stale-candidate detection in `audit`
- An LLM extraction mode, and scoped namespaces

## License

MIT — see [LICENSE](LICENSE).

---

## 日本語サマリー

AIエージェント向けのメモリ運用パターンを実装した小さなキットです。事実は
LLMで抽出せず**原文のまま**保存し、検索は意味（bge-m3埋め込み）＋
キーワード（文字バイグラムのBM25）＋日付の3信号で行います。日付は同点の
決着用にだけ使い、「同じ事実」と言える近さの記録どうしを新しい順に
並べ替えるため、無関係な新しい記録が関連する古い記録を押しのけることは
ありません。訂正は明示コマンド `supersede` でのみ行い、古い記録は履歴に
残して検索から外します。正本は追記専用の `events.jsonl` で、SQLiteの
`store.db` はいつでも再構築できる派生物です。動作には Python 3、numpy、
bge-m3 を入れた Ollama が必要です。回帰評価（`eval.py`）のデータは
すべて架空のもので、12件のケースで検証します。
