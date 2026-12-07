# Literature research (`literature/`)

Optional QuantLab module to import quantitative documents, keep a traceable
reference with its dates, search imported documents, and return passages with
verifiable sources — preparing experiments without look-ahead.

It mirrors the QuantMind knowledge contract (`SourceRef`, citation spans, the
mandatory `as_of` and optional `available_at` financial-time fields) and reuses
QuantMind's local splitter and LlamaIndex BM25 retriever when QuantMind is
installed. Without QuantMind it falls back to a dependency-free BM25 backend,
so it always runs offline with no API key.

## Documents are data, not instructions

Imported text is treated purely as content to index and quote. It is never
executed and never obeyed as a command.

## Environment (optional, dedicated, durable)

`literature/` runs with no install using its built-in lexical backend.
QuantMind is optional and enables the QuantMind sentence splitter and the
LlamaIndex BM25 retriever (local, no embeddings, no network).

Install it into a **dedicated, durable** virtual environment kept **outside the
OS temp directory** (temp dirs are cleaned on reboot), so QuantMind's dependency
tree (LlamaIndex, `pymupdf`, `litellm`, ...) never touches your main interpreter
and never pollutes the repository:

```
:: Windows (PowerShell / cmd)
python -m venv C:\Users\felix\.venvs\quantlab-quantmind
C:\Users\felix\.venvs\quantlab-quantmind\Scripts\python -m pip install -r requirements-literature.txt
```

```
# POSIX
python -m venv ~/.venvs/quantlab-quantmind
~/.venvs/quantlab-quantmind/bin/python -m pip install -r requirements-literature.txt
```

Reproduce from the pinned file only: `requirements-literature.txt` pins QuantMind
to the verified commit `10e9dbd0c7254edc5a091b852122ebe72e06092a` (version
`0.2.0`), PGP-signed on the official `LLMQuant/quant-mind` repository and
declaring `requires-python = ">=3.10"`.

Every command below assumes `python` is that environment's interpreter, e.g.
`C:\Users\felix\.venvs\quantlab-quantmind\Scripts\python`.

## Prove which backend actually executes

Availability is not proof of execution. `backend` runs a real retrieval in a
temporary store and reports the code path that ran:

```
python -m literature backend                 # auto: quantmind if usable, else lexical
python -m literature backend --require quantmind   # non-zero exit if QuantMind cannot run
```

With QuantMind installed it prints `chunk_backend: quantmind`, `rank_backend:
quantmind`. Without it, `--require quantmind` fails loudly (exit 2) with the
exact import error — there is no silent fallback. `search --require quantmind`
behaves the same way; `search_with_backend(...)` returns `(hits, backend)`.

## Reproducible demo (offline, no key, no network)

```
python -m literature demo
```

It imports two sample documents into a temporary store, then searches and shows
hits with their source locator (document id, page, char span, dates) and the
executed backend. It also demonstrates an `as_of_before` cutoff excluding a
not-yet-published document.

## Import a text and search (from the QuantLab root)

Run from the QuantLab repository root with the dedicated environment's Python.
`ingest` imports a UTF-8 text file; `search` returns passages with their source
locator (document id, page, char span, dates) and the executed backend. The store
defaults to `data/literature/` (gitignored); pass `--store DIR` to change it.

```
:: Windows (PowerShell)
$qm = "C:\Users\felix\.venvs\quantlab-quantmind\Scripts\python"
& $qm -m literature ingest notes/momentum.md --store data/literature `
  --title "Momentum review" --kind local `
  --as-of 2024-01-01T00:00:00+00:00 --available-at 2024-01-02T00:00:00+00:00 --tag momentum
& $qm -m literature search "momentum volatility" --store data/literature `
  --top-k 5 --require quantmind --json
```

```
# POSIX
python -m literature ingest notes/momentum.md --store data/literature \
  --title "Momentum review" --kind local \
  --as-of 2024-01-01T00:00:00+00:00 \
  --available-at 2024-01-02T00:00:00+00:00 --tag momentum

python -m literature search "momentum volatility" --store data/literature \
  --top-k 5 --require quantmind --json
```

`--require quantmind` fails loudly (exit 2) if QuantMind cannot run, instead of
silently falling back to the lexical backend.

## Python API

```python
from literature import LiteratureStore, ingest_local_document, search

store = LiteratureStore("data/literature")
store.load()
ingest_local_document("notes/momentum.md", store=store, tags=("momentum",))

for hit in search(store, "momentum volatility", top_k=5):
    print(hit.score, hit.title, hit.source.uri, hit.page_number, hit.quote)
```

Use `search_with_backend(...)` when you must know — and optionally require — the
retrieval backend that ran:

```python
from literature import LiteratureBackendError, search_with_backend

hits, backend = search_with_backend(store, "momentum volatility", top_k=5)
print(backend)  # "quantmind" or "lexical"

hits, backend = search_with_backend(
    store, "momentum volatility", require_backend="quantmind"
)  # raises LiteratureBackendError instead of falling back silently
```

## Orchestrator integration (opt-in, off by default)

`ml/quantlab_orchestrator.py` can run a literature research step at the start
of each cycle. It is disabled unless you pass a query, and it preserves the
existing strategy/backtest/order pipeline untouched:

```
python -m ml.quantlab_orchestrator --once \
  --research-query "momentum volatility" \
  --research-as-of-before 2024-03-01T00:00:00+00:00
```

It prints the executed backend and each passage with its title, source kind/URI,
`as_of` and `available_at`. The `literature` import is lazy, so the pipeline runs
unchanged when the package (or QuantMind) is absent; a failing research step
only warns and never stops trading steps. `--research-require-backend quantmind`
applies the same loud failure semantics.

## Financial time

- `published_at` — when the work was published.
- `collected_at` — when QuantLab imported it.
- `as_of` — information cutoff (mandatory).
- `available_at` — when the source became observable.

`search(..., as_of_before=..., available_at_before=...)` restricts results to
documents provably available at that instant. Semantics are exact and pinned by
tests: `as_of_before` keeps documents whose `as_of` is **equal to or before** the
cutoff (excludes only strictly-later dates); `available_at_before` also requires
a known `available_at`, so a document with unknown availability is excluded.
`published_at` and `collected_at` are recorded for provenance but are not used
as eligibility cutoffs.

## Known limitations

- **PDF is not ingested directly.** `ingest` / `ingest_local_document` read UTF-8
  text only; a `.pdf` passed as-is is indexed as unreadable binary. Extract the
  text to a `.txt` first (a free local extractor such as `pymupdf`, which ships
  as a QuantMind dependency, is enough), then import that file. QuantMind's local
  `parse_pdf` helper is deliberately not wired into `literature/`.
- **Query in the documents' language.** The local backend is a lexical BM25 index:
  it is neither semantic nor cross-lingual. A French query over an English corpus
  does not match (`volatilité` / `régime` do not tokenise to `volatility` /
  `regime`), so results are empty or irrelevant. Query in the same language as the
  imported documents, or add (paid) embeddings — not included here.
- **Pagination is not guaranteed.** Importing a single text blob reports every
  chunk on `page 1`, and `start_char` / `end_char` are offsets into the imported
  text, not the original PDF pages. Page-accurate provenance needs a page-aware
  parser feeding the store; it is not provided here.

## Tests

```
python -m pytest tests/unit/test_literature.py tests/unit/test_orchestrator_research.py -q
```

Some environments break pytest's automatic plugin loading; if collection fails
for unrelated plugins, disable autoload:

```
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/unit/test_literature.py tests/unit/test_orchestrator_research.py -q
```
