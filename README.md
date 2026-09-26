# runbook-qa

Ask a folder of ops notes a question. If the notes don't actually cover it, the answer is "Not in the docs." The model is not called on that path.

The interesting part is the search, not the chat box. There isn't a chat box.

## What it does

Headings are the chunks. A long section is split into a window, and the heading stays on every piece, including the overlap. Ingest reads `runbooks/*.md` and replaces the collection, so editing a paragraph does not leave the old sentence behind. The same text twice does not become two rows.

Search is two lists. BM25 catches tokens like `ERR-5031`. MiniLM (`all-MiniLM-L6-v2`, on disk, no key) catches a paraphrase. Reciprocal rank fusion merges the ranks into one score. A hit has to be at least rank 3 on one list, or better when both lists agree. Weaker than that and the route refuses.

Vectors that are all zeros, or all the same distance, are ignored. Otherwise Chroma will invent an order and the keyword match loses.

## API

|                |                                             |
| -------------- | ------------------------------------------- |
| `GET /health`  | `{ "ok": true }` without touching the index |
| `POST /ingest` | rebuild from `RUNBOOK_DIR`                  |
| `POST /ask`    | `{ "question": "..." }`                     |

A hit looks like this:

```json
{
  "answer": "...",
  "refused": false,
  "citations": [
    { "doc": "outage.md", "section": "First checks", "score": 0.016 }
  ]
}
```

`refused: true` means a fixed sentence and an empty citation list. Empty questions and anything over 2000 characters are 422. Chroma or the model blowing up is 503, and the body does not include the exception text.

`score` is the fused rank. There isn't a second number hiding next to it.

## Run

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
```

That suite does not need a key. The embedder and the model are fakes.

To actually serve it, install the weights (`pip install sentence-transformers`) and set a key if you want real answers:

```
copy .env.example .env
python -m runbook_qa
```

`POST /ingest` then `POST /ask` on port 8000. Copy `.env.example` for `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `RUNBOOK_DIR`, and `CHROMA_DIR`.

The sample notes are in `runbooks/`. `eval/questions.json` is the frozen set: 12 lexical questions and 3 paraphrases. `python scripts/eval_retrieval.py` scores the lexical ones with a zero embedder. Last run here was 12/12. The paraphrases are for MiniLM, and that test stays skipped until the weights are already cached. It will not download them during `pytest`.

## What the tests lock

24 passed, 1 skipped, no key.

- A heading stays on the chunk. Overlap is not an unlabelled extra piece. Two headings don't bleed.
- An error code still ranks first when every embedding is zeros. Delete BM25 and that test goes red.
- No shared tokens and a far vector is a refusal, and the model fake is never called.
- Ingest, edit, ingest again: the old token is gone, the new one is searchable. A second ingest of the same file adds 0.
- A new `Index` on the same folder still finds what the last process wrote.
- The prompt for a real hit contains the passage. Temperature on the HTTP call is 0.
- `/health` does not touch the index. A huge question is 422. A model failure is 503 and the response does not echo the secret from the exception.

Docker runs the same pytest command (`docker build` then the image's default `CMD`).
