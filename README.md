# ProjectLens — evidence-first document Q&A

A runnable AI-assisted portfolio prototype for document retrieval, cited answers and a repeatable retrieval evaluation. Designed for a student who wants to learn and demonstrate the RAG workflow. The three bundled project specifications are fictional reference documents, **not credentials or past employment**.

## Start on Windows (Python 3.11+)

Extract the ZIP, open PowerShell in the ProjectLens folder and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open **http://127.0.0.1:8000**. No Docker, WSL, API key or paid service is needed for the default extractive demo. If Python 3.11 is not registered with the launcher, use `python -m venv .venv` instead. The first installation of dependencies needs an internet connection. To stop the server, press Ctrl+C.

## Demo in two minutes

1. On **Ask documents**, select an example or ask "Which retrieval method does Library Discovery use?" Read the source excerpts and their relative similarity scores.
2. In **Knowledge base**, paste your own project README or select a searchable PDF, Markdown or text file. Give it a title and click Index document. Ask a question that can only be answered by that document.
3. Ask about a subject absent from your corpus; the system should abstain if there is insufficient lexical evidence.
4. Open **Evaluation lab** and compare top-1 vs top-3. The eight sample questions use labels for three fictional documents. Metrics are generated from live retrieval results.
5. Optionally enable local LLM mode as explained below. The UI always labels the actual answer mode used.

## Optional: real generative RAG using Ollama

Install Ollama on your own computer from https://ollama.com/download/windows. With Ollama running locally, pull a small chat model:

```powershell
ollama pull qwen2.5:1.5b
```

In ProjectLens choose **Ollama · local LLM** and enter the installed tag. The Python backend sends the question plus retrieved passages to the local Ollama chat endpoint. If the model fails or cites nonexistent sources, it falls back to extractive sentences and labels that clearly. Without Ollama this is a retrieval-augmented **extractive** Q&A demo, not a claim of successful LLM synthesis. Model installation and actual model execution are optional and were not verified in the build environment; the integration and fallback paths have automated tests using simulated responses.

## Architecture

```
PDF / .txt / .md / paste
      ↓
text extraction → paragraph-aware overlapping chunks → SQLite document store
      ↓
word TF-IDF (78%) + character n-gram TF-IDF (22%) → cosine similarity
      ↓
top-k + score/word-overlap filter
      ↓
extractive sentence selection OR local Ollama LLM with source-only prompt
      ↓
answer, source excerpts, citation IDs, actual mode, measured latency
```

- FastAPI API + responsive vanilla HTML/CSS/JS interface.
- Pypdf extracts selectable PDF text, not OCR for scanned documents.
- SQLite persists documents; the in-memory index rebuilds on ingestion/deletion, suitable for small local corpora.
- Retrieval runs locally; no uploaded document is sent to a remote LLM.
- Scores are similarity measures, **not confidence probabilities**. The abstention threshold is a heuristic. Ollama citation ID validation checks format/range, not factual entailment.
- This is a local portfolio prototype, not a production service. It lacks user authentication, rate limits, adversarial evaluation, durable vector search, and large-corpus scaling. Do not expose the server to the internet or upload confidential records to public deployments.

## Evaluation

`GET /api/evaluate?k=3` runs a reproducible benchmark on the built-in corpus, independently of user uploads. Six answerable questions and two unsupported queries. Relevant sources are labeled at the **document level**. Top-k is the number of retrieved chunks; deduplicating by document yields the returned document ranks.

- Recall@k = fraction of labeled relevant documents found.
- MRR = average inverse rank of the first relevant document.
- Abstention accuracy = fraction of unanswerable questions receiving no passages.
- Latency = measured elapsed retrieval time, not generation latency.

Metrics describe only this tiny curated set: do not represent them as general accuracy or model performance. Expand the benchmark with held-out questions and difficult negatives before making stronger claims.

## API

Open http://127.0.0.1:8000/docs for the interactive API docs.
- GET /api/health
- GET /api/documents
- POST /api/documents: title + text, or title + filename + file_base64
- DELETE /api/documents/{id} (user-added documents)
- POST /api/ask: question, k, mode (extractive/ollama), model
- GET /api/evaluate?k=3

## Automated tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests exercise the API, index persistence, text and PDF uploads, retrieval, no-answer behavior, evaluation, invalid input, chunk overlap, citation validation and mocked local LLM behavior.

## Make the project yours

Replace the fictional reference documents with your own detailed project readmes; create held-out evaluation cases in `demo_data.py`; compare different k values and threshold settings. Be able to explain how TF-IDF differs from dense embeddings and why retrieval metrics are not generation metrics. Keep the AI-assisted origin clear when presenting the project. After running and understanding the system, describe the features you've actually tested and any changes you implemented yourself.

Suggested interview explanation: "I explored a document Q&A pipeline that chunks project documentation, retrieves relevant passages, returns answers with source IDs and measures retrieval performance. Its default mode is extractive; optional Ollama integration enables local language-model synthesis."
