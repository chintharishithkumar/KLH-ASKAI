# KLH AskAI
GENesis AI 1.0 — Problem 1: Academic Rules Assistant

A genuine retrieval-augmented generation portal for the supplied Y25 B.Tech Artificial Intelligence and Data Science regulations. No fine-tuning, training, hard-coded question answers, or internet search. It uses the provided PDF, a cached hybrid search index, and a dual-provider inference backend:
- **Online (default): Groq Cloud** using `openai/gpt-oss-20b` with strict structured JSON outputs and `reasoning_effort="low"`.
- **Offline (fallback): Local Ollama** using `qwen2.5:3b` (optimized with `num_ctx=3072`, `num_predict=480`, `keep_alive="30m"`, and `maxItems=5`).

You can switch between **Online (Groq)** and **Offline (Ollama)** directly in the top bar of the web UI.

## Dual-provider configuration (Groq API key)
`GROQ_API_KEY` is loaded **server-side only** from the environment (or a gitignored local `.env` file). Never commit your key, put it in frontend code, or paste it into browser inputs.

Copy `.env.example` to `.env` or set the variable in PowerShell before starting `app.py`:
```powershell
$env:GROQ_API_KEY="your_groq_api_key_here"
.\.venv\Scripts\python.exe app.py
```

## Fastest setup (Windows, your ASUS VivoBook)
1. Install Python 3.11 or 3.12 and Ollama using their official installers. Open Ollama.
2. Extract this ZIP. Open PowerShell inside the **KLH-AskAI** folder.
3. Run:
```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe warmup.py
.\.venv\Scripts\python.exe app.py
```
4. Open **http://127.0.0.1:8000** in a browser. Check the Ollama-ready status and ask a question.

If Ollama cannot connect, ensure the Ollama application is open (or run `ollama serve` in a separate terminal if it is not already serving). If a model name is missing, run its pull command. Model downloads require internet and available disk space. Once Python dependencies and model files are installed, the system can work offline.

### macOS/Linux
```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python warmup.py
python app.py
```

If you prefer a larger chat model and have time/RAM, run `ollama pull qwen2.5:7b`, then on PowerShell set `$env:OLLAMA_MODEL="qwen2.5:7b"` before launching app.py. Linux/macOS: `export OLLAMA_MODEL=qwen2.5:7b`. The 3B model is the default for faster local startup, not a guarantee of accuracy. Test both if possible.

## How it works
1. **Ingest:** PyMuPDF reads the PDF, including native tables. A grid-aware Tesseract OCR pass extracts image tables; full grading tables were manually checked against the same PDF, with source-hash-bound corrections for mathematical symbols and letters. These are source transcriptions, not answer templates. The source PDF, checked corpus and preprocessing code are included.
2. **Chunk:** Headings and page boundaries guide chunking. Long sections use ~230 words with 40-word overlap; tables are kept together when possible. Each passage has an ID, section, printed page and PDF viewer page.
3. **Retrieve:** BM25 plus Ollama embeddings (nomic-embed-text), with normalized cosine similarity and weighted reciprocal rank fusion. Multiple query views capture compound questions. Adjacent fragments are included when useful.
4. **Generate:** Retrieved passages go to a local pretrained chat model via Ollama's /api/chat. Structured claims cite retrieved IDs. No model training occurs.
5. **Validate/display:** Unknown citation IDs are rejected server-side; a citation is resolved to its stored section/page and source text. The user can inspect the source and open the exact PDF page. The prompt requires abstention when evidence is not sufficient. Citation-ID checking does not prove the model's factual entailment: evaluate the answer against the linked passage.

The default lexical fallback works if the embedding service is unavailable; generation still requires a real Ollama model. The interface never substitutes canned answers. The app uses only the local PDF for evidence.

## Cloud Deployment (Render Free Tier)
KLH AskAI includes a ready-to-use `render.yaml` blueprint that runs **completely independently of your laptop and Ollama**:
- **Generation:** Groq Cloud (`openai/gpt-oss-20b`, `reasoning_effort="low"`, strict JSON schema)
- **Retrieval:** Pure **BM25** (`HYBRID_SEARCH=0`, `OLLAMA_ENABLED=0`, `WARMUP_ON_START=0`) — clearly displayed as `BM25` in the UI
- **Dependencies:** Minimal runtime `requirements.txt` (`fastapi`, `uvicorn`, `numpy`); optional PDF rebuild packages live in `requirements-ingest.txt`
- **Health check:** `GET /healthz` (fast, zero external network calls)
- **Rate limiting:** `RATE_LIMIT_PER_MIN=12` per client IP (`429` + `Retry-After`)
- **Secrets:** `GROQ_API_KEY` is marked `sync: false` and stored **only** in Render Environment Variables (`.env` is gitignored)

### Local vs. Cloud Modes
| Setting | Local (Windows laptop) | Cloud (Render free tier) |
|---|---|---|
| `LLM_PROVIDER` | `groq` (toggle to `ollama` in UI) | `groq` |
| `OLLAMA_ENABLED` | `1` | `0` |
| `HYBRID_SEARCH` | `1` (BM25 + `nomic-embed-text`) | `0` (BM25 only) |
| `HOST` / `PORT` | `127.0.0.1:8000` | `0.0.0.0:$PORT` |

## Testing
Run offline retrieval, table formatting, Groq schema/error handling, and API integration tests:
```powershell
.\.venv\Scripts\python.exe -m pip install httpx2
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
Run live evaluation against Groq, Ollama, or both:
```powershell
.\.venv\Scripts\python.exe evaluate.py --provider groq
.\.venv\Scripts\python.exe evaluate.py --provider ollama
.\.venv\Scripts\python.exe evaluate.py --provider both
```
The evaluation script asks all ten organizer queries, an unseen attendance question, and three out-of-scope questions. It writes actual generated responses into `evaluation_results_<provider>.json` (and `evaluation_results.json`) with retrieval, generation, and total latency metrics. Check each answer for completeness manually. No prewritten answers are exposed to the model.

## Rebuild the index (only if needed)
The supplied corpus.json is already built. To repeat extraction, install Tesseract OCR, ensure its binary is in PATH (or set TESSERACT_CMD to its full path), and run:
```powershell
.\.venv\Scripts\python.exe ingest.py
.\.venv\Scripts\python.exe warmup.py
```
Only this rebuild requires Tesseract. The semantic cache is invalidated automatically when corpus/model changes. The source PDF hash is verified when the server starts.

## Configuration
| Environment variable | Default |
|---|---|
| LLM_PROVIDER | groq (`groq` or `ollama`) |
| GROQ_API_KEY | *(unset; required for Online Groq mode)* |
| GROQ_MODEL | openai/gpt-oss-20b |
| GROQ_REASONING_EFFORT | low |
| GROQ_MAX_TOKENS | 1024 |
| GROQ_TIMEOUT | 60 |
| OLLAMA_URL | http://127.0.0.1:11434 |
| OLLAMA_MODEL | qwen2.5:3b |
| OLLAMA_EMBED_MODEL | nomic-embed-text |
| OLLAMA_NUM_CTX | 3072 |
| OLLAMA_NUM_PREDICT | 480 |
| OLLAMA_KEEP_ALIVE | 30m |
| HYBRID_SEARCH | 1 (0 forces BM25) |
| RETRIEVE_LIMIT | 5 |
| MAX_CONTEXT_CHARS | 6000 |
| PORT | 8000 |

The server is bound to localhost for a safe live demo. Do not expose Ollama or this unauthenticated development server to the internet. The initial semantic indexing can take time; run warmup.py before judges arrive. PDF printed page numbers are one higher than the physical PDF viewer positions; the UI displays both.

## Files
- app.py — FastAPI backend and web host
- rag.py — retrieval, Ollama inference, prompt and citation validation
- ingest.py — text, table and OCR ingestion
- static/ — responsive portal
- data/ — only the provided PDF, its checked source corpus and verified table data
- tests/ — organizer query inputs and automated retrieval/API checks
- evaluate.py — actual-model evaluation script
- TECHNICAL_NOTE.md — one-page submission explanation

## Official setup references
- Ollama installer: https://ollama.com/download
- Chat model: https://ollama.com/library/qwen2.5:3b
- Embeddings: https://ollama.com/library/nomic-embed-text
- API: https://docs.ollama.com/api/chat and https://docs.ollama.com/api/embed

## Current validation status
The supplied PDF has been ingested. Keyword retrieval and API tests can run without model downloads. The LLM was not available in the build environment; actual generated responses and semantic embeddings must be evaluated once Ollama is installed on the demo computer. No model-accuracy or judge score is claimed.
