# Research Paper Explainer

A multi-agent AI app built with **OpenAI Agents SDK**, **LiteLLM**, **PyMuPDF**, and **Streamlit** that parses academic PDFs, extracts structured paper analysis, and routes requests to specialized agents for beginner explanations, technical deep dives, math & Mermaid diagrams, critical peer reviews, Q&A, and quizzes.

## Architecture

```mermaid
flowchart LR
    PDF["PDF File"] --> Parser["PDFParser (PyMuPDF)"]
    Parser --> Extractor["SectionExtractor"]
    Extractor --> Processed["processed_paper.json"]
    Processed --> Analyzer["Paper Analyzer Agent"]
    Analyzer --> Analysis["paper_analysis.json"]

    Analysis --> Context["AgentContext"]
    Context --> Orch["Orchestrator Agent (SQLiteSession)"]
    Orch --> Prof["Professor Agent"]
    Orch --> Res["Researcher Agent"]
    Orch --> Math["Math Diagram Agent"]
    Orch --> Crit["Critical Reviewer Agent"]
    Orch --> Doubt["Doubt Solver Agent"]
    Orch --> Quiz["Quiz Agent (PaperQuiz JSON)"]
```

## Features

- **PDF Ingestion (`ingestion/`)**: PyMuPDF parser with file/encryption/empty-page validation, accurate `page_count`, metadata cleanup, preamble preservation, and regex-based section extraction.
- **8 Specialized Agents (`app/agents/`)**: Dynamic per-run context injection (`RunContextWrapper[AgentContext]`), structured Pydantic outputs (`PaperAnalysis`, `PaperQuiz`), and `SQLiteSession` memory for multi-turn chat.
- **Guardrails (`app/guardrails/`)**: Deterministic input guardrail (blocks blank, oversized `> 8000` chars, and prompt-injection/secret-exfiltration inputs) and output guardrail (blocks blank outputs and leaked API keys) attached to every agent.
- **Context Tools (`app/tools/`)**: Function tools (`get_paper_metadata`, `get_analysis_field`, `search_paper_content`) wired into `Doubt Solver`, `Researcher`, `Critical Reviewer`, and `Math Diagram` agents.
- **Per-Session Storage (`app/services/`)**: `PaperStorageService` manages uploaded PDFs, processed JSON, and analysis JSON with path-traversal protection. Each browser session gets its own folder under `storage/sessions/<session>/`, so a page refresh starts clean and visitors never share papers or chats. Folders idle for 24 hours are deleted automatically, and the **Clear papers and chats** button removes the current session's data at once.
- **Model Selector & Keys (`app/config/`)**: Pick a Gemini or Groq model in the sidebar and type that provider's API key. Keys stay in memory for the browser session only, are never written to disk or logs, and are blocked from appearing in agent output. The **Check key and model** button sends one tiny request to confirm the key, the model name, and the rate limit.
- **Rate Limits**: Rate-limit errors show a clear message instead of a raw error. For Groq models, the sidebar shows the free-tier limit from the provider's docs.
- **Retry & Logging (`app/config/`)**: Centralized `LitellmModel` factory (`get_default_model()`) that resolves the chosen model and key per request, exponential backoff retry settings (`408/429/5xx`, network/provider errors), root-anchored paths, and UTF-8 logging.
- **Standalone Streamlit UI (`frontend/streamlit_app.py`)**: Ready for Streamlit Community Cloud with 8 tabs (**Overview**, **Professor**, **Researcher**, **Math & Diagram**, **Critical Review**, **Quiz**, **Doubt Solver**, **Chat**).

## Agents

| Agent | Module | Role | Tools | Output |
| :--- | :--- | :--- | :--- | :--- |
| **Paper Analyzer** | `app/agents/paper_analyzer.py` | Extracts structured summary from raw sections | — | `PaperAnalysis` (JSON) |
| **Research Paper Orchestrator** | `app/agents/orchestrator.py` | Routes requests to specialists via handoffs | — | Specialist response |
| **Professor Agent** | `app/agents/professor.py` | Beginner-friendly explanations with analogies | — | Text / Markdown |
| **Researcher Agent** | `app/agents/researcher.py` | Deep technical explanation | Paper tools | Text / Markdown |
| **Math Diagram Agent** | `app/agents/math_diagram.py` | Equations, derivations, and Mermaid diagrams | Paper tools | Markdown |
| **Critical Reviewer Agent** | `app/agents/critical_reviewer.py` | 10-point objective peer review | Paper tools | Markdown |
| **Doubt Solver Agent** | `app/agents/doubt_solver.py` | Answers questions grounded in the paper | Paper tools | Text / Markdown |
| **Quiz Agent** | `app/agents/quiz_agent.py` | Generates MCQs with validated answer keys | — | `PaperQuiz` (JSON) |

## Sample Results (`Attention Is All You Need`)

Tested on `storage/NIPS-2017-attention-is-all-you-need-Paper.pdf`:

### Ingestion Output
| Metric | Value |
| :--- | :--- |
| **Paper ID** | `nips-2017-attention-is-all-you-need-paper` |
| **Title** | Attention is All you Need |
| **Pages** | `11` (`metadata.page_count: 11`) |
| **Total Characters** | `32,698` |
| **Extracted Sections (10)** | `Preamble`, `Abstract`, `Introduction`, `Background`, `Model Architecture`, `Training`, `Results`, `Conclusion`, `Acknowledgements`, `References` |

### Generated Artifacts

| Stage / Agent | Output File | Size |
| :--- | :--- | :--- |
| Ingestion (CLI) | [`storage/processed_paper.json`](storage/processed_paper.json) | 35.7 KB |
| Paper Analyzer (CLI) | [`storage/paper_analysis.json`](storage/paper_analysis.json) | 2.8 KB |

> The Streamlit app does not keep these files in the repo. Papers you upload are saved per browser session under `storage/sessions/` (gitignored) and are not listed for a new visitor.
| Professor Explanation | [`storage/paper_explanation.txt`](storage/paper_explanation.txt) | 4.3 KB |
| Researcher Explanation | [`storage/researcher_explanation.txt`](storage/researcher_explanation.txt) | 4.7 KB |
| Math & Mermaid Diagram | [`storage/math_diagram_explanation.md`](storage/math_diagram_explanation.md) | 4.5 KB |
| Critical Review | [`storage/critical_review.md`](storage/critical_review.md) | 5.2 KB |

### Sample `PaperAnalysis` Highlights
- **Problem Statement**: Dominant sequence transduction models rely on complex recurrent or convolutional neural networks, which suffer from an inherently sequential nature that precludes parallelization within training examples, becoming a bottleneck as sequence lengths increase.
- **Proposed Methodology**: The Transformer — stacked self-attention and point-wise, fully connected layers for both encoder and decoder, using multi-head attention and positional encodings.
- **Key Findings**:
  - **28.4 BLEU** on WMT 2014 English-to-German (outperforming previous ensembles by over 2 BLEU).
  - **41.0 BLEU** on WMT 2014 English-to-French (new single-model state-of-the-art).
  - Big model trained in **3.5 days on 8 GPUs**.
- **Limitations**: Reduced effective resolution from averaging attention-weighted positions (mitigated by multi-head attention), scaling dependency for stable softmax gradients, and $O(n^2)$ memory growth for very long sequences.

### Sample Outputs Preview

<details>
<summary><b>Professor Agent (Beginner Explanation)</b></summary>

> *"Think of the Transformer like moving from a **single-lane road** (old models) to a **massive superhighway** (Transformers). On the single-lane road, cars (data) have to go one by one. On the superhighway, hundreds of cars can travel side-by-side at the same time."*

Full output: [`storage/paper_explanation.txt`](storage/paper_explanation.txt)

</details>

<details>
<summary><b>Researcher Agent (Technical Explanation)</b></summary>

Covers sequential dependency bottlenecks, scaled dot-product attention, multi-head projections, positional encodings, $O(n^2 \cdot d)$ complexity, Adam warmup schedule, label smoothing ($\epsilon_{ls} = 0.1$), WMT 2014 benchmarks, and BLEU comparisons.

Full output: [`storage/researcher_explanation.txt`](storage/researcher_explanation.txt)

</details>

<details>
<summary><b>Math Diagram Agent (Mermaid Architecture Diagram)</b></summary>

```mermaid
graph TD
    subgraph Encoder
    A[Input Embeddings] --> B[Positional Encoding]
    B --> C[Multi-Head Attention]
    C --> D[Add & Norm]
    D --> E[Feed Forward]
    E --> F[Add & Norm]
    end

    subgraph Decoder
    G[Output Embeddings] --> H[Positional Encoding]
    H --> I[Masked Multi-Head Attention]
    I --> J[Add & Norm]
    J --> K[Encoder-Decoder Attention]
    K --> L[Add & Norm]
    L --> M[Feed Forward]
    M --> N[Add & Norm]
    end

    F --> K
    N --> O[Linear & Softmax]
```

Full output: [`storage/math_diagram_explanation.md`](storage/math_diagram_explanation.md)

</details>

<details>
<summary><b>Critical Reviewer Agent (Peer Review)</b></summary>

Evaluates 10 dimensions: research novelty, methodology strengths/weaknesses ($O(n^2)$ complexity, static positional encodings), experimental quality, dataset suitability, BLEU/FLOPs metrics, comparisons, reproducibility, author-stated vs. reviewer-observed limitations, and future directions.

Full output: [`storage/critical_review.md`](storage/critical_review.md)

</details>

## Project Structure

```text
research_paper_explainer/
├── .streamlit/
│   └── secrets.toml.example # Streamlit Cloud secrets template
├── app/
│   ├── agents/              # Specialist agents, orchestrator, and context helpers
│   ├── config/              # Settings, shared model factory, retry & logging config
│   ├── guardrails/          # Input/output safety & secret-leak guardrails
│   ├── schemas/             # Pydantic models (AgentContext, PaperAnalysis, PaperQuiz)
│   ├── services/            # Per-paper filesystem storage service
│   ├── tools/               # Function tools for metadata, analysis fields, and search
│   └── workflows/           # Async runnable workflows for every agent
├── frontend/
│   └── streamlit_app.py     # Standalone multi-tab Streamlit UI
├── ingestion/
│   ├── pdf_parser.py        # PyMuPDF text & metadata extraction
│   ├── section_extractor.py # Regex-based section splitter with preamble support
│   └── paper_processor.py   # End-to-end PDF -> processed_paper.json pipeline
├── storage/                 # Sample PDF, CLI artifacts, per-session folders (gitignored), logs
├── tests/
│   ├── test_pdf_parser.py   # Parser, section, processor, schema, agent, and storage tests
│   └── test_request_key.py  # Per-request model/key routing, leak guardrail, model check
├── .env                     # Local environment variables (gitignored)
├── .dockerignore            # Keeps secrets and runtime data out of the Docker image
├── .gitignore
├── Dockerfile               # Container image for the Streamlit app (Python 3.13)
├── docker-compose.yml       # Runs the image locally on port 8501
├── requirements.txt
└── README.md
```

## Setup

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

You can give the Gemini API key in the app's sidebar at runtime, so no config file is needed. If you prefer a server-side default, create a `.env` file in the project root:

```env
# Optional: fallback key used when no key is entered in the sidebar
GEMINI_API_KEY=your_gemini_api_key_here

# Optional
GROQ_API_KEY=your_groq_api_key_here
GEMINI_MODEL=gemini/gemini-3.1-flash-lite
```

**How the key is used:** paste your key into the **Gemini API key** or **Groq API key** field in the sidebar. The key for the model you select is used. Keys are kept in memory for your browser session only and are never written to disk or logs. A key entered in the sidebar takes priority over the server's secret for that provider. Uploading and viewing PDFs works without a key; the agent buttons unlock once the selected model's key is available.

**Choosing a model:** pick one from the sidebar **Model** selector. Gemini and Groq models are listed in `app/config/model_options.py`, so add or remove entries there.

Verify configuration loads cleanly (secrets stay masked):

```bash
python -m app.config.settings
```

## Run Locally

```bash
streamlit run frontend/streamlit_app.py
```

Open `http://localhost:8501`, paste a Gemini or Groq API key in the sidebar, pick a model, click **Check key and model**, upload a PDF (e.g., `storage/NIPS-2017-attention-is-all-you-need-Paper.pdf`), click **Analyze Paper**, and explore each tab. Use **Clear papers and chats** to remove your uploads and chat history.

### Run with Docker

Requires Docker with Compose v2.24 or newer.

```bash
docker compose up --build
```

Open `http://localhost:8501`. The image uses Python 3.13 and installs `requirements.txt`. Secrets are not copied into the image: keys come from `.env` (read at run time, optional) or from the sidebar. Logs are written to `storage/logs` on your machine. Uploaded papers and chats live inside the container and are removed when it is removed.

To stop the app: `docker compose down`.

### Optional CLI workflows

```bash
python -m ingestion.paper_processor
python -m app.workflows.paper_analysis
python -m app.workflows.professor_explanation
python -m app.workflows.researcher_explanation
python -m app.workflows.math_diagram
python -m app.workflows.critical_review
python -m app.workflows.quiz_workflow
python -m app.workflows.doubt_solver
python -m app.workflows.orchestrator_workflow
```

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (`.env` and `.streamlit/secrets.toml` are gitignored).
2. Open [share.streamlit.io](https://share.streamlit.io) → **Create app**.
3. Set:
   - **Repository**: your GitHub repo
   - **Branch**: `main`
   - **Main file path**: `frontend/streamlit_app.py`
4. Optional, under **Advanced settings → Secrets**, paste a fallback key:
   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"
   ```
   You can skip this step. Each visitor can then paste their own key in the sidebar.
5. Click **Deploy**.

> Community Cloud installs `requirements.txt` and ignores `Dockerfile` and `docker-compose.yml`, so the Docker files do not affect the hosted app.

> Choosing between the two: if you set `GEMINI_API_KEY` in Secrets, everyone who opens the app uses your key unless they enter their own. If you leave it unset, every visitor must bring their own key, so you don't pay for others' usage.

> Note: Streamlit Community Cloud uses ephemeral local storage, so uploaded PDFs and per-session chat history reset when the app restarts.

## Test Results

```bash
python -m pytest -v
```

Latest verified run: **20 passed** covering:
- Per-request model and key routing, the leak guardrail, and the key/model check (`test_request_key.py`)
- `PDFParser` text, metadata, `page_count`, and invalid-file handling
- `SectionExtractor` preamble preservation and title casing
- `PaperProcessor` on `NIPS-2017-attention-is-all-you-need-Paper.pdf`
- `PaperQuiz` schema validation
- Dynamic context injection across all 8 agents
- Input/output guardrails and agent wiring
- Context tools (`get_paper_metadata`, `get_analysis_field`, `search_paper_content`)
- `PaperStorageService` ID sanitization and path-traversal protection
