# Enterprise Document Intelligence System

**EDIS** is a FastAPI workspace for asking questions about documents, reviewing summaries, and comparing revisions. A document answer includes the source file, page number, and supporting excerpt so a reader can check the claim.

**[Architecture](#system-architecture) · [RAG pipeline](#agentic-rag-architecture) · [Benchmark](#rag-evaluation) · [Setup](#installation-and-setup) · [AWS deployment](#aws-deployment) · [Project structure](#project-structure) · [Testing](#testing-and-ci)**

## Key Features

### Document Chat

- Drag and drop one or more PDF, DOCX, or TXT files, or load the server dataset. Create named knowledge bases, switch between them, and remove individual files from the Document Library.
- Ask follow-up questions in a saved conversation or select **New Chat**. Spell checking and context-aware suggestions help with query entry.
- Read streamed answers and inspect cited evidence. When available, the page preview highlights the matching passage in the extracted text.
- Use general chat for everyday questions. When a document question lacks supporting evidence, EDIS explains that it cannot answer from the selected knowledge base.

### Analysis and Summary

Generate a title, summary, keywords, language metadata, and page count. Long analyses can run in the background. Save default instructions or supply a different focus for a single report. Review the result, approve it, or request a revision with feedback.

### Document Comparison

Compare two versions page by page for PDFs or by section for other documents. EDIS aligns content, identifies additions, removals, edits, and unchanged passages, and summarizes the differences. Reviewers can request a revised comparison without losing the earlier report.

### My Reports

Search, filter, and page through saved analysis and comparison reports. Reopen a report without another model call, inspect its source files, review status, and revision history, or export it as PDF or Word (`.docx`).

### Authentication

Users can register, sign in, show or hide passwords, and sign out. EDIS validates and hashes passwords, manages browser sessions, and scopes knowledge bases, conversations, and reports to the signed-in account.

## System Architecture

![EDIS feature flow from the browser through FastAPI to authentication, indexing, chat, analysis, and comparison](edis_probelem_statement_and_diagram/edis_feature_flow.png)

## Agentic RAG Architecture

EDIS builds two indexes when a user adds documents. At question time, LangGraph coordinates the search and can retry with the original wording if a rewritten follow-up finds no evidence.

```mermaid
flowchart TD
    subgraph Ingest["Document indexing"]
        Files["PDF, DOCX or TXT"] --> Split["Extract text and retain file and page metadata"]
        Split --> Embed["Local BGE embeddings via FastEmbed"]
        Embed --> Vector[("ChromaDB")]
        Split --> Terms[("SQLite FTS5")]
    end

    Ask["User question"] --> Route{"Needs document evidence?"}
    Route -->|No| General["General chat"]
    Route -->|Yes| Rewrite["Rewrite follow-ups using chat history"]
    Rewrite --> Query["Expand acronyms and terminology"]
    Query --> Dense["Vector search"]
    Query --> Keywords["BM25 search"]
    Vector --> Dense
    Terms --> Keywords
    Dense --> Fusion["Reciprocal rank fusion"]
    Keywords --> Fusion
    Fusion --> Rank["Rerank passages and filter weak matches"]
    Rank --> Evidence{"Evidence found?"}
    Evidence -->|Yes| Answer["Generate an answer from the selected passages"]
    Answer --> Cite["Stream the answer with file and page citations"]
    Evidence -->|No| Retry{"Was the question rewritten?"}
    Retry -->|Yes| Original["Use the original question once"]
    Original --> Query
    Retry -->|No| Abstain["Explain that the documents lack enough evidence"]

    classDef storage fill:#e1f5ef,stroke:#17745c,color:#104638
    classDef decision fill:#efedff,stroke:#6355a7,color:#352c66
    classDef result fill:#e6f2ff,stroke:#3269a1,color:#173e64
    class Vector,Terms storage
    class Route,Evidence,Retry decision
    class Cite,General,Abstain result
```

### How the pipeline works

1. **Index the files.** EDIS extracts text, splits it into passages with source metadata, and builds a ChromaDB vector index and a SQLite FTS5 keyword index. FastEmbed runs `BAAI/bge-base-en-v1.5` locally.
2. **Choose a route.** The chat workflow distinguishes general conversation from questions that need document evidence. LangGraph coordinates follow-up rewriting and retrieval.
3. **Search both indexes.** Local terminology and acronym expansion helps match phrases such as “multi-factor authentication” and “MFA.” Dense search finds related meanings while BM25 looks for matching terms.
4. **Select evidence.** Reciprocal rank fusion combines the two rankings. A local reranker and relevance filters select passages for the answer.
5. **Respond with sources.** The model uses the selected passages to answer. If no passage qualifies, EDIS returns a no-evidence response.

For example, the synthetic travel policy requires economy class for domestic flights. A user can ask *“Which cabin class is required for domestic flights?”* and check the cited page for the rule.

## RAG Evaluation

The development benchmark covers **20 synthetic cases** across travel, HR leave, and information security policies. It includes 15 questions with reference answers, 3 questions without supporting evidence, and 2 general chat cases. NVIDIA generated answers and Google Gemini judged the RAGAS metrics. Both runs used a retrieval limit of five.

| Metric | Baseline | Optimized | Cases scored, before → after | Target |
|---|---:|---:|---:|---:|
| Faithfulness | 100.00% | 100.00% | 11 → 13 | 70% |
| Answer relevancy | 70.73% | 83.28% | 20 → 20 | 70% |
| Answer correctness | 74.58% | 87.63% | 15 → 15 | 70% |
| Recall@5 | 73.33% | 86.67% | 15 → 15 | 70% |
| Citation page match | 73.33% | 86.67% | 15 → 15 | 100% |
| Routing accuracy | 90.00% | 100.00% | 20 → 20 | 100% |
| Unsupported question handling | 100.00% | 100.00% | 3 → 3 | 100% |

**What changed.** The optimized pipeline routed 20 of 20 questions correctly, up from 18. It matched the expected citation page on 13 of 15 applicable questions, up from 11. The changes included document-aware routing, local query expansion, and prompts that favor complete answers.

**How to interpret the scores.** All 20 cases completed. Five of seven metrics met their targets. Answer relevancy and citation page match fell below target, so the quality check returned `failed`. Relevancy includes greetings and responses to unsupported questions. Faithfulness covers only cases that received a score. This small dataset guided system tuning, so these results do not estimate performance on unseen enterprise documents.

## Installation and Setup

### Windows PowerShell

Use Git, Python 3.12, and credentials for the providers you choose. Run these commands from a new terminal. For an existing checkout, start in its root directory and skip the clone step.

```powershell
git clone https://github.com/faridkhan02/Enterprise-AI-Document-Intelligence-Agentic-RAG-Platform.git
Set-Location Enterprise-AI-Document-Intelligence-Agentic-RAG-Platform
python -m venv env
.\env\Scripts\Activate.ps1
python -m pip install uv
uv pip compile requirements.txt --no-emit-package orjson -o requirements.resolved.txt
uv pip install --no-deps -r requirements.resolved.txt
if (-not (Test-Path .env)) { Copy-Item env.example .env }
```

The dependency commands follow the Docker and CI installation method. The project uses a MeteorJSON compatibility package for the `orjson` import.

### macOS and Linux

With Git, uv, and Python 3.12 installed, run these commands from the repository root.

```bash
uv venv env --python 3.12 --seed
source env/bin/activate
uv pip compile requirements.txt --no-emit-package orjson -o requirements.resolved.txt
uv pip install --no-deps -r requirements.resolved.txt
test -f .env || cp env.example .env
```

### Configure providers

Edit the local `.env` file. This example uses Groq for analysis and comparison, NVIDIA for chat, and local embeddings.

```dotenv
LLM_PROVIDER=groq
CHAT_LLM_PROVIDER=nvidia
EMBEDDING_PROVIDER=fastembed
```

Set `GROQ_API_KEY` and `NVIDIA_API_KEY` for this configuration. The Gemini evaluation below also needs `GOOGLE_API_KEY`. Keep credentials out of Git and use one `NAME=value` entry per line. The first use of local embeddings may download model files.

### Start the workspace

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8080 --reload --reload-dir app
```

| Local page | Purpose |
|---|---|
| [Workspace](http://127.0.0.1:8080/workspace) | Sign in, select a knowledge base, and upload files |
| [Documentation](http://127.0.0.1:8080/docs) | Read the project guide |
| [API Reference](http://127.0.0.1:8080/api-reference) | Explore the interactive API |
| [Health check](http://127.0.0.1:8080/api/health) | Check whether the API responds |

To run the optional dataset downloader, open a second terminal in the project root, activate the environment, and run `python -m streamlit run data_downloading_script/streamlit_app.py`.

### Docker

Create the local `.env` first. These PowerShell commands expose the service on localhost, mount the document folder read-only, and preserve output in a named volume.

```powershell
New-Item -ItemType Directory -Force -Path .\documents | Out-Null
docker build -t edis-app:latest .
docker run --rm -p 127.0.0.1:8080:8080 --env-file .env -v edis-output:/app/output --mount "type=bind,source=$($PWD.Path)\documents,target=/app/documents,readonly" edis-app:latest
```

## AWS Deployment

EDIS ran as a single **Amazon ECS Fargate** task in Hyderabad (`ap-south-2`) for a three-day demo. The task passed its container health check on `GET /api/health`. The demo used a temporary public IP with inbound TCP port `8080` restricted to the tester’s IP address.

| Component | Demo configuration |
| --- | --- |
| Compute | Linux x86-64, 1 vCPU, 4 GiB RAM |
| Container registry | Amazon ECR repository `edis-app` |
| ECS | Cluster `edis-cluster`, service `edis-service`, task family `edis` |
| Model access | Groq for analysis and comparison, NVIDIA for chat, FastEmbed for local embeddings |
| Credentials | GitHub Actions uses OIDC. The ECS execution role reads API keys from AWS Secrets Manager. |
| Logs | CloudWatch log group `/ecs/edis-v1` |

### How releases work

1. On a push to `main` or a manual run on `main`, [CI](.github/workflows/ci.yml) runs tests, security checks and a Docker build.
2. After those checks pass, the [deployment workflow](.github/workflows/deploy.yml) publishes the image to ECR with the commit SHA and `latest` tags.
3. For an active service with a desired count above zero, the workflow updates the [task definition](deploy/task-definition.json) with the commit-specific image and monitors the rollout. If the service is missing or scaled to zero, the workflow publishes the image and skips the rollout.

The workflow reads `AWS_ROLE_ARN`, `ECR_REPOSITORY`, `ECS_CLUSTER` and `ECS_SERVICE` from GitHub repository variables. It checks the repository, AWS account and resource names before deployment. Adapt those checks and the task definition before deploying a fork.

### Verify and stop the demo

- **Check the service.** In ECS, look for one running, healthy task. From the allowed IP, open `http://<task-public-ip>:8080/api/health`. The IP can change when ECS replaces the task.
- **Test document chat.** Use a small sample PDF, enter a knowledge base name and select **Create**. Ask a question and check the cited page. The image excludes the local `documents/` folder, so **Load Dataset** needs files supplied separately.
- **Protect demo data.** Use disposable credentials and non-sensitive files over HTTP. This task has no persistent storage for SQLite or uploaded documents. Save any needed reports before replacing or stopping it.
- **End the demo.** After three days, update `edis-service` to **0 desired tasks** and verify that zero tasks are running. Shutdown is manual. ECR images, logs and secrets remain until cleaned up separately.

## Project Structure

Selected files and directories in the repository. The feature diagram lives alongside the other architecture assets.

```text
.
├── .github/workflows/ci.yml       Automated checks and Docker build
├── .github/workflows/deploy.yml   Publish to ECR and update ECS
├── deploy/task-definition.json    Fargate container settings
├── app/
│   ├── main.py                    FastAPI entry point and documentation
│   ├── api/                       Authentication and application routes
│   ├── ai_module/
│   │   ├── document_ingestion.py   Parsing, chunking, and embeddings
│   │   ├── document_chat.py        Chat routing and responses
│   │   ├── document_chat_graph.py  LangGraph workflow
│   │   ├── lexical_index.py        SQLite FTS5 keyword search
│   │   ├── retrieval.py            Hybrid search and reranking
│   │   ├── prompt_manager.py       Model instructions
│   │   ├── evals.py                Evaluation fixtures and checks
│   │   ├── ragas_benchmark_v1.json 20-case benchmark
│   │   └── ragas_evaluation.py     Scoring, reports, and checkpoints
│   ├── config/config.py           Environment settings
│   ├── services/                  Accounts, conversations, and workflows
│   ├── ui/                        Workspace, scripts, and styles
│   └── utils/                     Model clients, logging, and tracing
├── data_downloading_script/       Standalone Streamlit downloader
├── tests/                         Python and JavaScript tests
├── Dockerfile
├── env.example
├── requirements.txt
├── edis_probelem_statement_and_diagram/
│   └── edis_feature_flow.png       Architecture diagram
└── README.md                      Project documentation
```

## Testing and CI

The optimization pass recorded **183 Python tests and 7 JavaScript tests passing** locally. GitHub Actions checks Python errors, runs tests, audits dependencies with pip-audit, scans code with Bandit, and builds the Docker image. The CI workflow documents exceptions to the dependency audit.

```powershell
python -m pytest -q tests
node --test tests/js/chat-suggestions.test.js
python -m flake8 --select E9,F app data_downloading_script tests
```

### Reproduce the benchmark

Run the following in one PowerShell session. The dry run checks the selection without making live API calls. Each new session below creates a timestamped output path to keep previous results separate.

```powershell
$env:MODEL_TIMEOUT_SECONDS = "60"
$env:MODEL_MAX_RETRIES = "1"
$env:RAGAS_ENABLED = "true"
$env:RAGAS_JUDGE_PROVIDER = "google"
$env:RAGAS_MAX_CONCURRENCY = "1"
$env:RAGAS_REQUEST_DELAY_SECONDS = "8"
$env:RAGAS_MAX_RETRIES = "2"
$env:RAGAS_TIMEOUT_SECONDS = "60"
$env:RAGAS_EVALUATION_DEADLINE_SECONDS = "600"
$dataset = "app/ai_module/ragas_benchmark_v1.json"
$metrics = "faithfulness,answer_relevancy,answer_correctness,recall_at_5,citation_page_match,routing_accuracy,unsupported_handling_accuracy"
$output = "output/evaluations/run-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
python -m app.ai_module.ragas_evaluation --dry-run --dataset $dataset --metrics $metrics --limit 20 --top-k 5
```

The live run uses provider quota. Save the printed output path if you plan to resume later.

```powershell
Write-Output $output
python -m app.ai_module.ragas_evaluation --dataset $dataset --metrics $metrics --limit 20 --top-k 5 --output-dir $output
```

If the report shows `evaluation_incomplete: true`, reuse the same settings and output path. In a new terminal, restore the original value of `$output` before resuming.

```powershell
python -m app.ai_module.ragas_evaluation --dataset $dataset --metrics $metrics --limit 20 --top-k 5 --output-dir $output --resume --retry-failed-metrics
```

Review `evaluation_summary.json` for scores, sample counts, and thresholds. Use `evaluation_results.json` to investigate individual answers. Keep the hidden `.ragas_checkpoint.json` with the report until the run finishes.

## Caching and observability

The retrieval cache reuses matching passages for repeated searches within the same knowledge base. EDIS still generates a reply for the current conversation. Saved reports can be reopened without a new model request.

### Logs and privacy

EDIS uses structured logs with request IDs. LangSmith tracing is optional. Review your provider and tracing settings before uploading sensitive files. Local embeddings keep vector generation on the host, but hosted models may receive questions and document excerpts.

## Author

[Md Farid Khan](https://github.com/faridkhan02) · [LinkedIn](https://www.linkedin.com/in/md-farid-khan-bb662b2b4/)
