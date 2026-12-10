# CourseMind AI — AI Services

CourseMind AI AI Services is the Python-based AI and processing component of the CourseMind AI platform. It is implemented with **FastAPI** and is designed to be called by the main Node.js/Express backend through internal API routes.

The service provides course-aware AI chat using retrieval-augmented generation (RAG), document chunk embedding, syllabus and past-paper extraction, practice-question generation and evaluation, study-plan and topic-agent operations, analytics, and machine-learning functionality.

This document describes the implementation found in the uploaded `CourseMind_AI_AI_Services` repository. It distinguishes the behavior visible in this Python codebase from dependencies that must be configured in Supabase, Google Gemini, or the separate Node.js backend.

---

## Table of Contents

1. [Role in CourseMind AI](#1-role-in-coursemind-ai)
2. [Technology Stack](#2-technology-stack)
3. [Architecture Overview](#3-architecture-overview)
4. [Project Structure](#4-project-structure)
5. [Application Initialization](#5-application-initialization)
6. [Internal API Security](#6-internal-api-security)
7. [API Reference](#7-api-reference)
8. [Document Processing Pipeline](#8-document-processing-pipeline)
9. [Chunking and Embedding Generation](#9-chunking-and-embedding-generation)
10. [RAG and AI Chat](#10-rag-and-ai-chat)
11. [Other AI Capabilities](#11-other-ai-capabilities)
12. [Machine-Learning Modules](#12-machine-learning-modules)
13. [Supabase Integration](#13-supabase-integration)
14. [Background Worker](#14-background-worker)
15. [Configuration and Environment Variables](#15-configuration-and-environment-variables)
16. [Prerequisites](#16-prerequisites)
17. [Windows Installation and Setup](#17-windows-installation-and-setup)
18. [Running the API and Worker](#18-running-the-api-and-worker)
19. [Testing](#19-testing)
20. [Environment Pre-flight Check](#20-environment-pre-flight-check)
21. [Troubleshooting](#21-troubleshooting)
22. [Important Implementation Notes](#22-important-implementation-notes)

---

## 1. Role in CourseMind AI

The AI Services component contains the Python implementation for AI-assisted learning operations. It is not the main public API of the platform.

Its responsibilities include:

- Creating document and query embeddings with Google Gemini.
- Retrieving relevant course-document chunks from Supabase.
- Generating course-material-grounded chat responses.
- Extracting syllabus topics from processed syllabus documents.
- Extracting questions from processed past-paper documents.
- Generating practice questions in supported formats.
- Supporting practice sessions and answer evaluation.
- Supporting topic-branch practice and quiz-duel operations.
- Providing topic analytics, evidence, coverage, priorities, and knowledge-map data.
- Running topic-classification, difficulty, performance, and learning-pattern ML workflows.
- Generating agent/dashboard and study-plan data.
- Processing queued document jobs through a separate background worker.

The Node.js backend is the service expected to call these internal APIs. The browser frontend should not call this service directly or receive its internal secret.

## 2. Technology Stack

The following technologies are declared in the repository's `requirements.txt` or imported by the application.

| Technology / library | Purpose in this service |
|---|---|
| Python | Main implementation language |
| FastAPI | Defines HTTP API routes and request handling |
| Uvicorn | ASGI server used to run FastAPI |
| Pydantic | Request models, type validation, and settings validation |
| pydantic-settings | Loads application settings from environment variables and `.env` |
| Supabase Python client | Accesses Supabase database and Storage |
| Google Gen AI SDK (`google-genai`) | Calls Gemini embedding and text-generation models |
| PyMuPDF (`pymupdf`) | Extracts text from PDF pages |
| scikit-learn | ML estimators, feature processing, model selection, and evaluation |
| NumPy | Numerical data operations used by ML components |
| joblib | Model persistence/loading support |
| httpx | HTTP client and worker network exception handling; also used by tests |
| pytest | Automated test runner |
| pytest-cov | Test coverage support from `requirements-dev.txt` |

### Dependency files

- `requirements.txt`: application and test dependencies.
- `requirements-dev.txt`: includes `requirements.txt` and adds `pytest-cov`.

Install the development requirements when you want to run the test suite with coverage support.

## 3. Architecture Overview

The service uses a layered structure:

```mermaid
flowchart TD
    Backend[Node.js / Express Backend]
    API[FastAPI Routes]
    Security[Internal Key Dependency]
    Services[Application Services]
    AI[Gemini AI Modules]
    ML[Machine Learning Modules]
    Repositories[Repository Layer]
    DB[Supabase Database and Storage]
    Worker[Background Worker]
    Jobs[Processing Jobs]

    Backend --> API
    API --> Security
    Security --> Services
    Services --> AI
    Services --> ML
    Services --> Repositories
    Repositories --> DB
    Worker --> Jobs
    Worker --> Services
    Jobs --> DB
```

### Main layers

| Layer | Directory | Responsibility |
|---|---|---|
| API | `app/api/` | HTTP routes, request models, validation, and HTTP error mapping |
| Core | `app/core/` | Settings, internal-key validation, and application errors |
| Services | `app/services/` | Business workflows for RAG, processing, practice, analytics, and ML |
| AI | `app/ai/` | Gemini calls and AI-based extraction/generation |
| Repositories | `app/repositories/` | Supabase table, RPC, and Storage operations |
| Database client | `app/db/` | Cached Supabase client and result helpers |
| ML | `app/ml/` | Model algorithms, estimators, registry, and prediction logic |
| Search | `app/search/` | Search and ranking algorithms |
| Agents | `app/agents/` | Agent-related implementation |
| Worker | `app/worker.py` | Polls and processes queued background jobs |

### High-level request flow

For a synchronous AI operation:

1. The Node.js backend sends a request to a FastAPI route.
2. The route checks the internal API key.
3. The route validates path parameters and the request body.
4. The route calls the relevant service function.
5. The service coordinates AI modules, ML code, and repositories as needed.
6. Repositories read from or write to Supabase.
7. The route returns the result to the Node.js backend.

Document processing is different: the worker polls the processing-job queue and handles jobs outside the HTTP request lifecycle.

## 4. Project Structure

The repository has the following main structure:

```text
CourseMind_AI_AI_Services/
│
├── app/
│   ├── agents/
│   │   └── stage6_agents.py
│   │
│   ├── ai/
│   │   ├── gemini.py
│   │   ├── past_paper_extractor.py
│   │   ├── question_formats_generator.py
│   │   ├── question_generator.py
│   │   └── syllabus_extractor.py
│   │
│   ├── api/
│   │   ├── agents.py
│   │   ├── analytics.py
│   │   ├── chat.py
│   │   ├── health.py
│   │   ├── ml.py
│   │   ├── practice.py
│   │   ├── practice_branch.py
│   │   ├── practice_formats.py
│   │   ├── quiz_duel.py
│   │   └── stats.py
│   │
│   ├── core/
│   │   ├── config.py
│   │   ├── errors.py
│   │   └── security.py
│   │
│   ├── db/
│   │   ├── client.py
│   │   └── helpers.py
│   │
│   ├── ml/
│   │   ├── difficulty.py
│   │   ├── estimators.py
│   │   ├── pattern_analysis.py
│   │   ├── performance.py
│   │   ├── registry.py
│   │   └── topic_classifier.py
│   │
│   ├── repositories/
│   │   ├── chat_repository.py
│   │   ├── chunk_repository.py
│   │   ├── document_repository.py
│   │   ├── embedding_repository.py
│   │   ├── health_repository.py
│   │   ├── job_repository.py
│   │   ├── ml_repository.py
│   │   ├── notification_repository.py
│   │   ├── past_paper_repository.py
│   │   ├── practice_repository.py
│   │   ├── question_repository.py
│   │   ├── rag_repository.py
│   │   ├── stage6_repository.py
│   │   ├── storage_repository.py
│   │   ├── syllabus_topic_repository.py
│   │   └── topic_stats_repository.py
│   │
│   ├── schemas/
│   ├── search/
│   │   └── algorithms.py
│   │
│   ├── services/
│   │   ├── analytics_service.py
│   │   ├── chunking.py
│   │   ├── difficulty_service.py
│   │   ├── insights_service.py
│   │   ├── ml_service.py
│   │   ├── past_paper_practice_service.py
│   │   ├── pattern_analysis_service.py
│   │   ├── pdf_service.py
│   │   ├── performance_service.py
│   │   ├── practice_branch_service.py
│   │   ├── practice_formats_service.py
│   │   ├── practice_service.py
│   │   ├── processing_service.py
│   │   ├── quiz_duel_service.py
│   │   ├── rag_service.py
│   │   ├── stage6_service.py
│   │   └── stats_service.py
│   │
│   ├── main.py
│   └── worker.py
│
├── scripts/
│   ├── check_env.py
│   ├── ml_demo.py
│   ├── ml_difficulty_demo.py
│   └── ml_performance_demo.py
│
├── tests/
│   ├── conftest.py
│   ├── fakes.py
│   ├── *_corpus.py
│   └── test_*.py
│
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
├── requirements-dev.txt
└── Run Commads
```

### Important files

| File | Responsibility |
|---|---|
| `app/main.py` | Creates the FastAPI application and registers routers |
| `app/core/config.py` | Defines and loads application settings |
| `app/core/security.py` | Validates the `X-Internal-Key` header |
| `app/core/errors.py` | Defines `PermanentJobError` for non-retryable processing failures |
| `app/db/client.py` | Creates and caches the Supabase client |
| `app/ai/gemini.py` | Gemini client, embedding functions, and answer generation |
| `app/services/rag_service.py` | Retrieval-augmented chat workflow |
| `app/services/processing_service.py` | Document and extraction job processing |
| `app/services/chunking.py` | Text normalization and page-preserving chunk creation |
| `app/services/pdf_service.py` | PDF page text extraction |
| `app/worker.py` | Background job polling and execution |
| `scripts/check_env.py` | Checks environment values and external integrations |
| `pytest.ini` | Pytest discovery and configuration |

## 5. Application Initialization

The FastAPI application is created in `app/main.py`:

```python
from fastapi import FastAPI

app = FastAPI(title="CourseMind AI Service")
```

The application registers routers for:

- Health checks
- Topic statistics
- Chat
- Practice
- Practice formats
- Agents and study-plan operations
- Quiz duel
- Topic-branch practice
- Analytics and insights
- Machine learning

The application is run with the import path:

```text
app.main:app
```

This means:

- `app.main` identifies the Python module.
- `app` after the colon identifies the FastAPI application object.

The API does not define a custom global URL prefix in `main.py`. Individual routers define their own prefixes, primarily `/internal`.

## 6. Internal API Security

Most routes are internal routes intended for communication between the Node.js backend and Python AI Services.

### Header

Protected routes require:

```http
X-Internal-Key: <shared-secret>
```

### How validation works

`app/core/security.py` defines `require_internal_key`.

1. The dependency reads the `X-Internal-Key` header.
2. It compares the supplied value with `AI_INTERNAL_KEY` from application settings.
3. It uses `hmac.compare_digest` for comparison.
4. If the configured key is empty or the supplied key does not match, the request receives HTTP `401 Unauthorized`.

The same secret must be configured in the Node.js backend and this Python service.

### Public health route

`GET /health` is registered on the public health router and does not use the internal-key dependency.

The following health routes are internal and protected:

- `GET /internal/db-check`
- `GET /internal/health/full`

All other registered application routers include `require_internal_key` as a router-level dependency.

**Security warning:** `SUPABASE_SERVICE_ROLE_KEY` bypasses Supabase Row Level Security. It must remain on the server. Repository operations should continue to scope queries by user and course identifiers as implemented. Never expose this key or `AI_INTERNAL_KEY` to the frontend.

## 7. API Reference

All paths below are registered by `app/main.py` and the individual router files. Except for `GET /health`, the endpoints require the `X-Internal-Key` header.

The API uses UUID path parameters and Pydantic request models where defined. `user_id` is supplied in request bodies for many POST/PATCH operations and as a query parameter for several GET operations.

### 7.1 Health

| Method | Endpoint | Authentication | Purpose |
|---|---|---|---|
| GET | `/health` | Public | Basic service health response |
| GET | `/internal/db-check` | Internal key | Checks database connectivity |
| GET | `/internal/health/full` | Internal key | Runs the fuller health check |

### 7.2 Chat and RAG

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/internal/courses/{course_id}/chat` | Ask a course-material-grounded question |
| GET | `/internal/courses/{course_id}/chat/sessions` | List chat sessions for a user and course |
| GET | `/internal/courses/{course_id}/chat/sessions/{session_id}` | Retrieve a chat session |

The chat POST body is defined by `ChatRequest`:

| Field | Type | Rule / default |
|---|---|---|
| `user_id` | UUID | Required |
| `question` | string | 3–4000 characters |
| `session_id` | UUID or null | Optional |
| `depth` | string | `short`, `detailed`, or `step_by_step`; default `detailed` |
| `simplify` | boolean | Default `false` |
| `include_examples` | boolean | Default `false` |

The sessions list accepts `user_id` and `limit` as query parameters. `limit` defaults to 30 and must be between 1 and 100.

### 7.3 Agent and study-plan operations

Base prefix: `/internal/courses/{course_id}/agents`

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/dashboard` | Get agent dashboard data |
| POST | `/course-dashboard` | Get course dashboard data |
| POST | `/prerequisites/{topic_id}` | Return prerequisite path for a topic |
| POST | `/syllabus/{topic_id}/subtree` | Return a syllabus topic subtree |
| POST | `/study-plan/generate` | Generate a study plan |
| POST | `/study-plan/current` | Get the current study plan |
| POST | `/study-plan/complete` | Mark a study-plan item complete |
| PATCH | `/study-plan/items/{item_id}` | Update a study-plan item |

These routes use request models containing `user_id`; completion also requires `item_id`. Updating a plan item accepts `status` and optional `planned_date`.

### 7.4 Analytics and insights

Base prefix: `/internal`

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/courses/{course_id}/topics/{topic_id}/evidence` | Retrieve topic evidence |
| GET | `/courses/{course_id}/priority` | Retrieve topic priorities |
| GET | `/courses/{course_id}/priority/weights` | Read priority weights |
| PUT | `/courses/{course_id}/priority/weights` | Update priority weights |
| GET | `/courses/{course_id}/topics/{topic_id}/material/suggestions` | Suggest relevant document chunks for a topic |
| POST | `/courses/{course_id}/topics/{topic_id}/material` | Create a topic-to-material link |
| GET | `/courses/{course_id}/coverage` | Retrieve topic coverage |
| GET | `/courses/{course_id}/gaps` | Detect course learning gaps |
| GET | `/courses/{course_id}/paper-insights` | Retrieve past-paper insights |
| GET | `/courses/{course_id}/knowledge-map` | Retrieve syllabus-to-exam knowledge map |
| GET | `/courses/{course_id}/knowledge-map/topics/{topic_id}` | Retrieve knowledge details for one topic |

The analytics GET operations generally accept `user_id` as a query parameter.

`GET .../material/suggestions` accepts `limit` (default 10; range 1–50).

`GET .../knowledge-map/topics/{topic_id}` accepts `limit` (default 20; range 1–100).

The priority-weight update body contains:

```json
{
  "frequency": 0.4,
  "marks": 0.25,
  "syllabus_weight": 0.2,
  "mastery": 0.15
}
```

Each value is validated between 0 and 1. The material-link body contains `chunk_id`, `method` (`manual` or `ai`, default `manual`), and optional `similarity` between 0 and 1.

### 7.5 Practice

Base prefix: `/internal`

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/courses/{course_id}/practice/generate` | Generate practice questions |
| POST | `/courses/{course_id}/practice/questions` | List practice questions |
| POST | `/courses/{course_id}/practice/sessions` | Start a practice session |
| POST | `/courses/{course_id}/practice/sessions/{session_id}/attempts` | Submit a practice attempt |
| POST | `/courses/{course_id}/practice/past-paper/questions` | List reviewed past-paper questions |
| POST | `/courses/{course_id}/practice/past-paper/sessions` | Start past-paper practice |
| POST | `/courses/{course_id}/practice/sessions/{session_id}/past-paper-attempts` | Submit a written past-paper answer |
| POST | `/courses/{course_id}/practice/sessions/{session_id}/report` | Retrieve a practice-session report |

These operations use Pydantic request models defined in `app/api/practice.py`. Their request fields differ by operation. Refer to those models when constructing backend requests; do not assume every practice endpoint has the same body.

### 7.6 Practice formats

Base prefix: `/internal`

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/courses/{course_id}/practice/formats/generate` | Generate questions in a selected format |
| POST | `/courses/{course_id}/practice/formats/sessions` | Start a format-specific practice session |
| POST | `/courses/{course_id}/practice/formats/sessions/{session_id}/attempts` | Submit an answer |

Generation supports `mcq`, `true_false`, `short_answer`, and `long_answer`. `number_of_questions` defaults to 5 and must be between 1 and 20. Difficulty is `easy`, `medium`, or `hard`, defaulting to `medium`.

The start-session request requires 1–50 question IDs. Answer submission supports an optional selected option ID, optional response text (up to 20,000 characters), and optional response time.

### 7.7 Topic-branch practice

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/internal/courses/{course_id}/practice/topics/{topic_id}/branch-session` | Start practice across a topic branch |

The request body contains `user_id`, `max_questions_per_topic` (default 5, range 1–20), and `max_total_questions` (default 50, range 1–50).

### 7.8 Quiz duel

Base prefix: `/internal/courses/{course_id}/quiz-duel`

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/start` | Start a quiz-duel game |
| POST | `/{game_id}/answer` | Submit an answer for a game position |

Starting a game requires `user_id` and `topic_id`. Answer submission requires `user_id`, `question_id`, `selected_option_id`, and `position` (0–8).

### 7.9 Machine learning

Base prefix: `/internal` unless the path itself starts with `/ml`.

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/courses/{course_id}/ml/topic-classifier/train` | Train the course topic classifier |
| GET | `/courses/{course_id}/ml/status` | Read topic-classifier status |
| POST | `/courses/{course_id}/ml/classify-questions` | Classify course questions |
| POST | `/courses/{course_id}/ml/difficulty/train` | Train the difficulty model |
| GET | `/courses/{course_id}/ml/difficulty/status` | Read difficulty-model status |
| POST | `/courses/{course_id}/ml/difficulty/predict` | Predict question difficulty |
| POST | `/ml/performance/train` | Train the performance model |
| GET | `/ml/performance/status` | Read performance-model status |
| GET | `/courses/{course_id}/ml/readiness` | Read performance readiness |
| GET | `/courses/{course_id}/ml/performance/readiness` | Read performance readiness (alternate registered route) |
| POST | `/ml/patterns/train` | Train learning-pattern model |
| GET | `/ml/patterns/status` | Read learning-pattern model status |
| GET | `/courses/{course_id}/ml/learning-patterns` | Retrieve learning-pattern results |

Training and prediction request bodies are defined by Pydantic models in `app/api/ml.py`. Several status and readiness endpoints accept `user_id` as a query parameter. Consult the request model definitions for exact fields before calling these routes.

### 7.10 Topic statistics

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/internal/courses/{course_id}/topic-stats` | Retrieve course topic statistics |

This endpoint accepts `user_id` as a query parameter.

### API behavior and errors

The routes map known validation/business errors to HTTP errors in their handlers. Common statuses used by the implementation include:

- `200`: successful GET or operation response.
- `400`: invalid input or operation rejected by service logic.
- `401`: missing or incorrect internal key.
- `404`: requested chat session, topic, or resource not found in handlers that explicitly map this condition.
- `409`: idempotency conflict in format-question generation.
- `502`: Gemini returned an unusable response in format generation.
- `500`: unexpected processing or service failure.

FastAPI can also return its standard request-validation response when a path, query, or body value does not satisfy the declared type or Pydantic constraints.

### Interactive API documentation

When the server is running locally, FastAPI exposes Swagger UI at:

```text
http://localhost:8000/docs
```

OpenAPI JSON is normally available at:

```text
http://localhost:8000/openapi.json
```

Use Swagger to inspect the exact request schema generated from the current source code. Protected routes require the internal header; the OpenAPI page being accessible does not make those operations public.

## 8. Document Processing Pipeline

Document processing is implemented as background work. The Python API process and the worker process have separate responsibilities.

### Processing lifecycle

```mermaid
flowchart TD
    Upload[Document uploaded through application]
    Queue[Processing job stored in Supabase]
    Worker[Python background worker claims job]
    Fetch[Read document metadata]
    Download[Download PDF from Supabase Storage]
    Extract[Extract text from PDF pages]
    Filter[Discard pages below minimum text length]
    Chunk[Split text into page-preserving chunks]
    Embed[Generate Gemini embeddings]
    Save[Insert chunks and vectors into document_chunks]
    Ready[Mark document ready]
    ExtractType{Document type?}
    Syllabus[Enqueue syllabus topic extraction]
    PastPaper[Enqueue past-paper question extraction]
    Done[Complete job]

    Upload --> Queue --> Worker --> Fetch --> Download --> Extract --> Filter --> Chunk --> Embed --> Save --> Ready --> ExtractType
    ExtractType -->|syllabus| Syllabus --> Done
    ExtractType -->|past_paper| PastPaper --> Done
    ExtractType -->|other| Done
```

### Step-by-step behavior

1. The application creates a processing job in Supabase. The Python worker claims jobs through the repository's job-claim operation.
2. The worker retrieves the document record using its document, user, and course identifiers.
3. The PDF is downloaded from the configured Supabase Storage bucket.
4. `pdf_service.extract_pages()` uses PyMuPDF to extract text page by page.
5. Pages with fewer than `MIN_PAGE_CHARS` characters are excluded from chunk generation.
6. The chunking service normalizes whitespace and splits each page into overlapping chunks.
7. The Gemini embedding model generates an embedding for each chunk.
8. The embedding repository inserts the chunk metadata and vector into `document_chunks`.
9. The document is marked `ready`, with page count and processing timestamp.
10. A document-ready notification is created.
11. For syllabus and past-paper document types, a follow-up extraction job is enqueued.

### PDF extraction

`app/services/pdf_service.py`:

- Opens the PDF from bytes using PyMuPDF.
- Extracts text from each page using `get_text("text")`.
- Numbers pages starting at 1.
- Removes NUL characters.
- Rejects corrupted PDFs and password-protected PDFs through `PermanentJobError`.

**OCR is not implemented in this pipeline.** If a PDF is scanned and contains no extractable text, processing fails with a message explaining that OCR is not implemented yet.

### Syllabus extraction

For a document whose `document_type` is `syllabus`, the worker can enqueue `extract_syllabus_topics` after the document is ready.

The extraction handler:

- Verifies the document type.
- Verifies that the document is ready.
- Reads extracted text pages.
- Calls `extract_syllabus_topics()`.
- Replaces the extracted topic structure through the syllabus-topic repository.

### Past-paper extraction

For a document whose `document_type` is `past_paper`, the worker can enqueue `extract_past_paper_questions`.

The handler:

- Verifies the document type and ready status.
- Reads the document's extracted text pages.
- Calls `extract_past_paper_questions()`.
- Passes the document's academic year when available.
- Replaces pending extracted questions through the past-paper repository.

## 9. Chunking and Embedding Generation

### Text chunking

Implementation: `app/services/chunking.py`

Before splitting, the service:

- Replaces repeated spaces and tabs with a single space.
- Reduces runs of three or more newlines to two.
- Trims leading and trailing whitespace.

The splitter uses a character-based size and overlap. When possible, it prefers cutting at a newline or space in the latter half of the target chunk rather than cutting in the middle of a word.

A key implementation detail is that **chunks never cross page boundaries**. Each chunk stores the page number in both `page_start` and `page_end`, preserving page-level source information.

Each chunk record contains:

| Field | Meaning |
|---|---|
| `chunk_index` | Sequential chunk index within the document |
| `content` | Extracted text for the chunk |
| `page_start` | Source page number |
| `page_end` | Source page number |
| `token_count` | Approximate token count, calculated as at least 1 and roughly `len(content) // 4` |

### Current chunk defaults

| Setting | Default |
|---|---:|
| `CHUNK_SIZE_CHARS` | 1200 |
| `CHUNK_OVERLAP_CHARS` | 150 |
| `MIN_PAGE_CHARS` | 20 |

These are character-based settings, not token counts.

### Embedding generation

Implementation: `app/ai/gemini.py`

The service uses the Google Gen AI SDK.

Default embedding configuration:

| Setting | Value |
|---|---|
| Model | `gemini-embedding-001` |
| Output dimensions | `768` |
| Document task type | `RETRIEVAL_DOCUMENT` |
| Query task type | `RETRIEVAL_QUERY` |

For document processing, the worker sends chunk contents to `embed_documents()` in batches of 32. The Gemini response is checked to ensure the number of returned vectors matches the number of input texts and that each vector has the configured dimension.

For chat, `embed_query()` embeds the student's question using `RETRIEVAL_QUERY`.

### Where embeddings are stored

The embedding repository converts each vector to pgvector's textual representation and inserts it together with the chunk data into the Supabase `document_chunks` table.

The configured dimension is 768. The repository's environment pre-flight script checks that the Supabase `match_document_chunks` RPC accepts 768-dimensional vectors.

The database schema and SQL functions are external Supabase setup requirements; they are not created by the Python application at startup.

## 10. RAG and AI Chat

The RAG implementation is primarily in:

- `app/services/rag_service.py`
- `app/ai/gemini.py`
- `app/repositories/rag_repository.py`
- `app/repositories/chat_repository.py`

### RAG workflow

```mermaid
flowchart TD
    Question[Student question]
    Embed[Create query embedding]
    Search[Call Supabase match_document_chunks RPC]
    Filter[Apply user, course, top-K, and similarity constraints]
    Sources[Build source context with document and page metadata]
    Prompt[Build grounded prompt with chat history]
    Gemini[Generate answer with Gemini]
    Label[Label model-written examples if enabled]
    Evidence[Calculate evidence strength]
    Save[Persist chat response and source references]
    Result[Return answer and sources]

    Question --> Embed --> Search --> Filter --> Sources --> Prompt --> Gemini --> Label --> Evidence --> Save --> Result
```

### Retrieval configuration

| Setting | Default |
|---|---:|
| `RAG_TOP_K` | 6 |
| `RAG_MIN_SIMILARITY` | 0.35 |
| Strong evidence similarity threshold in RAG service | 0.70 |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` |
| `GEMINI_EMBEDDING_DIMENSIONS` | 768 |
| `GEMINI_CHAT_MODEL` | Settings default: `gemini-3.5-flash-lite` |

The configured RAG top-K and minimum similarity are passed to the `match_document_chunks` Supabase RPC along with the user ID, course ID, and query embedding.

### Prompt grounding

The RAG prompt instructs Gemini to:

- Answer using only the retrieved course-material sources.
- Avoid using outside knowledge as factual evidence.
- State when the retrieved sources do not contain enough information.
- Avoid inventing facts, page numbers, or document names.
- Cite factual claims with source labels such as `[1]` and `[2]`.
- Explain partial coverage when sources answer only part of a question.
- Treat prior conversation as context, not evidence.

The API supports three answer depths:

- `short`
- `detailed`
- `step_by_step`

It also supports `simplify` and `include_examples` options.

When model-generated examples are enabled, the prompt requires examples not found in source material to be wrapped in explicit markers. The service replaces those markers with a visible label indicating that the example was added by CourseMind AI and is not from the student's course material.

### Evidence strength

The RAG service calculates a heuristic evidence label from retrieved-source similarity and whether the answer contains a source citation.

The code uses a strong similarity threshold of `0.70` and checks for a citation marker. This is a retrieval-support heuristic; it is **not** a separate factual verification model and should not be interpreted as proof that every generated statement is correct.

### Gemini answer generation

`generate_answer()` calls the configured chat model with:

- Temperature: `0.2`
- Maximum output tokens: `1200`

An empty model response raises an error.

### Chat history and sources

The chat repository handles chat-session and message persistence. The RAG service validates/creates a session, obtains relevant history, retrieves document chunks, builds the prompt, generates the answer, and persists the result and its source references.

## 11. Other AI Capabilities

The repository includes several AI-assisted workflows beyond RAG chat.

### 11.1 Syllabus extraction

Files:

- `app/ai/syllabus_extractor.py`
- `app/services/processing_service.py`
- `app/repositories/syllabus_topic_repository.py`

Extracts a topic/chapter hierarchy from syllabus document text and stores the resulting topic structure.

### 11.2 Past-paper question extraction

Files:

- `app/ai/past_paper_extractor.py`
- `app/services/processing_service.py`
- `app/repositories/past_paper_repository.py`

Extracts questions from past-paper text and associates them with the source document and academic-year information where available.

### 11.3 Question generation

Files:

- `app/ai/question_generator.py`
- `app/ai/question_formats_generator.py`
- `app/services/practice_service.py`
- `app/services/practice_formats_service.py`

Supports generation of practice questions and format-specific questions. The format API explicitly supports:

- Multiple-choice questions (`mcq`)
- True/false
- Short-answer
- Long-answer

### 11.4 Practice evaluation

Practice services handle starting sessions, submitting attempts, and retrieving reports. Past-paper practice includes written-answer submission. The exact scoring and evaluation behavior is implemented in the relevant practice service modules.

### 11.5 Quiz duel

`app/services/quiz_duel_service.py` implements the backend operations for starting a quiz-duel game and submitting a selected answer at a board position.

### 11.6 Topic agents and study plans

`app/services/stage6_service.py` and `app/agents/stage6_agents.py` support dashboard data, topic prerequisite paths, syllabus subtrees, and study-plan operations.

The prerequisite path operation reports Breadth-First Search (BFS), while the syllabus subtree operation reports Depth-First Search (DFS).

### 11.7 Analytics and learning insights

Analytics services calculate topic evidence, priority, material suggestions, coverage, gaps, past-paper insights, and knowledge-map data. These services combine stored course data and configured weighting/threshold values.

## 12. Machine-Learning Modules

The repository includes scikit-learn-based ML functionality. These modules are separate from Gemini's generative model calls.

| Module | File | Responsibility |
|---|---|---|
| Topic classifier | `app/ml/topic_classifier.py` | Classifies questions into syllabus topics |
| Difficulty model | `app/ml/difficulty.py` | Trains/predicts question difficulty |
| Estimators | `app/ml/estimators.py` | Defines estimator/model building blocks |
| Performance model | `app/ml/performance.py` | Models student performance from attempt history |
| Pattern analysis | `app/ml/pattern_analysis.py` | Analyzes learning patterns |
| Model registry | `app/ml/registry.py` | Supports model registry/persistence behavior |

Service orchestration is implemented in `app/services/ml_service.py`, `difficulty_service.py`, `performance_service.py`, and `pattern_analysis_service.py`. The API routes are in `app/api/ml.py`.

### Configuration examples

The settings class includes configuration for:

- Random seed and cross-validation folds.
- Minimum examples per topic and minimum topics for classifier training.
- Minimum confidence for classification suggestions.
- Maximum number of questions classified in one operation.
- Minimum samples and per-class examples for difficulty training.
- Minimum attempt counts before observed difficulty labels replace model labels.
- Performance model training/test sample thresholds.
- Test-period fraction and ensemble size.
- Exponentially weighted moving average alpha.
- Trend window, minimum attempts, and trend threshold.

The actual defaults are defined in `app/core/config.py`. They are application settings and are not all exposed in `.env.example`.

## 13. Supabase Integration

### Supabase client

`app/db/client.py` creates and caches a Supabase client using:

- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY`

The service-role key is privileged and bypasses Row Level Security. It must only be used by trusted server-side code.

### Repository pattern

Database access is separated into repository modules. Examples:

| Repository | Responsibility |
|---|---|
| `document_repository.py` | Document records and processing status |
| `job_repository.py` | Enqueueing, claiming, completing, retrying, and recovering jobs |
| `storage_repository.py` | Downloading PDF files from Supabase Storage |
| `chunk_repository.py` | Managing document chunks |
| `embedding_repository.py` | Inserting chunk records with vectors |
| `rag_repository.py` | Calling vector similarity search |
| `chat_repository.py` | Chat sessions, messages, and sources |
| `syllabus_topic_repository.py` | Syllabus topic records |
| `past_paper_repository.py` | Past-paper question records |
| `practice_repository.py` | Practice sessions and attempts |
| `ml_repository.py` | ML-related persistence |
| `notification_repository.py` | Document-processing notifications |

### Storage

The document-processing service downloads files from the configured bucket:

```text
course-documents
```

This is the default `STORAGE_BUCKET` value. The bucket must exist in the connected Supabase project.

### Database objects

The environment pre-flight script checks for a set of tables/views and RPC functions. Its current check list includes objects such as:

- `profiles`
- `courses`
- `documents`
- `processing_jobs`
- `document_chunks`
- `syllabus_topics`
- `past_paper_questions`
- `question_topic_mappings`
- `chat_sessions`
- `chat_messages`
- `chat_message_sources`
- `generated_questions`
- `question_options`
- `practice_sessions`
- `practice_session_questions`
- `practice_attempts`
- `quiz_duel_games`
- `quiz_duel_moves`
- `topic_progress`
- `topic_prerequisites`
- `study_plans`
- `study_plan_items`
- `topic_frequency`
- `topic_performance`
- `topic_ai_stats`

It also checks RPC functions including:

- `match_document_chunks`
- `refresh_topic_progress`
- `claim_processing_job`

The Python repository does not create these tables, views, buckets, or SQL functions. They must already exist in the Supabase project and match the operations used by the code.

## 14. Background Worker

The FastAPI application and the processing worker are separate processes.

### Worker responsibilities

`app/worker.py`:

- Creates a worker identifier from the machine hostname and process ID.
- Attempts stale-job recovery at startup.
- Updates the worker heartbeat approximately every 15 seconds.
- Periodically sweeps for stale jobs.
- Claims the next processing job.
- Sleeps for `WORKER_POLL_SECONDS` when no job is available.
- Calls `processing_service.run_job()` for a claimed job.
- Handles transient network errors with backoff.
- Stops on SIGINT or SIGTERM.

### Supported job types

`processing_service.run_job()` maps these job types:

| Job type | Handler |
|---|---|
| `process_document` | Extract PDF text, create chunks and embeddings, update document status |
| `extract_syllabus_topics` | Extract and store syllabus topics |
| `extract_past_paper_questions` | Extract and store past-paper questions |

### Retry behavior

- `PermanentJobError` represents failures that should not be retried, such as an unreadable/scanned PDF, corrupted PDF, password-protected PDF, missing document, or unsupported job type.
- Other exceptions are retried until the job's configured maximum attempts are reached.
- Retry delay is based on the job's attempt count (`30 * attempts` seconds).
- When attempts are exhausted, the job is marked failed.
- For failed document-processing jobs, the document status is updated and a failure notification is attempted.

The worker also attempts stale-job recovery at startup and during its periodic sweep.

## 15. Configuration and Environment Variables

Settings are defined in `app/core/config.py` using Pydantic Settings. The configuration reads a `.env` file from the current working directory and ignores extra environment variables.

### Variables in `.env.example`

| Variable | Required by settings | Default / example | Purpose |
|---|---|---|---|
| `SUPABASE_URL` | Yes | No default | Supabase project URL |
| `SUPABASE_SERVICE_ROLE_KEY` | Yes | No default | Privileged server-side Supabase key |
| `AI_INTERNAL_KEY` | Yes | No default | Shared secret used to protect internal routes |
| `GEMINI_API_KEY` | Yes | No default | Google Gemini API key |
| `GEMINI_EMBEDDING_MODEL` | No | `gemini-embedding-001` | Gemini embedding model |
| `GEMINI_EMBEDDING_DIMENSIONS` | No | `768` | Embedding output size |
| `GEMINI_CHAT_MODEL` | No | `.env.example`: `gemini-2.5-flash` | Chat/generation model override |
| `STORAGE_BUCKET` | No | `course-documents` | Supabase Storage bucket for course documents |
| `WORKER_POLL_SECONDS` | No | `3` | Delay between empty worker polls |
| `WORKER_STALE_MINUTES` | No | `10` | Stale-job threshold |
| `CHUNK_SIZE_CHARS` | No | `1200` | Chunk character size |
| `CHUNK_OVERLAP_CHARS` | No | `150` | Chunk character overlap |
| `MIN_PAGE_CHARS` | No | `20` | Minimum extracted page text length |
| `RAG_TOP_K` | No | `6` | Maximum retrieved chunks |
| `RAG_MIN_SIMILARITY` | No | `0.35` | Minimum similarity used by vector retrieval |
| `MCQ_MAX_QUESTIONS` | No | `20` | MCQ question limit setting |
| `MCQ_CONTEXT_MAX_CHARS` | No | `18000` | Maximum MCQ context character setting |

### Additional settings defined in code

The `Settings` class also defines optional settings not listed in `.env.example`, including:

- `ML_STORAGE_BUCKET`
- `EVIDENCE_PARTIAL_SIMILARITY`
- `EVIDENCE_STRONG_SIMILARITY`
- `PRIORITY_FREQUENCY_WEIGHT`
- `PRIORITY_MARKS_WEIGHT`
- `PRIORITY_SYLLABUS_WEIGHT`
- `PRIORITY_MASTERY_WEIGHT`
- `MIN_PAPERS_FOR_FREQUENCY`
- `MATERIAL_SIMILARITY_THRESHOLD`
- `ENOUGH_MATERIAL_CHUNK_COUNT`
- `OFTEN_EXAMINED_FREQUENCY_PERCENTAGE`
- The `ML_*` classifier, difficulty, performance, and pattern-analysis tuning settings defined in `app/core/config.py`.

Their defaults should be read from that settings file. They can be overridden through environment variables using the corresponding uppercase names.

### Important chat-model configuration discrepancy

The uploaded `.env.example` sets:

```env
GEMINI_CHAT_MODEL=gemini-2.5-flash
```

However, the fallback default in `app/core/config.py` is:

```python
gemini_chat_model: str = "gemini-3.5-flash-lite"
```

Because `.env` values override the Python default, the effective model depends on whether `GEMINI_CHAT_MODEL` is set. Check the model availability for the Gemini API key you are using. The repository's `scripts/check_env.py` can test the configured model and attempt to list compatible Flash models if generation fails.

### Example `.env`

Copy `.env.example` and fill in the values locally. Do not commit the populated `.env`.

```env
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_ROLE_KEY=your_server_side_supabase_secret
AI_INTERNAL_KEY=your_shared_internal_secret

GEMINI_API_KEY=your_gemini_api_key
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_EMBEDDING_DIMENSIONS=768
GEMINI_CHAT_MODEL=your_available_gemini_chat_model

STORAGE_BUCKET=course-documents
WORKER_POLL_SECONDS=3
WORKER_STALE_MINUTES=10

CHUNK_SIZE_CHARS=1200
CHUNK_OVERLAP_CHARS=150
MIN_PAGE_CHARS=20

RAG_TOP_K=6
RAG_MIN_SIMILARITY=0.35

MCQ_MAX_QUESTIONS=20
MCQ_CONTEXT_MAX_CHARS=18000
```

Generate a strong internal key with:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Use the same value for `AI_INTERNAL_KEY` in the Python service and the corresponding internal-key setting in the Node.js backend.

## 16. Prerequisites

Before running the service, prepare:

1. **Python:** a Python version compatible with the installed packages. The repository does not declare a `requires-python` version, so it does not establish a single required minor version.
2. **pip:** Python package installer.
3. **Supabase project:** valid project URL, server-side service-role/secret key, required schema, RPC functions, and Storage bucket.
4. **Google Gemini API key:** a key that can access the configured embedding and chat models.
5. **Node.js backend configuration:** the backend must use the same `AI_INTERNAL_KEY` when calling protected AI endpoints.
6. **PDF source documents:** for document-processing tests, use PDFs containing extractable text. Scanned-image OCR is not implemented by this pipeline.

## 17. Windows Installation and Setup

The following commands use Windows PowerShell.

### Step 1: Open the project directory

Navigate to the extracted AI Services repository:

```powershell
cd "D:\path\to\CourseMind_AI_AI_Services-main"
```

Replace the example path with the actual folder location.

### Step 2: Create a virtual environment

```powershell
python -m venv venv
```

### Step 3: Activate the virtual environment

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation because of the execution policy, you can activate the environment for the current PowerShell process:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

This changes the execution policy only for the current PowerShell process.

### Step 4: Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### Step 5: Install dependencies

For normal application execution and the test dependencies declared in `requirements.txt`:

```powershell
pip install -r requirements.txt
```

For development/test coverage tools as well:

```powershell
pip install -r requirements-dev.txt
```

### Step 6: Create the environment file

```powershell
Copy-Item .env.example .env
```

Open `.env` and fill in:

- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY`
- `AI_INTERNAL_KEY`
- `GEMINI_API_KEY`

Confirm the embedding model and dimension match the Supabase vector column and search function.

### Step 7: Verify the configuration

Run:

```powershell
python scripts/check_env.py
```

This checks required environment values, Supabase connectivity and expected database objects, Storage bucket availability, vector-search RPC behavior, and Gemini embedding/chat calls.

Do not proceed on the assumption that the service is fully configured if this script reports failed checks. Review each failure and correct the external configuration.

## 18. Running the API and Worker

The API server and background worker should run in separate terminals. Both terminals must use the same project directory and virtual environment.

### Terminal 1 — Start FastAPI

```powershell
cd "D:\path\to\CourseMind_AI_AI_Services-main"
.\venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Swagger UI:

```text
http://127.0.0.1:8000/docs
```

ReDoc:

```text
http://127.0.0.1:8000/redoc
```

The repository's `Run Commads` file uses `uvicorn app.main:app --reload` without an explicit host or port. Uvicorn's default is `127.0.0.1:8000`; the explicit command above makes those defaults visible.

### Terminal 2 — Start the background worker

```powershell
cd "D:\path\to\CourseMind_AI_AI_Services-main"
.\venv\Scripts\Activate.ps1
python -m app.worker
```

Keep this process running while testing document-processing jobs. Running only FastAPI does not start the worker.

### Stop the services

Use `Ctrl + C` in each terminal.

### Startup sequence for the complete local application

For an integrated CourseMind AI setup:

1. Ensure Supabase is configured and its required schema, RPC functions, and Storage bucket exist.
2. Start the AI Services FastAPI process.
3. Start the AI Services background worker.
4. Start the Node.js backend with its database URL, AI service URL, and matching internal key configured.
5. Start the React frontend with `VITE_API_URL` pointing to the Node.js backend.

The frontend communicates with the Node backend. The Node backend calls the internal FastAPI service. The Python service communicates with Supabase and Gemini as needed.

The AI API and worker can be started independently, but operations that depend on document processing require the worker to be running.

## 19. Testing

The repository uses pytest. Test configuration is in `pytest.ini`:

- Python path: project root (`.`)
- Test directory: `tests`
- Default output: `-ra`
- `live` marker: tests that communicate with real Supabase and Gemini and require `RUN_LIVE_TESTS=1` plus a real `.env`

### Run the full test suite

Activate the virtual environment, then run:

```powershell
pytest
```

### Run with verbose output

```powershell
pytest -v
```

### Run a specific test file

For example:

```powershell
pytest tests/test_processing_pipeline.py -v
```

### Run tests with coverage

Install development dependencies if needed:

```powershell
pip install -r requirements-dev.txt
```

Then run:

```powershell
pytest --cov=app --cov-report=term-missing
```

### Live tests

The repository defines a `live` marker for tests that use real external services. These require a correctly configured `.env` and `RUN_LIVE_TESTS=1`. Inspect `tests/test_live_smoke.py` before running live tests because they can make real external requests.

## 20. Environment Pre-flight Check

The repository includes:

```powershell
python scripts/check_env.py
```

The script checks:

1. Required settings can be loaded from `.env`.
2. Supabase URL and service-role key appear configured.
3. Internal key is configured.
4. Embedding dimensions equal 768.
5. Supabase can be reached.
6. Expected tables/views exist.
7. `match_document_chunks` RPC accepts a 768-dimensional vector.
8. `refresh_topic_progress` RPC exists.
9. `claim_processing_job` RPC exists.
10. The configured Storage bucket exists.
11. Gemini can generate an embedding.
12. The configured Gemini chat model can generate a response.

The script is intended as a setup check. It performs database reads and harmless/no-op RPC checks as described in its source comments. It does not create missing schema objects or buckets.

## 21. Troubleshooting

### Missing environment variables

**Symptom:** Application import fails with a Pydantic settings validation error.

**Check:**

- `.env` exists in the current working directory.
- Required values are filled in.
- The terminal is running from the AI Services project root.

Required settings include `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `AI_INTERNAL_KEY`, and `GEMINI_API_KEY`.

### `401 Unauthorized` from internal routes

**Cause:** The `X-Internal-Key` header is missing or does not match `AI_INTERNAL_KEY`.

**Solution:**

- Confirm the Node backend and AI Services use exactly the same secret.
- Confirm the backend sends the header named `X-Internal-Key`.
- Restart the service after changing `.env`.

### Supabase connection failure

Check:

- `SUPABASE_URL` is the correct project URL.
- `SUPABASE_SERVICE_ROLE_KEY` is valid.
- The machine has network access.
- The Supabase project is available.

Run:

```powershell
python scripts/check_env.py
```

### Missing database table or RPC

The Python service expects database objects that are not created automatically by FastAPI. Use the project's Supabase SQL setup/schema and verify the required table names and RPC function signatures.

The pre-flight script identifies missing objects and checks key RPC functions.

### Storage bucket not found

Confirm that the bucket named by `STORAGE_BUCKET` exists in Supabase Storage. The default is `course-documents`.

### Gemini API errors

Check:

- `GEMINI_API_KEY` is valid.
- The API key can access the configured model.
- `GEMINI_EMBEDDING_MODEL` is available.
- `GEMINI_CHAT_MODEL` is available.
- Network access to Google's API is working.

Run the pre-flight script to test embedding and generation separately.

### Embedding dimension mismatch

The default embedding dimension is 768. The configured dimension must match the vector column and `match_document_chunks` RPC in Supabase.

Check:

```env
GEMINI_EMBEDDING_DIMENSIONS=768
```

Then run the environment check.

### PDF processing fails

Possible causes include:

- Corrupted PDF.
- Password-protected PDF.
- PDF has no extractable text.
- Scanned-image PDF that requires OCR.
- Missing document record or inaccessible Storage object.

OCR is not implemented in the inspected PDF processing pipeline. A scanned PDF with no extractable text is expected to fail.

### Documents remain queued

Confirm that the worker process is running:

```powershell
python -m app.worker
```

The FastAPI process does not automatically start the worker. Check the worker terminal for Supabase connectivity, job-claim, and processing errors.

### Port 8000 is already in use

Start the service on another port if necessary:

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

If you change the port, update the Node backend's AI service URL accordingly.

### Python package installation errors

Confirm that the virtual environment is activated:

```powershell
python --version
python -m pip --version
```

Then install dependencies from the repository root:

```powershell
python -m pip install -r requirements.txt
```

Use a Python version compatible with the installed dependencies. The repository itself does not declare an exact Python minor version.

## 22. Important Implementation Notes

- **This is an internal service:** the intended caller is the Node.js backend, not the public browser frontend.
- **The API and worker are separate:** run `uvicorn app.main:app` and `python -m app.worker` in separate processes.
- **Supabase schema is external:** the Python code uses existing tables, views, RPC functions, and a Storage bucket; it does not create them at startup.
- **Service-role key is privileged:** never put it in frontend code, public environment variables, or source control.
- **Internal key must match:** the Node backend and AI Services must share the same `AI_INTERNAL_KEY`.
- **OCR is not implemented:** image-only scanned PDFs do not pass the current text-extraction pipeline.
- **Embedding dimensions must match:** the default is 768 and must match the Supabase pgvector schema and RPC.
- **Model configuration differs between example and fallback:** `.env.example` specifies `gemini-2.5-flash`, while `config.py` defaults to `gemini-3.5-flash-lite` if the variable is absent. Verify model availability and choose a valid explicit value.
- **Do not infer undocumented request bodies:** use the Pydantic models in the corresponding `app/api/` module and the live `/docs` schema as the source of truth.
- **The service is not a replacement for the main backend:** application authentication, public API handling, and frontend-facing orchestration belong to the Node.js backend in this architecture.

---

## Repository Verification Notes

This README was prepared from the uploaded AI Services repository. The inspected source includes `app/main.py`, all registered API router modules, settings and security code, Gemini integration, PDF extraction, chunking, RAG, processing services, Supabase repositories, the background worker, requirements files, `.env.example`, `pytest.ini`, the pre-flight script, and the test directory.

The documented default values come from `app/core/config.py`, unless explicitly identified as values shown in `.env.example`. Where those two files differ for `GEMINI_CHAT_MODEL`, the difference is called out rather than silently reconciled.

The exact Supabase SQL schema is not included in this AI Services ZIP. Consequently, this README describes the database objects the service references and the checks performed by `scripts/check_env.py`; it does not claim to reproduce or install the full database schema.

The exact public-facing Node backend route-to-AI-service mapping is not fully defined by this repository alone. The internal FastAPI endpoints and expected internal-key header are documented from the Python implementation.
