# Bonsai Assistant Implementation Plan

> **A record of the plan, not of the result.** What was built differs in places, among them the book edition, the
> labels, two additions to the search and the judge. See "Differences from the plan" in [the report](../../REPORT.md#differences-from-the-plan).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a question-answering system over the Bonsai book with checkable citations, and measure which search settings work best.

**Architecture:** A Python package `mp4` holds small components behind abstract base classes, built by a registry from a YAML file. Scripts and the Streamlit page call the same `Pipeline`. Experiments score every setup against labels made before any setup is compared.

**Tech Stack:** Python 3.12, uv, Pydantic, PyMuPDF, SentenceTransformers, FAISS, rank-bm25, OpenAI, Instructor, Streamlit 1.56 or later, Matplotlib, Seaborn, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-28-bonsai-assistant-design.md`

## Global Constraints

- Targets: Recall@5 > 0.80, Precision@5 > 0.60, MRR > 0.70, NDCG@5 > 0.75, answer average > 4.0, 5 s per question or less, repeat runs within 5%.
- No chunk exceeds 200 tokens, counted with the `all-MiniLM-L6-v2` tokenizer without special tokens.
- Embeddings are L2-normalised (`normalize_embeddings=True`; the library default is off).
- Tests never call a network or download a model; they use `HashEmbedder` and `FakeLLM`.
- Keys come from environment variables only: `OPENAI_API_KEY`, `LOCAL_LLM_API_KEY`.
- A prompt file is never edited after a run has used it; add the next version.
- Hosted calls stop at 5,000,000 input tokens in total.
- Read `aia-mp3-bonsai-rag` for reusable code; do not change that repository or the book's.
- Steps marked **CHAD** stop and wait for him. Nothing is pushed without his go.
- One commit per step that changes files, run outputs included, as Chad Josewski <cjosewski@gmail.com>.
- Repository text says "project brief" and does not reproduce it.

## Review Focus

1. A scanned PDF with no text: it is reported by name and the other files still ingest (Task 5).
2. The same PDF added twice: no duplicate chunks (Task 5).
3. Settings changed after an index was built: refuse with a clear message, never search a mismatched index (Task 5).
4. The model cites `[9]` when five passages were given: retried, then shown as an error, never as a source (Task 6).
5. A blank question, or one with no word from the book: a clear message or weak results, no crash (Tasks 4 and 13).

## File map

| File | Responsibility |
| --- | --- |
| `src/mp4/schemas.py` | Pydantic data types |
| `src/mp4/base.py` | Abstract base classes |
| `src/mp4/config.py`, `registry.py` | YAML settings; settings to components |
| `src/mp4/corpus.py`, `load.py` | Split the book PDF; read and clean PDFs |
| `src/mp4/chunking.py`, `embedding.py`, `store.py`, `retrieval.py`, `rerank.py` | One component type each |
| `src/mp4/pipeline.py` | Build, save, load and query an index |
| `src/mp4/llm.py`, `answer.py` | LLM clients and usage meter; cited answers |
| `src/mp4/questions.py`, `relevance.py`, `metrics.py`, `spotcheck.py` | Questions, labels, scores, Chad's sheets |
| `src/mp4/experiment.py`, `judge.py`, `charts.py` | Grid and loop; answer scores; figures |
| `scripts/ingest.py`, `serve.py`, `evaluate.py`, `app.py` | Command line and web page |
| `config/*.yaml`, `prompts/*.md`, `data/`, `results/` | Settings, prompts, inputs, committed outputs |

---

### Task 1: Plan records (repository `aia-plan`)

**Files:** Modify `docs/plan/DECISIONS.md`, `project.json`, `HANDOFF.md`; create `docs/progress/P2-03.md`; regenerate `docs/generated/`.

- [ ] **Step 1: CHAD** picks the edition and the new end dates for P2-03 and P2-05.
- [ ] **Step 2:** From updated `main`, branch `plan/p2-03-mp4`. Take the next free D-PLAN number and record: corpus and edition, option A, repository name, model roles, dates.
- [ ] **Step 3:** Run `generate_schedule`, `generate_backlog`, `generate_parent_issues` from `tools/`, then each with `--check`, then `python tools/check_docs.py` and `python -m unittest discover -s tests`. Expected: all pass.
- [ ] **Step 4:** Commit. **CHAD** approves the push and pull request.

### Task 2: Scaffold, types, interfaces, corpus and loader

**Files:** Create `pyproject.toml`, `LICENSE`, `src/mp4/{__init__,schemas,base,config,corpus,load}.py`, `config/baseline.yaml`; test `tests/test_config.py`, `tests/test_load.py`.

**Interfaces, produces:**

```python
# schemas.py: ids are uuid5, so the same input gives the same id
Document(id: UUID, content: str, metadata: dict)      # source, title, page_count, sha256, page_starts: list[int]
Chunk(id: UUID, content: str, metadata: dict)         # document_id, source, page_number, start_char, end_char, chunk_index
RetrievalResult(chunk: Chunk, score: float, retriever_type: Literal["dense","bm25","hybrid"])
RerankResult(chunk: Chunk, score: float, original_rank: int)
Citation(number: int, chunk_id: UUID, source: str, page_number: int, text_snippet: str, relevance_score: float)
QAResponse(query: str, answer: str, covered: bool, citations: list[Citation], chunks_used: list[Chunk], latency_s: float)
# base.py: one abstract method each unless listed
BaseChunker.chunk(document: Document) -> list[Chunk]
BaseEmbedder.embed(texts: list[str]) -> np.ndarray; attributes name: str, dim: int
BaseVectorStore.add(ids, vectors); .search(vector, k) -> list[tuple[UUID, float]]; .save(dir); .load(dir)
BaseRetriever.retrieve(query: str, top_k: int) -> list[RetrievalResult]
BaseReranker.rerank(query: str, results: list[RetrievalResult], top_k: int) -> list[RerankResult]
BaseLLM.generate(prompt: str, system_prompt: str, temperature: float | None = None) -> str
BaseLLM.structured(prompt: str, system_prompt: str, response_model: type[T]) -> T
# config.py
Settings: chunker{kind,size,overlap}, embedder{model}, retriever{kind,alpha}, reranker{model|None,pool}, llm{model,base_url,api_key_env}, top_k
load_settings(path: Path) -> Settings
Settings.index_key() -> str        # hash of chunker and embedder only
# corpus.py / load.py
split_book(pdf: Path, out_dir: Path) -> list[Path]
load_pdf(path: Path) -> Document   # raises PdfError(source, reason)
```

- [ ] **Step 1:** Write failing tests: an unknown chunker kind and `overlap >= size` are rejected; `index_key()` changes with chunk size and not with `top_k` or `alpha`; `load_pdf` on a two-page fixture returns both pages' text and correct `page_starts`; a textless PDF and a corrupt file each raise `PdfError` naming the file.
- [ ] **Step 2:** Run `uv run pytest -q`. Expected: import errors.
- [ ] **Step 3:** Implement. Reuse MP3's `_clean` and `find_headings`. `split_book` cuts at level-1 headings, which each start a page; it names files `NN-slug.pdf` and leaves out the front matter.
- [ ] **Step 4:** Run the tests. Expected: pass. Commit.
- [ ] **Step 5:** Split the v1.4 PDF into `data/papers/`, copy `NOTICE.md` and `PDF-NOTICE.md` beside it, and check that the file count equals the level-1 heading count (about 78) and that no body page is lost. Commit.

### Task 3: Chunkers

**Files:** Create `src/mp4/chunking.py`; test `tests/test_chunking.py`.

**Interfaces:** Consumes `BaseChunker`, `BaseEmbedder`. Produces `count_tokens(text) -> int`, `FixedChunker(size=200, overlap=40)`, `RecursiveChunker(size=200, overlap=40)`, `SemanticChunker(embedder, size=200, percentile=80)`.

- [ ] **Step 1:** Write failing tests, parametrised over all three: `document.content[start:end] == chunk.content`; no chunk is over 200 tokens; no word is split; the page number matches `page_starts`; ids repeat on a second run; an empty document gives `[]`; a one-sentence document gives one chunk. Also: recursive prefers a paragraph break over mid-paragraph; semantic cuts between two unrelated topics.
- [ ] **Step 2:** Run. Expected: fail.
- [ ] **Step 3:** Implement. Recursive separators, in order: blank line, line break, sentence end, space. Semantic: embed sentences with MiniLM, and cut where cosine distance between neighbours is above the 80th percentile or the size cap is reached. In tests the token counter is replaced by a word counter.
- [ ] **Step 4:** Run. Expected: pass. Commit.

### Task 4: Embedders, store, retrievers, rerankers

**Files:** Create `src/mp4/{embedding,store,retrieval,rerank,registry}.py`; test `tests/test_retrieval.py`, `tests/test_registry.py`.

**Interfaces, produces:** `STEmbedder(model)`, `HashEmbedder(dim=256)`, `EmbeddingCache(dir).embed(embedder, texts)`, `FaissStore(dim)`, `DenseRetriever`, `BM25Retriever`, `HybridRetriever(dense, bm25, alpha)`, `CrossEncoderReranker(model)`, `CohereReranker(model)`, and `build(settings, chunks, vectors) -> BaseRetriever`.

- [ ] **Step 1:** Write failing tests: vectors have unit length; store save and load return the same results; hybrid with alpha 1 orders as dense and with alpha 0 as BM25; min-max output lies in 0 to 1, and constant scores do not divide by zero; a query with no known word returns results without error; a blank query raises `ValueError("empty question")`; `top_k` above the corpus size returns all chunks; every `kind` in the registry returns a subclass of its base class.
- [ ] **Step 2:** Run. Expected: fail. **Step 3:** Implement from MP3's modules, adapted to these signatures. **Step 4:** Run. Expected: pass. Commit.

### Task 5: Index and `ingest.py`

**Files:** Create `src/mp4/pipeline.py`, `scripts/ingest.py`; test `tests/test_pipeline.py`.

**Interfaces, produces:**

```python
IngestReport(ingested: list[str], skipped: dict[str, str], chunks: int, seconds: float)
Pipeline.ingest(paths: list[Path], settings: Settings) -> tuple[Pipeline, IngestReport]
Pipeline.save(dir: Path); Pipeline.load(dir: Path, settings: Settings) -> Pipeline   # raises IndexMismatch
Pipeline.retrieve(query: str, top_k: int | None = None) -> list[RetrievalResult]     # reranks when configured
```

- [ ] **Step 1:** Write failing tests: one good and one textless PDF gives one ingested and one skipped with its reason; the same bytes under two names give one document; loading with a different chunk size raises `IndexMismatch` naming both settings; loading with a different `alpha` works; a folder with no usable PDF raises an error.
- [ ] **Step 2:** Run. Expected: fail. **Step 3:** Implement. **Step 4:** Run. Expected: pass. Commit.
- [ ] **Step 5:** Run `uv run python scripts/ingest.py data/papers/ -o cache/indices/baseline`. Expected: every file ingested, none skipped. Record seconds and index size in `results/ingest.json`. Commit.

### Task 6: Cited answers and `serve.py`

**Files:** Create `src/mp4/{llm,answer}.py`, `prompts/answer_v1.md`, `scripts/serve.py`; test `tests/test_answer.py`.

**Interfaces, produces:** `OpenAILLM(settings, meter)`, `FakeLLM(replies)`, `UsageMeter(path, max_input_tokens=5_000_000)`, `DraftAnswer(answer: str, covered: bool)`, `answer(query, pipeline, llm) -> QAResponse`, `AnswerError`.

- [ ] **Step 1:** Write failing tests: `[1]` and `[3]` map to the right chunks and pages; `[9]` of five passages is retried once and then raises `AnswerError`; a covered answer with no citation is retried the same way; `covered=False` returns no citations; an API timeout raises `AnswerError` with a readable message; the meter refuses a call past the cap and keeps its count across restarts.
- [ ] **Step 2:** Run. Expected: fail.
- [ ] **Step 3:** Implement. The prompt gives numbered passages and says to use only them, to cite every claim as `[n]`, and to set `covered` to false when they do not answer the question. Passage text is presented as reference material, not instructions.
- [ ] **Step 4:** Run. Expected: pass. Commit.
- [ ] **Step 5: CHAD** gives the go for paid calls, after current GPT-5.4 mini prices are looked up and shown. Ask three questions through `serve.py` and save them to `results/smoke.json`. Commit.

### Task 7: Question sets

**Files:** Create `src/mp4/questions.py`, `prompts/questions_v1.md`, `data/{queries,answers,qrels,single_fact,not_covered}.json`; test `tests/test_questions.py`.

**Interfaces, produces:** `KeyPoint(text, section_id, quote)`, `BroadQuestion(id, question, answer, key_points, half)`, `check(q, sections) -> str | None`, `generate(sections, llm, n=100, seed=41)`, `load_questions(dir) -> list[BroadQuestion]`.

- [ ] **Step 1:** Write failing tests for `check`: it rejects 2 or 7 key points, two points from one section, a quote absent from its section, a quote under 5 words, a question copying 6 or more consecutive words, and one that mentions "this section"; it accepts a valid item. Halves are 50 and 50, and no section serves as the seed of two questions.
- [ ] **Step 2:** Run. Expected: fail.
- [ ] **Step 3:** Implement. Pick 100 seed sections in equal strata across chapters and Reference. Offer the LLM the seed plus 11 related sections: the 4 nearest by BM25, the 4 nearest by mpnet, and 3 with the same subject tag or chapter. Count and log every rejected item.
- [ ] **Step 4:** Run. Expected: pass. Commit.
- [ ] **Step 5:** Copy 20 single-fact questions, with quotes, from MP3's `run-004` held-out half. Draft 10 not-covered questions. Commit.
- [ ] **Step 6: CHAD** gives the go. Generate and commit the 100 questions with drop counts.
- [ ] **Step 7: CHAD** reviews 20 tuning questions and the 10 not-covered ones. If more than 2 of the 20 are unclear or wrong, write `questions_v2` and regenerate the whole set.

### Task 8: Relevance labels, metrics and the ceiling check

**Files:** Create `src/mp4/{relevance,metrics,spotcheck}.py`, `prompts/relevance_v1.md`; test `tests/test_metrics.py`, `tests/test_relevance.py`.

**Interfaces, produces:** `recall_at_k`, `precision_at_k`, `reciprocal_rank`, `ndcg_at_k` (each `(ranked, relevant, k)`; reciprocal rank without `k`), `Labels = dict[str, set[UUID]]`, `build_pool(question, setups, chunks, depth=10)`, `label(questions, pools, llm) -> Labels`, `ceiling(labels, k=5) -> tuple[float, float]`, `write_sheet`, `score_sheet`.

- [ ] **Step 1:** Write failing tests with worked numbers: ranking `[a,x,b,y,z]` with relevant `{a,b,c}` gives Precision@5 0.40, Recall@5 0.667, reciprocal rank 1.0 and NDCG@5 0.704; `ceiling` for relevant counts 4 and 6 gives (0.90, 0.917). Also: a chunk holding a full quote is always in the pool and relevant; the pool order given to the LLM is shuffled; a skipped verdict is an error, not a "no"; an interrupted run resumes.
- [ ] **Step 2:** Run. Expected: fail. **Step 3:** Implement. **Step 4:** Run. Expected: pass. Commit.
- [ ] **Step 5: CHAD** gives the go. Label all three chunkers' pools, and commit the labels.
- [ ] **Step 6: Ceiling check** on the tuning half, per chunker: Precision@5 at least 0.75 and Recall@5 at least 0.90. On a miss, log it, revise the question prompt and repeat Task 7 Step 6. Do not run Task 9 until it passes.
- [ ] **Step 7: CHAD** labels 30 blind pairs. Continue at agreement 0.80 or more; otherwise write `relevance_v2`, relabel and check on 30 new pairs.

### Task 9: Experiment grid and `evaluate.py`

**Files:** Create `src/mp4/experiment.py`, `scripts/evaluate.py`, `config/experiments/grid.yaml`, `ITERATION_LOG.md`; test `tests/test_experiment.py`.

**Interfaces, produces:** `ExperimentResult(experiment_id, config, metrics, latency_ms, query_results)`, `run(settings, questions, labels, half) -> ExperimentResult`, `run_grid(grid, half) -> list[ExperimentResult]`, `best(results)`, `heldout(settings, force=False)`.

- [ ] **Step 1:** Write failing tests: the grid file expands to 15 distinct setups with unique ids; saved JSON holds the full configuration and per-question results; `best` ranks by NDCG@5 and then MRR; a second `heldout` call is refused, and with `force=True` the repeat is recorded.
- [ ] **Step 2:** Run. Expected: fail. **Step 3:** Implement. **Step 4:** Run. Expected: pass. Commit.
- [ ] **Step 5:** Run `uv run python scripts/evaluate.py config/experiments/grid.yaml -p data/papers/ -q data/queries.json -o results/run-001/`. It uses the tuning half and makes no hosted calls. Commit results and a log entry.

### Task 10: Answer judge

**Files:** Create `src/mp4/judge.py`, `prompts/answer_judge_v1.md`; test `tests/test_judge.py`.

**Interfaces, produces:** `AnswerScore(relevance, accuracy, completeness, citation_quality: int 1..5, reasons: str)`, `score(response, question, llm) -> AnswerScore`, `agreement(judge, chad) -> dict`.

- [ ] **Step 1:** Write failing tests: a score of 0 or 6 is rejected; the judge sees the reference answer and the cited passages, not the answer model's name; `agreement` reports the share within 1 point and the share on the same side of 4.0.
- [ ] **Step 2:** Run. Expected: fail. **Step 3:** Implement at temperature 0. **Step 4:** Run. Expected: pass. Commit.
- [ ] **Step 5: CHAD** names the local model and address, and gives the go. Answer the 50 tuning questions with the grid's best setup and score them. Commit.
- [ ] **Step 6: CHAD** scores 20 of those answers blind. Both agreement shares must reach 0.80; otherwise write `answer_judge_v2` and check on 20 different answers. If that also fails, report it and ask him which judge to use.

### Task 11: Improvement loop, held-out run and performance

**Files:** Modify `src/mp4/experiment.py`, `ITERATION_LOG.md`; test `tests/test_experiment.py`.

- [ ] **Step 1:** Write a failing test for `improve(base, trials) -> list[Decision]`: a trial is kept only when NDCG@5 rises, or ties with a higher MRR; dropped trials are recorded with their deltas.
- [ ] **Step 2:** Run, implement, run. Expected: fail, then pass. Commit.
- [ ] **Step 3:** From the grid's best setup, try alpha 0.3, 0.5 and 0.7, then `cross-encoder/ms-marco-MiniLM-L-6-v2`, then `BAAI/bge-reranker-base`, each over the top 20. Label any new top-10 passage outside the pool first, then rescore every setup. Commit each trial and its log entry (change, reason, before, after, delta).
- [ ] **Step 4:** Rerun the full grid with the kept changes as `results/run-002/`. Commit.
- [ ] **Step 5:** On the tuning half, revise the answer prompt if any criterion averages 4.0 or less. Ask the 10 not-covered questions three times each; at least 9 must be declined every time. Commit.
- [ ] **Step 6: CHAD** gives the go. Label any held-out top-10 passage outside the pool first. Then run the held-out half once: retrieval, answers, scores and the single-fact set. A miss is reported as a miss. Commit.
- [ ] **Step 7:** Run the final setup twice and check every metric is within 5%. Record ingest time, mean and worst question time, index size and peak memory in `results/performance.json`. Commit.

### Task 12: Charts

**Files:** Create `src/mp4/charts.py`; test `tests/test_charts.py`. Produces `make_all(results_dir, out_dir) -> list[Path]`.

- [ ] **Step 1:** Write a failing test: fixture results give six non-empty PNGs named `01_metrics_heatmap`, `02_dimension_impact`, `03_before_after`, `04_answer_radar`, `05_latency`, `06_alpha_sweep`.
- [ ] **Step 2:** Run, implement, run. Expected: fail, then pass. The heatmap prints each value, 03 prints each delta, and targets are drawn where they apply.
- [ ] **Step 3:** Generate from real results, open every image and fix anything unreadable. Commit.

### Task 13: Streamlit page

**Files:** Create `app.py`; test `tests/test_app.py` (uses `streamlit.testing.v1.AppTest`).

- [ ] **Step 1:** Write failing tests with a fake pipeline: the sidebar offers chunker, embedding model, retriever and top-k; a question shows its answer, citations with file and page, and an expander for each source passage; a blank question shows "Type a question first"; a not-covered answer says the book does not cover it and shows no sources; an uploaded textless PDF shows its name and reason; an `AnswerError` shows a message, not a traceback.
- [ ] **Step 2:** Run, implement, run. Expected: fail, then pass. Uploads go to `cache/uploads/` as a separate collection and never mix with the book. A change of chunker or model rebuilds the index with a progress message. Commit.
- [ ] **Step 3:** Run `uv run streamlit run app.py`, ask three questions, upload one PDF and look at the page. **CHAD** tries it.

### Task 14: Write-up and publish check

**Files:** Create `README.md`, `docs/REPORT.md`, `docs/REQUIREMENTS-CHECK.md`.

- [ ] **Step 1:** Write the README in the MP3 layout: status, results against targets, charts, how to run, ground truth and its limits, iterations, licences. State the question design and the single-fact figures beside the main result.
- [ ] **Step 2:** Write the report: the decision table (decision, experiment, evidence), which dimension mattered most, whether hybrid and reranking were worth it, and failure cases. Check every figure against `results/`.
- [ ] **Step 3:** Fill in the requirements check, item by item, with evidence. Mark anything unmet as unmet.
- [ ] **Step 4:** From a fresh clone run `uv sync`, `uv run pytest -q`, `uv run ruff check`, then ingest and one question. Expected: all succeed using only the README.
- [ ] **Step 5:** Run the publish check. **CHAD** decides on the GitHub repository, its visibility, the push and the blog post. Then update the `aia-plan` records and issue #11.
