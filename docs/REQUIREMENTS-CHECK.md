# Requirements check

The project's checklist, item by item, on 31 December 2026. "Met" means that the evidence is in this repository.
The search and answer figures are those of the held-out half (`results/run-007/`) unless a line says otherwise. Speed, index size and the repeat run
are from the tuning half.

**The project uses its own data.** The project brief allows another subject as long as the techniques, tools and
targets stay the same. The supplied research papers and their labels are replaced by the author's book, 100 questions about it, and
labels made for them. The targets are unchanged.

**Summary.** Three of the four search targets are not met. The average answer score is met by a
margin that may be chance, and not for completeness on its own. A few items are met in part, and say so. The rest are met.

## Pipeline and components

| Item | Status | Evidence |
| --- | --- | --- |
| PDFs are read into a FAISS index without a crash | Met | 195 PDFs, none skipped, 55 s (`results/run-005/performance.json`); `scripts/ingest.py` |
| At least 3 ways to cut the text | Met | fixed, recursive, semantic (`src/mp4/chunking.py`) |
| At least 2 embedding models | Met | `all-MiniLM-L6-v2`, `all-mpnet-base-v2` |
| Dense, BM25 and hybrid search, chosen in a settings file | Met | `retriever.kind` in `config/`; `src/mp4/retrieval.py` |
| Answers cite their source passages | Met | each `[n]` is matched to a chapter file and page, and a number that was not given is refused (`src/mp4/answer.py`, `tests/test_answer.py`) |
| Every component has an abstract base class and can be exchanged without a code change | **Met but for the vector store** | six classes in `src/mp4/base.py`. The vector store has one, but FAISS is its only version and no setting names it. The class for the language model has `structured()`, which returns a checked reply, in place of a method that returns plain text |
| Damaged PDFs and failing model calls do not crash it | Met | a PDF that cannot be read is named and the rest go on (`tests/test_load.py`, `tests/test_pipeline.py`); timeouts, refusals and odd replies become a readable message (`tests/test_answer.py`, `tests/test_app.py`) |

## Experiments and metrics

| Item | Status | Evidence |
| --- | --- | --- |
| At least 12 setups compared | Met | 15 in the grid (3 ways to cut × BM25, and 2 models × dense and hybrid), and 8 more in the trials after it (`results/run-005/`) |
| At least 10 different questions for each | Met | 50 tuning questions for every setup, 50 held-out for the final one |
| Precision@5, Recall@5, MRR and NDCG@5 from labelled passages | Met | `src/mp4/metrics.py`, checked against examples worked by hand (`tests/test_metrics.py`). The labels are the project's own, from text matching and models, and checked in part by the author |
| Best setup: MRR above 0.70 | **Met** | 0.806 |
| Best setup: NDCG@5 above 0.75 | **Not met** | 0.659 |
| Best setup: Recall@5 above 0.80 | **Not met** | 0.613 |
| Best setup: Precision@5 above 0.60 | **Not met** | 0.556 |
| A model scores answers for relevance, accuracy, completeness and citations | Met | GPT-5.4 on 50 tuning and 50 held-out answers (`results/run-005/scores/`, `results/run-007/scores/`). It failed the check for single answers, so it is used for averages only |
| Average answer score above 4.0 | **Met on average, not for completeness** | The author, 20 held-out answers: 4.04 (chance range 3.8 to 4.3). GPT-5.4, all 50: 4.12 (3.99 to 4.24). The margin may be chance. Completeness alone: 2.80 and 2.76 |
| Results saved as JSON with the full settings | Met | every search and answer file in `results/run-*/`, with checksums of the inputs. A score file names the setup that it belongs to |

## Charts

Drawn with Matplotlib, saved as PNG in `results/charts/`, with titles and the targets. Each scale is named in a title or beside its axis.

| Item | Status | Evidence |
| --- | --- | --- |
| Heatmap of the four metrics | Met | `01_metrics_heatmap.png` |
| What each choice is worth | Met | `02_dimension_impact.png` |
| Before and after each change, with the difference | Met | `03_before_after.png` |
| Radar of the answer scores | Met | `04_answer_radar.png` (tuning half) |
| Search time by setup | Met, another form | `05_latency.png` shows the median and the 95th percentile, not a histogram or box plot |
| Hybrid weight | Met | `06_alpha_sweep.png`: 0.3, 0.5 and 0.7 |

## Iteration log and traceability

| Item | Status | Evidence |
| --- | --- | --- |
| Every change with its reason, before, after and difference | Met | [`ITERATION_LOG.md`](../ITERATION_LOG.md) for the search, [`ANSWER-LOG.md`](ANSWER-LOG.md) for the answers. Changes that made things worse are in both |
| Each final choice traces to an experiment | **Met for everything that was varied** | the decision table in [`REPORT.md`](REPORT.md#every-decision-and-its-evidence); `config/final.yaml` lists the trials that led to it. Passage length, overlap, the 30 passages for the reranker and the writing model were set without an experiment |
| A clear winner, explained from the data | **Met in part** | The best setup, recursive cutting with hybrid search, is clearly ahead of meaning alone and narrowly ahead of BM25. Its lead over the next two setups may be chance. The reasons given fit the figures but were not tested |

## Interfaces

| Item | Status | Evidence |
| --- | --- | --- |
| Command line for indexing, asking and evaluating | Met | `scripts/ingest.py`, `scripts/serve.py`, `scripts/evaluate.py` |
| Web page with a settings sidebar | Met | `app.py`: way of cutting, search, model and number of passages; upload of PDFs |
| Answers with citations and a passage viewer | Met | `app.py`, `tests/test_app.py` |

## Documentation

| Item | Status | Evidence |
| --- | --- | --- |
| How to run it from end to end | Met for indexing and asking; described for the evaluation | [`README.md`](../README.md). The evaluation cannot be repeated from this repository, because its questions and labels are not published |
| Comparison report with figures | Met | [`REPORT.md`](REPORT.md) |
| Why some setups did better than others | Met | [`REPORT.md`](REPORT.md#which-choice-mattered-most) |

## Speed and repeatability

| Item | Status | Evidence |
| --- | --- | --- |
| A question takes 5 seconds or less | Met on average | mean 3.6 s; the slowest of 50 took 6.4 s |
| Time to index, index size, memory | Measured | 55 s for 195 PDFs, 12.2 MB, 0.95 GB |
| The same setup twice within 5% | Met | largest change 3.6%, and 4.1% once the passages new to the second run were labelled |

## Choices that differ from the brief's suggestions

- **Passages of up to 200 tokens,** not 512: `all-MiniLM-L6-v2` reads no more than 256.
- **Tokens are counted with that model's own tokenizer,** not `tiktoken`, for the same reason.
- **Cohere's reranker was not used.** Two open models and GPT-5.4 mini were compared instead.
- **No sliding window as a way of its own.** The fixed and recursive ways overlap by 40 tokens.

## Open

| Item | Status |
| --- | --- |
| Whether a demo video is required | Not settled |
