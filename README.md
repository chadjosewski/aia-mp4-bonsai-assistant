# Bonsai assistant: answers from a book, with pages you can check

You ask a question about Bonsai, the openBIM and IFC add-on for Blender. The assistant searches the
book [*Bonsai for Blender: In Practice*](https://bonsai-book.cjosewski.workers.dev/), writes an answer
from what it finds, and names the chapter and page behind each statement. If the book does not cover the
question, it says so.

**Status (31 December 2026):** the assistant works from end to end, on a web page and on the command line,
and its evaluation is finished. **It misses three of its four search targets.** The answers average just above
their target, but they leave out steps. The final figures come from 50 held-out questions, which
no setting was chosen on and which were run once.

- [`docs/REPORT.md`](docs/REPORT.md): why each setting was chosen, what failed, and what to try next
- [`docs/REQUIREMENTS-CHECK.md`](docs/REQUIREMENTS-CHECK.md): the project's checklist, item by item

## Results

### Search

| First 5 passages | Held-out half | Tuning half | Target | On the held-out half |
| --- | --- | --- | --- | --- |
| MRR | **0.806** (0.73 to 0.88) | 0.818 (0.74 to 0.89) | above 0.70 | met |
| NDCG@5 | **0.659** (0.60 to 0.72) | 0.629 (0.57 to 0.69) | above 0.75 | **missed** |
| Recall@5 | **0.613** (0.55 to 0.68) | 0.575 (0.52 to 0.63) | above 0.80 | **missed** |
| Precision@5 | **0.556** (0.50 to 0.61) | 0.536 (0.48 to 0.59) | above 0.60 | **missed** |

Each half has 50 questions. The ranges show how far chance alone could move a figure: 95% of 10,000 random redraws
of the 50 questions fall inside them. With the same labels, a perfect search would reach Precision@5
0.86 and Recall@5 0.935 on the held-out half (0.88 and 0.945 on the tuning half), so the targets were within
reach.

In plain terms: for 49 of the 50 held-out questions at least one of the first five passages helps, and it is usually at or near the
top. But a question has 4.8 relevant passages on average, and the first five hold about three in five of
them.

### Answers

Scores run from 1 to 5. The author scored 20 random held-out answers without seeing the judge's scores.

| | The author, 20 answers | GPT-5.4, the same 20 | GPT-5.4, all 50 held-out | GPT-5.4, 50 tuning |
| --- | --- | --- | --- | --- |
| Relevance | 4.65 | 4.85 | 4.76 | 4.84 |
| Accuracy | 4.20 | 4.30 | 4.58 | 4.60 |
| Completeness | **2.80** | 2.75 | **2.76** | 2.92 |
| Citation quality | 4.50 | 4.45 | 4.38 | 4.70 |
| Average of the four | **4.04** | 4.09 | **4.12** | 4.265 |

The target is an average above 4.0. It is met, narrowly. Completeness on its own is far below 4: the
answers are mostly right, but leave out steps, values or checks that the book gives.

**How far to trust the judge.** GPT-5.4's averages come close to the author's, but it failed the test for single
answers: both had to land on the same side of the target for at least 80% of the answers, and on the held-out
20 that was 75% for the average and 60% for citations. A local model of another family
(Qwen3.5 122B) had failed the same test before it. GPT-5.4 also belongs to the same family as the model that writes the
answers. So read its averages beside the author's, and not its score for any one answer.

### Other checks

| Check | Result | Target | |
| --- | --- | --- | --- |
| Questions the book does not cover, each asked three times | 9 of 10 declined every time (29 of 30 replies) | 9 of 10 | met |
| Time for a question, search and answer | mean 3.6 s, median 3.5 s, worst 6.4 s | 5 s | mean met, worst missed |
| The same setup run twice, with fresh model replies | largest change 3.6% | within 5% | met |
| 20 questions about a single fact, from an earlier project | Recall@5 0.85, MRR 0.57 | none | tuning figure, not held out |
| Building the index | 195 PDFs in 55 s, 12.2 MB on disk | none | |
| Peak memory while answering | 0.95 GB | none | |

Times are from a Windows 11 desktop with a 24-thread Intel processor, with the search models on the
processor. The repeat run also found 11 passages that had no label. Two reviewers judged them
afterwards: one was relevant, and with it the largest change is 4.1%.

### Charts (tuning half)

| | |
| --- | --- |
| ![Retrieval quality of each search setup](results/charts/01_metrics_heatmap.png) | ![What each choice is worth](results/charts/02_dimension_impact.png) |
| ![Each change tried, before and after](results/charts/03_before_after.png) | ![Answer scores](results/charts/04_answer_radar.png) |
| ![Time taken](results/charts/05_latency.png) | ![The weight between meaning and exact words](results/charts/06_alpha_sweep.png) |

## The setup that was kept

| Step | Choice | What it was compared with |
| --- | --- | --- |
| Cut the text into passages | At paragraphs and sentences, up to 200 tokens, 40 of overlap | Equal lengths; where the topic changes |
| Compare meaning | `all-MiniLM-L6-v2`, on your computer | `all-mpnet-base-v2` |
| Search | Half meaning, half exact words (BM25) | Either one alone; weights 0.3 and 0.7 |
| Favour chapters that score well as a whole | Weight 0.4 | 0, 0.2 and 0.8 |
| Put the best passages first | GPT-5.4 mini reads the first 30 and names the best 10 | No reranking; two small models made for reranking |
| Write the answer | GPT-5.4 mini, from those 10 passages | 5 passages; two earlier prompts |

Every part can be exchanged in a settings file (`config/`). The settings in `config/final.yaml` are the ones above.

## Try it

You need Python 3.12 or later, [uv](https://docs.astral.sh/uv/) and an OpenAI API key.

```
uv sync
uv run python scripts/ingest.py data/sample -o cache/my-index
```

The first run downloads the search model. This step needs no key. The answers do, so set yours:

```
export OPENAI_API_KEY="..."        # macOS, Linux
$env:OPENAI_API_KEY = "..."        # Windows PowerShell
```

```
uv run python scripts/serve.py -i cache/my-index -q "How do I set the thickness of a slab?"
uv run streamlit run app.py
```

Without `-q`, `serve.py` keeps asking for questions. On the web page you can also change the search settings, read
every passage behind an answer, and ask about PDFs of your own.

- **This repository holds three sample chapters, not the whole book.** Answers from it are thinner than
  the ones measured above, and many questions will be declined.
- **What leaves your computer.** Your question and up to 30 passages go to OpenAI, from your own PDFs too if you
  upload some. The index and the search models stay on your computer.
- **What it costs.** A question uses about 9,000 input tokens in two calls, just under one US cent at
  [OpenAI's prices](https://openai.com/api/pricing/) of 31 December 2026 (an estimate). The page and `serve.py` stop
  at 1,000,000 input tokens. The limit is in `config/usage.yaml` and the count in `local/usage.json`.

To check the code, run `uv run pytest -q` and `uv run ruff check`. The tests take a few minutes, need no
key and never use the network.

## How it was measured

### The book

Edition v1.7.1 of the author's own book (commit `3934fc0`), without its front matter, images and pages that only list or
sum up others: 195 PDFs, one for each chapter, Reference page or appendix, with 1,472 pages and about 492,000 words. A page
number in a citation is the page inside that chapter's PDF.

### The questions

- **100 broad questions**, 50 to tune on and 50 held out. GPT-5.4 mini wrote them. Each needs points from at least
  three sections of the book, because questions with one short answer cannot show whether a search finds everything.
- **An answer key for each**, with 6 to 10 points and a quote from the book for each point. Claude wrote and
  reviewed the keys. The author checked 50 of them in three rounds and found a problem in 16 of 20, then 8 of 20,
  then 4 of 10. The keys were corrected after each round. Going by the last one, about four in ten of the keys
  that he did not see may still lack a detail.
- **10 questions that the book does not cover**, confirmed by the author, and 20 single-fact questions.

Fifteen questions were reworded while the keys were corrected. No setup had been scored yet.

### Which passages count as relevant

A passage is relevant if it fully states one of a question's five core points. A key has 6 to 10 points,
but counting them all gave a question 9.5 relevant passages on average, and then even a perfect search
could not have reached the Recall@5 target. Four core points were tried before five. This was settled
from the labels alone, before any setup was scored ([how](docs/REPORT.md#the-labels)).

- Two Claude reviewers judged each passage separately, and a third settled the few on which they differed (agreement
  98.6% on the tuning half and 99.5% on the held-out half).
- The author judged 30 of the tuning passages without seeing the labels, and agreed on 27 (90%). In the three others he was
  stricter.

### What to keep in mind

1. **The labels are made by models.** The author checked 30 passages of the tuning half. He checked none of the held-out half,
   and none of the passages that were labelled later, when the trials brought up new ones.
2. **The two halves were labelled differently.** On the tuning half GPT-5.4 mini first set aside passages that it
   found irrelevant. On the held-out half the reviewers read them all.
3. **A passage that nobody judged counts as not relevant.** There were none in the reported runs.
4. **50 questions are few.** The held-out figures are a little higher than the tuning ones, but well inside the range
   of chance.
5. **You cannot repeat the evaluation from this repository.** The keys quote the book at length, and the
   questions, keys and labels are not published. The results are: the figures here come from `results/`,
   and `results/checks/` has the author's checks, as ids and verdicts, and how the labels were made.

## What changed on the way

1. **Fifteen setups compared** (`run-001`): three ways to cut the text, two models for meaning, and three kinds of search.
2. **Weights and small rerankers** (`run-002`): none helped, so none was kept.
3. **Favouring good chapters** (`run-003`): kept at weight 0.4.
4. **GPT-5.4 mini as reranker** (`run-004`): kept. Answers were written and scored for the first time. Two better answer prompts followed.
5. **Everything run again with the final labels** (`run-005`), and ten passages for each answer instead of five. This is the tuning run reported here.
6. **The final setup once more, with fresh replies** (`run-006`), to see how much it varies.
7. **The held-out half, once** (`run-007`).

Each search trial is a row in [`ITERATION_LOG.md`](ITERATION_LOG.md), with its reason and its figures before and after.
The changes to the answers are in [`docs/ANSWER-LOG.md`](docs/ANSWER-LOG.md).

All of it together sent 6.4 million input tokens to OpenAI and got 1.2 million back, about 15 US dollars at the prices of
31 December 2026 (an estimate, `results/usage.json` has the counts).

## What is in this repository

| Path | Contents |
| --- | --- |
| `app.py` | The web page |
| `scripts/` | `ingest.py`, `serve.py` and `evaluate.py`, and the steps of the evaluation: `make_questions.py`, `make_labels.py`, `answer_questions.py`, `judge_answers.py`, `measure_performance.py`, `make_charts.py` |
| `src/mp4/` | One module for each part; `base.py` holds the interfaces that make them exchangeable |
| `config/` | The final setup, the grid and the trials |
| `prompts/` | Every prompt, by version. A version is not changed once a run has used it |
| `data/sample/` | Three chapters as PDFs, with their licence notice |
| `results/` | Every run, with its full settings and the figures for each question; the charts; the checks |
| `docs/` | The report, the checklist, the answer log, and the design and plan |
| `tests/` | About 1,650 tests, all offline |

`uv run python scripts/evaluate.py --help` shows how a grid is run. The command that made the charts:

```
uv run python scripts/make_charts.py results/ -o results/charts/ --run run-005
```

## Licences

Copyright © 2026 Chad Josewski. All rights reserved: the code is here to be read and evaluated. See
[LICENSE](LICENSE).

Material from the book keeps its own licences: the text is
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), and its code samples and the Reference's settings
tables are GPL-3.0-or-later. That covers the sample chapters and the passages quoted in `results/`, where the saved answers
repeat the book's wording in places. [`data/sample/NOTICE.md`](data/sample/NOTICE.md) has the details.
