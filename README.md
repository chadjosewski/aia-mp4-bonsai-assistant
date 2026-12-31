# Bonsai assistant: answers from a book, with pages you can check

You ask a question about Bonsai, the openBIM and IFC add-on for Blender. The assistant searches the
book [*Bonsai for Blender: In Practice*](https://bonsai-book.cjosewski.workers.dev/), writes an answer
from what it finds, and names the chapter and page behind each statement. When the book does not cover a
question, it is meant to say so, and in the tests it did 29 times out of 30.

**Status (31 December 2026):** the assistant works from end to end, on a web page and on the command line,
and its evaluation is finished. **It misses three of its four search targets.** The answers average just above
their target, by a margin that may be chance, and they leave out steps. The final figures come from 50
held-out questions, which were kept aside while the settings were chosen and were then run once.

It follows two earlier projects on the same book: [Bonsai help Q&A](https://github.com/chadjosewski/aia-mp1-bonsai-qa),
which made and checked help questions, and the [Bonsai retrieval benchmark](https://github.com/chadjosewski/aia-mp3-bonsai-rag),
which compared search settings.

## At a glance

| | |
| --- | --- |
| **Problem** | Answer questions about a technical book with sources that a reader can check, and find out which search settings do it best |
| **Status** | Complete (31 December 2026). It runs on your own computer, as a web page and on the command line. It is not a deployed service |
| **Data** | *Bonsai for Blender: In Practice* v1.7.1 as 195 PDFs with 1,472 pages, and 100 questions with answer keys |
| **Stack** | Python, PyMuPDF, sentence-transformers, FAISS, BM25, GPT-5.4 mini, Instructor, Pydantic, Streamlit |
| **Evaluation** | 15 search setups and 8 changes compared on 50 questions; the final one run once on 50 held-out questions; 20 of those answers scored blind by the author |
| **Result** | Held-out MRR 0.806 meets its target. NDCG@5 0.659, Recall@5 0.613 and Precision@5 0.556 miss theirs. The author's scores for the answers average 4.04 of 5, with 2.80 for completeness. A question takes 3.6 s on average |
| **More** | [Report](docs/REPORT.md): why each setting was chosen, what failed, what to try next · [Requirements check](docs/REQUIREMENTS-CHECK.md): the checklist, item by item |

## Results

### Search

The search is scored on the passages it puts first, each marked beforehand as relevant to the question or not:

- **MRR:** how near the top the first relevant passage stands. 1 means always in first place.
- **Precision@5:** the share of the first five passages that are relevant.
- **Recall@5:** the share of all relevant passages that are among the first five.
- **NDCG@5:** like the two above in one figure, with more credit for a relevant passage higher up.

| | Held-out half | Tuning half | Target | On the held-out half |
| --- | --- | --- | --- | --- |
| MRR (first 10 passages) | **0.806** (0.73 to 0.88) | 0.818 (0.74 to 0.89) | above 0.70 | met |
| NDCG@5 | **0.659** (0.60 to 0.72) | 0.629 (0.57 to 0.69) | above 0.75 | **missed** |
| Recall@5 | **0.613** (0.55 to 0.68) | 0.575 (0.52 to 0.63) | above 0.80 | **missed** |
| Precision@5 | **0.556** (0.50 to 0.61) | 0.536 (0.48 to 0.59) | above 0.60 | **missed** |

The settings were chosen on the 50 questions of the tuning half. The 50 of the held-out half were used once, at the end.
The ranges show how far chance alone could move a figure: 95% of 10,000 random redraws of the 50 questions fall
inside them. A perfect search would reach Precision@5 0.86 and Recall@5 0.935 on the held-out half (0.88 and 0.945
on the tuning half), so the targets were within reach.

In plain terms: for 49 of the 50 held-out questions at least one of the first five passages is relevant, usually at or near the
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

The target is an average above 4.0. **The held-out averages are above it, but the margin may be chance:** the ranges are
3.8 to 4.3 for the author's 20 answers and 3.99 to 4.24 for GPT-5.4's 50. Completeness on its own is far below 4. The
answers are mostly right, but leave out steps, values or checks that the book gives.

**How far to trust the judge.** The plan was to report a judge only if it agreed with the author. None did.
GPT-5.4's averages come close to his, but it failed the test for single
answers: both had to land on the same side of the target for at least 80% of the answers, and on the held-out
20 that was 75% for the average and 60% for citations. A local model of another family
(Qwen3.5 122B) had failed the same test before it. GPT-5.4 also belongs to the same family as the model that writes the
answers. So the author decided to give its averages beside his own scores, and to
use it for nothing else.

### Other checks

All with the final setup. The times and the repeat run are from the tuning half.

| Check | Result | Target | |
| --- | --- | --- | --- |
| Questions the book does not cover, each asked three times | 9 of 10 declined every time (29 of 30 replies) | 9 of 10 | met |
| Time for a question, search and answer | mean 3.6 s, median 3.5 s, worst 6.4 s | 5 s | mean met, worst missed |
| The same setup run twice, with fresh model replies | largest change 3.6% | within 5% | met |
| 20 questions about a single fact, from the retrieval benchmark | Recall@5 0.85, MRR 0.57 | none | tuning figure, not held out |
| Building the index | 195 PDFs in 55 s, 12.2 MB on disk | none | |
| Peak memory, building the index included | 0.95 GB | none | |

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

Passage length, overlap, the 30 passages that the reranker reads and the model that writes were set without an
experiment. All the parts above can be exchanged in a settings file (`config/`); `config/final.yaml` holds this setup. The
store for the search vectors (FAISS) has an interface too, but only this one version.

## Try it

You need Python 3.12 or later, [uv](https://docs.astral.sh/uv/) and, for answers, an OpenAI API key. Clone this repository,
open a terminal in its folder, install the packages and build an index from the sample chapters:

```
uv sync
uv run python scripts/ingest.py data/sample -o cache/my-index
```

`uv sync` fetches PyTorch, which is a large download. The second command fetches the search model the first time and
can take a minute or two. Neither needs a key.

Then set your key. On macOS or Linux:

```
export OPENAI_API_KEY="..."
```

In Windows PowerShell:

```
$env:OPENAI_API_KEY = "..."
```

Ask on the command line, or open the web page:

```
uv run python scripts/serve.py -i cache/my-index -q "How do I set the thickness of a slab?"
uv run streamlit run app.py
```

Without `-q`, `serve.py` keeps asking for questions. The web page builds an index of its own. There you can also change the
search settings, read every passage behind an answer, and ask about PDFs of your own. Without a key the page still
searches, but writes no answers.

- **This repository holds three sample chapters, not the whole book.** Answers from it are thinner than
  the ones measured above, and many questions will be declined. The PDFs of the whole book are not published here,
  and neither is the curated text that `scripts/build_pdfs.py` makes them from. The book itself is
  [free to read online](https://bonsai-book.cjosewski.workers.dev/).
- **What leaves your computer.** Your question and up to 30 passages go to OpenAI, from your own PDFs too if you
  upload some. The index and the search models stay on your computer.
- **What it costs.** A question uses about 9,000 input tokens in two calls, just under one US cent at
  [OpenAI's prices](https://openai.com/api/pricing/) of 31 December 2026 (an estimate). The page and `serve.py` stop
  at 1,000,000 input tokens. The limit is in `config/usage.yaml` and the count in `local/usage.json`.

To check the code, run `uv run pytest -q` and `uv run ruff check`. The tests take about seven minutes, need no
key and never use the network. On Windows some are skipped, most of them because a library for making PDFs is missing there.

## How it was measured

### The book

Edition v1.7.1 of the author's own book (commit `3934fc0`), without its front matter, images and pages that only list or
sum up others: 195 PDFs, one for each chapter, Reference page or appendix, with 1,472 pages and about 492,000 words. A page
number in a citation is the page inside that chapter's PDF.

### The questions

- **100 broad questions**, 50 to tune on and 50 held out. GPT-5.4 mini wrote them. Each needs points from at least
  three sections of the book, because questions with one short answer cannot show whether a search finds everything.
- **An answer key for each**, with 6 to 10 points and a quote from the book for each point. Claude wrote and
  reviewed the keys. The author checked the 50 keys of the tuning half in three rounds and found a problem in 16 of 20,
  then 8 of 20, then 4 of 10. All three were over the limits set for them (2 of 20, and then 1 of 10). All 100 keys
  were rewritten after the first round and gone over again after the second. After the third, the four keys were corrected, and the
  author chose to go on and to report the rates. **He checked no key of the
  held-out half.** Going by the last round, about four in ten of those may lack a detail, though ten keys are too few to
  say this closely (12% to 74%).
- **10 questions that the book does not cover**, confirmed by the author, and 20 single-fact questions.

Fifteen questions were reworded while the keys were corrected. No setup had been scored by then.

### Which passages count as relevant

A passage is relevant if it fully states one of a question's five core points. A key has 6 to 10 points,
but counting them all gave a question 9.5 relevant passages on average, and then even a perfect search
could not have reached the Recall@5 target. Four core points were tried before five. This was settled
from the labels alone, before any setup was scored ([how](docs/REPORT.md#the-labels)).

- **A passage that holds the quote of a core point word for word counts as relevant without a review.** On the held-out half that
  is 191 of the 238 relevant passages (80%).
- Two Claude reviewers judged the other passages separately, and a third settled the few on which they differed. They agreed on
  98.6% in the first round of the tuning half and on 99.4% on the held-out half.
- The author judged 30 of the tuning passages without seeing the labels, and agreed on 27 (90%). In the three others he was
  stricter.

### What to keep in mind

1. **The labels come from models and from text matching.** The author checked 30 passages of the tuning half. He checked none of
   the held-out half, and none that were labelled later, when the trials brought up new ones.
2. **The two halves were labelled differently.** On the tuning half GPT-5.4 mini first set aside passages that it
   found irrelevant. Of 40 of those, checked later, none was relevant, which still allows for up to about 9%. On the held-out half
   nothing was set aside.
3. **A passage that nobody judged counts as not relevant.** There were none in the reported runs.
4. **50 questions are few.** On the held-out half three figures are a little higher than on the tuning half and MRR is a little lower,
   all well inside the range of chance.
5. **You cannot repeat the evaluation from this repository.** The keys quote the book at length, and the
   questions, keys and labels are not published. The results are: the figures here come from `results/`,
   and `results/checks/` has the author's checks, as ids and verdicts, and how the labels were made.

## What changed on the way

1. **Fifteen setups compared** (`run-001`): three ways to cut the text, two models for meaning, and three kinds of search.
2. **Weights and small rerankers** (`run-002`): none helped, so none was kept.
3. **Favouring good chapters** (`run-003`): kept at weight 0.4.
4. **GPT-5.4 mini as reranker** (`run-004`): kept. Answers were written and scored for the first time. A second prompt seemed to make them
   fuller and less accurate, and a third more accurate again.
5. **Ten passages for each answer instead of five** (`run-005`), and everything run once more. This is the tuning run reported here.
6. **The final setup once more, with fresh replies** (`run-006`), to see how much it varies.
7. **The held-out half, once** (`run-007`).

Each search trial is a row in [`ITERATION_LOG.md`](ITERATION_LOG.md), with its reason and its figures before and after.
The changes to the answers are in [`docs/ANSWER-LOG.md`](docs/ANSWER-LOG.md).

All of it together sent 6.4 million input tokens to OpenAI and got 1.2 million back, about 15 US dollars at the prices of
31 December 2026. That is an estimate: `results/usage.json` counts the tokens, but not which of the two models they went to. The work that
Claude did on the keys and labels is not in it.

## What is in this repository

| Path | Contents |
| --- | --- |
| `app.py` | The web page |
| `scripts/` | `ingest.py`, `serve.py` and `evaluate.py`, and the steps of the evaluation: `make_questions.py`, `make_labels.py`, `answer_questions.py`, `judge_answers.py`, `measure_performance.py`, `make_charts.py` |
| `src/mp4/` | One module for each part; `base.py` holds their interfaces |
| `config/` | The final setup, the grid and the trials |
| `prompts/` | The prompts, by version. A version is not changed once a saved run has used it |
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
