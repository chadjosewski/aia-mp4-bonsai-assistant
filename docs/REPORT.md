# Report: what was tried, what worked, what failed

31 December 2026. The figures come from `results/`. Unless a line says otherwise, they are from the tuning half
(50 questions) in `results/run-005/`, on which every decision was made. The held-out half was run once, at the
end (`results/run-007/`). The [README](../README.md) has the main results and how they were measured.

"Chance range" means that 95% of 10,000 random redraws of the 50 questions fall inside it. A
difference whose range includes zero may be chance.

## In short

- **MRR is the only search target met.** On the held-out half NDCG@5 is 0.659 (target above 0.75), Recall@5 0.613 (0.80)
  and Precision@5 0.556 (0.60).
- **How to search mattered most.** Meaning and exact words together beat either one alone.
- **The two additions that were kept helped together.** They raised Recall@5 from 0.503 to 0.575. The gain in
  NDCG@5 may be chance, and so may that of the second one alone.
- **Answers are mostly right and mostly incomplete.** The author gave 20 held-out answers 4.20 for accuracy and 2.80
  for completeness. The average of 4.04 is above the target of 4.0, by a margin that may be chance (3.8 to 4.3).
- **The answer judge can be trusted for averages only.**

## Every decision and its evidence

| Decision | Experiment | Evidence |
| --- | --- | --- |
| Cut the text at paragraphs and sentences ("recursive") | grid, 15 setups | mean NDCG@5 0.488, against 0.461 for equal lengths and 0.386 for cuts where the topic changes. The lead over equal lengths may be chance (−0.018 to +0.071) |
| Search by meaning and exact words together ("hybrid") | grid | mean NDCG@5 0.508, against 0.469 for exact words (BM25) and 0.371 for meaning |
| `all-MiniLM-L6-v2` for meaning | grid | chosen for the best single setup, 0.571 against 0.561 (may be chance, −0.013 to +0.033), and for half the search time (21 against 43 ms). On average over the grid `all-mpnet-base-v2` was better: 0.454 against 0.425 |
| Equal weight for meaning and words (alpha 0.5) | trials 1 to 3 | NDCG@5 0.571, against 0.566 at 0.3 and 0.531 at 0.7 |
| No small reranking model | trials 4 and 5 | `ms-marco-MiniLM-L-6-v2` −0.016 and `bge-reranker-base` −0.009 NDCG@5. The second raised MRR by 0.029, but NDCG@5 decides first |
| Favour chapters that score well as a whole, weight 0.4 | trials 6 to 8 | 0.571 to 0.596 at weight 0.2, 0.601 at 0.4, 0.597 at 0.8 |
| GPT-5.4 mini puts the first 30 passages in order | trial 9 | NDCG@5 0.601 to 0.629, Recall@5 0.533 to 0.575, Precision@5 0.492 to 0.536, MRR 0.835 to 0.818 |
| 10 passages for each answer, not 5 | [answer log](ANSWER-LOG.md), step 4 | average answer score 4.175 to 4.265 (+0.09, may be chance, −0.06 to +0.245) |
| Third answer prompt | answer log, steps 2 and 3 | 4.04 to 4.175 against the second prompt (+0.135, may be chance, −0.015 to +0.28). Only the gain in citation quality is clear: 4.34 to 4.64 (+0.08 to +0.52) |
| GPT-5.4 as judge, for averages only | three checks against the author | see [the judge](#the-answer-judge) |

The rule for the search trials was set beforehand: a change stays if NDCG@5 rises, or if it ties and MRR rises. Each trial
changes one part of the setup kept so far, and has its row in [`ITERATION_LOG.md`](../ITERATION_LOG.md). Trial 2 is the setup as it
was, for comparison.

**Not compared with anything:** passages of 200 tokens (the smaller model reads no more than 256), an overlap of 40, 30 passages
for the GPT reranker, and GPT-5.4 mini as the model that writes. They were set without an experiment. The 30 passages were chosen after a look at the tuning half, the other three beforehand.

## Which choice mattered most

The way to search. Between its best and worst kind the mean NDCG@5 of the grid differs by 0.138, between the ways to cut
the text by 0.102, and between the two models for meaning by 0.029, in favour of the one that was not chosen.

**Why hybrid wins.** Exact words alone beat meaning alone with every way of cutting. The book's questions name panels, buttons and
classes such as `IfcWall`, and those names stand in the text. Meaning adds passages that say it in other words. This is
a likely reason, but it was not tested. In the best setup, hybrid is ahead of BM25 by 0.047 (0.004 to 0.091) and of
meaning alone by 0.187 (0.123 to 0.251).

**Why recursive cutting may win.** It is clearly ahead of cutting where the topic changes (+0.102, 0.059 to 0.146). Against equal lengths
it is clearly ahead in the setup that won (+0.063, 0.013 to 0.114) and with exact words alone (+0.057, 0.006 to 0.107). With meaning alone, equal
lengths did slightly better.
All three ways keep a passage to 200 tokens, since `all-MiniLM-L6-v2` reads no
more than 256. What differs is where they cut (`results/checks/passage-sizes.json`):

| | Passages | Median length | End at a sentence |
| --- | --- | --- | --- |
| Equal lengths | 4,712 | 200 tokens | 12% |
| Recursive | 4,873 | 182 tokens | 45% |
| Where the topic changes | 6,085 | 116 tokens | 72% |

Equal lengths break most steps in the middle. Cutting where the topic changes keeps sentences whole, but its
passages are short and do not overlap, so a passage more often holds only part of a point. Recursive cutting sits between the two. This fits
the figures, but was not tested.

**The winner of the grid is not a clear one.** The best setup leads the same setup with the other model by 0.010, and equal
lengths with `all-mpnet-base-v2` by 0.039 (−0.014 to +0.094). Both may be chance. Its lead over BM25 alone, over meaning alone, and over
the other ways of cutting with the same model is outside the range of chance, though it was picked as the best of 15, which flatters it.

Labels were added for the recursive passages when the trials brought up new ones, and not for the other two ways. That made the figures
of the recursive setups slightly lower, not higher.

## Were the extras worth it?

| Search | NDCG@5 | MRR | Recall@5 | Precision@5 | Precision in the first 3 | Time for one search, median |
| --- | --- | --- | --- | --- | --- | --- |
| A. Best setup of the grid | 0.571 | 0.822 | 0.503 | 0.468 | 0.533 | 21 ms |
| A with `ms-marco-MiniLM-L-6-v2` on the first 20 (dropped) | 0.555 | 0.812 | 0.480 | 0.440 | 0.567 | 208 ms |
| A with `bge-reranker-base` on the first 20 (dropped) | 0.561 | 0.852 | 0.477 | 0.440 | 0.553 | 1.46 s |
| B. A with good chapters favoured, weight 0.4 (kept) | 0.601 | 0.835 | 0.533 | 0.492 | 0.587 | 23 ms |
| B with GPT-5.4 mini on the first 30 (kept) | 0.629 | 0.818 | 0.575 | 0.536 | 0.640 | 1.13 s |

- **Favouring good chapters** costs nothing and helped: +0.030 NDCG@5 (0.003 to 0.063). The passages that answer a question often
  stand in one chapter.
- **The GPT reranker** added 0.028 NDCG@5, which may be chance (−0.039 to +0.095). It costs a paid call of about 6,000 tokens and
  about a second for each question. It was kept because the rule set beforehand says so.
- **Both together** against the best setup of the grid: Recall@5 +0.072 (0.006 to 0.139), Precision@5 +0.068 (0.008 to
  0.128), NDCG@5 +0.058 (−0.011 to +0.127), MRR −0.004. NDCG@5 rose on 30 questions and fell on 19.
- **The small rerankers** did not raise NDCG@5 and were dropped. All their differences may be chance: slightly better in the first three
  places, slightly worse in the first five. A possible reason, not tested: they are trained to find one passage that answers a
  question, and these questions need several.

## Why the search targets were missed

The index seems to hold what is needed, and the question does not lead to it. When the same index is searched with a question's core
points in place of the question, it reaches NDCG@5 0.88, Recall@5 0.82 and Precision@5 0.74. That was a quick trial, noted in
`results/checks/labels.json` without a run file. It flatters the index, because the core points also decide what is
relevant, and no user could ask that way. The first ten passages of the final setup hold 76% of the relevant ones, against 58% in the first five. So most are
found, and ranked too low.

The held-out half came out slightly better than the tuning half on NDCG@5, Recall@5 and Precision@5. The differences are well inside
chance, and part of them may come from the way the two halves were labelled.

## Why answers are incomplete

The author's view is that the book is a cause: it spreads what belongs together over several pages. An answer key of the tuning half
has 8.6 points on average, from 4.0 sections on 3.8 pages (`results/checks/answer-key-spread.json`).

| Pages the points stand on | Questions | Share of the points in the first 5 passages | Completeness, 5 passages (`run-004`) | Completeness, 10 passages (final setup) |
| --- | --- | --- | --- | --- |
| 1 to 3 | 22 | 77% | 3.05 | 3.00 |
| 4 or 5 | 25 | 57% | 2.76 | 2.96 |
| 6 or more | 3 | 37% | 2.00 | 2.00 |

**With five passages the spread seemed to matter.** Completeness fell with the number of pages (correlation −0.28), and went
more closely with the share of the points that the passages held (0.69). For about 15 of the 50 questions no choice of five passages could
hold every point. So the limit was raised to ten, which hold 80% of the points instead of 65%.

**With ten passages the number of pages hardly matters any more,** outside the three questions that reach over six pages or more. How many
points the passages hold still does (correlation 0.47). Yet completeness as a whole rose only from 2.84 to 2.92, which may be chance. For 18
questions the ten passages held every point, and their answers still averaged only 3.17. So the model leaves out points that it has in front of
it. A complete answer would fit in the length it writes: its answers have a median of 188 words, and the full reference answers 187 (counted
from the unpublished keys).

## Where it fails

Three of the weakest questions of the tuning half, with NDCG@5 between 0.15 and 0.17:

| Question | What the search did | What the answer did |
| --- | --- | --- |
| How to check that a linked model is in the right place (q046) | One of 5 relevant passages in the first ten. It stayed with the chapter on linking models. Most of the checks stand in three others | Said wrongly that the book has no check after a correction. Accuracy 3, completeness 2 |
| How to assign an element to a task and work out its duration (q024) | Two of 4 in the first ten. Descriptions of the panels in the Reference took the place of the steps in the chapter | Assigned the element as an input of the task. It has to be an output. Accuracy 2, completeness 2 |
| How to verify a crossing of pipes in a film, a map and an atlas (q081) | One of 5 in the first ten. It found neighbouring exercises in the same two chapters | Described those exercises instead. Nothing it says is wrong, but most of what was asked is missing. Completeness 2 |

They show three kinds of failure: the points are spread over several chapters, the Reference crowds out the instructions, and the book
has several worked examples that look alike. The author's remarks on the held-out answers name the same things: missing
steps and values, and steps from another example.

**Questions that the book does not cover.** The final setup declined 29 of 30. The one it answered asked how to walk through a model in
a virtual reality headset; it explained walking through the model on the screen.

## The answer judge

The test, set beforehand: against 20 answers scored blind by the author, at least 80% of the scores within 1 point, and at least 80% on
the same side of 4 (above it, or not), for each criterion and for the average.

| Judge, and the author's 20 answers | Relevance | Accuracy | Completeness | Citations | Average | Passed |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5 122B, first 20 | **70%** | **55%** | 95% | **70%** | 80% | no |
| GPT-5.4, second 20 | 80% | **70%** | 100% | **65%** | **70%** | no |
| GPT-5.4, 20 held-out answers | 85% | 80% | 100% | **60%** | **75%** | no |

The table shows the share on the same side of 4. Within 1 point all three checks passed, with 80% or more on everything. The averages stay close:
on the held-out 20 the largest difference is 0.20, for relevance. That is why GPT-5.4 is used for averages and for nothing else, with the
author's own scores beside it. The design had asked for more: a judge's scores were to be reported only once it agreed with the author. None did,
and the author decided on this use instead.

- GPT-5.4's prompt was changed on the first 20 answers, so its result there is no evidence and is not in the table.
- It belongs to the same family as the model that writes the answers. The plan was a judge from another family.
- The first two sets were drawn from every level of the judge's scores. That is fair for this test, but their averages say nothing about all
  50 answers. The held-out 20 were drawn at random.

## The labels

What counts as relevant was changed three times before any setup was scored. The test was what a perfect search could reach, worked out
from the labels alone: at least 0.75 for Precision@5 and 0.90 for Recall@5.

| A passage is relevant if it states | Judged by | Best possible Precision@5 and Recall@5 | |
| --- | --- | --- | --- |
| any point of the key | GPT-5.4 mini | 1.00 and 0.56 | too many relevant passages for 5 places |
| one of 4 core points | GPT-5.4 mini | 0.91 to 0.95 and 0.84 to 0.85 | the model was too generous: reviewers confirmed 30 of 126 |
| one of 4 core points | two Claude reviewers | from 0.74 to 0.79 and from 0.97 to 0.99 | Precision@5 below the limit of 0.75 for one way of cutting |
| **one of 5 core points** | two Claude reviewers | from 0.85 to 0.88 and from 0.93 to 0.97 | used |

Later the trials added labels, and the best possible figures moved to 0.88 and 0.945 for the recursive passages. A passage that holds
the quote of a core point counts as relevant without a review; on the held-out half those are 191 of 238.

The core points were picked without looking at any search result. No question was dropped for being hard. Still, the number five was chosen
so that the targets could be reached, and with another number the scores would differ. All points of a key still count when an
answer is scored.

## Differences from the plan

- **Book edition.** The design named v1.4. The author chose the current edition, v1.7.1.
- **Answer keys** have 6 to 10 points. Planned were 3 to 6.
- **Two limits were missed, and handled in another way than planned.** The plan was to write all the questions anew if the author found more than 2 of
  20 wrong, or if a perfect search could not reach the targets. Instead the answer keys were rewritten and the questions kept, 15 of them
  reworded. And what counts as relevant was narrowed from any point of a key to five core points. The author approved the narrower rule, and going
  on after the last check of the keys.
- **Labels.** Planned as a language model's work alone. Two reviewers were added when the model proved too generous.
- **Two additions to the search** (favouring chapters, the GPT reranker) were not in the plan. The author approved them after
  the planned trials had all been dropped.
- **Ten passages for each answer.** Planned were five.
- **Cohere's reranker** was in the plan and was taken out, unused.
- **Judge.** Planned as a local model of another family, to be reported only once it agreed with the author. It failed, GPT-5.4 failed too, and
  the author approved GPT-5.4 for averages only.
- **Token limit.** Planned at 5 million input tokens. The author raised it, and 6.4 million were used.
- **Files.** `corpus.py` became `curate.py` and `render.py`, and the speed figures are in `results/run-005/performance.json`.
- **Single-fact questions** were planned for the held-out run. They had been seen while tuning, so they are given as a tuning figure
  only.

## What to try next

These are ideas, not results.

1. **Search once for each part of a question.** The gap between searching with the question and with its core points is the largest one found.
   A simple split at commas and "and" did not help in a quick trial; a language model could split better.
2. **Ask the model for a list of points first, and the answer second,** to stop it from condensing.
3. **Keep the Reference and the chapters apart,** and take passages from both.
4. **Give each passage the headings above it,** so that similar examples can be told apart. The chapter's title alone did
   not help in a quick trial.
5. **More questions and more blind checks by the author,** above all of the held-out labels. With 50 questions, changes of 0.03 cannot be told
   from chance.
