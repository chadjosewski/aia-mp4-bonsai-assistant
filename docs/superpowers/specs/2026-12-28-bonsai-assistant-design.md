# Bonsai assistant: design

> **A record of the plan, not of the result.** What was built differs in places, among them the book edition, the
> labels, two additions to the search and the judge. See "Differences from the plan" in [the report](../../REPORT.md#differences-from-the-plan).

Date: 2026-12-28. Project: Mini Project 4 (P2-03, aia-plan issue #11).

**Approved by Chad on 2026-12-28:** broad multi-passage questions, and the design as presented in chat.
**Changed since that approval, awaiting his decision:** the book edition (see "Corpus").

## Intent

Answer a Bonsai user's question from Chad's book, *Bonsai BIM for Blender*, with sources the user can
check. This is the working core of the Bonsai chatbot, one deliberately finite component of the AEC
platform. It follows the curated corpus (MP1) and the retrieval benchmark (MP3).

## Goals

- Every part can be swapped from a config file: chunker, embedding model, retriever, reranker, LLM.
- A command line for ingesting, asking and evaluating, and a Streamlit page for asking.
- Measured choices: each setting in the final system traces to a recorded experiment.

| Measure | Target |
| --- | --- |
| Recall@5 | above 0.80 |
| Precision@5 | above 0.60 |
| MRR | above 0.70 |
| NDCG@5 | above 0.75 |
| Answer scores (relevance, accuracy, completeness, citation quality; 1 to 5) | average above 4.0 |
| Time per question | 5 s or less |
| Same configuration run twice | every metric within 5% |

## Non-goals

Chat memory, user accounts, deployment, driving Blender, routing through the governance gateway.

## Anti-goals

- Meeting a target by dropping questions after seeing how search did on them.
- Confident answers to things the book does not cover.
- Presenting a judge as reliable without checking it against Chad's own labels.

## Corpus

**Proposed: v1.4** (commit `910f455`), the pack already curated and reviewed: 523 chapter sections and
277 Reference sections. The chat design said v1.6.0, with only new or changed sections to review.
Measured on December 28, that does not hold:

| | v1.4 | v1.6.0 |
| --- | --- | --- |
| Markdown pages under `docs/` | 100 | 384 |
| Size | 1,414 KB | 6,804 KB |
| Pages unchanged from v1.4 | | 3 |

Moving to v1.6.0 means curating and reviewing almost a whole new book first. v1.4 also keeps results
comparable with MP3. The pipeline reads any folder of PDFs, so a later edition is a data change.

The 674-page v1.4 PDF is split at its chapter and Reference-page titles into one PDF each (about 78), so
a citation names a chapter file and a page. The book's licence notice travels with the files.

## Approaches considered

| Approach | Trade-off | |
| --- | --- | --- |
| **A. Broad questions whose answers use 3 to 6 passages** | All targets reachable; needs new questions, labels and spot checks | **Chosen by Chad** |
| B. Whole section counts as relevant, chunks of about 128 tokens | No new labels; Precision@5 cannot exceed about 0.61 even with perfect search | |
| C. The supplied arXiv benchmark | Labels supplied; leaves the Bonsai path | |

Why MP3's questions cannot be reused as the main set: they average 1.3 to 1.6 relevant passages, which
caps Precision@5 at about 0.31.

## Questions and relevance

- 100 broad questions, 50 for tuning and 50 held out. Each has a reference answer made of 3 to 6 key
  points. Every key point names a different section and carries an exact quote from it.
- A passage is relevant if it fully states at least one key point. An LLM labels a pool of candidates
  for each chunker; passages outside the pool count as not relevant, and the README says so.
- **Ceiling check before any comparison:** from the labels alone, compute the best Precision@5 and
  Recall@5 a perfect search could reach. If the tuning half falls below 0.75 or 0.90, the question
  prompt is revised and the whole set regenerated. Single questions are never removed.
- 20 single-fact questions from MP3 are reported separately (Recall@5 and MRR), so the choice of broad
  questions stays visible.
- 10 questions the book does not answer, each asked three times.

## Method

- Chunkers: fixed-size, recursive, semantic (embedding breakpoints). All stay at 200 tokens or fewer,
  because `all-MiniLM-L6-v2` cuts input at 256 word pieces.
- Embeddings: `all-MiniLM-L6-v2` (fast) and `all-mpnet-base-v2` (quality), run locally.
- Retrieval: BM25, dense and hybrid. That gives 15 distinct setups (3 x 2 x 2, plus 3 BM25).
- Improvements are tried one at a time on the tuning half: hybrid weights 0.3, 0.5 and 0.7, then two
  cross-encoder rerankers. The rule is NDCG@5 first, MRR second. The held-out half is run once.
- Answers: GPT-5.4 mini, numbered citations checked in code, and an explicit "not covered" outcome.
- Answer judge: a local Qwen model, a different family from the answer model. Its scores are reported
  as the result only after it agrees with Chad's blind scores on 20 answers.

## Constraints

- Only the book, which is public, is sent to the hosted API. No former-employer material.
- Model runs, pushes and publication each need Chad's go. Every step is a commit, run outputs included.
- Code is all rights reserved; the book's text stays CC BY-SA 4.0 and its code samples GPL-3.0.

## Calls made here, for Chad to correct

- The split into chapter PDFs, the 200-token cap, and the ceiling-check thresholds.
- "Agrees" for the answer judge means within 1 point on at least 80% of scores, and the same side of
  4.0 on at least 80% of answers.
- "Not covered" passes at 9 of 10 questions declined in all three repeats.
- A cap of 5 million hosted input tokens for the project. Rough need: 2.5 million (an estimate).

## Open

1. Edition: v1.4 or v1.6.0.
2. Which local Qwen model and address the answer judge uses. The llama-server found running on the
   workstation asks for a key, so its model was not identified.
3. Whether a demo video is required (Chad is asking on December 30).
4. Current GPT-5.4 mini prices, to be looked up before the first paid run.
5. New dates for MP4 and for P2-05.
