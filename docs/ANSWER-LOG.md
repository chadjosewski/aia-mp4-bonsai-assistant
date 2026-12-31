# Answer log

Changes to how answers are written and scored. The search trials are in
[`ITERATION_LOG.md`](../ITERATION_LOG.md), which the evaluation script writes. This log is written by hand from the
files it names.

All of it is on the tuning half, with the search of the final setup. Figures are relevance / accuracy /
completeness / citation quality, and then the average of the four. In brackets behind a difference is the range that 95% of 10,000 random redraws of
the questions give. If it includes zero, the difference may be chance. Each step was run on 30 December 2026.

| No. | Change | Reason | Before | After | Difference | Kept |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Judge: Qwen3.5 122B with `answer_judge_v1`, to GPT-5.4 with `answer_judge_v2` (after a try of Qwen with it, which did worse) | Qwen failed the check against the author's 20 scores. It took off marks for accuracy and citations when something was only missing | Qwen on those 20: 4.40 / 3.65 / 2.65 / 4.25, average 3.74 | GPT-5.4 on the same 20: 4.85 / 4.50 / 2.30 / 4.45, average 4.025. The author: 4.65 / 4.40 / 2.35 / 4.65, average 4.01 | not a change in the answers | yes, for averages only: it later failed its own check on 20 other answers |
| 2 | Answer prompt `v1` to `v2`: give every step, place and value | Completeness was the weakest score, for the author too (2.35) | same 20 questions, GPT-5.4: 4.85 / 4.50 / 2.30 / 4.45, average 4.025 | 4.65 / 3.90 / 2.70 / 4.25, average 3.875 | −0.20 / −0.60 / +0.40 / −0.20, average −0.15 (−0.35 to +0.06) | as a step to `v3` |
| 3 | Answer prompt `v2` to `v3`: check that a passage is about the thing asked, and never claim that nothing more is needed | About half of the 17 answers with an accuracy score below 4 (counted by reading them, not saved) said wrongly that the book gave no further steps. `v2` had asked for a note on what the passages leave out | all 50: 4.82 / 4.22 / 2.78 / 4.34, average 4.04 | 4.74 / 4.48 / 2.84 / 4.64, average 4.175 | −0.08 / +0.26 / +0.06 / +0.30, average +0.135 (−0.015 to +0.28) | yes |
| 4 | Passages for each answer: 5 to 10 | The first 5 passages held 65% of the points of a key, and the first 10 held 80% | all 50: 4.74 / 4.48 / 2.84 / 4.64, average 4.175 | 4.84 / 4.60 / 2.92 / 4.70, average 4.265 | +0.10 / +0.12 / +0.08 / +0.06, average +0.09 (−0.06 to +0.245) | yes |

Where the figures come from:

- 1: `results/run-004/scores/` (Qwen's scores and the author's) and `results/checks/judge-tuning.json`
- 2: `results/checks/judge-tuning.json` (before) and `results/run-004/scores-v2/` (after, the same 20 questions)
- 3: `results/run-004/scores-v2/` and `scores-v3/`
- 4: `results/run-004/scores-v3/` and `results/run-005/scores/`

What the steps taught:

- **More detail seemed to bring more mistakes.** Step 2 raised completeness (+0.15 to +0.65) and lowered accuracy (−1.20 to 0.00). Step 3 brought
  accuracy back up (−0.06 to +0.58) and clearly raised citation quality (+0.08 to +0.52).
- **More passages did not make the answers complete.** Step 4 put 80% of a key's points in front of the
  model instead of 65%, and completeness rose by 0.08 (−0.12 to +0.28). The model
  seems to leave out points that it has read.
- **Questions that the book does not cover** were asked with `v3` only: 29 of 30 declined with 5 passages, and 29 of 30 with
  10. The one that slipped through was a different question each time.
- **The judge's own spread was not measured.** No set of answers was scored twice by the same judge and prompt, so
  part of the differences in this table may come from the judge.
