# Aldarion Training Notes

Working log for debugging the training loop. Read this before continuing work on it.

## Goal

A self-play -> training -> evaluation loop that produces steadily stronger models, not models
that beat their predecessor and then lose to older ones.

## Original symptom

The system ran for about a week and kept promoting models, but in matches between all the
promoted models the results looked like noise.

## Status

The loop was rebuilt and a new run was started from a random model on 2026-12-18. **It is not
yet shown that the regression is solved.** Judge it by the `PROGRESS` lines in
`logs/evaluation.log` and by `python -m src.run tournament`, not by the number of promotions.

### First night (2026-12-19, 10:00)

- 21 promotions in 18 hours without a rejection. New champions score 82-88% against the one 5
  generations earlier, so the promotions are not noise so far.
- Against `material`: 0% up to generation 11, 13% at generation 21, flat over the last four.
- Removing an own piece from an opening position lowers generation 21's value by 0.24 (queen),
  0.11 (rook), 0.07 (knight) and 0.04 (pawn). Generation 5 barely noticed.
- 0% against `material` early on is no sign of a bug: the same search with a perfect material
  count as value and a uniform policy also scores only 0-3% with 100-400 simulations.

## What was wrong

Measured or demonstrated:

- Promotion was close to a lottery. With 64 games and a 55% threshold, an equally strong
  candidate passed roughly 15-24% of the time, depending on the draw rate.
- Only 48 of the 64 evaluation games were distinct once the 24 fixed openings were used.
- A crash during an evaluation game was scored as a draw.
- Past positions were encoded from alternating perspectives.
- Every self-play checkmate was counted as a black win in the statistics.

Found by reading the code:

- An unreadable best model was treated as missing and replaced by a random one.
- Evaluation ignored its `c_puct`, and several other settings did nothing.
- The search could not see repetitions.
- Training restarted from the best model for each candidate, so small gains were lost.
- Restarting the training worker reused model names.
- Evaluation started from Chess960 positions while training used standard chess (fixed before
  the rebuild, as were the duplicated board in the history and the evaluation game IDs).

It is not known how much each of these contributed, because the old models no longer exist.

## Value overfitting

All positions of a game share one result, so training on them repeatedly teaches the value head
to recognize games. With 4 samples per position it did worse on new games than always guessing
the average. Networks trained from scratch on the same data, tested on held-out games
(guessing scores 0.466):

| Samples per position | Value loss | Policy loss |
|---|---|---|
| 0.25 | 0.459 | 3.039 |
| 0.5 | 0.492 | 3.038 |
| 1 | 0.528 | 3.037 |

Hence `samples_per_position = 0.25`, changed at step 5000. The training log shows the loss on
unseen games next to the score for guessing; the value loss has to stay below it.

## Design decisions

- Evaluate on standard chess. Use Chess960 only if self-play does too.
- Games run in large batches per process. One process does about 4,950 simulations/s, the old
  search did 213. 28 processes with 128 games each reached about 68,000 evaluations/s at 140 W.
  NVIDIA MPS was tried and did not help.
- The network went from 7x256 to 10x128: over twice the evaluations per second at batch 128.
- Training continues from its own weights after a rejection; candidates are a running average.
- Networks play deterministically, so a match repeated with the same openings gives the same
  games. Progress checks use openings that the promotion matches never use. The ones up to
  generation 3 did not, and repeated the promotion match when the opponent was the same.
- If any process of a match fails, the whole match is repeated. Broken games never count.
- GPU events must be recorded on the stream of the GPU in use. `event.record()` without a stream
  uses the default GPU, so processes on cuda:1 read results before they were ready. There is a
  regression test for it.

## Running it

- The GPUs reached 93-95 C at 140 W. Limit them to 100 W, again after every reboot:
  `sudo nvidia-smi -pm 1 && sudo nvidia-smi -pl 100`
- A reboot stops training. `scripts/start_training.sh` resumes from the last saved candidate.

## Next

1. Keep checking that new champions score clearly above 50% against the one 5 generations earlier
   and that the score against `material` rises. If either stalls, look at the number of
   simulations and the learning rate.
2. The learning rate is constant. Lower it when progress levels off.
