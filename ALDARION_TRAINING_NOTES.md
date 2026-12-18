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

## Design decisions

- Evaluate on standard chess. Use Chess960 only if self-play does too.
- Games run in large batches per process. One process does about 4,950 simulations/s, the old
  search did 213. 28 processes with 128 games each reached about 68,000 evaluations/s at 140 W.
  NVIDIA MPS was tried and did not help.
- The network went from 7x256 to 10x128: over twice the evaluations per second at batch 128.
- Training continues from its own weights after a rejection; candidates are a running average.
- If any process of a match fails, the whole match is repeated. Broken games never count.
- GPU events must be recorded on the stream of the GPU in use. `event.record()` without a stream
  uses the default GPU, so processes on cuda:1 read results before they were ready. There is a
  regression test for it.

## Running it

- The GPUs reached 93-95 C at 140 W. Limit them to 100 W, again after every reboot:
  `sudo nvidia-smi -pm 1 && sudo nvidia-smi -pl 100`
- A reboot stops training. `scripts/start_training.sh` resumes from the last saved candidate.

## Next

1. Check that new champions score clearly above 50% against the one 5 generations earlier. If
   not after several promotions, stop and investigate.
2. The learning rate is constant. Lower it when progress levels off.
