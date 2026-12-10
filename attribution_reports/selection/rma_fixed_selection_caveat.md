# Caveat for the rma_fixed DEV selection receipt

Evidence: /root/sr-attribution/reports/dev_phase1_expert_sha.json (2026-12-08).

Phase one of the repaired RMA does not depend on the two hyperparameters the DEV
selection chooses: the candidates lr 3e-4 / history 30, lr 1e-3 / history 30 and
lr 3e-4 / history 50 saved byte-identical phase-one experts on every task and seed.

The fourth candidate, lr 1e-3 / history 50, has a different phase-one expert on
hopper and walker2d (the same one as the others on halfcheetah). Its jobs on
those two tasks started after the checkpoint restart of 2026-12-07 13:18 and
never went through it, while the other candidates' jobs did. Both phase ones
are valid; they are not bit-identical. Treat this as extra seed-like noise on
that one candidate when reading its DEV score on hopper and walker2d.

Consequence for the formal runs: phase one prefetched before the selection
(tools/prefetch_rma_phase1.py) is the phase one the formal run would have
trained itself, so the formal jobs start phase two directly.
