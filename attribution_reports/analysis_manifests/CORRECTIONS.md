# Correction 2026-12-07 11:33:03

Removed 8 manifest entries (sr_rma_plus x 4 checkpoints x {zfreeze, zzero}) that were
evaluated with fixed beta=0.25. An arm's representation interventions use the rule of its
own primary evaluation; for RMA+ that is beta=1 (betamin is its supplementary mode).
The tool now reads the primary mode from the job's status receipt. The four z modes of
these checkpoints are re-evaluated under beta=1 with --resume.
Removed keys: [('hopper', 1, 'zfreeze'), ('hopper', 1, 'zzero'), ('halfcheetah', 0, 'zfreeze'), ('halfcheetah', 0, 'zzero'), ('halfcheetah', 1, 'zfreeze'), ('halfcheetah', 1, 'zzero'), ('halfcheetah', 2, 'zfreeze'), ('halfcheetah', 2, 'zzero')]

# Correction 2026-12-07 12:54:55

Removed 12 manifest entries (sr_rma_plus x 4 checkpoints x {ext_gain, ext_damping, ext_gravity})
that were evaluated with fixed beta=0.25, for the same reason as the z modes above: the rule of an
arm's own primary evaluation is beta=1 for RMA+. They are re-evaluated under beta=1 with --resume.
Removed keys: [('hopper', 1, 'ext_gain'), ('hopper', 1, 'ext_damping'), ('hopper', 1, 'ext_gravity'), ('halfcheetah', 0, 'ext_gain'), ('halfcheetah', 0, 'ext_damping'), ('halfcheetah', 0, 'ext_gravity'), ('halfcheetah', 1, 'ext_gain'), ('halfcheetah', 1, 'ext_damping'), ('halfcheetah', 1, 'ext_gravity'), ('halfcheetah', 2, 'ext_gain'), ('halfcheetah', 2, 'ext_damping'), ('halfcheetah', 2, 'ext_gravity')]
