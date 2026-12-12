# Attribution study: frozen Full against its one-change arms

Generated 2026-12-12T04:58:51+00:00 by `mujoco_baselines.report_sr_attribution`.

- root: `/root/sr-attribution/results`
- full_root: `/root/mjbexp-sr-rma-fixed-results`
- ablation_root: `/root/mjbexp-sr-rma-ablation-results`
- rma_plus_root: `/root/rma-plus-h20/results`
- no_beta_root: `/root/sr-rma-no-beta-h20/results`
- rma_episodes_root: `/root/sr-rma-fast-handoff/original-rma-episodes`
- analysis_root: `/root/sr-attribution/analysis`
- out: `/root/sr-attribution/report-rev.oVGxurPF/live`

Recipe: `/root/sr-attribution/report-code/configs/sr_rma/attribution_v1.json`; its contrasts C1, C2, C3, C4, C5, C6, C7, C8, C9 and the G-P0 gate rule are read from it.


* `full` is the mean over grid cells of the per-cell mean return, one value per training seed; `ood` restricts the cells to those outside the training range, `nominal` is the nominal condition, `worst10` the worst tenth of the cells, `termination_rate` the fraction of terminated episodes.
* Two independently trained arms: Welch test with a 95% t interval (pairing them by seed number is descriptive only). Two evaluation rules of the same checkpoint: paired t test over the training seeds, with the per-seed differences.
* From three seeds on, a mean carries the 95% t interval mean ± t·SE over the seeds and the cell reads `mean (n) [low, high]`; below three seeds it reads `mean (n) n<3`. Below five seeds no bootstrap or percentile interval is printed and the per-seed values are shown.
* Holm's adjustment runs inside each table over every (task × contrast) pair with a test.
* `—` marks absent data; every absence is listed under Gaps and in `attribution_verdict.json`.

## T1 Main table — `full` and the secondary metrics, one row per arm and task

Each arm under its own evaluation rule. Cells: mean over training seeds (n) [95% t interval].

| arm | task | seeds | full | ood | nominal | worst10 | termination_rate |
|---|---|---|---|---|---|---|---|
| original RMA | hopper | — | — | — | — | — | — |
| original RMA | halfcheetah | — | — | — | — | — | — |
| original RMA | walker2d | — | — | — | — | — | — |
| rma_fixed | hopper | — | — | — | — | — | — |
| rma_fixed | halfcheetah | — | — | — | — | — | — |
| rma_fixed | walker2d | — | — | — | — | — | — |
| rma_fixed_pert | hopper | — | — | — | — | — | — |
| rma_fixed_pert | halfcheetah | — | — | — | — | — | — |
| rma_fixed_pert | walker2d | — | — | — | — | — | — |
| attr_plain | hopper | — | — | — | — | — | — |
| attr_plain | halfcheetah | — | — | — | — | — | — |
| attr_plain | walker2d | — | — | — | — | — | — |
| attr_plain_pert | hopper | — | — | — | — | — | — |
| attr_plain_pert | halfcheetah | — | — | — | — | — | — |
| attr_plain_pert | walker2d | — | — | — | — | — | — |
| attr_nopert | hopper | — | — | — | — | — | — |
| attr_nopert | halfcheetah | — | — | — | — | — | — |
| attr_nopert | walker2d | — | — | — | — | — | — |
| Full | hopper | — | — | — | — | — | — |
| Full | halfcheetah | — | — | — | — | — | — |
| Full | walker2d | — | — | — | — | — | — |
| no-beta | hopper | — | — | — | — | — | — |
| no-beta | halfcheetah | — | — | — | — | — | — |
| no-beta | walker2d | — | — | — | — | — | — |
| nodyn | hopper | — | — | — | — | — | — |
| nodyn | halfcheetah | — | — | — | — | — | — |
| nodyn | walker2d | — | — | — | — | — | — |
| noprobe | hopper | — | — | — | — | — | — |
| noprobe | halfcheetah | — | — | — | — | — | — |
| noprobe | walker2d | — | — | — | — | — | — |
| RMA+ | hopper | — | — | — | — | — | — |
| RMA+ | halfcheetah | — | — | — | — | — | — |
| RMA+ | walker2d | — | — | — | — | — | — |


## T2 Factorial (2×2×2) and encoder-supervision arms

Position = (history representation z, action-gain perturbation D, beta), read from the trained configuration, or from the committed recipe when the arm has no job folder yet. Supervision = the encoder losses that train the encoder. `where` names the result root of every seed.

### 2×2×2 cells

| arm | position / supervision | task | full, mean over seeds | seeds | where |
|---|---|---|---|---|---|
| Full | (1, 1, 1) | hopper | — | — | — |
| Full | (1, 1, 1) | halfcheetah | — | — | — |
| Full | (1, 1, 1) | walker2d | — | — | — |
| no-beta | (1, 1, 0) | hopper | — | — | — |
| no-beta | (1, 1, 0) | halfcheetah | — | — | — |
| no-beta | (1, 1, 0) | walker2d | — | — | — |
| attr_nopert | (1, 0, 1); recipe: z / - / beta | hopper | — | — | — |
| attr_nopert | (1, 0, 1); recipe: z / - / beta | halfcheetah | — | — | — |
| attr_nopert | (1, 0, 1); recipe: z / - / beta | walker2d | — | — | — |
| attr_nopert_nobeta | (1, 0, 0); recipe: z / - / - | hopper | — | — | — |
| attr_nopert_nobeta | (1, 0, 0); recipe: z / - / - | halfcheetah | — | — | — |
| attr_nopert_nobeta | (1, 0, 0); recipe: z / - / - | walker2d | — | — | — |
| attr_nohist | (0, 1, 1); recipe: - / D / beta | hopper | — | — | — |
| attr_nohist | (0, 1, 1); recipe: - / D / beta | halfcheetah | — | — | — |
| attr_nohist | (0, 1, 1); recipe: - / D / beta | walker2d | — | — | — |
| attr_plain_pert | (0, 1, 0); recipe: - / D / - | hopper | — | — | — |
| attr_plain_pert | (0, 1, 0); recipe: - / D / - | halfcheetah | — | — | — |
| attr_plain_pert | (0, 1, 0); recipe: - / D / - | walker2d | — | — | — |
| attr_plain_beta | (0, 0, 1); recipe: - / - / beta | hopper | — | — | — |
| attr_plain_beta | (0, 0, 1); recipe: - / - / beta | halfcheetah | — | — | — |
| attr_plain_beta | (0, 0, 1); recipe: - / - / beta | walker2d | — | — | — |
| attr_plain | (0, 0, 0); recipe: - / - / - | hopper | — | — | — |
| attr_plain | (0, 0, 0); recipe: - / - / - | halfcheetah | — | — | — |
| attr_plain | (0, 0, 0); recipe: - / - / - | walker2d | — | — | — |


Contrast against Full (Welch; difference = arm − Full; the per-seed values are printed below five seeds on either side).

| contrast | task | left mean (n) | right mean (n) | difference | 95% t interval | t (df) | p | p Holm | per-seed values |
|---|---|---|---|---|---|---|---|---|---|
| no-beta − Full | hopper | — | — | — | — | — | — | — | — |
| no-beta − Full | halfcheetah | — | — | — | — | — | — | — | — |
| no-beta − Full | walker2d | — | — | — | — | — | — | — | — |
| attr_nopert − Full | hopper | — | — | — | — | — | — | — | — |
| attr_nopert − Full | halfcheetah | — | — | — | — | — | — | — | — |
| attr_nopert − Full | walker2d | — | — | — | — | — | — | — | — |
| attr_nopert_nobeta − Full | hopper | — | — | — | — | — | — | — | — |
| attr_nopert_nobeta − Full | halfcheetah | — | — | — | — | — | — | — | — |
| attr_nopert_nobeta − Full | walker2d | — | — | — | — | — | — | — | — |
| attr_nohist − Full | hopper | — | — | — | — | — | — | — | — |
| attr_nohist − Full | halfcheetah | — | — | — | — | — | — | — | — |
| attr_nohist − Full | walker2d | — | — | — | — | — | — | — | — |
| attr_plain_pert − Full | hopper | — | — | — | — | — | — | — | — |
| attr_plain_pert − Full | halfcheetah | — | — | — | — | — | — | — | — |
| attr_plain_pert − Full | walker2d | — | — | — | — | — | — | — | — |
| attr_plain_beta − Full | hopper | — | — | — | — | — | — | — | — |
| attr_plain_beta − Full | halfcheetah | — | — | — | — | — | — | — | — |
| attr_plain_beta − Full | walker2d | — | — | — | — | — | — | — | — |
| attr_plain − Full | hopper | — | — | — | — | — | — | — | — |
| attr_plain − Full | halfcheetah | — | — | — | — | — | — | — | — |
| attr_plain − Full | walker2d | — | — | — | — | — | — | — | — |

Holm over all 0 (task × contrast) pairs with a test in this table (the arms of this sub-table × 3 tasks); 0 rejected at 0.05 after adjustment.

Other metrics of the same contrasts (difference [95% t interval]).

| arm | contrast | task | ood | in_range | nominal | worst10 | termination_rate |
|---|---|---|---|---|---|---|---|
| no-beta | no-beta − Full | hopper | — | — | — | — | — |
| no-beta | no-beta − Full | halfcheetah | — | — | — | — | — |
| no-beta | no-beta − Full | walker2d | — | — | — | — | — |
| attr_nopert | attr_nopert − Full | hopper | — | — | — | — | — |
| attr_nopert | attr_nopert − Full | halfcheetah | — | — | — | — | — |
| attr_nopert | attr_nopert − Full | walker2d | — | — | — | — | — |
| attr_nopert_nobeta | attr_nopert_nobeta − Full | hopper | — | — | — | — | — |
| attr_nopert_nobeta | attr_nopert_nobeta − Full | halfcheetah | — | — | — | — | — |
| attr_nopert_nobeta | attr_nopert_nobeta − Full | walker2d | — | — | — | — | — |
| attr_nohist | attr_nohist − Full | hopper | — | — | — | — | — |
| attr_nohist | attr_nohist − Full | halfcheetah | — | — | — | — | — |
| attr_nohist | attr_nohist − Full | walker2d | — | — | — | — | — |
| attr_plain_pert | attr_plain_pert − Full | hopper | — | — | — | — | — |
| attr_plain_pert | attr_plain_pert − Full | halfcheetah | — | — | — | — | — |
| attr_plain_pert | attr_plain_pert − Full | walker2d | — | — | — | — | — |
| attr_plain_beta | attr_plain_beta − Full | hopper | — | — | — | — | — |
| attr_plain_beta | attr_plain_beta − Full | halfcheetah | — | — | — | — | — |
| attr_plain_beta | attr_plain_beta − Full | walker2d | — | — | — | — | — |
| attr_plain | attr_plain − Full | hopper | — | — | — | — | — |
| attr_plain | attr_plain − Full | halfcheetah | — | — | — | — | — |
| attr_plain | attr_plain − Full | walker2d | — | — | — | — | — |

### encoder supervision

| arm | position / supervision | task | full, mean over seeds | seeds | where |
|---|---|---|---|---|---|
| Full | (1, 1, 1) | hopper | — | — | — |
| Full | (1, 1, 1) | halfcheetah | — | — | — |
| Full | (1, 1, 1) | walker2d | — | — | — |
| nodyn | probe only (λ_dyn 1, λ_probe 0.1, λ_cons 0.1; privileged critic) | hopper | — | — | — |
| nodyn | probe only (λ_dyn 1, λ_probe 0.1, λ_cons 0.1; privileged critic) | halfcheetah | — | — | — |
| nodyn | probe only (λ_dyn 1, λ_probe 0.1, λ_cons 0.1; privileged critic) | walker2d | — | — | — |
| noprobe | prediction only (λ_dyn 1, λ_probe 0, λ_cons 0.1; privileged critic) | hopper | — | — | — |
| noprobe | prediction only (λ_dyn 1, λ_probe 0, λ_cons 0.1; privileged critic) | halfcheetah | — | — | — |
| noprobe | prediction only (λ_dyn 1, λ_probe 0, λ_cons 0.1; privileged critic) | walker2d | — | — | — |
| RMA+ | none (λ_dyn 1, λ_probe 0, λ_cons 0.1; privileged critic) | hopper | — | — | — |
| RMA+ | none (λ_dyn 1, λ_probe 0, λ_cons 0.1; privileged critic) | halfcheetah | — | — | — |
| RMA+ | none (λ_dyn 1, λ_probe 0, λ_cons 0.1; privileged critic) | walker2d | — | — | — |
| attr_labelenc | probe only (λ_dyn 1, λ_probe 1, λ_cons 0; privileged critic); recipe: label-supervised encoder | hopper | — | — | — |
| attr_labelenc | probe only (λ_dyn 1, λ_probe 1, λ_cons 0; privileged critic); recipe: label-supervised encoder | halfcheetah | — | — | — |
| attr_labelenc | probe only (λ_dyn 1, λ_probe 1, λ_cons 0; privileged critic); recipe: label-supervised encoder | walker2d | — | — | — |
| attr_nopriv | prediction + probe (λ_dyn 1, λ_probe 0.1, λ_cons 0.1; no privileged critic); recipe: no privileged critic | hopper | — | — | — |
| attr_nopriv | prediction + probe (λ_dyn 1, λ_probe 0.1, λ_cons 0.1; no privileged critic); recipe: no privileged critic | halfcheetah | — | — | — |
| attr_nopriv | prediction + probe (λ_dyn 1, λ_probe 0.1, λ_cons 0.1; no privileged critic); recipe: no privileged critic | walker2d | — | — | — |


Contrast against Full (Welch; difference = arm − Full; the per-seed values are printed below five seeds on either side).

| contrast | task | left mean (n) | right mean (n) | difference | 95% t interval | t (df) | p | p Holm | per-seed values |
|---|---|---|---|---|---|---|---|---|---|
| nodyn − Full | hopper | — | — | — | — | — | — | — | — |
| nodyn − Full | halfcheetah | — | — | — | — | — | — | — | — |
| nodyn − Full | walker2d | — | — | — | — | — | — | — | — |
| noprobe − Full | hopper | — | — | — | — | — | — | — | — |
| noprobe − Full | halfcheetah | — | — | — | — | — | — | — | — |
| noprobe − Full | walker2d | — | — | — | — | — | — | — | — |
| RMA+ − Full | hopper | — | — | — | — | — | — | — | — |
| RMA+ − Full | halfcheetah | — | — | — | — | — | — | — | — |
| RMA+ − Full | walker2d | — | — | — | — | — | — | — | — |
| attr_labelenc − Full | hopper | — | — | — | — | — | — | — | — |
| attr_labelenc − Full | halfcheetah | — | — | — | — | — | — | — | — |
| attr_labelenc − Full | walker2d | — | — | — | — | — | — | — | — |
| attr_nopriv − Full | hopper | — | — | — | — | — | — | — | — |
| attr_nopriv − Full | halfcheetah | — | — | — | — | — | — | — | — |
| attr_nopriv − Full | walker2d | — | — | — | — | — | — | — | — |

Holm over all 0 (task × contrast) pairs with a test in this table (the arms of this sub-table × 3 tasks); 0 rejected at 0.05 after adjustment.

Other metrics of the same contrasts (difference [95% t interval]).

| arm | contrast | task | ood | in_range | nominal | worst10 | termination_rate |
|---|---|---|---|---|---|---|---|
| nodyn | nodyn − Full | hopper | — | — | — | — | — |
| nodyn | nodyn − Full | halfcheetah | — | — | — | — | — |
| nodyn | nodyn − Full | walker2d | — | — | — | — | — |
| noprobe | noprobe − Full | hopper | — | — | — | — | — |
| noprobe | noprobe − Full | halfcheetah | — | — | — | — | — |
| noprobe | noprobe − Full | walker2d | — | — | — | — | — |
| RMA+ | RMA+ − Full | hopper | — | — | — | — | — |
| RMA+ | RMA+ − Full | halfcheetah | — | — | — | — | — |
| RMA+ | RMA+ − Full | walker2d | — | — | — | — | — |
| attr_labelenc | attr_labelenc − Full | hopper | — | — | — | — | — |
| attr_labelenc | attr_labelenc − Full | halfcheetah | — | — | — | — | — |
| attr_labelenc | attr_labelenc − Full | walker2d | — | — | — | — | — |
| attr_nopriv | attr_nopriv − Full | hopper | — | — | — | — | — |
| attr_nopriv | attr_nopriv − Full | halfcheetah | — | — | — | — | — |
| attr_nopriv | attr_nopriv − Full | walker2d | — | — | — | — | — |

## T3 Deployment modes of one checkpoint

Full under gated / beta1 / betamin: betamin is the archived primary rule, beta1 and gated are supplementary evaluations from the analysis manifest. Every other arm with more than one evaluation rule follows, RMA+ with its archived beta1 and betamin. Paired contrasts over the training seeds whose checkpoint both rules scored; difference = left − right.

| arm | task | gated | beta1 | betamin |
|---|---|---|---|---|

| arm | contrast | task | left mean (n) | right mean (n) | difference | 95% t interval | t (df) | p | p Holm | per-seed values |
|---|---|---|---|---|---|---|---|---|---|---|

Holm over all 0 (task × contrast) pairs with a test in this table (every arm × task × rule pair with a test); 0 rejected at 0.05 after adjustment.

Other metrics of the same contrasts (difference [95% t interval]).

| arm | contrast | task | ood | in_range | nominal | worst10 | termination_rate |
|---|---|---|---|---|---|---|---|

Per-seed values of `full` under each rule.

| arm | task | seed | gated | beta1 | betamin |
|---|---|---|---|---|---|

## T4 Mechanism: representation interventions and decodability

`normal` is the archived evaluation under each receipt's `base_mode` (the arm's own rule) of the same checkpoint. Each intervention replaces z by a constant: `zfreeze` the mean z of the nominal condition, `zzero` zeros, `zcell` the cell's own mean z, `zshuffle` the mean z of the farthest grid cell. Paired contrasts over the training seeds; difference = intervention − normal.

| arm | task | normal | zfreeze | zzero | zcell | zshuffle | z between-cell variance |
|---|---|---|---|---|---|---|---|


| arm | contrast | task | left mean (n) | right mean (n) | difference | 95% t interval | t (df) | p | p Holm | per-seed values |
|---|---|---|---|---|---|---|---|---|---|---|

Holm over all 0 (task × contrast) pairs with a test in this table (every arm × task × intervention with a test); 0 rejected at 0.05 after adjustment.

Decodability of the context from z, mean over the training seeds.

| arm | task | seeds | between-cell variance fraction | ridge R², all cells | ridge R², in-range cells | ridge R², out-of-range cells | probe-head R², mass | probe-head R², friction | note |
|---|---|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — | — | — |


## T5 Compute

From the job folders: the training device, the wall-clock training time and peak RSS of the finished trainings, and the parameter count (weight and bias elements) of the inference networks of a loadable `ckpt/final.pt`. Action scale/bias buffers and normaliser statistics are not counted; `critics` are training-only. Seeds marked `archived` were trained before the result roots were lost: their device and times come from the archived verdict, measured on the earlier container.

| arm | task | device | job folders (seeds) | trained | train wall, h (mean; per seed) | peak RSS, GiB (max) | inference parameters |
|---|---|---|---|---|---|---|---|
| original RMA | hopper | — | — | — | — | — | — |
| original RMA | halfcheetah | — | — | — | — | — | — |
| original RMA | walker2d | — | — | — | — | — | — |
| rma_fixed | hopper | — | — | — | — | — | — |
| rma_fixed | halfcheetah | — | — | — | — | — | — |
| rma_fixed | walker2d | — | — | — | — | — | — |
| rma_fixed_pert | hopper | — | — | — | — | — | — |
| rma_fixed_pert | halfcheetah | — | — | — | — | — | — |
| rma_fixed_pert | walker2d | — | — | — | — | — | — |
| rma_fixed_long | hopper | — | — | — | — | — | — |
| rma_fixed_long | halfcheetah | — | — | — | — | — | — |
| rma_fixed_long | walker2d | — | — | — | — | — | — |
| attr_plain | hopper | — | — | — | — | — | — |
| attr_plain | halfcheetah | — | — | — | — | — | — |
| attr_plain | walker2d | — | — | — | — | — | — |
| attr_plain_pert | hopper | — | — | — | — | — | — |
| attr_plain_pert | halfcheetah | — | — | — | — | — | — |
| attr_plain_pert | walker2d | — | — | — | — | — | — |
| attr_nopert | hopper | cuda | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_nopert | halfcheetah | cuda | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_nopert | walker2d | cuda | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| Full | hopper | — | — | — | — | — | — |
| Full | halfcheetah | — | — | — | — | — | — |
| Full | walker2d | — | — | — | — | — | — |
| no-beta | hopper | — | — | — | — | — | — |
| no-beta | halfcheetah | — | — | — | — | — | — |
| no-beta | walker2d | — | — | — | — | — | — |
| nodyn | hopper | cpu | 2 (3, 4) | 0 | — | — | — |
| nodyn | halfcheetah | cpu | 2 (3, 4) | 0 | — | — | — |
| nodyn | walker2d | cpu | 2 (3, 4) | 0 | — | — | — |
| noprobe | hopper | cpu | 2 (3, 4) | 0 | — | — | — |
| noprobe | halfcheetah | cpu | 2 (3, 4) | 0 | — | — | — |
| noprobe | walker2d | cpu | 2 (3, 4) | 0 | — | — | — |
| RMA+ | hopper | cpu | 2 (3, 4) | 0 | — | — | — |
| RMA+ | halfcheetah | cpu | 2 (3, 4) | 0 | — | — | — |
| RMA+ | walker2d | cpu | 2 (3, 4) | 0 | — | — | — |
| attr_nopert_nobeta | hopper | cpu | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_nopert_nobeta | halfcheetah | cpu | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_nopert_nobeta | walker2d | cpu | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_plain_beta | hopper | cpu | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_plain_beta | halfcheetah | cpu | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_plain_beta | walker2d | cpu | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_nohist | hopper | cpu | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_nohist | halfcheetah | cpu | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_nohist | walker2d | cpu | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_labelenc | hopper | cpu | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_labelenc | halfcheetah | cpu | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_labelenc | walker2d | cpu | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_nopriv | hopper | cuda | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_nopriv | halfcheetah | cuda | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_nopriv | walker2d | cuda | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_full_cpu | hopper | — | — | — | — | — | — |
| attr_full_cpu | halfcheetah | — | — | — | — | — | — |
| attr_full_cpu | walker2d | — | — | — | — | — | — |


Recipe facts: SR arms use batch 256 with one critic update, one actor update and one encoder update per environment step; the original RMA baseline used batch 32.

## T6 External validity — perturbation families outside the training distribution

From the analysis manifest: seed-averaged plain mean return at each perturbation level (n seeds in the row label). `*` marks the all-nominal cell of the family; `archived` counts the seeds whose average comes from the archived verdict.


### ext_gain — uniform action gain (executed action = clip(gain x a)), 7 levels

hopper: —

halfcheetah: —

walker2d: —

### ext_damping — joint damping x {0.25, 0.5, 1, 2, 4} and friction x {0.5, 1, 2}

hopper: —

halfcheetah: —

walker2d: —

### ext_gravity — gravity x {0.7, 0.85, 1, 1.15, 1.3} and torso mass x {0.7, 1, 1.3}

hopper: —

halfcheetah: —

walker2d: —

## T7 Learning curves — return of the inference-only snapshots

From the analysis manifest: every third test cell and the nominal condition, 10 episodes per cell, scored at the training step of each snapshot. `mean` averages the per-cell means over the grid cells and then over the training seeds. Points of the archived verdict are seed averages and are marked `archived`.

— no learning-curve receipt in the analysis manifest yet.

## C1-C9 — the pre-registered contrasts

Difference = left − right on `full`. Welch between two trainings, the paired test for two rules of the same checkpoint (C8, evaluated on Full). A contrast whose arm is absent on a task reads `data missing`.

- **C1** `Full - attr_nopert` — Contribution of change D (action-gain perturbation) when adaptation is on.
- **C2** `attr_plain_pert - attr_plain` — Contribution of change D when there is no adaptation and no beta.
- **C3** `Full - attr_plain_pert` — Contribution of the method's own components (history representation and beta) on top of the recipe and D.
- **C4** `attr_plain - original RMA` — Contribution of the training recipe (single stage, batch, normalization).
- **C5** `rma_fixed - original RMA` — Change brought by repairing the RMA implementation.
- **C6** `Full - rma_fixed_pert` — Method comparison under equal conditions (D and the repaired recipe on both sides).
- **C7** `Full - sr_full_nobeta` — Total effect of beta in training and evaluation.
- **C8** `same checkpoint: betamin - beta1; gated - betamin` — Effect of beta at inference; effect of the gate.
- **C9** `Full - attr_nohist; attr_labelenc - Full` — Effect of z with beta kept on; label supervision versus prediction supervision.

| id | contrast | task | left mean (n) | right mean (n) | difference | 95% t interval | t (df) | p | p Holm | test | per-seed values |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | Full - attr_nopert | hopper | — | — | data missing | — | — | — | — | — | — |
| C1 | Full - attr_nopert | halfcheetah | — | — | data missing | — | — | — | — | — | — |
| C1 | Full - attr_nopert | walker2d | — | — | data missing | — | — | — | — | — | — |
| C2 | attr_plain_pert - attr_plain | hopper | — | — | data missing | — | — | — | — | — | — |
| C2 | attr_plain_pert - attr_plain | halfcheetah | — | — | data missing | — | — | — | — | — | — |
| C2 | attr_plain_pert - attr_plain | walker2d | — | — | data missing | — | — | — | — | — | — |
| C3 | Full - attr_plain_pert | hopper | — | — | data missing | — | — | — | — | — | — |
| C3 | Full - attr_plain_pert | halfcheetah | — | — | data missing | — | — | — | — | — | — |
| C3 | Full - attr_plain_pert | walker2d | — | — | data missing | — | — | — | — | — | — |
| C4 | attr_plain - original RMA | hopper | — | — | data missing | — | — | — | — | — | — |
| C4 | attr_plain - original RMA | halfcheetah | — | — | data missing | — | — | — | — | — | — |
| C4 | attr_plain - original RMA | walker2d | — | — | data missing | — | — | — | — | — | — |
| C5 | rma_fixed - original RMA | hopper | — | — | data missing | — | — | — | — | — | — |
| C5 | rma_fixed - original RMA | halfcheetah | — | — | data missing | — | — | — | — | — | — |
| C5 | rma_fixed - original RMA | walker2d | — | — | data missing | — | — | — | — | — | — |
| C6 | Full - rma_fixed_pert | hopper | — | — | data missing | — | — | — | — | — | — |
| C6 | Full - rma_fixed_pert | halfcheetah | — | — | data missing | — | — | — | — | — | — |
| C6 | Full - rma_fixed_pert | walker2d | — | — | data missing | — | — | — | — | — | — |
| C7 | Full - sr_full_nobeta | hopper | — | — | data missing | — | — | — | — | — | — |
| C7 | Full - sr_full_nobeta | halfcheetah | — | — | data missing | — | — | — | — | — | — |
| C7 | Full - sr_full_nobeta | walker2d | — | — | data missing | — | — | — | — | — | — |
| C8 | betamin - beta1 | hopper | — | — | data missing | — | — | — | — | — | — |
| C8 | betamin - beta1 | halfcheetah | — | — | data missing | — | — | — | — | — | — |
| C8 | betamin - beta1 | walker2d | — | — | data missing | — | — | — | — | — | — |
| C8 | gated - betamin | hopper | — | — | data missing | — | — | — | — | — | — |
| C8 | gated - betamin | halfcheetah | — | — | data missing | — | — | — | — | — | — |
| C8 | gated - betamin | walker2d | — | — | data missing | — | — | — | — | — | — |
| C9 | Full - attr_nohist | hopper | — | — | data missing | — | — | — | — | — | — |
| C9 | Full - attr_nohist | halfcheetah | — | — | data missing | — | — | — | — | — | — |
| C9 | Full - attr_nohist | walker2d | — | — | data missing | — | — | — | — | — | — |
| C9 | attr_labelenc - Full | hopper | — | — | data missing | — | — | — | — | — | — |
| C9 | attr_labelenc - Full | halfcheetah | — | — | data missing | — | — | — | — | — | — |
| C9 | attr_labelenc - Full | walker2d | — | — | data missing | — | — | — | — | — | — |

Holm over all 0 (task × contrast) pairs with a test in this table (the task × contrast pairs of this table); 0 rejected at 0.05 after adjustment.

Other metrics of the same contrasts (difference [95% t interval]).

| arm | contrast | task | ood | in_range | nominal | worst10 | termination_rate |
|---|---|---|---|---|---|---|---|
| C1 | Full - attr_nopert | hopper | — | — | — | — | — |
| C1 | Full - attr_nopert | halfcheetah | — | — | — | — | — |
| C1 | Full - attr_nopert | walker2d | — | — | — | — | — |
| C2 | attr_plain_pert - attr_plain | hopper | — | — | — | — | — |
| C2 | attr_plain_pert - attr_plain | halfcheetah | — | — | — | — | — |
| C2 | attr_plain_pert - attr_plain | walker2d | — | — | — | — | — |
| C3 | Full - attr_plain_pert | hopper | — | — | — | — | — |
| C3 | Full - attr_plain_pert | halfcheetah | — | — | — | — | — |
| C3 | Full - attr_plain_pert | walker2d | — | — | — | — | — |
| C4 | attr_plain - original RMA | hopper | — | — | — | — | — |
| C4 | attr_plain - original RMA | halfcheetah | — | — | — | — | — |
| C4 | attr_plain - original RMA | walker2d | — | — | — | — | — |
| C5 | rma_fixed - original RMA | hopper | — | — | — | — | — |
| C5 | rma_fixed - original RMA | halfcheetah | — | — | — | — | — |
| C5 | rma_fixed - original RMA | walker2d | — | — | — | — | — |
| C6 | Full - rma_fixed_pert | hopper | — | — | — | — | — |
| C6 | Full - rma_fixed_pert | halfcheetah | — | — | — | — | — |
| C6 | Full - rma_fixed_pert | walker2d | — | — | — | — | — |
| C7 | Full - sr_full_nobeta | hopper | — | — | — | — | — |
| C7 | Full - sr_full_nobeta | halfcheetah | — | — | — | — | — |
| C7 | Full - sr_full_nobeta | walker2d | — | — | — | — | — |
| C8 | betamin - beta1 | hopper | — | — | — | — | — |
| C8 | betamin - beta1 | halfcheetah | — | — | — | — | — |
| C8 | betamin - beta1 | walker2d | — | — | — | — | — |
| C8 | gated - betamin | hopper | — | — | — | — | — |
| C8 | gated - betamin | halfcheetah | — | — | — | — | — |
| C8 | gated - betamin | walker2d | — | — | — | — | — |
| C9 | Full - attr_nohist | hopper | — | — | — | — | — |
| C9 | Full - attr_nohist | halfcheetah | — | — | — | — | — |
| C9 | Full - attr_nohist | walker2d | — | — | — | — | — |
| C9 | attr_labelenc - Full | hopper | — | — | — | — | — |
| C9 | attr_labelenc - Full | halfcheetah | — | — | — | — | — |
| C9 | attr_labelenc - Full | walker2d | — | — | — | — | — |

## G-P0 gate

Rule (recipe): Evaluated once the P0 arms and the repaired RMA arms are complete, on the test grid, with the statistics above.

- Branch I when: C3 = Full - attr_plain_pert is positive on at least 2 of 3 tasks with Holm-adjusted p < 0.05.
- Branch II when: Otherwise.
- Always: If C1 or C2 is significant, D is written as a core component and the main table includes rma_fixed_pert and attr_plain_pert. C6 is the only admissible reading of 'improvement over RMA'; '1.3-1.9x over the original RMA' is a footnote about the original implementation.

**State: WAITING_FOR_DATA**.

Missing inputs (the gate needs at least 3 seeds of Full, attr_plain_pert, rma_fixed and rma_fixed_pert on every task; 5 for the decision):

- sr_full / hopper: 0 seed(s) evaluated, 3 needed
- sr_full / halfcheetah: 0 seed(s) evaluated, 3 needed
- sr_full / walker2d: 0 seed(s) evaluated, 3 needed
- attr_plain_pert / hopper: 0 seed(s) evaluated, 3 needed
- attr_plain_pert / halfcheetah: 0 seed(s) evaluated, 3 needed
- attr_plain_pert / walker2d: 0 seed(s) evaluated, 3 needed
- rma_fixed / hopper: 0 seed(s) evaluated, 3 needed
- rma_fixed / halfcheetah: 0 seed(s) evaluated, 3 needed
- rma_fixed / walker2d: 0 seed(s) evaluated, 3 needed
- rma_fixed_pert / hopper: 0 seed(s) evaluated, 3 needed
- rma_fixed_pert / halfcheetah: 0 seed(s) evaluated, 3 needed
- rma_fixed_pert / walker2d: 0 seed(s) evaluated, 3 needed

C3 = Full − attr_plain_pert per task (Holm over the three tasks of C3; a task counts towards branch I when the difference is positive and rejected after Holm):

| task | difference | 95% t interval | p | p Holm (tasks of C3) | positive | rejected after Holm | counts for branch I | seeds left vs right |
|---|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — | — |


C1 (Full − attr_nopert): not evaluated, an arm has no data on hopper, halfcheetah, walker2d.
C2 (attr_plain_pert − attr_plain): not evaluated, an arm has no data on hopper, halfcheetah, walker2d.

## Gaps

Every missing (arm, task, seed, rule) is listed in `attribution_verdict.json` under `gaps`.
- archived: rma / primary: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (no episode file)
- formal: attr_full_cpu / betamin: halfcheetah: seeds 0,1; hopper: seeds 0,1; walker2d: seeds 0,1 (no job folder)
- formal: attr_labelenc / betamin: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- formal: attr_nohist / betamin: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- formal: attr_nopert / betamin: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- formal: attr_nopert_nobeta / beta1: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- formal: attr_nopriv / betamin: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- formal: attr_plain / beta1: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (no job folder)
- formal: attr_plain_beta / betamin: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- formal: attr_plain_pert / beta1: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (no job folder)
- formal: rma_fixed / gated: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (no job folder)
- formal: rma_fixed_long / gated: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (no job folder)
- formal: rma_fixed_pert / gated: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (no job folder)
- formal: sr_full / betamin: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (no job folder)
- formal: sr_full_nobeta / beta1: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (no job folder)
- formal: sr_full_nodyn / betamin: halfcheetah: seeds 3,4; hopper: seeds 3,4; walker2d: seeds 3,4 (job state TRAINING)
- formal: sr_full_nodyn / betamin: halfcheetah: seeds 0,1,2; hopper: seeds 0,1,2; walker2d: seeds 0,1,2 (no job folder)
- formal: sr_full_noprobe / betamin: halfcheetah: seeds 3,4; hopper: seeds 3,4; walker2d: seeds 3,4 (job state TRAINING)
- formal: sr_full_noprobe / betamin: halfcheetah: seeds 0,1,2; hopper: seeds 0,1,2; walker2d: seeds 0,1,2 (no job folder)
- formal: sr_rma_plus / beta1: halfcheetah: seeds 3,4; hopper: seeds 3,4; walker2d: seeds 3,4 (job state TRAINING)
- formal: sr_rma_plus / beta1: halfcheetah: seeds 0,1,2; hopper: seeds 0,1,2; walker2d: seeds 0,1,2 (no job folder)
- supplementary: attr_labelenc / beta1: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- supplementary: attr_nohist / beta1: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- supplementary: attr_nopert / beta1: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- supplementary: attr_nopriv / beta1: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- supplementary: attr_plain_beta / beta1: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- supplementary: sr_rma_plus / betamin: halfcheetah: seeds 3,4; hopper: seeds 3,4; walker2d: seeds 3,4 (job state TRAINING)
- supplementary: sr_rma_plus / betamin: halfcheetah: seeds 0,1,2; hopper: seeds 0,1,2; walker2d: seeds 0,1,2 (no job folder)

Data notes (not errors):

- /root/sr-attribution/analysis/analysis_manifest.jsonl is absent: no supplementary evaluations
- /root/sr-attribution/analysis/z_decode_manifest.jsonl is absent
