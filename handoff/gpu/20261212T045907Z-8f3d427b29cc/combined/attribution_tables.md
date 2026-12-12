# Attribution study: frozen Full against its one-change arms

Generated 2026-12-12T04:58:57+00:00 by `mujoco_baselines.report_sr_attribution`.

- root: `/root/sr-attribution/results`
- full_root: `/root/mjbexp-sr-rma-fixed-results`
- ablation_root: `/root/mjbexp-sr-rma-ablation-results`
- rma_plus_root: `/root/rma-plus-h20/results`
- no_beta_root: `/root/sr-rma-no-beta-h20/results`
- rma_episodes_root: `/root/sr-rma-fast-handoff/original-rma-episodes`
- analysis_root: `/root/sr-attribution/analysis`
- out: `/root/sr-attribution/report-rev.oVGxurPF/combined`

Recipe: `/root/sr-attribution/report-code/configs/sr_rma/attribution_v1.json`; its contrasts C1, C2, C3, C4, C5, C6, C7, C8, C9 and the G-P0 gate rule are read from it.

* Archived verdict `/root/sr-attribution/report-code/attribution_reports/report/attribution_verdict.json` (generated 2026-12-10T08:13:17+00:00): the result roots of the arms it evaluated are gone, so their evaluations are read from it as per-seed values without episodes, with the provenance `archived:verdict-2026-12-10`. Its seed-averaged tables are marked `archived`. 447 rows recomputed over exactly the seeds of the archived verdict equal its rows.

* `full` is the mean over grid cells of the per-cell mean return, one value per training seed; `ood` restricts the cells to those outside the training range, `nominal` is the nominal condition, `worst10` the worst tenth of the cells, `termination_rate` the fraction of terminated episodes.
* Two independently trained arms: Welch test with a 95% t interval (pairing them by seed number is descriptive only). Two evaluation rules of the same checkpoint: paired t test over the training seeds, with the per-seed differences.
* From three seeds on, a mean carries the 95% t interval mean ± t·SE over the seeds and the cell reads `mean (n) [low, high]`; below three seeds it reads `mean (n) n<3`. Below five seeds no bootstrap or percentile interval is printed and the per-seed values are shown.
* Holm's adjustment runs inside each table over every (task × contrast) pair with a test.
* `—` marks absent data; every absence is listed under Gaps and in `attribution_verdict.json`.

## T1 Main table — `full` and the secondary metrics, one row per arm and task

Each arm under its own evaluation rule. Cells: mean over training seeds (n) [95% t interval].

| arm | task | seeds | full | ood | nominal | worst10 | termination_rate |
|---|---|---|---|---|---|---|---|
| original RMA | hopper | 0, 1, 2, 3, 4 | 1,392.4 (n=5) [1,206.9, 1,577.9] | 1,294.0 (n=5) [1,160.2, 1,427.9] | 2,782.7 (n=5) [1,934.8, 3,630.6] | 376.8 (n=5) [257.5, 496.0] | 84.2% (n=5) [76.7%, 91.7%] |
| original RMA | halfcheetah | 0, 1, 2, 3, 4 | 7,334.0 (n=5) [5,882.7, 8,785.2] | 7,283.2 (n=5) [5,818.4, 8,748.0] | 10,974.7 (n=5) [9,262.0, 12,687.4] | 3,105.6 (n=5) [1,617.6, 4,593.5] | 0.0% (n=5) [0.0%, 0.0%] |
| original RMA | walker2d | 0, 1, 2, 3, 4 | 3,112.8 (n=5) [1,896.1, 4,329.5] | 3,086.8 (n=5) [1,851.7, 4,322.0] | 5,135.6 (n=5) [4,283.1, 5,988.0] | 865.0 (n=5) [-710.8, 2,440.7] | 49.3% (n=5) [21.6%, 76.9%] |
| rma_fixed | hopper | 0, 1, 2, 3, 4 | 1,139.6 (n=5) [1,070.4, 1,208.7] | 1,002.7 (n=5) [926.6, 1,078.7] | 3,055.6 (n=5) [1,903.7, 4,207.5] | 344.5 (n=5) [168.1, 520.9] | 94.0% (n=5) [92.2%, 95.8%] |
| rma_fixed | halfcheetah | 0, 1, 2, 3, 4 | 8,498.3 (n=5) [7,481.8, 9,514.8] | 8,438.5 (n=5) [7,444.1, 9,432.9] | 13,071.1 (n=5) [9,882.6, 16,259.6] | 3,275.1 (n=5) [1,085.8, 5,464.4] | 0.0% (n=5) [0.0%, 0.0%] |
| rma_fixed | walker2d | 0, 1, 2, 3, 4 | 3,531.2 (n=5) [2,584.4, 4,477.9] | 3,492.4 (n=5) [2,530.5, 4,454.3] | 6,072.5 (n=5) [5,629.7, 6,515.2] | 265.1 (n=5) [-106.5, 636.8] | 45.6% (n=5) [23.6%, 67.7%] |
| rma_fixed_pert | hopper | 0, 1, 2, 3, 4 | 1,655.0 (n=5) [1,395.1, 1,914.9] | 1,516.8 (n=5) [1,278.4, 1,755.1] | 2,867.3 (n=5) [2,009.4, 3,725.2] | 355.7 (n=5) [228.3, 483.1] | 85.9% (n=5) [76.0%, 95.8%] |
| rma_fixed_pert | halfcheetah | 0, 1, 2, 3, 4 | 9,416.0 (n=5) [8,873.5, 9,958.4] | 9,362.7 (n=5) [8,823.6, 9,901.7] | 13,459.9 (n=5) [12,450.0, 14,469.8] | 3,624.2 (n=5) [3,139.1, 4,109.3] | 0.0% (n=5) [0.0%, 0.0%] |
| rma_fixed_pert | walker2d | 0, 1, 2, 3, 4 | 4,803.6 (n=5) [3,989.4, 5,617.8] | 4,783.2 (n=5) [3,960.5, 5,605.9] | 6,087.5 (n=5) [5,534.6, 6,640.4] | 1,361.5 (n=5) [-207.4, 2,930.4] | 18.6% (n=5) [6.8%, 30.5%] |
| attr_plain | hopper | 0, 1, 2, 3, 4 | 1,149.2 (n=5) [531.9, 1,766.5] | 983.1 (n=5) [504.0, 1,462.1] | 3,044.2 (n=5) [842.4, 5,246.0] | 341.1 (n=5) [73.6, 608.6] | 93.6% (n=5) [89.4%, 97.8%] |
| attr_plain | halfcheetah | 0, 1, 2, 3, 4 | 8,571.2 (n=5) [7,279.9, 9,862.4] | 8,499.7 (n=5) [7,218.7, 9,780.7] | 14,017.9 (n=5) [10,142.1, 17,893.7] | 3,335.3 (n=5) [1,163.0, 5,507.5] | 0.0% (n=5) [0.0%, 0.0%] |
| attr_plain | walker2d | 0, 1, 2, 3, 4 | 4,062.6 (n=5) [3,031.4, 5,093.8] | 4,024.7 (n=5) [2,983.6, 5,065.8] | 6,413.9 (n=5) [5,720.2, 7,107.5] | 816.3 (n=5) [-309.2, 1,941.7] | 43.4% (n=5) [26.2%, 60.6%] |
| attr_plain_pert | hopper | 0, 1, 2, 3, 4 | 2,334.9 (n=5) [1,790.3, 2,879.5] | 2,216.2 (n=5) [1,654.9, 2,777.4] | 3,705.6 (n=5) [3,652.7, 3,758.4] | 464.8 (n=5) [384.9, 544.7] | 59.9% (n=5) [28.3%, 91.5%] |
| attr_plain_pert | halfcheetah | 0, 1, 2, 3, 4 | 9,329.9 (n=5) [8,503.2, 10,156.5] | 9,244.6 (n=5) [8,414.6, 10,074.6] | 15,869.8 (n=5) [15,110.0, 16,629.5] | 1,577.2 (n=5) [389.8, 2,764.6] | 0.0% (n=5) [0.0%, 0.0%] |
| attr_plain_pert | walker2d | 0, 1, 2, 3, 4 | 4,020.6 (n=5) [3,732.5, 4,308.7] | 3,998.1 (n=5) [3,713.3, 4,282.9] | 5,470.9 (n=5) [4,883.5, 6,058.3] | 811.6 (n=5) [177.5, 1,445.7] | 22.0% (n=5) [16.2%, 27.9%] |
| attr_nopert | hopper | — | — | — | — | — | — |
| attr_nopert | halfcheetah | — | — | — | — | — | — |
| attr_nopert | walker2d | — | — | — | — | — | — |
| Full | hopper | 0, 1, 2, 3, 4 | 2,415.0 (n=5) [2,067.5, 2,762.5] | 2,266.7 (n=5) [1,890.2, 2,643.1] | 3,967.1 (n=5) [3,765.6, 4,168.6] | 375.1 (n=5) [217.8, 532.4] | 63.2% (n=5) [34.8%, 91.6%] |
| Full | halfcheetah | 0, 1, 2, 3, 4 | 9,748.7 (n=5) [8,534.5, 10,962.9] | 9,684.7 (n=5) [8,466.2, 10,903.1] | 14,603.5 (n=5) [13,393.2, 15,813.8] | 2,344.6 (n=5) [1,067.9, 3,621.3] | 0.0% (n=5) [0.0%, 0.0%] |
| Full | walker2d | 0, 1, 2, 3, 4 | 5,999.8 (n=5) [5,357.2, 6,642.3] | 5,985.3 (n=5) [5,338.9, 6,631.7] | 6,906.8 (n=5) [6,483.1, 7,330.5] | 3,633.8 (n=5) [2,124.9, 5,142.6] | 9.4% (n=5) [1.0%, 17.8%] |
| no-beta | hopper | 0, 1, 2, 3, 4 | 2,039.1 (n=5) [1,705.6, 2,372.7] | 1,968.7 (n=5) [1,699.9, 2,237.6] | 2,307.9 (n=5) [1,494.8, 3,121.0] | 456.2 (n=5) [265.8, 646.5] | 81.7% (n=5) [68.9%, 94.4%] |
| no-beta | halfcheetah | 0, 1, 2, 3, 4 | 9,351.7 (n=5) [8,586.8, 10,116.7] | 9,283.8 (n=5) [8,522.1, 10,045.4] | 14,521.1 (n=5) [13,020.4, 16,021.9] | 2,357.7 (n=5) [1,599.6, 3,115.9] | 0.0% (n=5) [0.0%, 0.0%] |
| no-beta | walker2d | 0, 1, 2, 3, 4 | 5,627.2 (n=5) [4,680.6, 6,573.9] | 5,608.4 (n=5) [4,656.0, 6,560.8] | 6,815.0 (n=5) [6,218.7, 7,411.4] | 2,354.4 (n=5) [446.7, 4,262.1] | 12.7% (n=5) [4.9%, 20.5%] |
| nodyn | hopper | 0, 1, 2 | 2,638.9 (n=3) [2,217.8, 3,059.9] | 2,526.9 (n=3) [2,058.6, 2,995.2] | 3,653.6 (n=3) [3,593.7, 3,713.5] | 509.5 (n=3) [435.6, 583.4] | 36.9% (n=3) [-2.0%, 75.8%] |
| nodyn | halfcheetah | 0, 1, 2 | 10,307.1 (n=3) [7,999.2, 12,615.1] | 10,250.2 (n=3) [7,943.3, 12,557.0] | 14,678.8 (n=3) [12,173.7, 17,184.0] | 3,272.6 (n=3) [657.8, 5,887.3] | 0.0% (n=3) [0.0%, 0.0%] |
| nodyn | walker2d | 0, 1, 2 | 5,336.6 (n=3) [2,638.6, 8,034.6] | 5,324.6 (n=3) [2,608.3, 8,040.9] | 6,082.3 (n=3) [4,441.9, 7,722.8] | 3,649.1 (n=3) [-3,692.2, 10,990.4] | 8.6% (n=3) [-27.2%, 44.4%] |
| noprobe | hopper | 0, 1, 2 | 2,415.5 (n=3) [1,519.8, 3,311.1] | 2,261.7 (n=3) [1,259.0, 3,264.4] | 3,802.0 (n=3) [3,698.8, 3,905.1] | 471.6 (n=3) [151.4, 791.7] | 54.9% (n=3) [2.4%, 107.4%] |
| noprobe | halfcheetah | 0, 1, 2 | 9,557.6 (n=3) [6,882.3, 12,232.8] | 9,496.1 (n=3) [6,792.8, 12,199.4] | 14,210.4 (n=3) [10,626.3, 17,794.5] | 3,801.4 (n=3) [110.7, 7,492.1] | 0.0% (n=3) [0.0%, 0.0%] |
| noprobe | walker2d | 0, 1, 2 | 4,769.1 (n=3) [2,783.0, 6,755.2] | 4,746.7 (n=3) [2,769.4, 6,723.9] | 6,131.5 (n=3) [3,620.0, 8,643.0] | 987.4 (n=3) [-578.9, 2,553.8] | 19.4% (n=3) [14.8%, 24.1%] |
| RMA+ | hopper | 1 | 2,102.2 (n=1) n<3 | 1,945.9 (n=1) n<3 | 3,817.5 (n=1) n<3 | 471.8 (n=1) n<3 | 72.6% (n=1) n<3 |
| RMA+ | halfcheetah | 0, 1, 2 | 9,862.9 (n=3) [9,567.9, 10,158.0] | 9,798.1 (n=3) [9,510.9, 10,085.3] | 14,759.7 (n=3) [11,764.4, 17,755.0] | 2,938.3 (n=3) [-1,394.3, 7,270.9] | 0.0% (n=3) [0.0%, 0.0%] |
| RMA+ | walker2d | — | — | — | — | — | — |


## T2 Factorial (2×2×2) and encoder-supervision arms

Position = (history representation z, action-gain perturbation D, beta), read from the trained configuration, or from the committed recipe when the arm has no job folder yet. Supervision = the encoder losses that train the encoder. `where` names the result root of every seed.

### 2×2×2 cells

| arm | position / supervision | task | full, mean over seeds | seeds | where |
|---|---|---|---|---|---|
| Full | (1, 1, 1) | hopper | 2,415.0 (n=5) | 0, 1, 2, 3, 4 | 0,1,2,3,4←verdict-2026-12-10 |
| Full | (1, 1, 1) | halfcheetah | 9,748.7 (n=5) | 0, 1, 2, 3, 4 | 0,1,2,3,4←verdict-2026-12-10 |
| Full | (1, 1, 1) | walker2d | 5,999.8 (n=5) | 0, 1, 2, 3, 4 | 0,1,2,3,4←verdict-2026-12-10 |
| no-beta | (1, 1, 0) | hopper | 2,039.1 (n=5) | 0, 1, 2, 3, 4 | 0,1,2,3,4←verdict-2026-12-10 |
| no-beta | (1, 1, 0) | halfcheetah | 9,351.7 (n=5) | 0, 1, 2, 3, 4 | 0,1,2,3,4←verdict-2026-12-10 |
| no-beta | (1, 1, 0) | walker2d | 5,627.2 (n=5) | 0, 1, 2, 3, 4 | 0,1,2,3,4←verdict-2026-12-10 |
| attr_nopert | (1, 0, 1); recipe: z / - / beta | hopper | — | — | — |
| attr_nopert | (1, 0, 1); recipe: z / - / beta | halfcheetah | — | — | — |
| attr_nopert | (1, 0, 1); recipe: z / - / beta | walker2d | — | — | — |
| attr_nopert_nobeta | (1, 0, 0); recipe: z / - / - | hopper | — | — | — |
| attr_nopert_nobeta | (1, 0, 0); recipe: z / - / - | halfcheetah | — | — | — |
| attr_nopert_nobeta | (1, 0, 0); recipe: z / - / - | walker2d | — | — | — |
| attr_nohist | (0, 1, 1); recipe: - / D / beta | hopper | — | — | — |
| attr_nohist | (0, 1, 1); recipe: - / D / beta | halfcheetah | — | — | — |
| attr_nohist | (0, 1, 1); recipe: - / D / beta | walker2d | — | — | — |
| attr_plain_pert | (0, 1, 0); recipe: - / D / - | hopper | 2,334.9 (n=5) | 0, 1, 2, 3, 4 | 0,1,2,3,4←verdict-2026-12-10 |
| attr_plain_pert | (0, 1, 0); recipe: - / D / - | halfcheetah | 9,329.9 (n=5) | 0, 1, 2, 3, 4 | 0,1,2,3,4←verdict-2026-12-10 |
| attr_plain_pert | (0, 1, 0); recipe: - / D / - | walker2d | 4,020.6 (n=5) | 0, 1, 2, 3, 4 | 0,1,2,3,4←verdict-2026-12-10 |
| attr_plain_beta | (0, 0, 1); recipe: - / - / beta | hopper | — | — | — |
| attr_plain_beta | (0, 0, 1); recipe: - / - / beta | halfcheetah | — | — | — |
| attr_plain_beta | (0, 0, 1); recipe: - / - / beta | walker2d | — | — | — |
| attr_plain | (0, 0, 0); recipe: - / - / - | hopper | 1,149.2 (n=5) | 0, 1, 2, 3, 4 | 0,1,2,3,4←verdict-2026-12-10 |
| attr_plain | (0, 0, 0); recipe: - / - / - | halfcheetah | 8,571.2 (n=5) | 0, 1, 2, 3, 4 | 0,1,2,3,4←verdict-2026-12-10 |
| attr_plain | (0, 0, 0); recipe: - / - / - | walker2d | 4,062.6 (n=5) | 0, 1, 2, 3, 4 | 0,1,2,3,4←verdict-2026-12-10 |


Contrast against Full (Welch; difference = arm − Full; the per-seed values are printed below five seeds on either side).

| contrast | task | left mean (n) | right mean (n) | difference | 95% t interval | t (df) | p | p Holm | per-seed values |
|---|---|---|---|---|---|---|---|---|---|
| no-beta − Full | hopper | 2,039.1 (n=5) | 2,415.0 (n=5) | -375.9 | [-776.1, 24.3] | -2.17 (8.0) | 0.0622 | 0.3733 | — |
| no-beta − Full | halfcheetah | 9,351.7 (n=5) | 9,748.7 (n=5) | -397.0 | [-1,628.7, 834.8] | -0.77 (6.7) | 0.4685 | 1.0000 | — |
| no-beta − Full | walker2d | 5,627.2 (n=5) | 5,999.8 (n=5) | -372.5 | [-1,345.8, 600.8] | -0.90 (7.0) | 0.3959 | 1.0000 | — |
| attr_nopert − Full | hopper | — | 2,415.0 (n=5) | — | — | — | — | — | — |
| attr_nopert − Full | halfcheetah | — | 9,748.7 (n=5) | — | — | — | — | — | — |
| attr_nopert − Full | walker2d | — | 5,999.8 (n=5) | — | — | — | — | — | — |
| attr_nopert_nobeta − Full | hopper | — | 2,415.0 (n=5) | — | — | — | — | — | — |
| attr_nopert_nobeta − Full | halfcheetah | — | 9,748.7 (n=5) | — | — | — | — | — | — |
| attr_nopert_nobeta − Full | walker2d | — | 5,999.8 (n=5) | — | — | — | — | — | — |
| attr_nohist − Full | hopper | — | 2,415.0 (n=5) | — | — | — | — | — | — |
| attr_nohist − Full | halfcheetah | — | 9,748.7 (n=5) | — | — | — | — | — | — |
| attr_nohist − Full | walker2d | — | 5,999.8 (n=5) | — | — | — | — | — | — |
| attr_plain_pert − Full | hopper | 2,334.9 (n=5) | 2,415.0 (n=5) | -80.1 | [-633.8, 473.5] | -0.34 (6.8) | 0.7410 | 1.0000 | — |
| attr_plain_pert − Full | halfcheetah | 9,329.9 (n=5) | 9,748.7 (n=5) | -418.8 | [-1,668.0, 830.3] | -0.79 (7.1) | 0.4543 | 1.0000 | — |
| attr_plain_pert − Full | walker2d | 4,020.6 (n=5) | 5,999.8 (n=5) | -1,979.2 | [-2,612.3, -1,346.0] | -7.80 (5.5) | 0.0003 | 0.0031 | — |
| attr_plain_beta − Full | hopper | — | 2,415.0 (n=5) | — | — | — | — | — | — |
| attr_plain_beta − Full | halfcheetah | — | 9,748.7 (n=5) | — | — | — | — | — | — |
| attr_plain_beta − Full | walker2d | — | 5,999.8 (n=5) | — | — | — | — | — | — |
| attr_plain − Full | hopper | 1,149.2 (n=5) | 2,415.0 (n=5) | -1,265.8 | [-1,882.9, -648.7] | -4.96 (6.3) | 0.0022 | 0.0177 | — |
| attr_plain − Full | halfcheetah | 8,571.2 (n=5) | 9,748.7 (n=5) | -1,177.5 | [-2,650.6, 295.6] | -1.84 (8.0) | 0.1025 | 0.5123 | — |
| attr_plain − Full | walker2d | 4,062.6 (n=5) | 5,999.8 (n=5) | -1,937.2 | [-2,981.4, -892.9] | -4.43 (6.7) | 0.0034 | 0.0238 | — |

Holm over all 9 (task × contrast) pairs with a test in this table (the arms of this sub-table × 3 tasks); 3 rejected at 0.05 after adjustment.

Other metrics of the same contrasts (difference [95% t interval]).

| arm | contrast | task | ood | in_range | nominal | worst10 | termination_rate |
|---|---|---|---|---|---|---|---|
| no-beta | no-beta − Full | hopper | -297.9 [-689.3, 93.4] | -1,077.3 [-1,998.1, -156.6] | -1,659.2 [-2,462.1, -856.4] | +81.0 [-125.3, 287.4] | +18.4% [-9.6%, 46.4%] |
| no-beta | no-beta − Full | halfcheetah | -400.9 [-1,635.4, 833.6] | -97.9 [-1,698.4, 1,502.7] | -82.4 [-1,696.3, 1,531.6] | +13.1 [-1,271.0, 1,297.3] | +0.0% (no test) |
| no-beta | no-beta − Full | walker2d | -377.0 [-1,356.1, 602.2] | -93.0 [-712.0, 525.9] | -91.8 [-711.0, 527.4] | -1,279.4 [-3,318.3, 759.6] | +3.2% [-6.3%, 12.8%] |
| attr_nopert | attr_nopert − Full | hopper | — | — | — | — | — |
| attr_nopert | attr_nopert − Full | halfcheetah | — | — | — | — | — |
| attr_nopert | attr_nopert − Full | walker2d | — | — | — | — | — |
| attr_nopert_nobeta | attr_nopert_nobeta − Full | hopper | — | — | — | — | — |
| attr_nopert_nobeta | attr_nopert_nobeta − Full | halfcheetah | — | — | — | — | — |
| attr_nopert_nobeta | attr_nopert_nobeta − Full | walker2d | — | — | — | — | — |
| attr_nohist | attr_nohist − Full | hopper | — | — | — | — | — |
| attr_nohist | attr_nohist − Full | halfcheetah | — | — | — | — | — |
| attr_nohist | attr_nohist − Full | walker2d | — | — | — | — | — |
| attr_plain_pert | attr_plain_pert − Full | hopper | -50.5 [-626.2, 525.2] | -347.2 [-856.8, 162.5] | -261.6 [-460.4, -62.8] | +89.7 [-66.2, 245.6] | -3.3% [-38.7%, 32.1%] |
| attr_plain_pert | attr_plain_pert − Full | halfcheetah | -440.1 [-1,693.7, 813.6] | +1,194.0 [-48.3, 2,436.3] | +1,266.3 [39.2, 2,493.3] | -767.4 [-2,216.8, 682.1] | +0.0% (no test) |
| attr_plain_pert | attr_plain_pert − Full | walker2d | -1,987.2 [-2,623.8, -1,350.6] | -1,474.6 [-2,093.6, -855.6] | -1,435.9 [-2,048.0, -823.8] | -2,822.2 [-4,306.6, -1,337.8] | +12.6% [3.9%, 21.3%] |
| attr_plain_beta | attr_plain_beta − Full | hopper | — | — | — | — | — |
| attr_plain_beta | attr_plain_beta − Full | halfcheetah | — | — | — | — | — |
| attr_plain_beta | attr_plain_beta − Full | walker2d | — | — | — | — | — |
| attr_plain | attr_plain − Full | hopper | -1,283.6 [-1,794.6, -772.6] | -1,105.7 [-2,978.4, 767.0] | -922.9 [-3,119.6, 1,273.8] | -34.0 [-302.7, 234.7] | +30.4% [2.1%, 58.7%] |
| attr_plain | attr_plain − Full | halfcheetah | -1,185.0 [-2,654.0, 284.0] | -613.4 [-4,422.2, 3,195.4] | -585.6 [-4,399.4, 3,228.2] | +990.7 [-1,191.5, 3,172.8] | +0.0% (no test) |
| attr_plain | attr_plain − Full | walker2d | -1,960.6 [-3,014.3, -906.9] | -459.3 [-1,126.0, 207.4] | -492.9 [-1,193.3, 207.4] | -2,817.5 [-4,403.3, -1,231.7] | +34.0% [17.0%, 51.0%] |

### encoder supervision

| arm | position / supervision | task | full, mean over seeds | seeds | where |
|---|---|---|---|---|---|
| Full | (1, 1, 1) | hopper | 2,415.0 (n=5) | 0, 1, 2, 3, 4 | 0,1,2,3,4←verdict-2026-12-10 |
| Full | (1, 1, 1) | halfcheetah | 9,748.7 (n=5) | 0, 1, 2, 3, 4 | 0,1,2,3,4←verdict-2026-12-10 |
| Full | (1, 1, 1) | walker2d | 5,999.8 (n=5) | 0, 1, 2, 3, 4 | 0,1,2,3,4←verdict-2026-12-10 |
| nodyn | probe only (λ_dyn 1, λ_probe 0.1, λ_cons 0.1; privileged critic) | hopper | 2,638.9 (n=3: 2,702.0 / 2,767.7 / 2,446.8) | 0, 1, 2 | 0,1,2←verdict-2026-12-10 |
| nodyn | probe only (λ_dyn 1, λ_probe 0.1, λ_cons 0.1; privileged critic) | halfcheetah | 10,307.1 (n=3: 9,282.0 / 10,545.8 / 11,093.6) | 0, 1, 2 | 0,1,2←verdict-2026-12-10 |
| nodyn | probe only (λ_dyn 1, λ_probe 0.1, λ_cons 0.1; privileged critic) | walker2d | 5,336.6 (n=3: 6,179.1 / 5,719.8 / 4,110.8) | 0, 1, 2 | 0,1,2←verdict-2026-12-10 |
| noprobe | prediction only (λ_dyn 1, λ_probe 0, λ_cons 0.1; privileged critic) | hopper | 2,415.5 (n=3: 2,071.0 / 2,790.2 / 2,385.2) | 0, 1, 2 | 0,1,2←verdict-2026-12-10 |
| noprobe | prediction only (λ_dyn 1, λ_probe 0, λ_cons 0.1; privileged critic) | halfcheetah | 9,557.6 (n=3: 8,390.6 / 10,513.0 / 9,769.1) | 0, 1, 2 | 0,1,2←verdict-2026-12-10 |
| noprobe | prediction only (λ_dyn 1, λ_probe 0, λ_cons 0.1; privileged critic) | walker2d | 4,769.1 (n=3: 3,933.3 / 4,847.5 / 5,526.5) | 0, 1, 2 | 0,1,2←verdict-2026-12-10 |
| RMA+ | none (λ_dyn 1, λ_probe 0, λ_cons 0.1; privileged critic) | hopper | 2,102.2 (n=1: 2,102.2) | 1 | 1←verdict-2026-12-10 |
| RMA+ | none (λ_dyn 1, λ_probe 0, λ_cons 0.1; privileged critic) | halfcheetah | 9,862.9 (n=3: 9,798.2 / 10,000.0 / 9,790.6) | 0, 1, 2 | 0,1,2←verdict-2026-12-10 |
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
| nodyn − Full | hopper | 2,638.9 (n=3) | 2,415.0 (n=5) | +223.8 | [-165.8, 613.5] | 1.41 (5.9) | 0.2090 | 1.0000 | nodyn 2,702.0 / 2,767.7 / 2,446.8 · Full 2,387.8 / 2,808.8 / 2,563.8 / 2,121.3 / 2,193.4 |
| nodyn − Full | halfcheetah | 10,307.1 (n=3) | 9,748.7 (n=5) | +558.4 | [-1,276.3, 2,393.1] | 0.81 (4.5) | 0.4599 | 1.0000 | nodyn 9,282.0 / 10,545.8 / 11,093.6 · Full 9,105.4 / 9,866.3 / 11,265.7 / 9,803.1 / 8,703.1 |
| nodyn − Full | walker2d | 5,336.6 (n=3) | 5,999.8 (n=5) | -663.2 | [-3,014.0, 1,687.6] | -0.99 (2.6) | 0.4055 | 1.0000 | nodyn 6,179.1 / 5,719.8 / 4,110.8 · Full 5,362.7 / 5,791.9 / 5,788.3 / 6,429.3 / 6,626.7 |
| noprobe − Full | hopper | 2,415.5 (n=3) | 2,415.0 (n=5) | +0.4 | [-715.6, 716.5] | 0.00 (3.5) | 0.9986 | 1.0000 | noprobe 2,071.0 / 2,790.2 / 2,385.2 · Full 2,387.8 / 2,808.8 / 2,563.8 / 2,121.3 / 2,193.4 |
| noprobe − Full | halfcheetah | 9,557.6 (n=3) | 9,748.7 (n=5) | -191.1 | [-2,305.6, 1,923.4] | -0.25 (4.0) | 0.8139 | 1.0000 | noprobe 8,390.6 / 10,513.0 / 9,769.1 · Full 9,105.4 / 9,866.3 / 11,265.7 / 9,803.1 / 8,703.1 |
| noprobe − Full | walker2d | 4,769.1 (n=3) | 5,999.8 (n=5) | -1,230.7 | [-2,863.0, 401.7] | -2.38 (3.0) | 0.0963 | 0.6741 | noprobe 3,933.3 / 4,847.5 / 5,526.5 · Full 5,362.7 / 5,791.9 / 5,788.3 / 6,429.3 / 6,626.7 |
| RMA+ − Full | hopper | 2,102.2 (n=1) | 2,415.0 (n=5) | -312.9 | — | — | — | — | RMA+ 2,102.2 · Full 2,387.8 / 2,808.8 / 2,563.8 / 2,121.3 / 2,193.4 |
| RMA+ − Full | halfcheetah | 9,862.9 (n=3) | 9,748.7 (n=5) | +114.2 | [-1,092.7, 1,321.2] | 0.26 (4.2) | 0.8085 | 1.0000 | RMA+ 9,798.2 / 10,000.0 / 9,790.6 · Full 9,105.4 / 9,866.3 / 11,265.7 / 9,803.1 / 8,703.1 |
| RMA+ − Full | walker2d | — | 5,999.8 (n=5) | — | — | — | — | — | — |
| attr_labelenc − Full | hopper | — | 2,415.0 (n=5) | — | — | — | — | — | — |
| attr_labelenc − Full | halfcheetah | — | 9,748.7 (n=5) | — | — | — | — | — | — |
| attr_labelenc − Full | walker2d | — | 5,999.8 (n=5) | — | — | — | — | — | — |
| attr_nopriv − Full | hopper | — | 2,415.0 (n=5) | — | — | — | — | — | — |
| attr_nopriv − Full | halfcheetah | — | 9,748.7 (n=5) | — | — | — | — | — | — |
| attr_nopriv − Full | walker2d | — | 5,999.8 (n=5) | — | — | — | — | — | — |

- No test for RMA+ − Full on hopper: needs at least two seeds per side (left 1, right 5).
Holm over all 7 (task × contrast) pairs with a test in this table (the arms of this sub-table × 3 tasks); 0 rejected at 0.05 after adjustment.

Other metrics of the same contrasts (difference [95% t interval]).

| arm | contrast | task | ood | in_range | nominal | worst10 | termination_rate |
|---|---|---|---|---|---|---|---|
| nodyn | nodyn − Full | hopper | +260.2 [-166.8, 687.3] | -103.7 [-466.9, 259.5] | -313.5 [-513.4, -113.6] | +134.4 [-20.8, 289.7] | -26.3% [-60.1%, 7.5%] |
| nodyn | nodyn − Full | halfcheetah | +565.5 [-1,269.1, 2,400.1] | +21.0 [-1,877.6, 1,919.5] | +75.3 [-1,905.1, 2,055.8] | +928.0 [-1,139.8, 2,995.7] | +0.0% (no test) |
| nodyn | nodyn − Full | walker2d | -660.7 [-3,027.9, 1,706.4] | -816.9 [-2,162.1, 528.4] | -824.5 [-2,231.8, 582.9] | +15.3 [-6,552.0, 6,582.7] | -0.8% [-32.1%, 30.4%] |
| noprobe | noprobe − Full | hopper | -5.0 [-809.9, 799.9] | +49.1 [-314.3, 412.5] | -165.1 [-364.0, 33.8] | +96.5 [-156.8, 349.7] | -8.3% [-50.2%, 33.6%] |
| noprobe | noprobe − Full | halfcheetah | -188.5 [-2,325.5, 1,948.5] | -388.0 [-3,250.2, 2,474.1] | -393.1 [-3,316.9, 2,530.7] | +1,456.8 [-1,542.0, 4,455.7] | +0.0% (no test) |
| noprobe | noprobe − Full | walker2d | -1,238.7 [-2,860.7, 383.4] | -728.2 [-3,078.0, 1,621.5] | -775.3 [-3,090.5, 1,539.9] | -2,646.3 [-4,247.8, -1,044.8] | +10.0% [1.7%, 18.3%] |
| RMA+ | RMA+ − Full | hopper | -320.8 (no test) | -241.7 (no test) | -149.7 (no test) | +96.7 (no test) | +9.3% (no test) |
| RMA+ | RMA+ − Full | halfcheetah | +113.4 [-1,098.1, 1,324.9] | +175.0 [-2,294.5, 2,644.5] | +156.2 [-2,228.0, 2,540.5] | +593.7 [-3,029.6, 4,217.1] | +0.0% (no test) |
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
| attr_plain | hopper | — | 1,149.2 (n=5) | — |
| attr_plain | halfcheetah | — | 8,571.2 (n=5) | — |
| attr_plain | walker2d | — | 4,062.6 (n=5) | — |
| attr_plain_pert | hopper | — | 2,334.9 (n=5) | — |
| attr_plain_pert | halfcheetah | — | 9,329.9 (n=5) | — |
| attr_plain_pert | walker2d | — | 4,020.6 (n=5) | — |
| Full | hopper | 2,355.4 (n=5) | 2,220.8 (n=5) | 2,415.0 (n=5) |
| Full | halfcheetah | 9,606.1 (n=5) | 9,290.4 (n=5) | 9,748.7 (n=5) |
| Full | walker2d | 5,901.4 (n=5) | 5,811.3 (n=5) | 5,999.8 (n=5) |
| no-beta | hopper | — | 2,039.1 (n=5) | — |
| no-beta | halfcheetah | — | 9,351.7 (n=5) | — |
| no-beta | walker2d | — | 5,627.2 (n=5) | — |
| nodyn | hopper | — | 2,320.2 (n=3: 2,703.6 / 2,597.5 / 1,659.4) | 2,638.9 (n=3: 2,702.0 / 2,767.7 / 2,446.8) |
| nodyn | halfcheetah | — | 10,034.6 (n=3: 9,053.1 / 10,274.4 / 10,776.3) | 10,307.1 (n=3: 9,282.0 / 10,545.8 / 11,093.6) |
| nodyn | walker2d | — | 5,330.7 (n=3: 6,367.8 / 5,681.7 / 3,942.7) | 5,336.6 (n=3: 6,179.1 / 5,719.8 / 4,110.8) |
| noprobe | hopper | — | 2,156.6 (n=3: 1,927.5 / 2,489.3 / 2,053.0) | 2,415.5 (n=3: 2,071.0 / 2,790.2 / 2,385.2) |
| noprobe | halfcheetah | — | 9,316.9 (n=3: 8,189.9 / 10,300.3 / 9,460.6) | 9,557.6 (n=3: 8,390.6 / 10,513.0 / 9,769.1) |
| noprobe | walker2d | — | 4,872.9 (n=3: 4,172.8 / 4,829.3 / 5,616.7) | 4,769.1 (n=3: 3,933.3 / 4,847.5 / 5,526.5) |
| RMA+ | hopper | — | 2,102.2 (n=1: 2,102.2) | 2,163.0 (n=1: 2,163.0) |
| RMA+ | halfcheetah | — | 9,862.9 (n=3: 9,798.2 / 10,000.0 / 9,790.6) | 9,964.5 (n=3: 9,800.1 / 10,128.5 / 9,965.0) |
| attr_full_cpu | hopper | — | — | 2,691.9 (n=2: 2,916.0 / 2,467.9) |
| attr_full_cpu | halfcheetah | — | — | 10,171.1 (n=2: 10,520.2 / 9,822.0) |
| attr_full_cpu | walker2d | — | — | 5,053.7 (n=2: 4,604.8 / 5,502.6) |

| arm | contrast | task | left mean (n) | right mean (n) | difference | 95% t interval | t (df) | p | p Holm | per-seed values |
|---|---|---|---|---|---|---|---|---|---|---|
| Full | betamin − beta1 | hopper | 2,415.0 (n=5) | 2,220.8 (n=5) | +194.2 | [34.2, 354.3] | 3.37 (4) | 0.0281 | 0.2806 | Δ +413.8 / +178.5 / +82.6 / +174.0 / +122.4 |
| Full | gated − betamin | hopper | 2,355.4 (n=5) | 2,415.0 (n=5) | -59.6 | [-176.0, 56.8] | -1.42 (4) | 0.2282 | 0.9390 | Δ -190.1 / -124.6 / -22.2 / +14.7 / +24.1 |
| Full | betamin − beta1 | halfcheetah | 9,748.7 (n=5) | 9,290.4 (n=5) | +458.3 | [109.7, 806.9] | 3.65 (4) | 0.0218 | 0.2394 | Δ +955.4 / +400.9 / +298.9 / +310.4 / +325.9 |
| Full | gated − betamin | halfcheetah | 9,606.1 (n=5) | 9,748.7 (n=5) | -142.6 | [-330.8, 45.6] | -2.10 (4) | 0.1032 | 0.7224 | Δ -405.5 / -131.4 / -85.6 / -61.1 / -29.5 |
| Full | betamin − beta1 | walker2d | 5,999.8 (n=5) | 5,811.3 (n=5) | +188.4 | [-28.6, 405.5] | 2.41 (4) | 0.0735 | 0.5878 | Δ +210.4 / +318.8 / +195.5 / -105.7 / +323.2 |
| Full | gated − betamin | walker2d | 5,901.4 (n=5) | 5,999.8 (n=5) | -98.4 | [-243.6, 46.8] | -1.88 (4) | 0.1331 | 0.7987 | Δ +29.4 / -237.8 / -195.9 / -2.0 / -85.8 |
| nodyn | betamin − beta1 | hopper | 2,638.9 (n=3) | 2,320.2 (n=3) | +318.7 | [-712.1, 1,349.5] | 1.33 (2) | 0.3148 | 0.9390 | Δ -1.6 / +170.2 / +787.5 |
| nodyn | betamin − beta1 | halfcheetah | 10,307.1 (n=3) | 10,034.6 (n=3) | +272.5 | [162.6, 382.4] | 10.67 (2) | 0.0087 | 0.1127 | Δ +228.9 / +271.3 / +317.4 |
| nodyn | betamin − beta1 | walker2d | 5,336.6 (n=3) | 5,330.7 (n=3) | +5.9 | [-442.7, 454.4] | 0.06 (2) | 0.9603 | 0.9603 | Δ -188.7 / +38.1 / +168.1 |
| noprobe | betamin − beta1 | hopper | 2,415.5 (n=3) | 2,156.6 (n=3) | +258.9 | [7.6, 510.1] | 4.43 (2) | 0.0473 | 0.4257 | Δ +143.5 / +300.9 / +332.2 |
| noprobe | betamin − beta1 | halfcheetah | 9,557.6 (n=3) | 9,316.9 (n=3) | +240.6 | [93.9, 387.4] | 7.05 (2) | 0.0195 | 0.2341 | Δ +200.7 / +212.7 / +308.5 |
| noprobe | betamin − beta1 | walker2d | 4,769.1 (n=3) | 4,872.9 (n=3) | -103.8 | [-425.4, 217.8] | -1.39 (2) | 0.2993 | 0.9390 | Δ -239.5 / +18.3 / -90.2 |
| RMA+ | betamin − beta1 | hopper | 2,163.0 (n=1) | 2,102.2 (n=1) | +60.8 | — | — | — | — | Δ +60.8 |
| RMA+ | betamin − beta1 | halfcheetah | 9,964.5 (n=3) | 9,862.9 (n=3) | +101.6 | [-120.4, 323.6] | 1.97 (2) | 0.1878 | 0.9390 | Δ +1.9 / +128.5 / +174.4 |

- No test for betamin − beta1 on hopper: needs at least two seeds per side (left 1, right 1).
32 arm × task × rule pairs have no evaluation on one side and are not listed.
Holm over all 13 (task × contrast) pairs with a test in this table (every arm × task × rule pair with a test); 0 rejected at 0.05 after adjustment.

Other metrics of the same contrasts (difference [95% t interval]).

| arm | contrast | task | ood | in_range | nominal | worst10 | termination_rate |
|---|---|---|---|---|---|---|---|
| Full | betamin − beta1 | hopper | +183.2 [41.0, 325.4] | +293.6 [-189.8, 777.1] | +277.6 [-363.2, 918.5] | -63.5 [-141.0, 14.0] | -12.8% [-19.0%, -6.6%] |
| Full | gated − betamin | hopper | -40.0 [-144.5, 64.6] | -236.4 [-709.1, 236.3] | -310.9 [-997.4, 375.6] | +6.9 [-31.1, 45.0] | +9.0% [2.2%, 15.8%] |
| Full | betamin − beta1 | halfcheetah | +464.3 [109.2, 819.5] | +0.1 [-281.1, 281.3] | -133.0 [-352.7, 86.7] | +324.7 [55.3, 594.0] | +0.0% (no test) |
| Full | gated − betamin | halfcheetah | -144.6 [-337.7, 48.6] | +5.1 [-332.7, 342.8] | +102.3 [-163.9, 368.5] | -48.2 [-140.1, 43.7] | +0.0% (no test) |
| Full | betamin − beta1 | walker2d | +189.2 [-26.5, 404.9] | +141.5 [-789.2, 1,072.2] | +392.7 [-1,262.5, 2,047.8] | +1,231.7 [-106.0, 2,569.3] | -7.9% [-14.1%, -1.7%] |
| Full | gated − betamin | walker2d | -98.5 [-248.4, 51.4] | -91.7 [-878.6, 695.2] | -295.2 [-1,673.0, 1,082.7] | -398.4 [-1,109.7, 312.9] | +5.3% [0.3%, 10.4%] |
| nodyn | betamin − beta1 | hopper | +331.4 [-682.0, 1,344.8] | +204.3 [-1,011.4, 1,420.0] | +158.5 [-819.2, 1,136.3] | +160.2 [-594.7, 915.1] | -23.2% [-57.1%, 10.8%] |
| nodyn | betamin − beta1 | halfcheetah | +277.5 [167.0, 388.0] | -106.0 [-344.1, 132.1] | -52.5 [-230.2, 125.2] | +608.5 [-648.2, 1,865.2] | +0.0% (no test) |
| nodyn | betamin − beta1 | walker2d | +9.1 [-444.7, 463.0] | -200.0 [-327.1, -72.8] | -215.9 [-266.3, -165.4] | +354.6 [-1,032.4, 1,741.7] | -4.2% [-16.4%, 8.1%] |
| noprobe | betamin − beta1 | hopper | +221.1 [-7.8, 450.0] | +598.8 [128.9, 1,068.7] | +512.2 [-1,829.4, 2,853.7] | -6.5 [-62.2, 49.2] | -10.7% [-13.1%, -8.2%] |
| noprobe | betamin − beta1 | halfcheetah | +243.8 [101.3, 386.4] | -2.3 [-586.8, 582.2] | +57.2 [-688.2, 802.7] | +282.2 [-189.7, 754.0] | +0.0% (no test) |
| noprobe | betamin − beta1 | walker2d | -102.9 [-430.8, 225.1] | -163.5 [-263.4, -63.5] | -201.7 [-256.6, -146.7] | -235.9 [-828.7, 356.8] | -1.3% [-4.7%, 2.0%] |
| RMA+ | betamin − beta1 | hopper | +67.5 (no test) | +0.5 (no test) | -356.2 (no test) | -63.7 (no test) | -22.8% (no test) |
| RMA+ | betamin − beta1 | halfcheetah | +105.1 [-119.5, 329.7] | -166.4 [-353.9, 21.0] | -172.2 [-479.3, 134.9] | +208.0 [-821.8, 1,237.7] | +0.0% (no test) |

Per-seed values of `full` under each rule.

| arm | task | seed | gated | beta1 | betamin |
|---|---|---|---|---|---|
| attr_plain | hopper | 0 | — | 1,339.4 | — |
| attr_plain | hopper | 1 | — | 1,516.4 | — |
| attr_plain | hopper | 2 | — | 293.9 | — |
| attr_plain | hopper | 3 | — | 1,442.4 | — |
| attr_plain | hopper | 4 | — | 1,154.0 | — |
| attr_plain | halfcheetah | 0 | — | 7,940.9 | — |
| attr_plain | halfcheetah | 1 | — | 8,075.2 | — |
| attr_plain | halfcheetah | 2 | — | 9,907.5 | — |
| attr_plain | halfcheetah | 3 | — | 7,498.0 | — |
| attr_plain | halfcheetah | 4 | — | 9,434.2 | — |
| attr_plain | walker2d | 0 | — | 3,505.6 | — |
| attr_plain | walker2d | 1 | — | 5,263.4 | — |
| attr_plain | walker2d | 2 | — | 3,240.1 | — |
| attr_plain | walker2d | 3 | — | 4,548.3 | — |
| attr_plain | walker2d | 4 | — | 3,755.6 | — |
| attr_plain_pert | hopper | 0 | — | 2,378.5 | — |
| attr_plain_pert | hopper | 1 | — | 2,474.4 | — |
| attr_plain_pert | hopper | 2 | — | 2,814.9 | — |
| attr_plain_pert | hopper | 3 | — | 1,617.4 | — |
| attr_plain_pert | hopper | 4 | — | 2,389.2 | — |
| attr_plain_pert | halfcheetah | 0 | — | 10,136.8 | — |
| attr_plain_pert | halfcheetah | 1 | — | 9,603.7 | — |
| attr_plain_pert | halfcheetah | 2 | — | 8,472.6 | — |
| attr_plain_pert | halfcheetah | 3 | — | 9,596.9 | — |
| attr_plain_pert | halfcheetah | 4 | — | 8,839.2 | — |
| attr_plain_pert | walker2d | 0 | — | 3,987.1 | — |
| attr_plain_pert | walker2d | 1 | — | 3,963.9 | — |
| attr_plain_pert | walker2d | 2 | — | 4,323.2 | — |
| attr_plain_pert | walker2d | 3 | — | 4,134.4 | — |
| attr_plain_pert | walker2d | 4 | — | 3,694.3 | — |
| Full | hopper | 0 | 2,197.7 | 1,974.1 | 2,387.8 |
| Full | hopper | 1 | 2,684.3 | 2,630.3 | 2,808.8 |
| Full | hopper | 2 | 2,541.6 | 2,481.2 | 2,563.8 |
| Full | hopper | 3 | 2,136.0 | 1,947.4 | 2,121.3 |
| Full | hopper | 4 | 2,217.5 | 2,071.0 | 2,193.4 |
| Full | halfcheetah | 0 | 8,699.9 | 8,149.9 | 9,105.4 |
| Full | halfcheetah | 1 | 9,735.0 | 9,465.4 | 9,866.3 |
| Full | halfcheetah | 2 | 11,180.0 | 10,966.7 | 11,265.7 |
| Full | halfcheetah | 3 | 9,742.0 | 9,492.7 | 9,803.1 |
| Full | halfcheetah | 4 | 8,673.5 | 8,377.1 | 8,703.1 |
| Full | walker2d | 0 | 5,392.1 | 5,152.3 | 5,362.7 |
| Full | walker2d | 1 | 5,554.1 | 5,473.1 | 5,791.9 |
| Full | walker2d | 2 | 5,592.4 | 5,592.8 | 5,788.3 |
| Full | walker2d | 3 | 6,427.3 | 6,534.9 | 6,429.3 |
| Full | walker2d | 4 | 6,540.9 | 6,303.5 | 6,626.7 |
| no-beta | hopper | 0 | — | 1,893.9 | — |
| no-beta | hopper | 1 | — | 2,119.6 | — |
| no-beta | hopper | 2 | — | 2,276.3 | — |
| no-beta | hopper | 3 | — | 2,261.2 | — |
| no-beta | hopper | 4 | — | 1,644.7 | — |
| no-beta | halfcheetah | 0 | — | 8,948.5 | — |
| no-beta | halfcheetah | 1 | — | 9,211.6 | — |
| no-beta | halfcheetah | 2 | — | 10,374.4 | — |
| no-beta | halfcheetah | 3 | — | 9,408.1 | — |
| no-beta | halfcheetah | 4 | — | 8,816.0 | — |
| no-beta | walker2d | 0 | — | 5,989.5 | — |
| no-beta | walker2d | 1 | — | 6,431.4 | — |
| no-beta | walker2d | 2 | — | 5,631.2 | — |
| no-beta | walker2d | 3 | — | 5,698.6 | — |
| no-beta | walker2d | 4 | — | 4,385.5 | — |
| nodyn | hopper | 0 | — | 2,703.6 | 2,702.0 |
| nodyn | hopper | 1 | — | 2,597.5 | 2,767.7 |
| nodyn | hopper | 2 | — | 1,659.4 | 2,446.8 |
| nodyn | halfcheetah | 0 | — | 9,053.1 | 9,282.0 |
| nodyn | halfcheetah | 1 | — | 10,274.4 | 10,545.8 |
| nodyn | halfcheetah | 2 | — | 10,776.3 | 11,093.6 |
| nodyn | walker2d | 0 | — | 6,367.8 | 6,179.1 |
| nodyn | walker2d | 1 | — | 5,681.7 | 5,719.8 |
| nodyn | walker2d | 2 | — | 3,942.7 | 4,110.8 |
| noprobe | hopper | 0 | — | 1,927.5 | 2,071.0 |
| noprobe | hopper | 1 | — | 2,489.3 | 2,790.2 |
| noprobe | hopper | 2 | — | 2,053.0 | 2,385.2 |
| noprobe | halfcheetah | 0 | — | 8,189.9 | 8,390.6 |
| noprobe | halfcheetah | 1 | — | 10,300.3 | 10,513.0 |
| noprobe | halfcheetah | 2 | — | 9,460.6 | 9,769.1 |
| noprobe | walker2d | 0 | — | 4,172.8 | 3,933.3 |
| noprobe | walker2d | 1 | — | 4,829.3 | 4,847.5 |
| noprobe | walker2d | 2 | — | 5,616.7 | 5,526.5 |
| RMA+ | hopper | 1 | — | 2,102.2 | 2,163.0 |
| RMA+ | halfcheetah | 0 | — | 9,798.2 | 9,800.1 |
| RMA+ | halfcheetah | 1 | — | 10,000.0 | 10,128.5 |
| RMA+ | halfcheetah | 2 | — | 9,790.6 | 9,965.0 |
| attr_full_cpu | hopper | 0 | — | — | 2,916.0 |
| attr_full_cpu | hopper | 1 | — | — | 2,467.9 |
| attr_full_cpu | halfcheetah | 0 | — | — | 10,520.2 |
| attr_full_cpu | halfcheetah | 1 | — | — | 9,822.0 |
| attr_full_cpu | walker2d | 0 | — | — | 4,604.8 |
| attr_full_cpu | walker2d | 1 | — | — | 5,502.6 |

## T4 Mechanism: representation interventions and decodability

`normal` is the archived evaluation under each receipt's `base_mode` (the arm's own rule) of the same checkpoint. Each intervention replaces z by a constant: `zfreeze` the mean z of the nominal condition, `zzero` zeros, `zcell` the cell's own mean z, `zshuffle` the mean z of the farthest grid cell. Paired contrasts over the training seeds; difference = intervention − normal.

| arm | task | normal | zfreeze | zzero | zcell | zshuffle | z between-cell variance |
|---|---|---|---|---|---|---|---|
| attr_plain_pert [rule: beta1] | hopper | 2,334.9 (n=5) | 2,334.9 (n=5) | 2,334.9 (n=5) | 2,334.9 (n=5) | 2,334.9 (n=5) | — |
| attr_plain_pert [rule: beta1] | halfcheetah | 9,329.9 (n=5) | 9,329.9 (n=5) | 9,329.9 (n=5) | 9,329.9 (n=5) | 9,329.9 (n=5) | — |
| attr_plain_pert [rule: beta1] | walker2d | 4,020.6 (n=5) | 4,020.6 (n=5) | 4,020.6 (n=5) | 4,020.6 (n=5) | 4,020.6 (n=5) | — |
| Full [rule: betamin] | hopper | 2,415.0 (n=5) | 1,985.8 (n=5) | 59.3 (n=5) | 2,304.9 (n=5) | 1,366.3 (n=5) | 0.0113 (n=5) |
| Full [rule: betamin] | halfcheetah | 9,748.7 (n=5) | 9,519.4 (n=5) | -405.0 (n=5) | 9,810.1 (n=5) | 9,212.6 (n=5) | 0.00926 (n=5) |
| Full [rule: betamin] | walker2d | 5,999.8 (n=5) | 5,196.4 (n=5) | -10.4 (n=5) | 5,382.1 (n=5) | 5,225.0 (n=5) | 0.0195 (n=5) |
| no-beta [rule: beta1] | hopper | 2,096.6 (n=3: 1,893.9 / 2,119.6 / 2,276.3) | 1,645.7 (n=3: 1,607.7 / 1,719.3 / 1,610.1) | 5.8 (n=3: -0.5 / 0.5 / 17.4) | 1,898.9 (n=3: 1,851.7 / 1,750.2 / 2,094.7) | 1,605.1 (n=3: 1,497.1 / 1,696.9 / 1,621.3) | 0.0107 (n=3) |
| no-beta [rule: beta1] | halfcheetah | 9,351.7 (n=5) | 9,004.4 (n=5) | 14.5 (n=5) | 9,436.1 (n=5) | 8,673.3 (n=5) | 0.013 (n=5) |
| nodyn [rule: betamin] | hopper | 2,638.9 (n=3: 2,702.0 / 2,767.7 / 2,446.8) | 2,403.1 (n=3: 2,464.5 / 2,622.3 / 2,122.6) | 1,413.0 (n=3: 2,611.0 / 1,032.4 / 595.6) | 2,680.6 (n=3: 2,737.6 / 2,724.9 / 2,579.4) | 2,151.9 (n=3: 2,379.0 / 2,130.1 / 1,946.5) | 0.00867 (n=3) |
| nodyn [rule: betamin] | halfcheetah | 10,307.1 (n=3: 9,282.0 / 10,545.8 / 11,093.6) | 10,054.2 (n=3: 9,221.7 / 10,090.2 / 10,850.6) | 238.4 (n=3: 243.1 / -7.3 / 479.3) | 10,333.2 (n=3: 9,251.0 / 10,628.6 / 11,119.9) | 9,619.8 (n=3: 8,973.6 / 9,629.5 / 10,256.5) | 0.0103 (n=3) |
| nodyn [rule: betamin] | walker2d | 5,336.6 (n=3: 6,179.1 / 5,719.8 / 4,110.8) | 5,298.6 (n=3: 6,173.2 / 5,644.1 / 4,078.4) | 66.4 (n=3: 137.4 / 35.8 / 26.0) | 5,317.3 (n=3: 6,199.9 / 5,682.7 / 4,069.3) | 5,279.4 (n=3: 6,173.7 / 5,685.0 / 3,979.6) | 0.00454 (n=3) |
| noprobe [rule: betamin] | hopper | 2,415.5 (n=3: 2,071.0 / 2,790.2 / 2,385.2) | 2,225.2 (n=3: 1,887.3 / 2,710.5 / 2,077.9) | 97.8 (n=3: 3.8 / 2.5 / 287.2) | 2,307.2 (n=3: 1,915.5 / 2,720.7 / 2,285.4) | 2,261.8 (n=3: 1,962.7 / 2,622.9 / 2,199.9) | 0.000181 (n=3) |
| noprobe [rule: betamin] | halfcheetah | 9,557.6 (n=3: 8,390.6 / 10,513.0 / 9,769.1) | 9,212.0 (n=3: 7,675.7 / 10,433.5 / 9,526.8) | -256.2 (n=3: -211.1 / -43.5 / -513.9) | 9,416.8 (n=3: 7,695.3 / 10,590.3 / 9,964.8) | 9,205.7 (n=3: 7,470.5 / 10,462.4 / 9,684.2) | 0.000354 (n=3) |
| noprobe [rule: betamin] | walker2d | 4,769.1 (n=3: 3,933.3 / 4,847.5 / 5,526.5) | 4,493.7 (n=3: 3,755.3 / 4,393.0 / 5,332.9) | -8.1 (n=3: -15.1 / -5.3 / -3.8) | 4,577.3 (n=3: 3,934.2 / 4,490.6 / 5,306.9) | 4,644.7 (n=3: 3,782.8 / 4,826.1 / 5,325.3) | 0.000345 (n=3) |
| RMA+ [rule: beta1] | hopper | 2,102.2 (n=1: 2,102.2) | 2,095.2 (n=1: 2,095.2) | 302.1 (n=1: 302.1) | 2,096.3 (n=1: 2,096.3) | 2,099.1 (n=1: 2,099.1) | 1.26e-11 (n=1) |
| RMA+ [rule: beta1] | halfcheetah | 9,862.9 (n=3: 9,798.2 / 10,000.0 / 9,790.6) | 9,867.6 (n=3: 9,802.1 / 9,949.6 / 9,851.1) | 1,714.3 (n=3: 3,487.6 / 2,023.0 / -367.7) | 9,851.4 (n=3: 9,787.5 / 9,923.3 / 9,843.3) | 9,865.4 (n=3: 9,810.0 / 9,966.2 / 9,820.2) | 2.36e-15 (n=3) |
| attr_full_cpu [rule: betamin] | hopper | 2,691.9 (n=2: 2,916.0 / 2,467.9) | 2,314.1 (n=2: 2,535.8 / 2,092.4) | 13.4 (n=2: 3.9 / 22.9) | 2,751.2 (n=2: 2,970.2 / 2,532.3) | 1,890.6 (n=2: 1,874.7 / 1,906.4) | 0.0107 (n=2) |
| attr_full_cpu [rule: betamin] | halfcheetah | 10,171.1 (n=2: 10,520.2 / 9,822.0) | 9,549.7 (n=2: 9,668.1 / 9,431.3) | 30.9 (n=2: 494.9 / -433.2) | 10,225.3 (n=2: 10,417.2 / 10,033.4) | 9,190.6 (n=2: 9,528.4 / 8,852.9) | 0.00787 (n=2) |
| attr_full_cpu [rule: betamin] | walker2d | 5,053.7 (n=2: 4,604.8 / 5,502.6) | 5,025.5 (n=2: 4,567.3 / 5,483.8) | 69.0 (n=2: 145.2 / -7.2) | 5,052.2 (n=2: 4,646.9 / 5,457.6) | 4,845.9 (n=2: 4,316.3 / 5,375.6) | 0.0252 (n=2) |


| arm | contrast | task | left mean (n) | right mean (n) | difference | 95% t interval | t (df) | p | p Holm | per-seed values |
|---|---|---|---|---|---|---|---|---|---|---|
| attr_plain_pert | zfreeze − normal | hopper | 2,334.9 (n=5) | 2,334.9 (n=5) | +0.0 | — | — | — | — | Δ +0.0 / +0.0 / +0.0 / +0.0 / +0.0 |
| attr_plain_pert | zzero − normal | hopper | 2,334.9 (n=5) | 2,334.9 (n=5) | +0.0 | — | — | — | — | Δ +0.0 / +0.0 / +0.0 / +0.0 / +0.0 |
| attr_plain_pert | zcell − normal | hopper | 2,334.9 (n=5) | 2,334.9 (n=5) | +0.0 | — | — | — | — | Δ +0.0 / +0.0 / +0.0 / +0.0 / +0.0 |
| attr_plain_pert | zshuffle − normal | hopper | 2,334.9 (n=5) | 2,334.9 (n=5) | +0.0 | — | — | — | — | Δ +0.0 / +0.0 / +0.0 / +0.0 / +0.0 |
| attr_plain_pert | zfreeze − normal | halfcheetah | 9,329.9 (n=5) | 9,329.9 (n=5) | +0.0 | — | — | — | — | Δ +0.0 / +0.0 / +0.0 / +0.0 / +0.0 |
| attr_plain_pert | zzero − normal | halfcheetah | 9,329.9 (n=5) | 9,329.9 (n=5) | +0.0 | — | — | — | — | Δ +0.0 / +0.0 / +0.0 / +0.0 / +0.0 |
| attr_plain_pert | zcell − normal | halfcheetah | 9,329.9 (n=5) | 9,329.9 (n=5) | +0.0 | — | — | — | — | Δ +0.0 / +0.0 / +0.0 / +0.0 / +0.0 |
| attr_plain_pert | zshuffle − normal | halfcheetah | 9,329.9 (n=5) | 9,329.9 (n=5) | +0.0 | — | — | — | — | Δ +0.0 / +0.0 / +0.0 / +0.0 / +0.0 |
| attr_plain_pert | zfreeze − normal | walker2d | 4,020.6 (n=5) | 4,020.6 (n=5) | +0.0 | — | — | — | — | Δ +0.0 / +0.0 / +0.0 / +0.0 / +0.0 |
| attr_plain_pert | zzero − normal | walker2d | 4,020.6 (n=5) | 4,020.6 (n=5) | +0.0 | — | — | — | — | Δ +0.0 / +0.0 / +0.0 / +0.0 / +0.0 |
| attr_plain_pert | zcell − normal | walker2d | 4,020.6 (n=5) | 4,020.6 (n=5) | +0.0 | — | — | — | — | Δ +0.0 / +0.0 / +0.0 / +0.0 / +0.0 |
| attr_plain_pert | zshuffle − normal | walker2d | 4,020.6 (n=5) | 4,020.6 (n=5) | +0.0 | — | — | — | — | Δ +0.0 / +0.0 / +0.0 / +0.0 / +0.0 |
| Full | zfreeze − normal | hopper | 1,985.8 (n=5) | 2,415.0 (n=5) | -429.3 | [-614.8, -243.7] | -6.42 (4) | 0.0030 | 0.1572 | Δ -239.1 / -617.3 / -329.2 / -516.4 / -444.2 |
| Full | zzero − normal | hopper | 59.3 (n=5) | 2,415.0 (n=5) | -2,355.7 | [-2,682.6, -2,028.8] | -20.01 (4) | <0.0001 | 0.0021 | Δ -2,384.8 / -2,661.2 / -2,554.4 / -2,116.7 / -2,061.7 |
| Full | zcell − normal | hopper | 2,304.9 (n=5) | 2,415.0 (n=5) | -110.2 | [-418.9, 198.5] | -0.99 (4) | 0.3778 | 1.0000 | Δ -116.8 / +6.5 / +53.8 / -538.0 / +43.6 |
| Full | zshuffle − normal | hopper | 1,366.3 (n=5) | 2,415.0 (n=5) | -1,048.7 | [-1,445.4, -652.0] | -7.34 (4) | 0.0018 | 0.1021 | Δ -700.4 / -1,248.8 / -1,497.5 / -912.2 / -884.5 |
| Full | zfreeze − normal | halfcheetah | 9,519.4 (n=5) | 9,748.7 (n=5) | -229.3 | [-540.2, 81.6] | -2.05 (4) | 0.1100 | 1.0000 | Δ -0.5 / -277.1 / -615.1 / -12.0 / -241.7 |
| Full | zzero − normal | halfcheetah | -405.0 (n=5) | 9,748.7 (n=5) | -10,153.7 | [-11,217.9, -9,089.6] | -26.49 (4) | <0.0001 | 0.0007 | Δ -9,974.5 / -9,946.4 / -11,453.5 / -10,312.1 / -9,082.1 |
| Full | zcell − normal | halfcheetah | 9,810.1 (n=5) | 9,748.7 (n=5) | +61.4 | [-236.5, 359.2] | 0.57 (4) | 0.5978 | 1.0000 | Δ +457.9 / -125.9 / +72.4 / +33.4 / -130.9 |
| Full | zshuffle − normal | halfcheetah | 9,212.6 (n=5) | 9,748.7 (n=5) | -536.1 | [-1,004.5, -67.7] | -3.18 (4) | 0.0336 | 1.0000 | Δ -730.7 / -353.7 / -1,071.6 / -437.7 / -87.1 |
| Full | zfreeze − normal | walker2d | 5,196.4 (n=5) | 5,999.8 (n=5) | -803.4 | [-1,205.2, -401.6] | -5.55 (4) | 0.0052 | 0.2525 | Δ -432.6 / -939.8 / -1,125.8 / -481.0 / -1,037.8 |
| Full | zzero − normal | walker2d | -10.4 (n=5) | 5,999.8 (n=5) | -6,010.2 | [-6,654.8, -5,365.6] | -25.89 (4) | <0.0001 | 0.0008 | Δ -5,368.2 / -5,802.3 / -5,802.8 / -6,436.9 / -6,640.7 |
| Full | zcell − normal | walker2d | 5,382.1 (n=5) | 5,999.8 (n=5) | -617.7 | [-850.9, -384.4] | -7.35 (4) | 0.0018 | 0.1021 | Δ -448.9 / -641.7 / -927.9 / -502.2 / -567.6 |
| Full | zshuffle − normal | walker2d | 5,225.0 (n=5) | 5,999.8 (n=5) | -774.8 | [-1,202.2, -347.3] | -5.03 (4) | 0.0073 | 0.3463 | Δ -519.6 / -660.7 / -870.9 / -493.3 / -1,329.3 |
| no-beta | zfreeze − normal | hopper | 1,645.7 (n=3) | 2,096.6 (n=3) | -450.9 | [-935.4, 33.5] | -4.00 (2) | 0.0571 | 1.0000 | Δ -286.2 / -400.3 / -666.3 |
| no-beta | zzero − normal | hopper | 5.8 (n=3) | 2,096.6 (n=3) | -2,090.8 | [-2,547.6, -1,634.0] | -19.69 (2) | 0.0026 | 0.1387 | Δ -1,894.4 / -2,119.0 / -2,258.9 |
| no-beta | zcell − normal | hopper | 1,898.9 (n=3) | 2,096.6 (n=3) | -197.8 | [-605.6, 210.1] | -2.09 (2) | 0.1722 | 1.0000 | Δ -42.2 / -369.4 / -181.7 |
| no-beta | zshuffle − normal | hopper | 1,605.1 (n=3) | 2,096.6 (n=3) | -491.5 | [-844.7, -138.3] | -5.99 (2) | 0.0268 | 1.0000 | Δ -396.9 / -422.7 / -655.0 |
| no-beta | zfreeze − normal | halfcheetah | 9,004.4 (n=5) | 9,351.7 (n=5) | -347.3 | [-570.3, -124.3] | -4.32 (4) | 0.0124 | 0.5216 | Δ -147.8 / -210.0 / -395.3 / -606.6 / -376.7 |
| no-beta | zzero − normal | halfcheetah | 14.5 (n=5) | 9,351.7 (n=5) | -9,337.2 | [-10,321.2, -8,353.3] | -26.35 (4) | <0.0001 | 0.0007 | Δ -9,055.8 / -9,371.5 / -10,684.7 / -8,714.9 / -8,859.2 |
| no-beta | zcell − normal | halfcheetah | 9,436.1 (n=5) | 9,351.7 (n=5) | +84.4 | [-546.7, 715.5] | 0.37 (4) | 0.7293 | 1.0000 | Δ +203.5 / +710.9 / +36.3 / +172.1 / -700.9 |
| no-beta | zshuffle − normal | halfcheetah | 8,673.3 (n=5) | 9,351.7 (n=5) | -678.5 | [-1,111.2, -245.7] | -4.35 (4) | 0.0121 | 0.5216 | Δ -294.5 / -731.9 / -770.8 / -411.1 / -1,184.0 |
| nodyn | zfreeze − normal | hopper | 2,403.1 (n=3) | 2,638.9 (n=3) | -235.7 | [-457.8, -13.7] | -4.57 (2) | 0.0447 | 1.0000 | Δ -237.6 / -145.5 / -324.2 |
| nodyn | zzero − normal | hopper | 1,413.0 (n=3) | 2,638.9 (n=3) | -1,225.9 | [-3,671.5, 1,219.7] | -2.16 (2) | 0.1637 | 1.0000 | Δ -91.1 / -1,735.3 / -1,851.3 |
| nodyn | zcell − normal | hopper | 2,680.6 (n=3) | 2,638.9 (n=3) | +41.7 | [-176.5, 260.0] | 0.82 (2) | 0.4971 | 1.0000 | Δ +35.5 / -42.9 / +132.5 |
| nodyn | zshuffle − normal | hopper | 2,151.9 (n=3) | 2,638.9 (n=3) | -487.0 | [-878.8, -95.2] | -5.35 (2) | 0.0332 | 1.0000 | Δ -323.0 / -637.6 / -500.3 |
| nodyn | zfreeze − normal | halfcheetah | 10,054.2 (n=3) | 10,307.1 (n=3) | -253.0 | [-744.4, 238.5] | -2.21 (2) | 0.1572 | 1.0000 | Δ -60.3 / -455.6 / -243.0 |
| nodyn | zzero − normal | halfcheetah | 238.4 (n=3) | 10,307.1 (n=3) | -10,068.8 | [-12,285.6, -7,851.9] | -19.54 (2) | 0.0026 | 0.1387 | Δ -9,038.9 / -10,553.0 / -10,614.3 |
| nodyn | zcell − normal | halfcheetah | 10,333.2 (n=3) | 10,307.1 (n=3) | +26.0 | [-115.4, 167.5] | 0.79 (2) | 0.5113 | 1.0000 | Δ -31.0 / +82.9 / +26.3 |
| nodyn | zshuffle − normal | halfcheetah | 9,619.8 (n=3) | 10,307.1 (n=3) | -687.3 | [-1,508.2, 133.7] | -3.60 (2) | 0.0692 | 1.0000 | Δ -308.4 / -916.3 / -837.2 |
| nodyn | zfreeze − normal | walker2d | 5,298.6 (n=3) | 5,336.6 (n=3) | -38.0 | [-125.4, 49.4] | -1.87 (2) | 0.2021 | 1.0000 | Δ -6.0 / -75.7 / -32.4 |
| nodyn | zzero − normal | walker2d | 66.4 (n=3) | 5,336.6 (n=3) | -5,270.2 | [-7,858.6, -2,681.7] | -8.76 (2) | 0.0128 | 0.5240 | Δ -6,041.7 / -5,684.0 / -4,084.8 |
| nodyn | zcell − normal | walker2d | 5,317.3 (n=3) | 5,336.6 (n=3) | -19.3 | [-105.5, 67.0] | -0.96 (2) | 0.4379 | 1.0000 | Δ +20.8 / -37.1 / -41.5 |
| nodyn | zshuffle − normal | walker2d | 5,279.4 (n=3) | 5,336.6 (n=3) | -57.1 | [-220.5, 106.3] | -1.50 (2) | 0.2714 | 1.0000 | Δ -5.5 / -34.7 / -131.2 |
| noprobe | zfreeze − normal | hopper | 2,225.2 (n=3) | 2,415.5 (n=3) | -190.2 | [-473.2, 92.7] | -2.89 (2) | 0.1016 | 1.0000 | Δ -183.7 / -79.7 / -307.2 |
| noprobe | zzero − normal | hopper | 97.8 (n=3) | 2,415.5 (n=3) | -2,317.6 | [-3,329.7, -1,305.6] | -9.85 (2) | 0.0101 | 0.4463 | Δ -2,067.2 / -2,787.7 / -2,098.0 |
| noprobe | zcell − normal | hopper | 2,307.2 (n=3) | 2,415.5 (n=3) | -108.3 | [-216.6, 0.0] | -4.30 (2) | 0.0500 | 1.0000 | Δ -155.5 / -69.6 / -99.8 |
| noprobe | zshuffle − normal | hopper | 2,261.8 (n=3) | 2,415.5 (n=3) | -153.6 | [-253.6, -53.7] | -6.61 (2) | 0.0221 | 0.8620 | Δ -108.3 / -167.3 / -185.3 |
| noprobe | zfreeze − normal | halfcheetah | 9,212.0 (n=3) | 9,557.6 (n=3) | -345.6 | [-1,165.4, 474.2] | -1.81 (2) | 0.2114 | 1.0000 | Δ -714.9 / -79.5 / -242.3 |
| noprobe | zzero − normal | halfcheetah | -256.2 (n=3) | 9,557.6 (n=3) | -9,813.7 | [-12,443.3, -7,184.2] | -16.06 (2) | 0.0039 | 0.1966 | Δ -8,601.7 / -10,556.6 / -10,283.0 |
| noprobe | zcell − normal | halfcheetah | 9,416.8 (n=3) | 9,557.6 (n=3) | -140.8 | [-1,342.8, 1,061.2] | -0.50 (2) | 0.6643 | 1.0000 | Δ -695.3 / +77.2 / +195.7 |
| noprobe | zshuffle − normal | halfcheetah | 9,205.7 (n=3) | 9,557.6 (n=3) | -351.9 | [-1,575.1, 871.4] | -1.24 (2) | 0.3414 | 1.0000 | Δ -920.1 / -50.6 / -84.9 |
| noprobe | zfreeze − normal | walker2d | 4,493.7 (n=3) | 4,769.1 (n=3) | -275.4 | [-661.4, 110.7] | -3.07 (2) | 0.0918 | 1.0000 | Δ -178.0 / -454.6 / -193.5 |
| noprobe | zzero − normal | walker2d | -8.1 (n=3) | 4,769.1 (n=3) | -4,777.2 | [-6,748.8, -2,805.5] | -10.43 (2) | 0.0091 | 0.4084 | Δ -3,948.3 / -4,852.9 / -5,530.3 |
| noprobe | zcell − normal | walker2d | 4,577.3 (n=3) | 4,769.1 (n=3) | -191.8 | [-640.3, 256.6] | -1.84 (2) | 0.2070 | 1.0000 | Δ +0.9 / -356.9 / -219.5 |
| noprobe | zshuffle − normal | walker2d | 4,644.7 (n=3) | 4,769.1 (n=3) | -124.4 | [-354.6, 105.9] | -2.32 (2) | 0.1457 | 1.0000 | Δ -150.5 / -21.4 / -201.2 |
| RMA+ | zfreeze − normal | hopper | 2,095.2 (n=1) | 2,102.2 (n=1) | -7.0 | — | — | — | — | Δ -7.0 |
| RMA+ | zzero − normal | hopper | 302.1 (n=1) | 2,102.2 (n=1) | -1,800.1 | — | — | — | — | Δ -1,800.1 |
| RMA+ | zcell − normal | hopper | 2,096.3 (n=1) | 2,102.2 (n=1) | -5.9 | — | — | — | — | Δ -5.9 |
| RMA+ | zshuffle − normal | hopper | 2,099.1 (n=1) | 2,102.2 (n=1) | -3.0 | — | — | — | — | Δ -3.0 |
| RMA+ | zfreeze − normal | halfcheetah | 9,867.6 (n=3) | 9,862.9 (n=3) | +4.7 | [-133.1, 142.4] | 0.15 (2) | 0.8977 | 1.0000 | Δ +3.9 / -50.4 / +60.5 |
| RMA+ | zzero − normal | halfcheetah | 1,714.3 (n=3) | 9,862.9 (n=3) | -8,148.6 | [-12,941.9, -3,355.4] | -7.31 (2) | 0.0182 | 0.7273 | Δ -6,310.6 / -7,977.0 / -10,158.3 |
| RMA+ | zcell − normal | halfcheetah | 9,851.4 (n=3) | 9,862.9 (n=3) | -11.6 | [-172.3, 149.2] | -0.31 (2) | 0.7861 | 1.0000 | Δ -10.7 / -76.7 / +52.7 |
| RMA+ | zshuffle − normal | halfcheetah | 9,865.4 (n=3) | 9,862.9 (n=3) | +2.5 | [-78.7, 83.7] | 0.13 (2) | 0.9070 | 1.0000 | Δ +11.7 / -33.8 / +29.6 |
| attr_full_cpu | zfreeze − normal | hopper | 2,314.1 (n=2) | 2,691.9 (n=2) | -377.8 | [-408.0, -347.7] | -159.11 (1) | 0.0040 | 0.2001 | Δ -380.2 / -375.5 |
| attr_full_cpu | zzero − normal | hopper | 13.4 (n=2) | 2,691.9 (n=2) | -2,678.5 | [-5,646.2, 289.1] | -11.47 (1) | 0.0554 | 1.0000 | Δ -2,912.1 / -2,445.0 |
| attr_full_cpu | zcell − normal | hopper | 2,751.2 (n=2) | 2,691.9 (n=2) | +59.3 | [-5.2, 123.8] | 11.69 (1) | 0.0543 | 1.0000 | Δ +54.2 / +64.4 |
| attr_full_cpu | zshuffle − normal | hopper | 1,890.6 (n=2) | 2,691.9 (n=2) | -801.4 | [-3,849.8, 2,247.1] | -3.34 (1) | 0.1852 | 1.0000 | Δ -1,041.3 / -561.4 |
| attr_full_cpu | zfreeze − normal | halfcheetah | 9,549.7 (n=2) | 10,171.1 (n=2) | -621.4 | [-3,552.4, 2,309.6] | -2.69 (1) | 0.2263 | 1.0000 | Δ -852.1 / -390.7 |
| attr_full_cpu | zzero − normal | halfcheetah | 30.9 (n=2) | 10,171.1 (n=2) | -10,140.3 | [-11,600.7, -8,679.9] | -88.22 (1) | 0.0072 | 0.3463 | Δ -10,025.3 / -10,255.2 |
| attr_full_cpu | zcell − normal | halfcheetah | 10,225.3 (n=2) | 10,171.1 (n=2) | +54.2 | [-1,942.9, 2,051.2] | 0.34 (1) | 0.7887 | 1.0000 | Δ -103.0 / +211.3 |
| attr_full_cpu | zshuffle − normal | halfcheetah | 9,190.6 (n=2) | 10,171.1 (n=2) | -980.5 | [-1,124.8, -836.2] | -86.36 (1) | 0.0074 | 0.3463 | Δ -991.9 / -969.2 |
| attr_full_cpu | zfreeze − normal | walker2d | 5,025.5 (n=2) | 5,053.7 (n=2) | -28.2 | [-147.2, 90.9] | -3.00 (1) | 0.2046 | 1.0000 | Δ -37.5 / -18.8 |
| attr_full_cpu | zzero − normal | walker2d | 69.0 (n=2) | 5,053.7 (n=2) | -4,984.7 | [-11,656.7, 1,687.4] | -9.49 (1) | 0.0668 | 1.0000 | Δ -4,459.6 / -5,509.8 |
| attr_full_cpu | zcell − normal | walker2d | 5,052.2 (n=2) | 5,053.7 (n=2) | -1.4 | [-554.4, 551.6] | -0.03 (1) | 0.9789 | 1.0000 | Δ +42.1 / -45.0 |
| attr_full_cpu | zshuffle − normal | walker2d | 4,845.9 (n=2) | 5,053.7 (n=2) | -207.7 | [-1,233.7, 818.2] | -2.57 (1) | 0.2360 | 1.0000 | Δ -288.5 / -127.0 |

- No test for zfreeze − normal on hopper: all per-seed differences are zero.
- No test for zzero − normal on hopper: all per-seed differences are zero.
- No test for zcell − normal on hopper: all per-seed differences are zero.
- No test for zshuffle − normal on hopper: all per-seed differences are zero.
- No test for zfreeze − normal on halfcheetah: all per-seed differences are zero.
- No test for zzero − normal on halfcheetah: all per-seed differences are zero.
- No test for zcell − normal on halfcheetah: all per-seed differences are zero.
- No test for zshuffle − normal on halfcheetah: all per-seed differences are zero.
- No test for zfreeze − normal on walker2d: all per-seed differences are zero.
- No test for zzero − normal on walker2d: all per-seed differences are zero.
- No test for zcell − normal on walker2d: all per-seed differences are zero.
- No test for zshuffle − normal on walker2d: all per-seed differences are zero.
- No test for zfreeze − normal on hopper: needs at least two seeds per side (left 1, right 1).
- No test for zzero − normal on hopper: needs at least two seeds per side (left 1, right 1).
- No test for zcell − normal on hopper: needs at least two seeds per side (left 1, right 1).
- No test for zshuffle − normal on hopper: needs at least two seeds per side (left 1, right 1).
Holm over all 60 (task × contrast) pairs with a test in this table (every arm × task × intervention with a test); 4 rejected at 0.05 after adjustment.

Decodability of the context from z, mean over the training seeds.

| arm | task | seeds | between-cell variance fraction | ridge R², all cells | ridge R², in-range cells | ridge R², out-of-range cells | probe-head R², mass | probe-head R², friction | note |
|---|---|---|---|---|---|---|---|---|---|
| sr_full | halfcheetah | 0, 1, 2, 3, 4 | 7.27e-05 | 0.593 | — | 0.594 | 0.388 | -1.55 | 5 seed(s) archived |
| sr_full | hopper | 0, 1, 2, 3, 4 | 0.00017 | 0.729 | 0.618 | 0.73 | 0.739 | 0.52 | 5 seed(s) archived |
| sr_full | walker2d | 0, 1, 2, 3, 4 | 8.04e-05 | 0.498 | — | 0.499 | 0.19 | 0.21 | 5 seed(s) archived |
| sr_full_nodyn | halfcheetah | 0, 1, 2 | 7.95e-05 | 0.545 | — | 0.557 | 0.45 | -1.52 | 3 seed(s) archived |
| sr_full_nodyn | hopper | 0, 1, 2 | 0.000125 | 0.692 | 0.735 | 0.694 | 0.655 | 0.555 | 3 seed(s) archived |
| sr_full_nodyn | walker2d | 0, 1, 2 | 5.86e-05 | 0.294 | — | 0.297 | 0.115 | 0.0488 | 3 seed(s) archived |
| sr_full_noprobe | halfcheetah | 0, 1, 2 | 2.28e-05 | 0.293 | — | 0.291 | -0.0103 | -1.53 | probe head untrained (lambda_probe = 0): its R² is not informative [3 seed(s) archived] |
| sr_full_noprobe | hopper | 0, 1, 2 | 5.27e-05 | 0.389 | 0.199 | 0.396 | -0.189 | -0.234 | probe head untrained (lambda_probe = 0): its R² is not informative [3 seed(s) archived] |
| sr_full_noprobe | walker2d | 0, 1, 2 | 1.19e-05 | 0.179 | — | 0.18 | -0.0967 | -0.102 | probe head untrained (lambda_probe = 0): its R² is not informative [3 seed(s) archived] |
| sr_rma_plus | halfcheetah | 0, 1, 2 | 1.28e-12 | 1.36e-05 | — | 1.3e-05 | -0.00282 | -1.58 | probe head untrained (lambda_probe = 0): its R² is not informative [3 seed(s) archived] |
| sr_rma_plus | hopper | 1 | 2.1e-08 | -3.65e-06 | -2.03e-14 | -3.27e-07 | -0.0613 | -0.0661 | probe head untrained (lambda_probe = 0): its R² is not informative [1 seed(s) archived] |


## T5 Compute

From the job folders: the training device, the wall-clock training time and peak RSS of the finished trainings, and the parameter count (weight and bias elements) of the inference networks of a loadable `ckpt/final.pt`. Action scale/bias buffers and normaliser statistics are not counted; `critics` are training-only. Seeds marked `archived` were trained before the result roots were lost: their device and times come from the archived verdict, measured on the earlier container.

| arm | task | device | job folders (seeds) | trained | train wall, h (mean; per seed) | peak RSS, GiB (max) | inference parameters |
|---|---|---|---|---|---|---|---|
| original RMA | hopper | — | — | — | — | — | — |
| original RMA | halfcheetah | — | — | — | — | — | — |
| original RMA | walker2d | — | — | — | — | — | — |
| rma_fixed | hopper | cpu | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 33.85 (30.92 / 31.05 / 31.31 / 54.19 / 21.80) | 4.69 | 176,742 (adapter state_dict) |
| rma_fixed | halfcheetah | cpu | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 40.44 (31.65 / 31.44 / 31.48 / 53.81 / 53.84) | 7.29 | 180,108 (adapter state_dict) |
| rma_fixed | walker2d | cpu | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 40.24 (30.84 / 30.95 / 30.81 / 53.91 / 54.71) | 7.29 | 180,108 (adapter state_dict) |
| rma_fixed_pert | hopper | cpu | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 27.14 (31.07 / 30.97 / 30.38 / 21.27 / 22.04) | 4.69 | 176,742 (adapter state_dict) |
| rma_fixed_pert | halfcheetah | cpu | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 27.59 (31.29 / 31.73 / 31.28 / 22.10 / 21.54) | 7.29 | 180,108 (adapter state_dict) |
| rma_fixed_pert | walker2d | cpu | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 27.40 (31.46 / 31.04 / 30.89 / 21.97 / 21.64) | 7.29 | 180,108 (adapter state_dict) |
| rma_fixed_long | hopper | — | — | — | — | — | — |
| rma_fixed_long | halfcheetah | — | — | — | — | — | — |
| rma_fixed_long | walker2d | — | — | — | — | — | — |
| attr_plain | hopper | cpu | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 52.31 (52.64 / 52.97 / 52.12 / 51.98 / 51.86) | 1.93 | encoder 32,352 + forward_head 80,651 + probe 66 + actor 144,646 = 257,715 |
| attr_plain | halfcheetah | cpu | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 52.64 (53.33 / 52.85 / 52.32 / 52.24 / 52.47) | 2.59 | encoder 32,640 + forward_head 84,497 + probe 66 + actor 147,724 = 264,927 |
| attr_plain | walker2d | cpu | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 51.59 (52.53 / 50.22 / 51.40 / 51.48 / 52.32) | 2.59 | encoder 32,640 + forward_head 84,497 + probe 66 + actor 147,724 = 264,927 |
| attr_plain_pert | hopper | cpu | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 36.40 (36.54 / 35.97 / 36.13 / 37.03 / 36.32) | 1.92 | encoder 32,352 + forward_head 80,651 + probe 66 + actor 144,646 = 257,715 |
| attr_plain_pert | halfcheetah | cpu | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 36.31 (36.45 / 36.53 / 36.59 / 36.50 / 35.50) | 2.59 | encoder 32,640 + forward_head 84,497 + probe 66 + actor 147,724 = 264,927 |
| attr_plain_pert | walker2d | cpu | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 36.57 (36.46 / 36.70 / 36.69 / 36.31 / 36.68) | 2.59 | encoder 32,640 + forward_head 84,497 + probe 66 + actor 147,724 = 264,927 |
| attr_nopert | hopper | cuda | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_nopert | halfcheetah | cuda | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| attr_nopert | walker2d | cuda | 5 (0, 1, 2, 3, 4) | 0 | — | — | — |
| Full | hopper | cuda | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 25.14 (26.41 / 26.34 / 26.16 / 21.08 / 25.74) | 3.05 | encoder 32,352 + forward_head 80,651 + probe 66 + actor 144,646 = 257,715 |
| Full | halfcheetah | cuda | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 24.40 (26.58 / 26.53 / 26.50 / 21.26 / 21.12) | 3.72 | encoder 32,640 + forward_head 84,497 + probe 66 + actor 147,724 = 264,927 |
| Full | walker2d | cuda | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 26.23 (26.65 / 26.61 / 26.02 / 25.97 / 25.90) | 3.72 | encoder 32,640 + forward_head 84,497 + probe 66 + actor 147,724 = 264,927 |
| no-beta | hopper | cuda | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 35.46 (31.79 / 32.08 / 31.88 / 40.77 / 40.79) | 3.04 | encoder 32,352 + forward_head 80,651 + probe 66 + actor 144,646 = 257,715 |
| no-beta | halfcheetah | cuda | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 33.24 (33.91 / 32.85 / 34.29 / 31.75 / 33.41) | 3.71 | encoder 32,640 + forward_head 84,497 + probe 66 + actor 147,724 = 264,927 |
| no-beta | walker2d | cuda | 5 (0, 1, 2, 3, 4); 5 archived | 5 | 39.03 (41.07 / 38.71 / 40.75 / 37.79 / 36.85) | 3.56 | encoder 32,640 + forward_head 84,497 + probe 66 + actor 147,724 = 264,927 |
| nodyn | hopper | cpu, cuda | 5 (0, 1, 2, 3, 4); 3 archived | 3 | 27.87 (25.44 / 29.14 / 29.02) | 3.05 | encoder 32,352 + forward_head 80,651 + probe 66 + actor 144,646 = 257,715 |
| nodyn | halfcheetah | cpu, cuda | 5 (0, 1, 2, 3, 4); 3 archived | 3 | 25.61 (25.65 / 25.65 / 25.54) | 3.72 | encoder 32,640 + forward_head 84,497 + probe 66 + actor 147,724 = 264,927 |
| nodyn | walker2d | cpu, cuda | 5 (0, 1, 2, 3, 4); 3 archived | 3 | 29.01 (29.46 / 35.74 / 21.82) | 3.72 | encoder 32,640 + forward_head 84,497 + probe 66 + actor 147,724 = 264,927 |
| noprobe | hopper | cpu, cuda | 5 (0, 1, 2, 3, 4); 3 archived | 3 | 29.43 (25.25 / 28.44 / 34.61) | 3.05 | encoder 32,352 + forward_head 80,651 + probe 66 + actor 144,646 = 257,715 |
| noprobe | halfcheetah | cpu, cuda | 5 (0, 1, 2, 3, 4); 3 archived | 3 | 25.49 (25.54 / 25.52 / 25.41) | 3.72 | encoder 32,640 + forward_head 84,497 + probe 66 + actor 147,724 = 264,927 |
| noprobe | walker2d | cpu, cuda | 5 (0, 1, 2, 3, 4); 3 archived | 3 | 30.55 (35.15 / 35.17 / 21.31) | 3.72 | encoder 32,640 + forward_head 84,497 + probe 66 + actor 147,724 = 264,927 |
| RMA+ | hopper | cpu, cuda | 3 (1, 3, 4); 1 archived | 1 | 18.10 (18.10) | 3.05 | encoder 32,352 + forward_head 80,651 + probe 66 + actor 144,646 = 257,715 |
| RMA+ | halfcheetah | cpu, cuda | 5 (0, 1, 2, 3, 4); 3 archived | 3 | 20.25 (21.24 / 18.28 / 21.22) | 3.72 | encoder 32,640 + forward_head 84,497 + probe 66 + actor 147,724 = 264,927 |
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
| attr_full_cpu | hopper | cpu | 2 (0, 1); 2 archived | 2 | 63.16 (63.03 / 63.30) | 1.95 | encoder 32,352 + forward_head 80,651 + probe 66 + actor 144,646 = 257,715 |
| attr_full_cpu | halfcheetah | cpu | 2 (0, 1); 2 archived | 2 | 64.22 (64.92 / 63.52) | 2.62 | encoder 32,640 + forward_head 84,497 + probe 66 + actor 147,724 = 264,927 |
| attr_full_cpu | walker2d | cpu | 2 (0, 1); 2 archived | 2 | 64.14 (64.63 / 63.65) | 2.62 | encoder 32,640 + forward_head 84,497 + probe 66 + actor 147,724 = 264,927 |


Recipe facts: SR arms use batch 256 with one critic update, one actor update and one encoder update per environment step; the original RMA baseline used batch 32.

## T6 External validity — perturbation families outside the training distribution

From the analysis manifest: seed-averaged plain mean return at each perturbation level (n seeds in the row label). `*` marks the all-nominal cell of the family; `archived` counts the seeds whose average comes from the archived verdict.


### ext_gain — uniform action gain (executed action = clip(gain x a)), 7 levels

**hopper**

| arm | gain 0.4 | gain 0.6 | gain 0.8 | gain 1 | gain 1.2 | gain 1.4 | gain 1.6 |
|---|---|---|---|---|---|---|---|
| attr_full_cpu (n=2) [2 archived] | 325.3 | 646.8 | 1,688.3 | 3,751.9 * | 3,753.0 | 3,750.1 | 3,739.4 |
| attr_plain (n=5) [5 archived] | 74.5 | 117.7 | 376.6 | 3,044.2 * | 3,574.9 | 3,401.4 | 3,364.8 |
| attr_plain_pert (n=5) [5 archived] | 142.1 | 549.3 | 1,883.3 | 3,705.6 * | 3,615.9 | 3,471.2 | 3,348.8 |
| rma_fixed (n=3) [3 archived] | 282.6 | 351.3 | 627.1 | 2,945.6 * | 2,874.4 | 2,688.2 | 2,507.7 |
| rma_fixed_pert (n=3) [3 archived] | 243.0 | 367.1 | 1,274.0 | 2,894.2 * | 2,757.8 | 2,757.8 | 2,686.5 |
| sr_full (n=5) [5 archived] | 332.2 | 881.1 | 2,271.0 | 3,967.1 * | 3,645.9 | 3,443.4 | 3,275.7 |
| sr_full_nobeta (n=3) [3 archived] | 340.9 | 806.4 | 2,366.0 | 2,303.6 * | 2,623.2 | 2,111.3 | 1,975.5 |
| sr_full_nodyn (n=3) [3 archived] | 333.2 | 846.6 | 2,467.9 | 3,653.6 * | 3,641.4 | 3,604.8 | 3,623.5 |
| sr_full_noprobe (n=3) [3 archived] | 325.1 | 748.1 | 2,317.5 | 3,802.0 * | 3,794.7 | 3,784.2 | 3,607.7 |
| sr_rma_plus (n=1) [1 archived] | 19.1 | 386.1 | 1,927.6 | 3,817.5 * | 3,698.5 | 3,085.1 | 2,785.0 |


**halfcheetah**

| arm | gain 0.4 | gain 0.6 | gain 0.8 | gain 1 | gain 1.2 | gain 1.4 | gain 1.6 |
|---|---|---|---|---|---|---|---|
| attr_full_cpu (n=2) [2 archived] | 195.9 | 4,237.1 | 12,493.1 | 15,209.1 * | 15,585.8 | 13,592.9 | 11,596.6 |
| attr_plain (n=5) [5 archived] | 1,396.8 | 3,778.2 | 9,403.1 | 14,017.9 * | 11,522.8 | 10,281.6 | 8,416.7 |
| attr_plain_pert (n=5) [5 archived] | 1,265.4 | 4,038.9 | 11,351.2 | 15,869.8 * | 15,231.5 | 13,667.4 | 12,455.5 |
| rma_fixed (n=3) [3 archived] | 1,296.5 | 4,570.6 | 10,242.9 | 14,369.4 * | 13,261.2 | 11,301.2 | 8,686.7 |
| rma_fixed_pert (n=3) [3 archived] | 1,295.6 | 3,900.4 | 9,902.7 | 12,892.1 * | 12,355.4 | 11,149.4 | 9,896.2 |
| sr_full (n=5) [5 archived] | 1,355.2 | 4,437.0 | 11,493.2 | 14,603.5 * | 14,639.3 | 13,410.5 | 11,918.4 |
| sr_full_nobeta (n=5) [5 archived] | 913.7 | 4,525.0 | 11,687.9 | 14,521.1 * | 14,491.1 | 13,172.8 | 12,083.0 |
| sr_full_nodyn (n=3) [3 archived] | 751.5 | 4,799.4 | 11,145.6 | 14,678.8 * | 14,679.8 | 13,446.1 | 12,164.8 |
| sr_full_noprobe (n=3) [3 archived] | 488.2 | 4,615.3 | 10,776.1 | 14,210.4 * | 13,867.7 | 13,198.1 | 12,017.1 |
| sr_rma_plus (n=3) [3 archived] | 1,387.7 | 4,576.1 | 11,546.6 | 14,759.7 * | 14,630.2 | 13,009.7 | 11,677.1 |


**walker2d**

| arm | gain 0.4 | gain 0.6 | gain 0.8 | gain 1 | gain 1.2 | gain 1.4 | gain 1.6 |
|---|---|---|---|---|---|---|---|
| attr_full_cpu (n=2) [2 archived] | 389.8 | 4,602.5 | 5,381.9 | 6,221.7 * | 6,104.0 | 6,029.0 | 6,009.3 |
| attr_plain (n=5) [5 archived] | 201.5 | 928.2 | 5,166.0 | 6,413.9 * | 5,425.6 | 4,799.5 | 4,606.7 |
| attr_plain_pert (n=5) [5 archived] | 273.9 | 2,096.3 | 4,984.5 | 5,470.9 * | 4,899.0 | 4,955.6 | 4,979.5 |
| rma_fixed (n=3) [3 archived] | 86.9 | 204.0 | 4,040.5 | 6,148.0 * | 6,041.9 | 5,846.5 | 5,645.4 |
| rma_fixed_pert (n=3) [3 archived] | 239.3 | 2,511.3 | 5,448.7 | 6,348.9 * | 6,248.7 | 6,171.3 | 5,959.6 |
| sr_full (n=5) [5 archived] | 391.3 | 5,298.3 | 6,381.7 | 6,906.8 * | 6,754.7 | 6,500.4 | 6,333.1 |
| sr_full_nodyn (n=3) [3 archived] | 500.0 | 4,756.5 | 5,706.8 | 6,082.3 * | 5,995.1 | 5,932.4 | 5,887.6 |
| sr_full_noprobe (n=3) [3 archived] | 499.6 | 4,331.4 | 5,538.9 | 6,131.5 * | 6,071.3 | 6,033.0 | 6,000.6 |


### ext_damping — joint damping x {0.25, 0.5, 1, 2, 4} and friction x {0.5, 1, 2}

**hopper**

| arm | damping | friction 0.5 | friction 1 | friction 2 |
|---|---|---|---|---|
| attr_full_cpu (n=2) [2 archived] | 0.25 | 2,398.3 | 3,829.4 | 76.1 |
| attr_full_cpu (n=2) [2 archived] | 0.5 | 2,390.4 | 3,800.4 | 76.1 |
| attr_full_cpu (n=2) [2 archived] | 1 | 2,114.5 | 3,751.9 * | 72.0 |
| attr_full_cpu (n=2) [2 archived] | 2 | 1,680.7 | 3,666.3 | 72.5 |
| attr_full_cpu (n=2) [2 archived] | 4 | 1,787.2 | 2,665.6 | 73.1 |
| attr_plain (n=5) [5 archived] | 0.25 | 417.9 | 2,881.9 | 218.3 |
| attr_plain (n=5) [5 archived] | 0.5 | 424.5 | 3,071.0 | 220.2 |
| attr_plain (n=5) [5 archived] | 1 | 429.9 | 3,044.2 * | 222.0 |
| attr_plain (n=5) [5 archived] | 2 | 431.4 | 2,195.7 | 222.6 |
| attr_plain (n=5) [5 archived] | 4 | 471.7 | 1,024.2 | 227.9 |
| attr_plain_pert (n=5) [5 archived] | 0.25 | 2,296.1 | 3,805.3 | 155.6 |
| attr_plain_pert (n=5) [5 archived] | 0.5 | 2,174.1 | 3,747.7 | 160.2 |
| attr_plain_pert (n=5) [5 archived] | 1 | 1,936.7 | 3,705.6 * | 170.0 |
| attr_plain_pert (n=5) [5 archived] | 2 | 1,705.6 | 3,023.9 | 178.9 |
| attr_plain_pert (n=5) [5 archived] | 4 | 1,036.7 | 2,145.5 | 214.4 |
| rma_fixed (n=3) [3 archived] | 0.25 | 490.0 | 3,053.4 | 246.8 |
| rma_fixed (n=3) [3 archived] | 0.5 | 495.9 | 3,268.6 | 244.7 |
| rma_fixed (n=3) [3 archived] | 1 | 510.1 | 2,945.6 * | 245.2 |
| rma_fixed (n=3) [3 archived] | 2 | 540.3 | 2,015.7 | 244.6 |
| rma_fixed (n=3) [3 archived] | 4 | 465.7 | 862.6 | 249.9 |
| rma_fixed_pert (n=3) [3 archived] | 0.25 | 1,379.7 | 2,870.4 | 258.0 |
| rma_fixed_pert (n=3) [3 archived] | 0.5 | 1,305.2 | 2,857.6 | 257.8 |
| rma_fixed_pert (n=3) [3 archived] | 1 | 1,267.5 | 2,894.2 * | 258.4 |
| rma_fixed_pert (n=3) [3 archived] | 2 | 1,180.8 | 2,534.6 | 260.9 |
| rma_fixed_pert (n=3) [3 archived] | 4 | 970.4 | 1,470.6 | 273.2 |
| sr_full (n=5) [5 archived] | 0.25 | 2,009.4 | 3,656.0 | 215.5 |
| sr_full (n=5) [5 archived] | 0.5 | 1,999.1 | 3,830.6 | 212.3 |
| sr_full (n=5) [5 archived] | 1 | 1,952.7 | 3,967.1 * | 218.1 |
| sr_full (n=5) [5 archived] | 2 | 2,081.4 | 3,522.6 | 227.6 |
| sr_full (n=5) [5 archived] | 4 | 1,737.2 | 2,710.1 | 240.1 |
| sr_full_nobeta (n=3) [3 archived] | 0.25 | 1,481.2 | 2,817.8 | 237.2 |
| sr_full_nobeta (n=3) [3 archived] | 0.5 | 1,543.4 | 3,107.7 | 237.9 |
| sr_full_nobeta (n=3) [3 archived] | 1 | 1,764.1 | 2,303.6 * | 239.8 |
| sr_full_nobeta (n=3) [3 archived] | 2 | 1,518.8 | 2,262.0 | 234.2 |
| sr_full_nobeta (n=3) [3 archived] | 4 | 1,186.1 | 2,285.5 | 223.1 |
| sr_full_nodyn (n=3) [3 archived] | 0.25 | 2,506.1 | 3,716.1 | 289.1 |
| sr_full_nodyn (n=3) [3 archived] | 0.5 | 2,278.3 | 3,684.5 | 289.3 |
| sr_full_nodyn (n=3) [3 archived] | 1 | 2,088.0 | 3,653.6 * | 290.2 |
| sr_full_nodyn (n=3) [3 archived] | 2 | 2,119.4 | 3,561.4 | 293.1 |
| sr_full_nodyn (n=3) [3 archived] | 4 | 1,902.6 | 2,580.2 | 292.4 |
| sr_full_noprobe (n=3) [3 archived] | 0.25 | 1,803.4 | 3,874.5 | 151.5 |
| sr_full_noprobe (n=3) [3 archived] | 0.5 | 1,803.3 | 3,847.7 | 151.4 |
| sr_full_noprobe (n=3) [3 archived] | 1 | 1,791.5 | 3,802.0 * | 151.1 |
| sr_full_noprobe (n=3) [3 archived] | 2 | 1,776.4 | 3,605.5 | 153.3 |
| sr_full_noprobe (n=3) [3 archived] | 4 | 1,546.0 | 2,849.0 | 162.6 |
| sr_rma_plus (n=1) [1 archived] | 0.25 | 1,047.0 | 3,833.9 | 156.9 |
| sr_rma_plus (n=1) [1 archived] | 0.5 | 1,025.3 | 3,826.7 | 156.9 |
| sr_rma_plus (n=1) [1 archived] | 1 | 1,003.0 | 3,817.5 * | 157.4 |
| sr_rma_plus (n=1) [1 archived] | 2 | 958.6 | 3,869.5 | 158.4 |
| sr_rma_plus (n=1) [1 archived] | 4 | 1,122.6 | 2,169.2 | 201.1 |


**halfcheetah**

| arm | damping | friction 0.5 | friction 1 | friction 2 |
|---|---|---|---|---|
| attr_full_cpu (n=2) [2 archived] | 0.25 | 7,189.4 | 4,926.0 | 2,202.0 |
| attr_full_cpu (n=2) [2 archived] | 0.5 | 10,633.0 | 9,140.2 | 4,244.4 |
| attr_full_cpu (n=2) [2 archived] | 1 | 15,555.3 | 15,209.1 * | 14,299.2 |
| attr_full_cpu (n=2) [2 archived] | 2 | 4,840.4 | 5,059.1 | 5,226.2 |
| attr_full_cpu (n=2) [2 archived] | 4 | 288.9 | 320.0 | 412.6 |
| attr_plain (n=5) [5 archived] | 0.25 | 6,411.3 | 3,478.1 | 2,128.9 |
| attr_plain (n=5) [5 archived] | 0.5 | 9,953.8 | 7,610.5 | 4,326.6 |
| attr_plain (n=5) [5 archived] | 1 | 13,546.5 | 14,017.9 * | 10,797.7 |
| attr_plain (n=5) [5 archived] | 2 | 4,450.5 | 4,515.5 | 4,295.0 |
| attr_plain (n=5) [5 archived] | 4 | 1,863.5 | 1,840.3 | 1,712.7 |
| attr_plain_pert (n=5) [5 archived] | 0.25 | 6,744.2 | 4,777.0 | 1,935.6 |
| attr_plain_pert (n=5) [5 archived] | 0.5 | 11,144.5 | 9,336.7 | 4,679.5 |
| attr_plain_pert (n=5) [5 archived] | 1 | 15,800.3 | 15,869.8 * | 14,471.3 |
| attr_plain_pert (n=5) [5 archived] | 2 | 4,283.0 | 4,476.0 | 4,674.1 |
| attr_plain_pert (n=5) [5 archived] | 4 | 1,414.3 | 1,467.7 | 1,327.9 |
| rma_fixed (n=3) [3 archived] | 0.25 | 7,258.4 | 5,013.5 | 2,585.2 |
| rma_fixed (n=3) [3 archived] | 0.5 | 11,542.8 | 8,776.9 | 3,998.8 |
| rma_fixed (n=3) [3 archived] | 1 | 13,970.2 | 14,369.4 * | 12,773.3 |
| rma_fixed (n=3) [3 archived] | 2 | 4,850.7 | 4,994.3 | 4,936.1 |
| rma_fixed (n=3) [3 archived] | 4 | 1,650.0 | 1,730.9 | 1,691.4 |
| rma_fixed_pert (n=3) [3 archived] | 0.25 | 6,675.9 | 5,142.7 | 3,100.4 |
| rma_fixed_pert (n=3) [3 archived] | 0.5 | 10,558.0 | 8,858.7 | 5,178.7 |
| rma_fixed_pert (n=3) [3 archived] | 1 | 12,477.3 | 12,892.1 * | 12,134.4 |
| rma_fixed_pert (n=3) [3 archived] | 2 | 4,453.7 | 4,456.7 | 4,402.1 |
| rma_fixed_pert (n=3) [3 archived] | 4 | 1,470.3 | 1,521.0 | 1,639.4 |
| sr_full (n=5) [5 archived] | 0.25 | 7,170.4 | 5,115.8 | 2,372.9 |
| sr_full (n=5) [5 archived] | 0.5 | 12,415.6 | 10,038.4 | 5,049.7 |
| sr_full (n=5) [5 archived] | 1 | 14,040.9 | 14,603.5 * | 13,623.3 |
| sr_full (n=5) [5 archived] | 2 | 5,014.8 | 5,308.4 | 5,389.4 |
| sr_full (n=5) [5 archived] | 4 | 1,137.1 | 1,231.9 | 1,157.0 |
| sr_full_nobeta (n=5) [5 archived] | 0.25 | 8,415.3 | 5,228.3 | 2,297.8 |
| sr_full_nobeta (n=5) [5 archived] | 0.5 | 12,392.4 | 7,978.7 | 4,383.4 |
| sr_full_nobeta (n=5) [5 archived] | 1 | 14,322.6 | 14,521.1 * | 13,529.7 |
| sr_full_nobeta (n=5) [5 archived] | 2 | 4,525.6 | 4,832.0 | 4,683.5 |
| sr_full_nobeta (n=5) [5 archived] | 4 | 828.3 | 884.8 | 942.1 |
| sr_full_nodyn (n=3) [3 archived] | 0.25 | 6,346.0 | 4,873.9 | 2,593.5 |
| sr_full_nodyn (n=3) [3 archived] | 0.5 | 11,051.4 | 8,914.0 | 4,953.3 |
| sr_full_nodyn (n=3) [3 archived] | 1 | 14,685.7 | 14,678.8 * | 13,469.8 |
| sr_full_nodyn (n=3) [3 archived] | 2 | 4,691.1 | 4,794.6 | 4,873.9 |
| sr_full_nodyn (n=3) [3 archived] | 4 | 1,732.5 | 1,682.7 | 1,552.6 |
| sr_full_noprobe (n=3) [3 archived] | 0.25 | 6,557.4 | 3,987.7 | 2,424.0 |
| sr_full_noprobe (n=3) [3 archived] | 0.5 | 12,566.0 | 9,312.8 | 5,367.1 |
| sr_full_noprobe (n=3) [3 archived] | 1 | 13,682.5 | 14,210.4 * | 12,695.6 |
| sr_full_noprobe (n=3) [3 archived] | 2 | 4,923.1 | 5,027.7 | 4,670.7 |
| sr_full_noprobe (n=3) [3 archived] | 4 | 614.6 | 726.4 | 599.1 |
| sr_rma_plus (n=3) [3 archived] | 0.25 | 7,832.2 | 4,969.0 | 1,981.8 |
| sr_rma_plus (n=3) [3 archived] | 0.5 | 11,051.6 | 7,868.6 | 4,990.8 |
| sr_rma_plus (n=3) [3 archived] | 1 | 14,446.4 | 14,759.7 * | 14,144.7 |
| sr_rma_plus (n=3) [3 archived] | 2 | 4,572.4 | 4,652.7 | 4,822.7 |
| sr_rma_plus (n=3) [3 archived] | 4 | 1,581.4 | 1,612.2 | 1,735.5 |


**walker2d**

| arm | damping | friction 0.5 | friction 1 | friction 2 |
|---|---|---|---|---|
| attr_full_cpu (n=2) [2 archived] | 0.25 | 5,871.9 | 6,226.8 | 4,449.6 |
| attr_full_cpu (n=2) [2 archived] | 0.5 | 5,873.4 | 6,226.2 | 4,445.9 |
| attr_full_cpu (n=2) [2 archived] | 1 | 5,864.2 | 6,221.7 * | 4,451.7 |
| attr_full_cpu (n=2) [2 archived] | 2 | 5,878.8 | 6,228.1 | 4,450.6 |
| attr_full_cpu (n=2) [2 archived] | 4 | 5,883.9 | 6,192.9 | 4,460.2 |
| attr_plain (n=5) [5 archived] | 0.25 | 5,116.4 | 6,367.4 | 3,943.0 |
| attr_plain (n=5) [5 archived] | 0.5 | 5,142.8 | 6,345.5 | 3,816.2 |
| attr_plain (n=5) [5 archived] | 1 | 5,167.3 | 6,413.9 * | 3,911.1 |
| attr_plain (n=5) [5 archived] | 2 | 5,065.5 | 6,438.0 | 4,120.9 |
| attr_plain (n=5) [5 archived] | 4 | 4,991.6 | 6,362.5 | 4,287.0 |
| attr_plain_pert (n=5) [5 archived] | 0.25 | 5,102.9 | 5,464.6 | 3,681.7 |
| attr_plain_pert (n=5) [5 archived] | 0.5 | 5,168.3 | 5,475.1 | 3,658.1 |
| attr_plain_pert (n=5) [5 archived] | 1 | 5,154.8 | 5,470.9 * | 3,750.6 |
| attr_plain_pert (n=5) [5 archived] | 2 | 5,184.7 | 5,459.6 | 3,708.1 |
| attr_plain_pert (n=5) [5 archived] | 4 | 5,058.1 | 5,424.0 | 3,560.8 |
| rma_fixed (n=3) [3 archived] | 0.25 | 2,625.2 | 6,150.1 | 2,750.7 |
| rma_fixed (n=3) [3 archived] | 0.5 | 2,652.9 | 6,150.4 | 2,794.2 |
| rma_fixed (n=3) [3 archived] | 1 | 2,618.3 | 6,148.0 * | 2,597.0 |
| rma_fixed (n=3) [3 archived] | 2 | 2,612.2 | 6,132.0 | 2,460.2 |
| rma_fixed (n=3) [3 archived] | 4 | 2,559.8 | 6,097.2 | 2,409.2 |
| rma_fixed_pert (n=3) [3 archived] | 0.25 | 5,861.9 | 6,362.6 | 4,073.1 |
| rma_fixed_pert (n=3) [3 archived] | 0.5 | 5,913.0 | 6,358.3 | 4,021.1 |
| rma_fixed_pert (n=3) [3 archived] | 1 | 5,952.8 | 6,348.9 * | 4,108.9 |
| rma_fixed_pert (n=3) [3 archived] | 2 | 5,930.0 | 6,331.4 | 4,373.7 |
| rma_fixed_pert (n=3) [3 archived] | 4 | 5,883.3 | 6,296.3 | 4,439.2 |
| sr_full (n=5) [5 archived] | 0.25 | 6,504.6 | 6,894.2 | 4,368.9 |
| sr_full (n=5) [5 archived] | 0.5 | 6,497.0 | 6,899.7 | 4,280.0 |
| sr_full (n=5) [5 archived] | 1 | 6,492.4 | 6,906.8 * | 4,376.7 |
| sr_full (n=5) [5 archived] | 2 | 6,480.8 | 6,910.0 | 4,528.8 |
| sr_full (n=5) [5 archived] | 4 | 6,429.0 | 6,870.0 | 4,677.0 |
| sr_full_nodyn (n=3) [3 archived] | 0.25 | 5,834.7 | 6,073.5 | 4,422.1 |
| sr_full_nodyn (n=3) [3 archived] | 0.5 | 5,829.2 | 6,084.9 | 4,578.7 |
| sr_full_nodyn (n=3) [3 archived] | 1 | 5,847.8 | 6,082.3 * | 4,664.6 |
| sr_full_nodyn (n=3) [3 archived] | 2 | 5,854.3 | 6,087.1 | 4,999.5 |
| sr_full_nodyn (n=3) [3 archived] | 4 | 5,866.0 | 6,073.3 | 5,293.0 |
| sr_full_noprobe (n=3) [3 archived] | 0.25 | 5,678.7 | 6,137.8 | 4,693.1 |
| sr_full_noprobe (n=3) [3 archived] | 0.5 | 5,675.1 | 6,135.8 | 4,531.9 |
| sr_full_noprobe (n=3) [3 archived] | 1 | 5,678.6 | 6,131.5 * | 4,538.5 |
| sr_full_noprobe (n=3) [3 archived] | 2 | 5,672.6 | 6,123.8 | 4,254.9 |
| sr_full_noprobe (n=3) [3 archived] | 4 | 5,675.7 | 6,080.9 | 3,881.5 |


### ext_gravity — gravity x {0.7, 0.85, 1, 1.15, 1.3} and torso mass x {0.7, 1, 1.3}

**hopper**

| arm | gravity | mass 0.7 | mass 1 | mass 1.3 |
|---|---|---|---|---|
| attr_full_cpu (n=2) [2 archived] | 0.7 | 3,437.0 | 2,492.0 | 3,115.2 |
| attr_full_cpu (n=2) [2 archived] | 0.85 | 3,199.1 | 3,689.4 | 3,742.5 |
| attr_full_cpu (n=2) [2 archived] | 1 | 3,527.4 | 3,751.9 * | 3,219.1 |
| attr_full_cpu (n=2) [2 archived] | 1.15 | 3,544.0 | 3,728.8 | 3,137.2 |
| attr_full_cpu (n=2) [2 archived] | 1.3 | 3,492.6 | 3,589.5 | 2,568.4 |
| attr_plain (n=5) [5 archived] | 0.7 | 1,177.8 | 2,870.7 | 1,846.4 |
| attr_plain (n=5) [5 archived] | 0.85 | 1,464.6 | 3,124.7 | 1,705.4 |
| attr_plain (n=5) [5 archived] | 1 | 1,491.7 | 3,044.2 * | 1,270.1 |
| attr_plain (n=5) [5 archived] | 1.15 | 807.1 | 754.6 | 545.7 |
| attr_plain (n=5) [5 archived] | 1.3 | 599.6 | 414.5 | 373.2 |
| attr_plain_pert (n=5) [5 archived] | 0.7 | 1,596.3 | 1,560.4 | 1,561.3 |
| attr_plain_pert (n=5) [5 archived] | 0.85 | 3,329.9 | 3,656.1 | 3,051.3 |
| attr_plain_pert (n=5) [5 archived] | 1 | 3,291.4 | 3,705.6 * | 2,567.5 |
| attr_plain_pert (n=5) [5 archived] | 1.15 | 3,226.1 | 3,243.3 | 2,210.2 |
| attr_plain_pert (n=5) [5 archived] | 1.3 | 3,138.5 | 2,431.2 | 1,939.3 |
| rma_fixed (n=3) [3 archived] | 0.7 | 829.3 | 1,940.3 | 2,111.1 |
| rma_fixed (n=3) [3 archived] | 0.85 | 1,255.8 | 2,765.1 | 2,137.8 |
| rma_fixed (n=3) [3 archived] | 1 | 1,099.8 | 2,945.6 * | 2,108.9 |
| rma_fixed (n=3) [3 archived] | 1.15 | 1,756.2 | 2,010.4 | 794.8 |
| rma_fixed (n=3) [3 archived] | 1.3 | 1,041.0 | 865.9 | 612.3 |
| rma_fixed_pert (n=3) [3 archived] | 0.7 | 306.2 | 419.0 | 2,014.6 |
| rma_fixed_pert (n=3) [3 archived] | 0.85 | 1,443.9 | 2,385.3 | 1,629.0 |
| rma_fixed_pert (n=3) [3 archived] | 1 | 3,148.8 | 2,894.2 * | 1,746.6 |
| rma_fixed_pert (n=3) [3 archived] | 1.15 | 3,501.5 | 2,461.7 | 2,008.5 |
| rma_fixed_pert (n=3) [3 archived] | 1.3 | 3,059.2 | 1,560.2 | 1,339.8 |
| sr_full (n=5) [5 archived] | 0.7 | 2,248.0 | 1,634.0 | 1,203.7 |
| sr_full (n=5) [5 archived] | 0.85 | 2,488.0 | 3,205.1 | 2,997.8 |
| sr_full (n=5) [5 archived] | 1 | 2,818.7 | 3,967.1 * | 3,867.8 |
| sr_full (n=5) [5 archived] | 1.15 | 3,216.8 | 3,231.2 | 3,390.0 |
| sr_full (n=5) [5 archived] | 1.3 | 2,932.2 | 2,752.5 | 2,867.7 |
| sr_full_nobeta (n=3) [3 archived] | 0.7 | 2,618.4 | 868.4 | 495.3 |
| sr_full_nobeta (n=3) [3 archived] | 0.85 | 2,464.6 | 3,380.0 | 2,029.1 |
| sr_full_nobeta (n=3) [3 archived] | 1 | 3,667.9 | 2,303.6 * | 2,555.0 |
| sr_full_nobeta (n=3) [3 archived] | 1.15 | 3,343.8 | 3,209.4 | 1,698.2 |
| sr_full_nobeta (n=3) [3 archived] | 1.3 | 3,190.3 | 2,520.5 | 2,289.2 |
| sr_full_nodyn (n=3) [3 archived] | 0.7 | 2,373.3 | 2,278.6 | 1,493.0 |
| sr_full_nodyn (n=3) [3 archived] | 0.85 | 3,455.8 | 3,644.4 | 3,157.7 |
| sr_full_nodyn (n=3) [3 archived] | 1 | 3,444.4 | 3,653.6 * | 3,058.9 |
| sr_full_nodyn (n=3) [3 archived] | 1.15 | 3,416.7 | 3,661.0 | 3,248.5 |
| sr_full_nodyn (n=3) [3 archived] | 1.3 | 3,401.2 | 3,380.4 | 2,461.4 |
| sr_full_noprobe (n=3) [3 archived] | 0.7 | 2,576.3 | 2,331.7 | 937.8 |
| sr_full_noprobe (n=3) [3 archived] | 0.85 | 3,350.2 | 2,891.9 | 2,920.0 |
| sr_full_noprobe (n=3) [3 archived] | 1 | 3,580.9 | 3,802.0 * | 2,607.9 |
| sr_full_noprobe (n=3) [3 archived] | 1.15 | 3,500.1 | 3,776.0 | 2,591.4 |
| sr_full_noprobe (n=3) [3 archived] | 1.3 | 3,467.2 | 2,549.6 | 2,318.7 |
| sr_rma_plus (n=1) [1 archived] | 0.7 | 2,845.9 | 3,598.9 | 2,435.3 |
| sr_rma_plus (n=1) [1 archived] | 0.85 | 1,897.0 | 3,706.8 | 2,009.3 |
| sr_rma_plus (n=1) [1 archived] | 1 | 1,970.9 | 3,817.5 * | 3,732.4 |
| sr_rma_plus (n=1) [1 archived] | 1.15 | 1,770.8 | 3,812.4 | 3,736.5 |
| sr_rma_plus (n=1) [1 archived] | 1.3 | 3,381.4 | 3,676.2 | 3,732.9 |


**halfcheetah**

| arm | gravity | mass 0.7 | mass 1 | mass 1.3 |
|---|---|---|---|---|
| attr_full_cpu (n=2) [2 archived] | 0.7 | 10,171.5 | 12,575.7 | 12,478.1 |
| attr_full_cpu (n=2) [2 archived] | 0.85 | 12,098.4 | 14,596.2 | 15,467.7 |
| attr_full_cpu (n=2) [2 archived] | 1 | 13,921.0 | 15,209.1 * | 14,604.1 |
| attr_full_cpu (n=2) [2 archived] | 1.15 | 14,789.2 | 14,339.0 | 10,647.6 |
| attr_full_cpu (n=2) [2 archived] | 1.3 | 12,905.3 | 9,919.6 | 6,447.0 |
| attr_plain (n=5) [5 archived] | 0.7 | 9,443.2 | 9,935.5 | 12,254.4 |
| attr_plain (n=5) [5 archived] | 0.85 | 10,547.4 | 13,405.0 | 13,508.6 |
| attr_plain (n=5) [5 archived] | 1 | 12,626.3 | 14,017.9 * | 12,667.3 |
| attr_plain (n=5) [5 archived] | 1.15 | 13,415.5 | 12,722.8 | 8,009.4 |
| attr_plain (n=5) [5 archived] | 1.3 | 12,254.6 | 7,965.3 | 6,300.7 |
| attr_plain_pert (n=5) [5 archived] | 0.7 | 8,454.6 | 11,084.4 | 12,707.0 |
| attr_plain_pert (n=5) [5 archived] | 0.85 | 11,526.3 | 15,006.0 | 15,485.8 |
| attr_plain_pert (n=5) [5 archived] | 1 | 13,780.6 | 15,869.8 * | 14,873.2 |
| attr_plain_pert (n=5) [5 archived] | 1.15 | 14,735.5 | 14,670.6 | 10,958.1 |
| attr_plain_pert (n=5) [5 archived] | 1.3 | 13,299.6 | 10,833.3 | 6,548.8 |
| rma_fixed (n=3) [3 archived] | 0.7 | 9,664.6 | 11,298.8 | 11,942.2 |
| rma_fixed (n=3) [3 archived] | 0.85 | 11,278.1 | 14,337.0 | 14,011.8 |
| rma_fixed (n=3) [3 archived] | 1 | 13,511.2 | 14,369.4 * | 13,883.7 |
| rma_fixed (n=3) [3 archived] | 1.15 | 13,591.5 | 13,361.0 | 8,822.9 |
| rma_fixed (n=3) [3 archived] | 1.3 | 12,539.1 | 8,988.5 | 6,388.8 |
| rma_fixed_pert (n=3) [3 archived] | 0.7 | 8,657.9 | 10,384.1 | 10,824.0 |
| rma_fixed_pert (n=3) [3 archived] | 0.85 | 10,583.9 | 12,373.9 | 12,335.9 |
| rma_fixed_pert (n=3) [3 archived] | 1 | 12,270.7 | 12,892.1 * | 12,398.5 |
| rma_fixed_pert (n=3) [3 archived] | 1.15 | 11,885.2 | 12,017.9 | 10,871.0 |
| rma_fixed_pert (n=3) [3 archived] | 1.3 | 11,430.9 | 10,010.5 | 7,618.7 |
| sr_full (n=5) [5 archived] | 0.7 | 10,595.3 | 12,182.7 | 12,574.8 |
| sr_full (n=5) [5 archived] | 0.85 | 12,437.7 | 13,799.8 | 14,113.7 |
| sr_full (n=5) [5 archived] | 1 | 13,431.1 | 14,603.5 * | 13,922.9 |
| sr_full (n=5) [5 archived] | 1.15 | 13,866.6 | 13,753.7 | 10,456.4 |
| sr_full (n=5) [5 archived] | 1.3 | 12,598.8 | 10,350.3 | 6,520.7 |
| sr_full_nobeta (n=5) [5 archived] | 0.7 | 11,068.9 | 12,765.5 | 13,461.5 |
| sr_full_nobeta (n=5) [5 archived] | 0.85 | 12,618.0 | 14,547.8 | 14,060.5 |
| sr_full_nobeta (n=5) [5 archived] | 1 | 13,984.0 | 14,521.1 * | 13,704.2 |
| sr_full_nobeta (n=5) [5 archived] | 1.15 | 13,996.8 | 13,255.1 | 10,581.6 |
| sr_full_nobeta (n=5) [5 archived] | 1.3 | 12,244.6 | 11,046.1 | 6,832.7 |
| sr_full_nodyn (n=3) [3 archived] | 0.7 | 9,954.1 | 12,284.7 | 13,015.4 |
| sr_full_nodyn (n=3) [3 archived] | 0.85 | 12,727.7 | 14,441.4 | 14,265.9 |
| sr_full_nodyn (n=3) [3 archived] | 1 | 14,205.1 | 14,678.8 * | 13,957.0 |
| sr_full_nodyn (n=3) [3 archived] | 1.15 | 14,126.5 | 13,637.2 | 11,724.2 |
| sr_full_nodyn (n=3) [3 archived] | 1.3 | 12,319.3 | 11,282.4 | 7,294.9 |
| sr_full_noprobe (n=3) [3 archived] | 0.7 | 10,006.8 | 11,326.2 | 11,708.9 |
| sr_full_noprobe (n=3) [3 archived] | 0.85 | 11,992.4 | 13,062.5 | 13,387.8 |
| sr_full_noprobe (n=3) [3 archived] | 1 | 12,663.2 | 14,210.4 * | 13,360.2 |
| sr_full_noprobe (n=3) [3 archived] | 1.15 | 13,753.6 | 13,511.5 | 11,206.7 |
| sr_full_noprobe (n=3) [3 archived] | 1.3 | 12,766.5 | 10,874.2 | 6,959.3 |
| sr_rma_plus (n=3) [3 archived] | 0.7 | 9,029.6 | 11,773.5 | 13,082.9 |
| sr_rma_plus (n=3) [3 archived] | 0.85 | 11,830.0 | 14,157.7 | 14,676.3 |
| sr_rma_plus (n=3) [3 archived] | 1 | 13,510.0 | 14,759.7 * | 14,171.1 |
| sr_rma_plus (n=3) [3 archived] | 1.15 | 13,976.2 | 14,097.0 | 11,329.9 |
| sr_rma_plus (n=3) [3 archived] | 1.3 | 12,967.6 | 11,160.8 | 7,566.1 |


**walker2d**

| arm | gravity | mass 0.7 | mass 1 | mass 1.3 |
|---|---|---|---|---|
| attr_full_cpu (n=2) [2 archived] | 0.7 | 5,209.0 | 5,509.4 | 5,624.5 |
| attr_full_cpu (n=2) [2 archived] | 0.85 | 5,632.5 | 5,948.4 | 6,059.6 |
| attr_full_cpu (n=2) [2 archived] | 1 | 6,003.8 | 6,221.7 * | 6,264.8 |
| attr_full_cpu (n=2) [2 archived] | 1.15 | 6,118.2 | 6,191.9 | 6,207.4 |
| attr_full_cpu (n=2) [2 archived] | 1.3 | 5,925.1 | 6,010.5 | 5,999.7 |
| attr_plain (n=5) [5 archived] | 0.7 | 3,393.1 | 3,561.2 | 3,341.9 |
| attr_plain (n=5) [5 archived] | 0.85 | 4,289.7 | 5,143.6 | 5,043.6 |
| attr_plain (n=5) [5 archived] | 1 | 6,177.0 | 6,413.9 * | 6,381.3 |
| attr_plain (n=5) [5 archived] | 1.15 | 6,395.3 | 6,327.3 | 6,099.5 |
| attr_plain (n=5) [5 archived] | 1.3 | 6,022.6 | 5,842.8 | 5,674.4 |
| attr_plain_pert (n=5) [5 archived] | 0.7 | 4,334.7 | 4,435.7 | 4,610.4 |
| attr_plain_pert (n=5) [5 archived] | 0.85 | 4,480.2 | 4,805.4 | 4,654.0 |
| attr_plain_pert (n=5) [5 archived] | 1 | 4,946.1 | 5,470.9 * | 5,528.8 |
| attr_plain_pert (n=5) [5 archived] | 1.15 | 5,288.7 | 5,436.3 | 5,444.6 |
| attr_plain_pert (n=5) [5 archived] | 1.3 | 5,279.1 | 5,344.1 | 5,348.7 |
| rma_fixed (n=3) [3 archived] | 0.7 | 4,504.7 | 3,103.8 | 3,293.7 |
| rma_fixed (n=3) [3 archived] | 0.85 | 5,563.2 | 6,013.8 | 5,843.4 |
| rma_fixed (n=3) [3 archived] | 1 | 5,860.6 | 6,148.0 * | 6,156.8 |
| rma_fixed (n=3) [3 archived] | 1.15 | 6,013.2 | 6,029.2 | 3,514.7 |
| rma_fixed (n=3) [3 archived] | 1.3 | 5,838.7 | 5,269.4 | 3,900.6 |
| rma_fixed_pert (n=3) [3 archived] | 0.7 | 5,028.6 | 5,329.8 | 5,079.7 |
| rma_fixed_pert (n=3) [3 archived] | 0.85 | 5,818.5 | 6,074.7 | 6,168.7 |
| rma_fixed_pert (n=3) [3 archived] | 1 | 6,220.3 | 6,348.9 * | 6,369.7 |
| rma_fixed_pert (n=3) [3 archived] | 1.15 | 6,328.7 | 6,320.3 | 6,255.0 |
| rma_fixed_pert (n=3) [3 archived] | 1.3 | 6,265.5 | 6,263.4 | 5,734.2 |
| sr_full (n=5) [5 archived] | 0.7 | 6,037.0 | 6,139.8 | 6,217.6 |
| sr_full (n=5) [5 archived] | 0.85 | 6,580.8 | 6,636.7 | 6,679.3 |
| sr_full (n=5) [5 archived] | 1 | 6,864.5 | 6,906.8 * | 6,906.0 |
| sr_full (n=5) [5 archived] | 1.15 | 6,950.6 | 6,939.5 | 6,923.1 |
| sr_full (n=5) [5 archived] | 1.3 | 6,950.7 | 6,883.0 | 6,787.3 |
| sr_full_nodyn (n=3) [3 archived] | 0.7 | 5,389.3 | 5,400.6 | 5,516.2 |
| sr_full_nodyn (n=3) [3 archived] | 0.85 | 5,708.1 | 5,837.0 | 5,750.5 |
| sr_full_nodyn (n=3) [3 archived] | 1 | 5,994.7 | 6,082.3 * | 6,048.7 |
| sr_full_nodyn (n=3) [3 archived] | 1.15 | 6,113.1 | 6,183.3 | 6,085.9 |
| sr_full_nodyn (n=3) [3 archived] | 1.3 | 6,097.6 | 6,081.2 | 5,991.1 |
| sr_full_noprobe (n=3) [3 archived] | 0.7 | 5,325.5 | 5,496.8 | 5,609.2 |
| sr_full_noprobe (n=3) [3 archived] | 0.85 | 5,647.7 | 5,884.5 | 6,014.5 |
| sr_full_noprobe (n=3) [3 archived] | 1 | 5,906.6 | 6,131.5 * | 6,193.3 |
| sr_full_noprobe (n=3) [3 archived] | 1.15 | 6,057.5 | 6,214.9 | 6,173.1 |
| sr_full_noprobe (n=3) [3 archived] | 1.3 | 6,034.9 | 6,092.3 | 6,000.8 |


## T7 Learning curves — return of the inference-only snapshots

From the analysis manifest: every third test cell and the nominal condition, 10 episodes per cell, scored at the training step of each snapshot. `mean` averages the per-cell means over the grid cells and then over the training seeds. Points of the archived verdict are seed averages and are marked `archived`.

| arm | task | step | n | cells | mean | nominal |
|---|---|---|---|---|---|---|
| attr_plain [archived] | halfcheetah | 500,000 | 5 | 52 | 7,264.2 | 9,795.0 |
| attr_plain [archived] | halfcheetah | 1,000,000 | 5 | 52 | 7,736.8 | 11,261.8 |
| attr_plain [archived] | halfcheetah | 1,500,000 | 5 | 52 | 7,994.3 | 12,316.7 |
| attr_plain [archived] | halfcheetah | 2,000,000 | 5 | 52 | 8,233.8 | 13,205.5 |
| attr_plain [archived] | halfcheetah | 2,500,000 | 5 | 52 | 8,252.7 | 13,710.0 |
| attr_plain [archived] | hopper | 500,000 | 5 | 30 | 1,560.7 | 3,539.5 |
| attr_plain [archived] | hopper | 1,000,000 | 5 | 30 | 1,556.8 | 3,527.3 |
| attr_plain [archived] | hopper | 1,500,000 | 5 | 30 | 1,617.1 | 3,161.1 |
| attr_plain [archived] | hopper | 2,000,000 | 5 | 30 | 1,541.6 | 3,665.9 |
| attr_plain [archived] | hopper | 2,500,000 | 5 | 30 | 1,594.6 | 3,841.5 |
| attr_plain [archived] | walker2d | 500,000 | 5 | 22 | 3,427.7 | 4,705.7 |
| attr_plain [archived] | walker2d | 1,000,000 | 5 | 22 | 3,732.6 | 5,726.9 |
| attr_plain [archived] | walker2d | 1,500,000 | 5 | 22 | 4,005.7 | 6,101.6 |
| attr_plain [archived] | walker2d | 2,000,000 | 5 | 22 | 4,096.1 | 5,983.5 |
| attr_plain [archived] | walker2d | 2,500,000 | 5 | 22 | 3,993.4 | 6,266.9 |
| attr_plain_pert [archived] | halfcheetah | 500,000 | 5 | 52 | 7,534.4 | 10,345.7 |
| attr_plain_pert [archived] | halfcheetah | 1,000,000 | 5 | 52 | 8,016.2 | 12,108.4 |
| attr_plain_pert [archived] | halfcheetah | 1,500,000 | 5 | 52 | 9,109.1 | 13,274.1 |
| attr_plain_pert [archived] | halfcheetah | 2,000,000 | 5 | 52 | 8,814.2 | 14,202.0 |
| attr_plain_pert [archived] | halfcheetah | 2,500,000 | 5 | 52 | 9,396.1 | 15,283.3 |
| attr_plain_pert [archived] | hopper | 500,000 | 5 | 30 | 1,840.1 | 2,810.1 |
| attr_plain_pert [archived] | hopper | 1,000,000 | 5 | 30 | 2,482.8 | 3,700.1 |
| attr_plain_pert [archived] | hopper | 1,500,000 | 5 | 30 | 2,399.7 | 3,482.0 |
| attr_plain_pert [archived] | hopper | 2,000,000 | 5 | 30 | 2,472.4 | 3,355.1 |
| attr_plain_pert [archived] | hopper | 2,500,000 | 5 | 30 | 2,390.8 | 3,655.0 |
| attr_plain_pert [archived] | walker2d | 500,000 | 5 | 22 | 2,967.7 | 4,573.1 |
| attr_plain_pert [archived] | walker2d | 1,000,000 | 5 | 22 | 3,613.8 | 4,916.9 |
| attr_plain_pert [archived] | walker2d | 1,500,000 | 5 | 22 | 3,627.9 | 4,993.0 |
| attr_plain_pert [archived] | walker2d | 2,000,000 | 5 | 22 | 3,795.8 | 5,264.7 |
| attr_plain_pert [archived] | walker2d | 2,500,000 | 5 | 22 | 3,848.0 | 5,356.9 |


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
| C1 | Full - attr_nopert | hopper | 2,415.0 (n=5) | — | data missing | — | — | — | — | — | — |
| C1 | Full - attr_nopert | halfcheetah | 9,748.7 (n=5) | — | data missing | — | — | — | — | — | — |
| C1 | Full - attr_nopert | walker2d | 5,999.8 (n=5) | — | data missing | — | — | — | — | — | — |
| C2 | attr_plain_pert - attr_plain | hopper | 2,334.9 (n=5) | 1,149.2 (n=5) | +1,185.7 | [500.1, 1,871.2] | 4.00 (7.9) | 0.0041 | 0.0898 | welch | — |
| C2 | attr_plain_pert - attr_plain | halfcheetah | 9,329.9 (n=5) | 8,571.2 (n=5) | +758.7 | [-554.6, 2,072.0] | 1.37 (6.8) | 0.2130 | 1.0000 | welch | — |
| C2 | attr_plain_pert - attr_plain | walker2d | 4,020.6 (n=5) | 4,062.6 (n=5) | -42.0 | [-1,058.3, 974.3] | -0.11 (4.6) | 0.9178 | 1.0000 | welch | — |
| C3 | Full - attr_plain_pert | hopper | 2,415.0 (n=5) | 2,334.9 (n=5) | +80.1 | [-473.5, 633.8] | 0.34 (6.8) | 0.7410 | 1.0000 | welch | — |
| C3 | Full - attr_plain_pert | halfcheetah | 9,748.7 (n=5) | 9,329.9 (n=5) | +418.8 | [-830.3, 1,668.0] | 0.79 (7.1) | 0.4543 | 1.0000 | welch | — |
| C3 | Full - attr_plain_pert | walker2d | 5,999.8 (n=5) | 4,020.6 (n=5) | +1,979.2 | [1,346.0, 2,612.3] | 7.80 (5.5) | 0.0003 | 0.0082 | welch | — |
| C4 | attr_plain - original RMA | hopper | 1,149.2 (n=5) | 1,392.4 (n=5) | -243.2 | [-850.9, 364.5] | -1.05 (4.7) | 0.3455 | 1.0000 | welch | — |
| C4 | attr_plain - original RMA | halfcheetah | 8,571.2 (n=5) | 7,334.0 (n=5) | +1,237.2 | [-380.0, 2,854.4] | 1.77 (7.9) | 0.1155 | 1.0000 | welch | — |
| C4 | attr_plain - original RMA | walker2d | 4,062.6 (n=5) | 3,112.8 (n=5) | +949.8 | [-381.1, 2,280.7] | 1.65 (7.8) | 0.1379 | 1.0000 | welch | — |
| C5 | rma_fixed - original RMA | hopper | 1,139.6 (n=5) | 1,392.4 (n=5) | -252.9 | [-435.2, -70.6] | -3.55 (5.1) | 0.0160 | 0.3192 | welch | — |
| C5 | rma_fixed - original RMA | halfcheetah | 8,498.3 (n=5) | 7,334.0 (n=5) | +1,164.3 | [-337.8, 2,666.4] | 1.82 (7.2) | 0.1099 | 1.0000 | welch | — |
| C5 | rma_fixed - original RMA | walker2d | 3,531.2 (n=5) | 3,112.8 (n=5) | +418.4 | [-875.7, 1,712.4] | 0.75 (7.5) | 0.4740 | 1.0000 | welch | — |
| C6 | Full - rma_fixed_pert | hopper | 2,415.0 (n=5) | 1,655.0 (n=5) | +760.0 | [394.5, 1,125.5] | 4.86 (7.4) | 0.0016 | 0.0358 | welch | — |
| C6 | Full - rma_fixed_pert | halfcheetah | 9,748.7 (n=5) | 9,416.0 (n=5) | +332.7 | [-863.6, 1,529.0] | 0.69 (5.5) | 0.5154 | 1.0000 | welch | — |
| C6 | Full - rma_fixed_pert | walker2d | 5,999.8 (n=5) | 4,803.6 (n=5) | +1,196.2 | [326.5, 2,065.8] | 3.20 (7.6) | 0.0135 | 0.2831 | welch | — |
| C7 | Full - sr_full_nobeta | hopper | 2,415.0 (n=5) | 2,039.1 (n=5) | +375.9 | [-24.3, 776.1] | 2.17 (8.0) | 0.0622 | 1.0000 | welch | — |
| C7 | Full - sr_full_nobeta | halfcheetah | 9,748.7 (n=5) | 9,351.7 (n=5) | +397.0 | [-834.8, 1,628.7] | 0.77 (6.7) | 0.4685 | 1.0000 | welch | — |
| C7 | Full - sr_full_nobeta | walker2d | 5,999.8 (n=5) | 5,627.2 (n=5) | +372.5 | [-600.8, 1,345.8] | 0.90 (7.0) | 0.3959 | 1.0000 | welch | — |
| C8 | betamin - beta1 | hopper | 2,415.0 (n=5) | 2,220.8 (n=5) | +194.2 | [34.2, 354.3] | 3.37 (4) | 0.0281 | 0.5051 | paired | Δ +413.8 / +178.5 / +82.6 / +174.0 / +122.4 |
| C8 | betamin - beta1 | halfcheetah | 9,748.7 (n=5) | 9,290.4 (n=5) | +458.3 | [109.7, 806.9] | 3.65 (4) | 0.0218 | 0.4135 | paired | Δ +955.4 / +400.9 / +298.9 / +310.4 / +325.9 |
| C8 | betamin - beta1 | walker2d | 5,999.8 (n=5) | 5,811.3 (n=5) | +188.4 | [-28.6, 405.5] | 2.41 (4) | 0.0735 | 1.0000 | paired | Δ +210.4 / +318.8 / +195.5 / -105.7 / +323.2 |
| C8 | gated - betamin | hopper | 2,355.4 (n=5) | 2,415.0 (n=5) | -59.6 | [-176.0, 56.8] | -1.42 (4) | 0.2282 | 1.0000 | paired | Δ -190.1 / -124.6 / -22.2 / +14.7 / +24.1 |
| C8 | gated - betamin | halfcheetah | 9,606.1 (n=5) | 9,748.7 (n=5) | -142.6 | [-330.8, 45.6] | -2.10 (4) | 0.1032 | 1.0000 | paired | Δ -405.5 / -131.4 / -85.6 / -61.1 / -29.5 |
| C8 | gated - betamin | walker2d | 5,901.4 (n=5) | 5,999.8 (n=5) | -98.4 | [-243.6, 46.8] | -1.88 (4) | 0.1331 | 1.0000 | paired | Δ +29.4 / -237.8 / -195.9 / -2.0 / -85.8 |
| C9 | Full - attr_nohist | hopper | 2,415.0 (n=5) | — | data missing | — | — | — | — | — | — |
| C9 | Full - attr_nohist | halfcheetah | 9,748.7 (n=5) | — | data missing | — | — | — | — | — | — |
| C9 | Full - attr_nohist | walker2d | 5,999.8 (n=5) | — | data missing | — | — | — | — | — | — |
| C9 | attr_labelenc - Full | hopper | — | 2,415.0 (n=5) | data missing | — | — | — | — | — | — |
| C9 | attr_labelenc - Full | halfcheetah | — | 9,748.7 (n=5) | data missing | — | — | — | — | — | — |
| C9 | attr_labelenc - Full | walker2d | — | 5,999.8 (n=5) | data missing | — | — | — | — | — | — |

Holm over all 24 (task × contrast) pairs with a test in this table (the task × contrast pairs of this table); 2 rejected at 0.05 after adjustment.

Other metrics of the same contrasts (difference [95% t interval]).

| arm | contrast | task | ood | in_range | nominal | worst10 | termination_rate |
|---|---|---|---|---|---|---|---|
| C1 | Full - attr_nopert | hopper | — | — | — | — | — |
| C1 | Full - attr_nopert | halfcheetah | — | — | — | — | — |
| C1 | Full - attr_nopert | walker2d | — | — | — | — | — |
| C2 | attr_plain_pert - attr_plain | hopper | +1,233.1 [617.6, 1,848.6] | +758.6 [-1,106.0, 2,623.1] | +661.3 [-1,540.1, 2,862.8] | +123.7 [-139.6, 387.0] | -33.7% [-65.2%, -2.3%] |
| C2 | attr_plain_pert - attr_plain | halfcheetah | +744.9 [-560.7, 2,050.5] | +1,807.4 [-2,028.4, 5,643.3] | +1,851.9 [-1,989.1, 5,692.9] | -1,758.0 [-3,923.3, 407.3] | +0.0% (no test) |
| C2 | attr_plain_pert - attr_plain | walker2d | -26.6 [-1,052.9, 999.8] | -1,015.3 [-1,751.1, -279.5] | -943.0 [-1,701.5, -184.5] | -4.7 [-1,129.9, 1,120.5] | -21.4% [-38.3%, -4.5%] |
| C3 | Full - attr_plain_pert | hopper | +50.5 [-525.2, 626.2] | +347.2 [-162.5, 856.8] | +261.6 [62.8, 460.4] | -89.7 [-245.6, 66.2] | +3.3% [-32.1%, 38.7%] |
| C3 | Full - attr_plain_pert | halfcheetah | +440.1 [-813.6, 1,693.7] | -1,194.0 [-2,436.3, 48.3] | -1,266.3 [-2,493.3, -39.2] | +767.4 [-682.1, 2,216.8] | +0.0% (no test) |
| C3 | Full - attr_plain_pert | walker2d | +1,987.2 [1,350.6, 2,623.8] | +1,474.6 [855.6, 2,093.6] | +1,435.9 [823.8, 2,048.0] | +2,822.2 [1,337.8, 4,306.6] | -12.6% [-21.3%, -3.9%] |
| C4 | attr_plain - original RMA | hopper | -310.9 [-783.1, 161.2] | +366.5 [-1,490.5, 2,223.5] | +261.5 [-1,902.6, 2,425.7] | -35.7 [-299.2, 227.8] | +9.4% [1.9%, 16.9%] |
| C4 | attr_plain - original RMA | halfcheetah | +1,216.5 [-404.8, 2,837.7] | +2,809.3 [-1,001.6, 6,620.3] | +3,043.2 [-774.3, 6,860.6] | +229.7 [-2,007.9, 2,467.2] | +0.0% (no test) |
| C4 | attr_plain - original RMA | walker2d | +937.9 [-410.5, 2,286.3] | +1,698.1 [162.8, 3,233.5] | +1,278.3 [358.9, 2,197.7] | -48.7 [-1,687.0, 1,589.5] | -5.9% [-33.8%, 22.1%] |
| C5 | rma_fixed - original RMA | hopper | -291.4 [-425.3, -157.4] | +93.6 [-598.2, 785.5] | +272.9 [-933.5, 1,479.4] | -32.2 [-213.4, 149.0] | +9.8% [2.4%, 17.3%] |
| C5 | rma_fixed - original RMA | halfcheetah | +1,155.3 [-350.8, 2,661.4] | +1,849.5 [-1,267.2, 4,966.2] | +2,096.4 [-1,077.0, 5,269.8] | +169.5 [-2,082.0, 2,421.0] | +0.0% (no test) |
| C5 | rma_fixed - original RMA | walker2d | +405.6 [-908.3, 1,719.6] | +1,221.8 [-312.5, 2,756.2] | +936.9 [90.8, 1,783.1] | -599.9 [-2,157.0, 957.3] | -3.7% [-33.3%, 26.0%] |
| C6 | Full - rma_fixed_pert | hopper | +749.9 [367.7, 1,132.1] | +851.1 [160.2, 1,542.0] | +1,099.9 [252.0, 1,947.7] | +19.4 [-150.0, 188.8] | -22.7% [-50.6%, 5.2%] |
| C6 | Full - rma_fixed_pert | halfcheetah | +322.0 [-878.1, 1,522.1] | +1,147.5 [-181.4, 2,476.4] | +1,143.6 [-173.0, 2,460.2] | -1,279.6 [-2,534.4, -24.8] | +0.0% (no test) |
| C6 | Full - rma_fixed_pert | walker2d | +1,202.1 [324.6, 2,079.7] | +819.7 [258.0, 1,381.4] | +819.3 [233.9, 1,404.7] | +2,272.3 [463.9, 4,080.6] | -9.2% [-21.5%, 3.1%] |
| C7 | Full - sr_full_nobeta | hopper | +297.9 [-93.4, 689.3] | +1,077.3 [156.6, 1,998.1] | +1,659.2 [856.4, 2,462.1] | -81.0 [-287.4, 125.3] | -18.4% [-46.4%, 9.6%] |
| C7 | Full - sr_full_nobeta | halfcheetah | +400.9 [-833.6, 1,635.4] | +97.9 [-1,502.7, 1,698.4] | +82.4 [-1,531.6, 1,696.3] | -13.1 [-1,297.3, 1,271.0] | +0.0% (no test) |
| C7 | Full - sr_full_nobeta | walker2d | +377.0 [-602.2, 1,356.1] | +93.0 [-525.9, 712.0] | +91.8 [-527.4, 711.0] | +1,279.4 [-759.6, 3,318.3] | -3.2% [-12.8%, 6.3%] |
| C8 | betamin - beta1 | hopper | +183.2 [41.0, 325.4] | +293.6 [-189.8, 777.1] | +277.6 [-363.2, 918.5] | -63.5 [-141.0, 14.0] | -12.8% [-19.0%, -6.6%] |
| C8 | betamin - beta1 | halfcheetah | +464.3 [109.2, 819.5] | +0.1 [-281.1, 281.3] | -133.0 [-352.7, 86.7] | +324.7 [55.3, 594.0] | +0.0% (no test) |
| C8 | betamin - beta1 | walker2d | +189.2 [-26.5, 404.9] | +141.5 [-789.2, 1,072.2] | +392.7 [-1,262.5, 2,047.8] | +1,231.7 [-106.0, 2,569.3] | -7.9% [-14.1%, -1.7%] |
| C8 | gated - betamin | hopper | -40.0 [-144.5, 64.6] | -236.4 [-709.1, 236.3] | -310.9 [-997.4, 375.6] | +6.9 [-31.1, 45.0] | +9.0% [2.2%, 15.8%] |
| C8 | gated - betamin | halfcheetah | -144.6 [-337.7, 48.6] | +5.1 [-332.7, 342.8] | +102.3 [-163.9, 368.5] | -48.2 [-140.1, 43.7] | +0.0% (no test) |
| C8 | gated - betamin | walker2d | -98.5 [-248.4, 51.4] | -91.7 [-878.6, 695.2] | -295.2 [-1,673.0, 1,082.7] | -398.4 [-1,109.7, 312.9] | +5.3% [0.3%, 10.4%] |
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

**State: READY** — branch II.

Inputs complete: every required arm has at least 3 seeds on every task (all five).

C3 = Full − attr_plain_pert per task (Holm over the three tasks of C3; a task counts towards branch I when the difference is positive and rejected after Holm):

| task | difference | 95% t interval | p | p Holm (tasks of C3) | positive | rejected after Holm | counts for branch I | seeds left vs right |
|---|---|---|---|---|---|---|---|---|
| hopper | +80.1 | [-473.5, 633.8] | 0.7410 | 0.9087 | yes | no | no | 5 vs 5 |
| halfcheetah | +418.8 | [-830.3, 1,668.0] | 0.4543 | 0.9087 | yes | no | no | 5 vs 5 |
| walker2d | +1,979.2 | [1,346.0, 2,612.3] | 0.0003 | 0.0010 | yes | yes | yes | 5 vs 5 |


C1 (Full − attr_nopert): not evaluated, an arm has no data on hopper, halfcheetah, walker2d.
C2 (attr_plain_pert − attr_plain), Holm over its tasks: significant after Holm on hopper — by the recipe's 'always' clause, D is then written up as a core component.

## Gaps

Every missing (arm, task, seed, rule) is listed in `attribution_verdict.json` under `gaps`.
- analysis: attr_plain / zcell: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (absent already in the archived verdict of 2026-12-10)
- analysis: attr_plain / zfreeze: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (absent already in the archived verdict of 2026-12-10)
- analysis: attr_plain / zshuffle: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (absent already in the archived verdict of 2026-12-10)
- analysis: attr_plain / zzero: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (absent already in the archived verdict of 2026-12-10)
- analysis: sr_full_nobeta / ext_damping: hopper: seeds 3,4; walker2d: seeds 0,1,2,3,4 (absent already in the archived verdict of 2026-12-10)
- analysis: sr_full_nobeta / ext_gain: hopper: seeds 3,4; walker2d: seeds 0,1,2,3,4 (absent already in the archived verdict of 2026-12-10)
- analysis: sr_full_nobeta / ext_gravity: hopper: seeds 3,4; walker2d: seeds 0,1,2,3,4 (absent already in the archived verdict of 2026-12-10)
- analysis: sr_full_nobeta / zcell: hopper: seeds 3,4; walker2d: seeds 0,1,2,3,4 (absent already in the archived verdict of 2026-12-10)
- analysis: sr_full_nobeta / zfreeze: hopper: seeds 3,4; walker2d: seeds 0,1,2,3,4 (absent already in the archived verdict of 2026-12-10)
- analysis: sr_full_nobeta / zshuffle: hopper: seeds 3,4; walker2d: seeds 0,1,2,3,4 (absent already in the archived verdict of 2026-12-10)
- analysis: sr_full_nobeta / zzero: hopper: seeds 3,4; walker2d: seeds 0,1,2,3,4 (absent already in the archived verdict of 2026-12-10)
- decodability: attr_full_cpu / z_decode: halfcheetah: seeds 0,1; hopper: seeds 0,1; walker2d: seeds 0,1 (absent already in the archived verdict of 2026-12-10)
- decodability: attr_plain / z_decode: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (absent already in the archived verdict of 2026-12-10)
- decodability: attr_plain_pert / z_decode: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (absent already in the archived verdict of 2026-12-10)
- decodability: sr_full_nobeta / z_decode: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (absent already in the archived verdict of 2026-12-10)
- formal: attr_labelenc / betamin: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- formal: attr_nohist / betamin: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- formal: attr_nopert / betamin: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- formal: attr_nopert_nobeta / beta1: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- formal: attr_nopriv / betamin: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- formal: attr_plain_beta / betamin: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- formal: rma_fixed_long / gated: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (no job folder)
- formal: sr_full_nodyn / betamin: halfcheetah: seeds 3,4; hopper: seeds 3,4; walker2d: seeds 3,4 (job state TRAINING)
- formal: sr_full_noprobe / betamin: halfcheetah: seeds 3,4; hopper: seeds 3,4; walker2d: seeds 3,4 (job state TRAINING)
- formal: sr_rma_plus / beta1: halfcheetah: seeds 3,4; hopper: seeds 3,4; walker2d: seeds 3,4 (job state TRAINING)
- formal: sr_rma_plus / beta1: hopper: seeds 0,2; walker2d: seeds 0,1,2 (no job folder)
- supplementary: attr_labelenc / beta1: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- supplementary: attr_nohist / beta1: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- supplementary: attr_nopert / beta1: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- supplementary: attr_nopriv / beta1: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- supplementary: attr_plain_beta / beta1: halfcheetah: seeds 0,1,2,3,4; hopper: seeds 0,1,2,3,4; walker2d: seeds 0,1,2,3,4 (job state TRAINING)
- supplementary: sr_rma_plus / betamin: halfcheetah: seeds 3,4; hopper: seeds 3,4; walker2d: seeds 3,4 (job state TRAINING)
- supplementary: sr_rma_plus / betamin: hopper: seeds 0,2; walker2d: seeds 0,1,2 (no job folder)

Data notes (not errors):

- /root/sr-attribution/analysis/analysis_manifest.jsonl is absent: no supplementary evaluations
- /root/sr-attribution/analysis/z_decode_manifest.jsonl is absent
- attr_plain ext_damping: receipts were produced by 2 different code identities
- attr_plain ext_gain: receipts were produced by 2 different code identities
- attr_plain ext_gravity: receipts were produced by 2 different code identities
- attr_plain lc1000000: receipts were produced by 2 different code identities
- attr_plain lc1500000: receipts were produced by 2 different code identities
- attr_plain lc2000000: receipts were produced by 2 different code identities
- attr_plain lc2500000: receipts were produced by 2 different code identities
- attr_plain lc500000: receipts were produced by 2 different code identities
- attr_plain_pert ext_damping: receipts were produced by 4 different code identities
- attr_plain_pert ext_gain: receipts were produced by 4 different code identities
- attr_plain_pert ext_gravity: receipts were produced by 4 different code identities
- attr_plain_pert lc1000000: receipts were produced by 4 different code identities
- attr_plain_pert lc1500000: receipts were produced by 4 different code identities
- attr_plain_pert lc2000000: receipts were produced by 4 different code identities
- attr_plain_pert lc2500000: receipts were produced by 4 different code identities
- attr_plain_pert lc500000: receipts were produced by 4 different code identities
- attr_plain_pert zcell: receipts were produced by 4 different code identities
- attr_plain_pert zfreeze: receipts were produced by 4 different code identities
- attr_plain_pert zshuffle: receipts were produced by 4 different code identities
- attr_plain_pert zzero: receipts were produced by 4 different code identities
- attr_plain_pert hopper seed0 zcell: 91 cells fell back to another z
- attr_plain_pert hopper seed0 zfreeze: 91 cells fell back to another z
- attr_plain_pert hopper seed0 zshuffle: 91 cells fell back to another z
- attr_plain_pert hopper seed1 zcell: 91 cells fell back to another z
- attr_plain_pert hopper seed1 zfreeze: 91 cells fell back to another z
- attr_plain_pert hopper seed1 zshuffle: 91 cells fell back to another z
- attr_plain_pert hopper seed2 zcell: 91 cells fell back to another z
- attr_plain_pert hopper seed2 zfreeze: 91 cells fell back to another z
- attr_plain_pert hopper seed2 zshuffle: 91 cells fell back to another z
- attr_plain_pert hopper seed3 zcell: 91 cells fell back to another z
- attr_plain_pert hopper seed3 zfreeze: 91 cells fell back to another z
- attr_plain_pert hopper seed3 zshuffle: 91 cells fell back to another z
- attr_plain_pert hopper seed4 zcell: 91 cells fell back to another z
- attr_plain_pert hopper seed4 zfreeze: 91 cells fell back to another z
- attr_plain_pert hopper seed4 zshuffle: 91 cells fell back to another z
- attr_plain_pert halfcheetah seed0 zcell: 155 cells fell back to another z
- attr_plain_pert halfcheetah seed0 zfreeze: 155 cells fell back to another z
- attr_plain_pert halfcheetah seed0 zshuffle: 155 cells fell back to another z
- attr_plain_pert halfcheetah seed1 zcell: 155 cells fell back to another z
- attr_plain_pert halfcheetah seed1 zfreeze: 155 cells fell back to another z
- attr_plain_pert halfcheetah seed1 zshuffle: 155 cells fell back to another z
- attr_plain_pert halfcheetah seed2 zcell: 155 cells fell back to another z
- attr_plain_pert halfcheetah seed2 zfreeze: 155 cells fell back to another z
- attr_plain_pert halfcheetah seed2 zshuffle: 155 cells fell back to another z
- attr_plain_pert halfcheetah seed3 zcell: 155 cells fell back to another z
- attr_plain_pert halfcheetah seed3 zfreeze: 155 cells fell back to another z
- attr_plain_pert halfcheetah seed3 zshuffle: 155 cells fell back to another z
- attr_plain_pert halfcheetah seed4 zcell: 155 cells fell back to another z
- attr_plain_pert halfcheetah seed4 zfreeze: 155 cells fell back to another z
- attr_plain_pert halfcheetah seed4 zshuffle: 155 cells fell back to another z
- attr_plain_pert walker2d seed0 zcell: 65 cells fell back to another z
- attr_plain_pert walker2d seed0 zfreeze: 65 cells fell back to another z
- attr_plain_pert walker2d seed0 zshuffle: 65 cells fell back to another z
- attr_plain_pert walker2d seed1 zcell: 65 cells fell back to another z
- attr_plain_pert walker2d seed1 zfreeze: 65 cells fell back to another z
- attr_plain_pert walker2d seed1 zshuffle: 65 cells fell back to another z
- attr_plain_pert walker2d seed2 zcell: 65 cells fell back to another z
- attr_plain_pert walker2d seed2 zfreeze: 65 cells fell back to another z
- attr_plain_pert walker2d seed2 zshuffle: 65 cells fell back to another z
- attr_plain_pert walker2d seed3 zcell: 65 cells fell back to another z
- attr_plain_pert walker2d seed3 zfreeze: 65 cells fell back to another z
- attr_plain_pert walker2d seed3 zshuffle: 65 cells fell back to another z
- attr_plain_pert walker2d seed4 zcell: 65 cells fell back to another z
- attr_plain_pert walker2d seed4 zfreeze: 65 cells fell back to another z
- attr_plain_pert walker2d seed4 zshuffle: 65 cells fell back to another z
- sr_full hopper seed3 zcell: 2 cells fell back to another z
- sr_full hopper seed3 zshuffle: 20 cells fell back to another z
- 447 row(s) recomputed over exactly the seeds of the archived verdict of 2026-12-10 equal its rows
