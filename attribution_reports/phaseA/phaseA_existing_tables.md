# Phase A — existing tables under the attribution conventions

Generated 2026-12-07T05:07:22+00:00 by `tools/phase_a_report.py` (commit 1041bcfc, uncommitted changes).

Archived evaluations: /root/mjbexp-sr-rma-fixed-results, /root/mjbexp-sr-rma-ablation-results, /root/rma-plus-h20/results, /root/sr-rma-fast-handoff/original-rma-episodes.

* `full` is the mean over grid cells of the per-cell mean return, one value per training seed; `ood` and `in_range` restrict the cells to those outside/inside the training range, `nominal` is the nominal condition, `worst10` the worst tenth of the cells, `termination_rate` the fraction of terminated episodes.
* Two independently trained arms: Welch test with a 95% t interval (pairing them by seed number is descriptive only). Two evaluations of the same checkpoint: paired t test over the training seeds, with the per-seed differences.
* Below five training seeds no bootstrap or percentile interval is printed; the per-seed values are printed instead.
* Holm's adjustment is applied inside each table over all (task × contrast) pairs; the adjusted p is printed next to the raw p.
* — marks absent data; every absence is listed under Gaps at the end.

## Reference means of `full`

Mean over training seeds of the full-grid return, each arm under its own evaluation rule (Full: beta = 0.25).

| arm | hopper | halfcheetah | walker2d |
|---|---|---|---|
| Full, all archived seeds | 2,415.0 (n=5) | 9,748.7 (n=5) | 5,999.8 (n=5) |
| Full, seeds 0–2 | 2,586.8 (n=3: 2,387.8 / 2,808.8 / 2,563.8) | 10,079.1 (n=3: 9,105.4 / 9,866.3 / 11,265.7) | 5,647.6 (n=3: 5,362.7 / 5,791.9 / 5,788.3) |
| original RMA, all archived seeds | 1,392.4 (n=5) | 7,334.0 (n=5) | 3,112.8 (n=5) |
| original RMA, seeds 0–2 | 1,403.9 (n=3: 1,278.3 / 1,519.4 / 1,413.9) | 7,431.3 (n=3: 8,815.5 / 6,164.9 / 7,313.6) | 3,492.5 (n=3: 4,762.4 / 2,945.7 / 2,769.5) |

## 1. Full vs original RMA (five training seeds each, Welch)

difference = Full − original RMA.

| metric | task | Full mean (n) | original RMA mean (n) | difference | 95% t interval | t (df) | p | p Holm |
|---|---|---|---|---|---|---|---|---|
| full | hopper | 2,415.0 (n=5) | 1,392.4 (n=5) | +1,022.6 | [676.9, 1,368.3] | 7.21 (6.1) | 0.0003 | 0.0063 |
| full | halfcheetah | 9,748.7 (n=5) | 7,334.0 (n=5) | +2,414.7 | [834.6, 3,994.9] | 3.54 (7.8) | 0.0080 | 0.0783 |
| full | walker2d | 5,999.8 (n=5) | 3,112.8 (n=5) | +2,886.9 | [1,677.7, 4,096.2] | 5.83 (6.1) | 0.0011 | 0.0184 |
| ood | hopper | 2,266.7 (n=5) | 1,294.0 (n=5) | +972.6 | [602.6, 1,342.7] | 6.76 (5.0) | 0.0011 | 0.0184 |
| ood | halfcheetah | 9,684.7 (n=5) | 7,283.2 (n=5) | +2,401.5 | [809.8, 3,993.1] | 3.50 (7.7) | 0.0085 | 0.0783 |
| ood | walker2d | 5,985.3 (n=5) | 3,086.8 (n=5) | +2,898.5 | [1,671.8, 4,125.3] | 5.77 (6.0) | 0.0012 | 0.0184 |
| in_range | hopper | 3,750.3 (n=5) | 2,278.0 (n=5) | +1,472.2 | [806.2, 2,138.3] | 5.37 (6.2) | 0.0016 | 0.0217 |
| in_range | halfcheetah | 14,616.1 (n=5) | 11,193.4 (n=5) | +3,422.8 | [2,014.5, 4,831.0] | 5.61 (8.0) | 0.0005 | 0.0092 |
| in_range | walker2d | 6,909.1 (n=5) | 4,751.7 (n=5) | +2,157.4 | [618.7, 3,696.1] | 3.70 (4.6) | 0.0163 | 0.0965 |
| nominal | hopper | 3,967.1 (n=5) | 2,782.7 (n=5) | +1,184.4 | [346.6, 2,022.2] | 3.77 (4.5) | 0.0161 | 0.0965 |
| nominal | halfcheetah | 14,603.5 (n=5) | 10,974.7 (n=5) | +3,628.8 | [1,852.6, 5,405.0] | 4.80 (7.2) | 0.0018 | 0.0235 |
| nominal | walker2d | 6,906.8 (n=5) | 5,135.6 (n=5) | +1,771.3 | [927.5, 2,615.0] | 5.17 (5.9) | 0.0022 | 0.0268 |
| worst10 | hopper | 375.1 (n=5) | 376.8 (n=5) | -1.6 | [-167.7, 164.4] | -0.02 (7.5) | 0.9821 | 0.9821 |
| worst10 | halfcheetah | 2,344.6 (n=5) | 3,105.6 (n=5) | -761.0 | [-2,396.0, 874.0] | -1.08 (7.8) | 0.3133 | 0.6266 |
| worst10 | walker2d | 3,633.8 (n=5) | 865.0 (n=5) | +2,768.8 | [956.2, 4,581.3] | 3.52 (8.0) | 0.0078 | 0.0783 |
| termination_rate | hopper | 63.2% (n=5) | 84.2% (n=5) | -21.0% | [-49.0%, 7.0%] | -1.98 (4.6) | 0.1099 | 0.3297 |
| termination_rate | halfcheetah | 0.0% (n=5) | 0.0% (n=5) | +0.0% | — | — | — | — |
| termination_rate | walker2d | 9.4% (n=5) | 49.3% (n=5) | -39.8% | [-67.0%, -12.6%] | -3.83 (4.7) | 0.0136 | 0.0950 |
| episode_length | hopper | 637.7 (n=5) | 387.1 (n=5) | +250.7 | [123.6, 377.7] | 4.98 (5.3) | 0.0035 | 0.0386 |
| episode_length | halfcheetah | 1,000.0 (n=5) | 1,000.0 (n=5) | +0.0 | — | — | — | — |
| episode_length | walker2d | 949.7 (n=5) | 667.2 (n=5) | +282.5 | [81.8, 483.2] | 3.77 (4.4) | 0.0164 | 0.0965 |

Holm over all 19 (task × contrast) pairs with a test in this table (3 tasks × 7 metrics); 9 rejected at 0.05 after adjustment.

- No test for Full / Full − original RMA / halfcheetah / termination_rate: zero variance in both arms with equal means.
- No test for Full / Full − original RMA / halfcheetah / episode_length: zero variance in both arms with equal means.

Holm over the three tasks of the primary metric alone: hopper 0.0010; halfcheetah 0.0080; walker2d 0.0022; 3 of 3 rejected at 0.05.

Mean over the three tasks of the per-task mean difference of `full` (hopper 1,022.6, halfcheetah 2,414.7, walker2d 2,886.9): 2,108.1, stratified bootstrap 95% interval [1,475.6, 2,691.7] (10,000 resamples of the seeds inside every task; reported because every task has five seeds).

Per-seed values of `full`.

| task | seed | Full | original RMA |
|---|---|---|---|
| hopper | 0 | 2,387.8 | 1,278.3 |
| hopper | 1 | 2,808.8 | 1,519.4 |
| hopper | 2 | 2,563.8 | 1,413.9 |
| hopper | 3 | 2,121.3 | 1,547.2 |
| hopper | 4 | 2,193.4 | 1,203.4 |
| hopper | mean / IQM over 5 and 5 seeds | 2,415.0 / 2,381.7 | 1,392.4 / 1,403.9 |
| halfcheetah | 0 | 9,105.4 | 8,815.5 |
| halfcheetah | 1 | 9,866.3 | 6,164.9 |
| halfcheetah | 2 | 11,265.7 | 7,313.6 |
| halfcheetah | 3 | 9,803.1 | 6,223.8 |
| halfcheetah | 4 | 8,703.1 | 8,152.1 |
| halfcheetah | mean / IQM over 5 and 5 seeds | 9,748.7 / 9,591.6 | 7,334.0 / 7,229.8 |
| walker2d | 0 | 5,362.7 | 4,762.4 |
| walker2d | 1 | 5,791.9 | 2,945.7 |
| walker2d | 2 | 5,788.3 | 2,769.5 |
| walker2d | 3 | 6,429.3 | 2,946.4 |
| walker2d | 4 | 6,626.7 | 2,140.0 |
| walker2d | mean / IQM over 5 and 5 seeds | 5,999.8 / 6,003.1 | 3,112.8 / 2,887.2 |

## 2. Ablations vs Full (training seeds 0–2, Welch)

Full is restricted to the seeds of the ablations. The arms are independent trainings, so the test is Welch's; pairing them by seed number is descriptive only.

| arm | task | full, mean over seeds |
|---|---|---|
| sr_full_nodyn | hopper | 2,638.9 (n=3: 2,702.0 / 2,767.7 / 2,446.8) |
| sr_full_nodyn | halfcheetah | 10,307.1 (n=3: 9,282.0 / 10,545.8 / 11,093.6) |
| sr_full_nodyn | walker2d | 5,336.6 (n=3: 6,179.1 / 5,719.8 / 4,110.8) |
| sr_full_noprobe | hopper | 2,415.5 (n=3: 2,071.0 / 2,790.2 / 2,385.2) |
| sr_full_noprobe | halfcheetah | 9,557.6 (n=3: 8,390.6 / 10,513.0 / 9,769.1) |
| sr_full_noprobe | walker2d | 4,769.1 (n=3: 3,933.3 / 4,847.5 / 5,526.5) |
| Full (seeds 0–2) | hopper | 2,586.8 (n=3: 2,387.8 / 2,808.8 / 2,563.8) |
| Full (seeds 0–2) | halfcheetah | 10,079.1 (n=3: 9,105.4 / 9,866.3 / 11,265.7) |
| Full (seeds 0–2) | walker2d | 5,647.6 (n=3: 5,362.7 / 5,791.9 / 5,788.3) |

| arm | contrast | task | left mean (n) | right mean (n) | difference | 95% t interval | t (df) | p | p Holm | per-seed |
|---|---|---|---|---|---|---|---|---|---|---|
| nodyn | nodyn − Full | hopper | 2,638.9 (n=3) | 2,586.8 (n=3) | +52.0 | [-390.6, 494.7] | 0.33 (3.8) | 0.7568 | 1.0000 | nodyn 2,702.0 / 2,767.7 / 2,446.8 · Full 2,387.8 / 2,808.8 / 2,563.8 |
| nodyn | nodyn − Full | halfcheetah | 10,307.1 (n=3) | 10,079.1 (n=3) | +228.0 | [-2,099.3, 2,555.4] | 0.27 (3.9) | 0.7973 | 1.0000 | nodyn 9,282.0 / 10,545.8 / 11,093.6 · Full 9,105.4 / 9,866.3 / 11,265.7 |
| nodyn | nodyn − Full | walker2d | 5,336.6 (n=3) | 5,647.6 (n=3) | -311.1 | [-2,844.5, 2,222.4] | -0.48 (2.2) | 0.6724 | 1.0000 | nodyn 6,179.1 / 5,719.8 / 4,110.8 · Full 5,362.7 / 5,791.9 / 5,788.3 |
| noprobe | noprobe − Full | hopper | 2,415.5 (n=3) | 2,586.8 (n=3) | -171.3 | [-909.3, 566.6] | -0.71 (3.2) | 0.5255 | 1.0000 | noprobe 2,071.0 / 2,790.2 / 2,385.2 · Full 2,387.8 / 2,808.8 / 2,563.8 |
| noprobe | noprobe − Full | halfcheetah | 9,557.6 (n=3) | 10,079.1 (n=3) | -521.6 | [-2,984.6, 1,941.5] | -0.59 (4.0) | 0.5881 | 1.0000 | noprobe 8,390.6 / 10,513.0 / 9,769.1 · Full 9,105.4 / 9,866.3 / 11,265.7 |
| noprobe | noprobe − Full | walker2d | 4,769.1 (n=3) | 5,647.6 (n=3) | -878.5 | [-2,670.7, 913.6] | -1.82 (2.4) | 0.1901 | 1.0000 | noprobe 3,933.3 / 4,847.5 / 5,526.5 · Full 5,362.7 / 5,791.9 / 5,788.3 |

Holm over all 6 (task × contrast) pairs with a test in this table (3 tasks × 2 contrasts); 0 rejected at 0.05 after adjustment.

Other metrics of the same contrasts (ablation − Full: difference [95% t interval]).

| arm | contrast | task | ood | in_range | nominal | worst10 | termination_rate |
|---|---|---|---|---|---|---|---|
| nodyn | nodyn − Full | hopper | +72.6 [-407.6, 552.8] | -132.7 [-276.5, 11.1] | -215.7 [-470.0, 38.6] | +115.5 [-304.1, 535.1] | -15.2% [-64.3%, 33.9%] |
| nodyn | nodyn − Full | halfcheetah | +231.7 [-2,091.2, 2,554.5] | -48.2 [-2,870.1, 2,773.8] | +20.2 [-2,786.5, 2,826.9] | +348.5 [-1,877.1, 2,574.0] | +0.0% (no test) |
| nodyn | nodyn − Full | walker2d | -306.1 [-2,859.4, 2,247.3] | -625.7 [-1,956.8, 705.3] | -629.6 [-2,027.5, 768.3] | +728.8 [-6,008.7, 7,466.2] | -4.3% [-34.6%, 26.1%] |
| noprobe | noprobe − Full | hopper | -192.6 [-1,020.8, 635.6] | +20.1 [-125.2, 165.4] | -67.4 [-302.9, 168.2] | +77.6 [-283.9, 439.1] | +2.8% [-48.8%, 54.4%] |
| noprobe | noprobe − Full | halfcheetah | -522.4 [-2,994.8, 1,950.0] | -457.2 [-3,627.1, 2,712.7] | -448.3 [-3,630.9, 2,734.4] | +877.3 [-2,162.2, 3,916.8] | +0.0% (no test) |
| noprobe | noprobe − Full | walker2d | -884.0 [-2,667.9, 900.0] | -537.1 [-2,849.7, 1,775.6] | -580.5 [-2,871.0, 1,710.0] | -1,932.9 [-3,619.3, -246.5] | +6.6% [-8.2%, 21.3%] |

## 3. RMA+ (only where at least two seeds exist on this machine)

### 3a. RMA+ (beta = 1) vs Full and vs original RMA — Welch

Full and original RMA are restricted to the seeds RMA+ has on the task.

| arm | task | full, mean over seeds |
|---|---|---|
| RMA+ beta1 | hopper | 2,102.2 (n=1: 2,102.2) |
| RMA+ betamin | hopper | 2,163.0 (n=1: 2,163.0) |
| Full, same seeds | hopper | 2,808.8 (n=1: 2,808.8) |
| original RMA, same seeds | hopper | 1,519.4 (n=1: 1,519.4) |
| RMA+ beta1 | halfcheetah | 9,862.9 (n=3: 9,798.2 / 10,000.0 / 9,790.6) |
| RMA+ betamin | halfcheetah | 9,964.5 (n=3: 9,800.1 / 10,128.5 / 9,965.0) |
| Full, same seeds | halfcheetah | 10,079.1 (n=3: 9,105.4 / 9,866.3 / 11,265.7) |
| original RMA, same seeds | halfcheetah | 7,431.3 (n=3: 8,815.5 / 6,164.9 / 7,313.6) |
| RMA+ beta1 | walker2d | — |
| RMA+ betamin | walker2d | — |
| Full, same seeds | walker2d | — |
| original RMA, same seeds | walker2d | — |

| arm | contrast | task | left mean (n) | right mean (n) | difference | 95% t interval | t (df) | p | p Holm | per-seed |
|---|---|---|---|---|---|---|---|---|---|---|
| RMA+ | RMA+ − Full | hopper | 2,102.2 (n=1) | 2,808.8 (n=1) | -706.6 | — | — | — | — | RMA+ 2,102.2 · Full 2,808.8 |
| RMA+ | RMA+ − original RMA | hopper | 2,102.2 (n=1) | 1,519.4 (n=1) | +582.8 | — | — | — | — | RMA+ 2,102.2 · original RMA 1,519.4 |
| RMA+ | RMA+ − Full | halfcheetah | 9,862.9 (n=3) | 10,079.1 (n=3) | -216.2 | [-2,894.7, 2,462.4] | -0.34 (2.0) | 0.7658 | 0.7658 | RMA+ 9,798.2 / 10,000.0 / 9,790.6 · Full 9,105.4 / 9,866.3 / 11,265.7 |
| RMA+ | RMA+ − original RMA | halfcheetah | 9,862.9 (n=3) | 7,431.3 (n=3) | +2,431.6 | [-834.2, 5,697.4] | 3.16 (2.0) | 0.0857 | 0.2570 | RMA+ 9,798.2 / 10,000.0 / 9,790.6 · original RMA 8,815.5 / 6,164.9 / 7,313.6 |
| RMA+ | RMA+ − Full | walker2d | — | — | — | — | — | — | — | — |
| RMA+ | RMA+ − original RMA | walker2d | — | — | — | — | — | — | — | — |

### 3b. RMA+ beta = 1 vs beta = 0.25 on the same checkpoints — paired

| arm | contrast | task | left mean (n) | right mean (n) | difference | 95% t interval | t (df) | p | p Holm | per-seed |
|---|---|---|---|---|---|---|---|---|---|---|
| RMA+ | RMA+ beta1 − betamin | hopper | 2,102.2 (n=1) | 2,163.0 (n=1) | -60.8 | — | — | — | — | Δ -60.8 |
| RMA+ | RMA+ beta1 − betamin | halfcheetah | 9,862.9 (n=3) | 9,964.5 (n=3) | -101.6 | [-323.6, 120.4] | -1.97 (2) | 0.1878 | 0.3756 | Δ -1.9 / -128.5 / -174.4 |
| RMA+ | RMA+ beta1 − betamin | walker2d | — | — | — | — | — | — | — | — |

- No test for RMA+ / RMA+ beta1 − betamin / hopper: needs at least two seeds per side (left 1, right 1).
Holm over all 3 (task × contrast) pairs with a test in this table (the tasks and contrasts with a test); 0 rejected at 0.05 after adjustment.

Other metrics of the same contrasts (difference [95% t interval]).

| arm | contrast | task | ood | in_range | nominal | worst10 | termination_rate |
|---|---|---|---|---|---|---|---|
| RMA+ | RMA+ − Full | hopper | -746.6 (no test) | -346.7 (no test) | -28.2 (no test) | -39.4 (no test) | +34.7% (no test) |
| RMA+ | RMA+ − original RMA | hopper | +546.6 (no test) | +908.6 (no test) | +1,395.4 (no test) | +78.1 (no test) | -8.0% (no test) |
| RMA+ | RMA+ − Full | halfcheetah | -220.4 [-2,894.2, 2,453.4] | +105.9 [-2,881.7, 3,093.5] | +101.1 [-2,829.0, 3,031.2] | +14.2 [-3,606.3, 3,634.7] | +0.0% (no test) |
| RMA+ | RMA+ − original RMA | halfcheetah | +2,413.1 [-872.1, 5,698.3] | +3,836.5 [1,022.2, 6,650.8] | +4,083.7 [338.8, 7,828.6] | -435.9 [-4,056.0, 3,184.3] | +0.0% (no test) |
| RMA+ | RMA+ − Full | walker2d | — | — | — | — | — |
| RMA+ | RMA+ − original RMA | walker2d | — | — | — | — | — |
| RMA+ | RMA+ beta1 − betamin | hopper | -67.5 (no test) | -0.5 (no test) | +356.2 (no test) | +63.7 (no test) | +22.8% (no test) |
| RMA+ | RMA+ beta1 − betamin | halfcheetah | -105.1 [-329.7, 119.5] | +166.4 [-21.0, 353.9] | +172.2 [-134.9, 479.3] | -208.0 [-1,237.7, 821.8] | +0.0% (no test) |
| RMA+ | RMA+ beta1 − betamin | walker2d | — | — | — | — | — |

## Statements to correct

Every verdict below is computed from the data under the conventions above.

- Full − original RMA on hopper (5 vs 5 training seeds, Welch): difference +1,022.6, 95% t interval [676.9, 1,368.3], raw p 0.0003; Holm-adjusted p 0.0063 over the 19 pairs of table 1 (rejected at 0.05) and 0.0010 over the three tasks of the primary metric alone (rejected).
- Full − original RMA on halfcheetah (5 vs 5 training seeds, Welch): difference +2,414.7, 95% t interval [834.6, 3,994.9], raw p 0.0080; Holm-adjusted p 0.0783 over the 19 pairs of table 1 (not rejected at 0.05) and 0.0080 over the three tasks of the primary metric alone (rejected).
- Full − original RMA on walker2d (5 vs 5 training seeds, Welch): difference +2,886.9, 95% t interval [1,677.7, 4,096.2], raw p 0.0011; Holm-adjusted p 0.0184 over the 19 pairs of table 1 (rejected at 0.05) and 0.0022 over the three tasks of the primary metric alone (rejected).
- nodyn − Full (seeds 0–2, Welch): hopper +52.0 [-390.6, 494.7], seeds positive/negative 1/2, p 0.7568; halfcheetah +228.0 [-2,099.3, 2,555.4], seeds positive/negative 2/1, p 0.7973; walker2d -311.1 [-2,844.5, 2,222.4], seeds positive/negative 1/2, p 0.6724. The earlier reading was 'no consistent directional effect of removing the next-step prediction supervision': every Welch interval covers zero, as stated; 0/3 contrasts rejected after Holm. The earlier table paired the two arms by seed number; they are independent trainings, so that pairing is descriptive only and the intervals above are Welch's.
- noprobe − Full (seeds 0–2, Welch): hopper -171.3 [-909.3, 566.6], seeds positive/negative 0/3, p 0.5255; halfcheetah -521.6 [-2,984.6, 1,941.5], seeds positive/negative 1/2, p 0.5881; walker2d -878.5 [-2,670.7, 913.6], seeds positive/negative 0/3, p 0.1901. The earlier reading was 'a consistent loss from removing the mass/friction probe supervision': not every seed of every task is negative; 0/3 contrasts rejected after Holm. The earlier table paired the two arms by seed number; they are independent trainings, so that pairing is descriptive only and the intervals above are Welch's.
- RMA+ beta=1 − beta=0.25 on hopper: needs at least two seeds per side (left 1, right 1) (per-seed difference -60.8); no interval and no p-value are reported.
- RMA+ beta=1 − beta=0.25 on halfcheetah, the same 3 checkpoints (paired t): difference -101.6, per-seed differences -1.9 / -128.5 / -174.4, 95% t interval [-323.6, 120.4], t(2) = -1.97, raw p 0.1878, Holm-adjusted p 0.3756. The interval includes zero, so the earlier statement (the earlier report quoted -102 [-174, -2], 'interval excludes 0', from a three-seed percentile bootstrap) is not supported by the paired t test.
- RMA+ beta=1 − beta=0.25 on walker2d: no archived pair on this machine; the statement cannot be evaluated.
- RMA+ − Full on hopper: difference -706.6 from 1 RMA+ seed(s); no test (needs at least two seeds per side (left 1, right 1)).
- RMA+ − original RMA on hopper: difference +582.8 from 1 RMA+ seed(s); no test (needs at least two seeds per side (left 1, right 1)).
- RMA+ − Full on halfcheetah (Welch, 3 vs 3 seeds): difference -216.2, 95% t interval [-2,894.7, 2,462.4], raw p 0.7658, Holm-adjusted p 0.7658; not rejected after Holm.
- RMA+ − original RMA on halfcheetah (Welch, 3 vs 3 seeds): difference +2,431.6, 95% t interval [-834.2, 5,697.4], raw p 0.0857, Holm-adjusted p 0.2570; not rejected after Holm.
- RMA+ − Full on walker2d: no RMA+ checkpoint on this machine; no test.
- RMA+ − original RMA on walker2d: no RMA+ checkpoint on this machine; no test.
- 12 contrasts of the tables above rest on fewer than five training seeds; they are reported with their per-seed values and a t interval, without any bootstrap or percentile interval.

## Gaps

- archived evaluation absent — sr_rma_plus/hopper: beta1: seeds 0, 2; betamin: seeds 0, 2.
- archived evaluation absent — sr_rma_plus/walker2d: beta1: seeds 0, 1, 2; betamin: seeds 0, 1, 2.
