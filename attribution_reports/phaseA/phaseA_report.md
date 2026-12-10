# Phase A — supplementary evaluations of the frozen checkpoints

Generated 2026-12-07T05:07:22+00:00 by `tools/phase_a_report.py` (commit 1041bcfc, uncommitted changes).

Archived evaluations: /root/mjbexp-sr-rma-fixed-results, /root/mjbexp-sr-rma-ablation-results, /root/rma-plus-h20/results, /root/sr-rma-fast-handoff/original-rma-episodes.

* `full` is the mean over grid cells of the per-cell mean return, one value per training seed; `ood` and `in_range` restrict the cells to those outside/inside the training range, `nominal` is the nominal condition, `worst10` the worst tenth of the cells, `termination_rate` the fraction of terminated episodes.
* Two independently trained arms: Welch test with a 95% t interval (pairing them by seed number is descriptive only). Two evaluations of the same checkpoint: paired t test over the training seeds, with the per-seed differences.
* Below five training seeds no bootstrap or percentile interval is printed; the per-seed values are printed instead.
* Holm's adjustment is applied inside each table over all (task × contrast) pairs; the adjusted p is printed next to the raw p.
* — marks absent data; every absence is listed under Gaps at the end.

## T-deployment — three evaluation rules of the same checkpoints

Full, nodyn and noprobe, per task. `betamin` (beta = 0.25) is the archived primary evaluation; `beta1` (beta = 1) and `gated` (adaptive gate) are supplementary evaluations of the same checkpoints. Cells are seed-averaged full-grid returns.

| arm | task | betamin (archived primary evaluation) | beta1 | gated |
|---|---|---|---|---|
| Full | hopper | 2,415.0 (n=5) | 2,220.8 (n=5) | 2,355.4 (n=5) |
| Full | halfcheetah | 9,748.7 (n=5) | 9,290.4 (n=5) | 9,606.1 (n=5) |
| Full | walker2d | 5,999.8 (n=5) | 5,811.3 (n=5) | 5,901.4 (n=5) |
| nodyn | hopper | 2,638.9 (n=3: 2,702.0 / 2,767.7 / 2,446.8) | 2,320.2 (n=3: 2,703.6 / 2,597.5 / 1,659.4) | — |
| nodyn | halfcheetah | 10,307.1 (n=3: 9,282.0 / 10,545.8 / 11,093.6) | 10,034.6 (n=3: 9,053.1 / 10,274.4 / 10,776.3) | — |
| nodyn | walker2d | 5,336.6 (n=3: 6,179.1 / 5,719.8 / 4,110.8) | 5,330.7 (n=3: 6,367.8 / 5,681.7 / 3,942.7) | — |
| noprobe | hopper | 2,415.5 (n=3: 2,071.0 / 2,790.2 / 2,385.2) | 2,156.6 (n=3: 1,927.5 / 2,489.3 / 2,053.0) | — |
| noprobe | halfcheetah | 9,557.6 (n=3: 8,390.6 / 10,513.0 / 9,769.1) | 9,316.9 (n=3: 8,189.9 / 10,300.3 / 9,460.6) | — |
| noprobe | walker2d | 4,769.1 (n=3: 3,933.3 / 4,847.5 / 5,526.5) | 4,872.9 (n=3: 4,172.8 / 4,829.3 / 5,616.7) | — |

Paired contrasts over the training seeds (difference = left − right).

| arm | contrast | task | left mean (n) | right mean (n) | difference | 95% t interval | t (df) | p | p Holm | per-seed |
|---|---|---|---|---|---|---|---|---|---|---|
| Full | betamin − beta1 | hopper | 2,415.0 (n=5) | 2,220.8 (n=5) | +194.2 | [34.2, 354.3] | 3.37 (4) | 0.0281 | 0.2526 | Δ +413.8 / +178.5 / +82.6 / +174.0 / +122.4 |
| Full | gated − betamin | hopper | 2,355.4 (n=5) | 2,415.0 (n=5) | -59.6 | [-176.0, 56.8] | -1.42 (4) | 0.2282 | 0.9130 | Δ -190.1 / -124.6 / -22.2 / +14.7 / +24.1 |
| Full | betamin − beta1 | halfcheetah | 9,748.7 (n=5) | 9,290.4 (n=5) | +458.3 | [109.7, 806.9] | 3.65 (4) | 0.0218 | 0.2176 | Δ +955.4 / +400.9 / +298.9 / +310.4 / +325.9 |
| Full | gated − betamin | halfcheetah | 9,606.1 (n=5) | 9,748.7 (n=5) | -142.6 | [-330.8, 45.6] | -2.10 (4) | 0.1032 | 0.6192 | Δ -405.5 / -131.4 / -85.6 / -61.1 / -29.5 |
| Full | betamin − beta1 | walker2d | 5,999.8 (n=5) | 5,811.3 (n=5) | +188.4 | [-28.6, 405.5] | 2.41 (4) | 0.0735 | 0.5143 | Δ +210.4 / +318.8 / +195.5 / -105.7 / +323.2 |
| Full | gated − betamin | walker2d | 5,901.4 (n=5) | 5,999.8 (n=5) | -98.4 | [-243.6, 46.8] | -1.88 (4) | 0.1331 | 0.6655 | Δ +29.4 / -237.8 / -195.9 / -2.0 / -85.8 |
| nodyn | betamin − beta1 | hopper | 2,638.9 (n=3) | 2,320.2 (n=3) | +318.7 | [-712.1, 1,349.5] | 1.33 (2) | 0.3148 | 0.9130 | Δ -1.6 / +170.2 / +787.5 |
| nodyn | gated − betamin | hopper | — | — | — | — | — | — | — | — |
| nodyn | betamin − beta1 | halfcheetah | 10,307.1 (n=3) | 10,034.6 (n=3) | +272.5 | [162.6, 382.4] | 10.67 (2) | 0.0087 | 0.1040 | Δ +228.9 / +271.3 / +317.4 |
| nodyn | gated − betamin | halfcheetah | — | — | — | — | — | — | — | — |
| nodyn | betamin − beta1 | walker2d | 5,336.6 (n=3) | 5,330.7 (n=3) | +5.9 | [-442.7, 454.4] | 0.06 (2) | 0.9603 | 0.9603 | Δ -188.7 / +38.1 / +168.1 |
| nodyn | gated − betamin | walker2d | — | — | — | — | — | — | — | — |
| noprobe | betamin − beta1 | hopper | 2,415.5 (n=3) | 2,156.6 (n=3) | +258.9 | [7.6, 510.1] | 4.43 (2) | 0.0473 | 0.3784 | Δ +143.5 / +300.9 / +332.2 |
| noprobe | gated − betamin | hopper | — | — | — | — | — | — | — | — |
| noprobe | betamin − beta1 | halfcheetah | 9,557.6 (n=3) | 9,316.9 (n=3) | +240.6 | [93.9, 387.4] | 7.05 (2) | 0.0195 | 0.2146 | Δ +200.7 / +212.7 / +308.5 |
| noprobe | gated − betamin | halfcheetah | — | — | — | — | — | — | — | — |
| noprobe | betamin − beta1 | walker2d | 4,769.1 (n=3) | 4,872.9 (n=3) | -103.8 | [-425.4, 217.8] | -1.39 (2) | 0.2993 | 0.9130 | Δ -239.5 / +18.3 / -90.2 |
| noprobe | gated − betamin | walker2d | — | — | — | — | — | — | — | — |

Holm over all 12 (task × contrast) pairs with a test in this table (3 arms × 3 tasks × 2 contrasts); 0 rejected at 0.05 after adjustment.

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
| nodyn | gated − betamin | hopper | — | — | — | — | — |
| nodyn | betamin − beta1 | halfcheetah | +277.5 [167.0, 388.0] | -106.0 [-344.1, 132.1] | -52.5 [-230.2, 125.2] | +608.5 [-648.2, 1,865.2] | +0.0% (no test) |
| nodyn | gated − betamin | halfcheetah | — | — | — | — | — |
| nodyn | betamin − beta1 | walker2d | +9.1 [-444.7, 463.0] | -200.0 [-327.1, -72.8] | -215.9 [-266.3, -165.4] | +354.6 [-1,032.4, 1,741.7] | -4.2% [-16.4%, 8.1%] |
| nodyn | gated − betamin | walker2d | — | — | — | — | — |
| noprobe | betamin − beta1 | hopper | +221.1 [-7.8, 450.0] | +598.8 [128.9, 1,068.7] | +512.2 [-1,829.4, 2,853.7] | -6.5 [-62.2, 49.2] | -10.7% [-13.1%, -8.2%] |
| noprobe | gated − betamin | hopper | — | — | — | — | — |
| noprobe | betamin − beta1 | halfcheetah | +243.8 [101.3, 386.4] | -2.3 [-586.8, 582.2] | +57.2 [-688.2, 802.7] | +282.2 [-189.7, 754.0] | +0.0% (no test) |
| noprobe | gated − betamin | halfcheetah | — | — | — | — | — |
| noprobe | betamin − beta1 | walker2d | -102.9 [-430.8, 225.1] | -163.5 [-263.4, -63.5] | -201.7 [-256.6, -146.7] | -235.9 [-828.7, 356.8] | -1.3% [-4.7%, 2.0%] |
| noprobe | gated − betamin | walker2d | — | — | — | — | — |

Per-seed values of `full` under each rule.

| arm | task | seed | betamin (archived primary evaluation) | beta1 | gated |
|---|---|---|---|---|---|
| Full | hopper | 0 | 2,387.8 | 1,974.1 | 2,197.7 |
| Full | hopper | 1 | 2,808.8 | 2,630.3 | 2,684.3 |
| Full | hopper | 2 | 2,563.8 | 2,481.2 | 2,541.6 |
| Full | hopper | 3 | 2,121.3 | 1,947.4 | 2,136.0 |
| Full | hopper | 4 | 2,193.4 | 2,071.0 | 2,217.5 |
| Full | halfcheetah | 0 | 9,105.4 | 8,149.9 | 8,699.9 |
| Full | halfcheetah | 1 | 9,866.3 | 9,465.4 | 9,735.0 |
| Full | halfcheetah | 2 | 11,265.7 | 10,966.7 | 11,180.0 |
| Full | halfcheetah | 3 | 9,803.1 | 9,492.7 | 9,742.0 |
| Full | halfcheetah | 4 | 8,703.1 | 8,377.1 | 8,673.5 |
| Full | walker2d | 0 | 5,362.7 | 5,152.3 | 5,392.1 |
| Full | walker2d | 1 | 5,791.9 | 5,473.1 | 5,554.1 |
| Full | walker2d | 2 | 5,788.3 | 5,592.8 | 5,592.4 |
| Full | walker2d | 3 | 6,429.3 | 6,534.9 | 6,427.3 |
| Full | walker2d | 4 | 6,626.7 | 6,303.5 | 6,540.9 |
| nodyn | hopper | 0 | 2,702.0 | 2,703.6 | — |
| nodyn | hopper | 1 | 2,767.7 | 2,597.5 | — |
| nodyn | hopper | 2 | 2,446.8 | 1,659.4 | — |
| nodyn | halfcheetah | 0 | 9,282.0 | 9,053.1 | — |
| nodyn | halfcheetah | 1 | 10,545.8 | 10,274.4 | — |
| nodyn | halfcheetah | 2 | 11,093.6 | 10,776.3 | — |
| nodyn | walker2d | 0 | 6,179.1 | 6,367.8 | — |
| nodyn | walker2d | 1 | 5,719.8 | 5,681.7 | — |
| nodyn | walker2d | 2 | 4,110.8 | 3,942.7 | — |
| noprobe | hopper | 0 | 2,071.0 | 1,927.5 | — |
| noprobe | hopper | 1 | 2,790.2 | 2,489.3 | — |
| noprobe | hopper | 2 | 2,385.2 | 2,053.0 | — |
| noprobe | halfcheetah | 0 | 8,390.6 | 8,189.9 | — |
| noprobe | halfcheetah | 1 | 10,513.0 | 10,300.3 | — |
| noprobe | halfcheetah | 2 | 9,769.1 | 9,460.6 | — |
| noprobe | walker2d | 0 | 3,933.3 | 4,172.8 | — |
| noprobe | walker2d | 1 | 4,847.5 | 4,829.3 | — |
| noprobe | walker2d | 2 | 5,526.5 | 5,616.7 | — |

## T-interventions — representation interventions

Full, nodyn, noprobe and RMA+, per task. `normal` is the archived evaluation that matches each receipt's `base_mode` (the arm's own evaluation rule). Each intervention replaces the history representation z by a constant: `zfreeze` the mean z of the nominal condition, `zzero` zeros, `zcell` the cell's own mean z, `zshuffle` the mean z of the grid cell farthest in context space. Cells are seed-averaged full-grid returns; the last column is the mean over seeds of the between-cell variance of z measured in the first pass.

| arm | task | normal | zfreeze | zzero | zcell | zshuffle | z between-cell variance |
|---|---|---|---|---|---|---|---|
| Full [rule: betamin] | hopper | 2,415.0 (n=5) | 1,985.8 (n=5) | 59.3 (n=5) | 2,304.9 (n=5) | 1,366.3 (n=5) | 0.0113 (n=5) |
| Full [rule: betamin] | halfcheetah | 9,748.7 (n=5) | 9,519.4 (n=5) | -405.0 (n=5) | 9,810.1 (n=5) | 9,212.6 (n=5) | 0.00926 (n=5) |
| Full [rule: betamin] | walker2d | 5,999.8 (n=5) | 5,196.4 (n=5) | -10.4 (n=5) | 5,382.1 (n=5) | 5,225.0 (n=5) | 0.0195 (n=5) |
| nodyn [rule: betamin] | hopper | 2,638.9 (n=3: 2,702.0 / 2,767.7 / 2,446.8) | 2,403.1 (n=3: 2,464.5 / 2,622.3 / 2,122.6) | 1,413.0 (n=3: 2,611.0 / 1,032.4 / 595.6) | 2,680.6 (n=3: 2,737.6 / 2,724.9 / 2,579.4) | 2,151.9 (n=3: 2,379.0 / 2,130.1 / 1,946.5) | 0.00867 (n=3) |
| nodyn [rule: betamin] | halfcheetah | 10,307.1 (n=3: 9,282.0 / 10,545.8 / 11,093.6) | 10,054.2 (n=3: 9,221.7 / 10,090.2 / 10,850.6) | 238.4 (n=3: 243.1 / -7.3 / 479.3) | 10,333.2 (n=3: 9,251.0 / 10,628.6 / 11,119.9) | 9,619.8 (n=3: 8,973.6 / 9,629.5 / 10,256.5) | 0.0103 (n=3) |
| nodyn [rule: betamin] | walker2d | 5,336.6 (n=3: 6,179.1 / 5,719.8 / 4,110.8) | 5,298.6 (n=3: 6,173.2 / 5,644.1 / 4,078.4) | 66.4 (n=3: 137.4 / 35.8 / 26.0) | 5,317.3 (n=3: 6,199.9 / 5,682.7 / 4,069.3) | 5,279.4 (n=3: 6,173.7 / 5,685.0 / 3,979.6) | 0.00454 (n=3) |
| noprobe [rule: betamin] | hopper | 2,415.5 (n=3: 2,071.0 / 2,790.2 / 2,385.2) | 2,225.2 (n=3: 1,887.3 / 2,710.5 / 2,077.9) | 97.8 (n=3: 3.8 / 2.5 / 287.2) | 2,307.2 (n=3: 1,915.5 / 2,720.7 / 2,285.4) | 2,261.8 (n=3: 1,962.7 / 2,622.9 / 2,199.9) | 0.000181 (n=3) |
| noprobe [rule: betamin] | halfcheetah | 9,557.6 (n=3: 8,390.6 / 10,513.0 / 9,769.1) | 9,212.0 (n=3: 7,675.7 / 10,433.5 / 9,526.8) | -256.2 (n=3: -211.1 / -43.5 / -513.9) | 9,416.8 (n=3: 7,695.3 / 10,590.3 / 9,964.8) | 9,205.7 (n=3: 7,470.5 / 10,462.4 / 9,684.2) | 0.000354 (n=3) |
| noprobe [rule: betamin] | walker2d | 4,769.1 (n=3: 3,933.3 / 4,847.5 / 5,526.5) | 4,493.7 (n=3: 3,755.3 / 4,393.0 / 5,332.9) | -8.1 (n=3: -15.1 / -5.3 / -3.8) | 4,577.3 (n=3: 3,934.2 / 4,490.6 / 5,306.9) | 4,644.7 (n=3: 3,782.8 / 4,826.1 / 5,325.3) | 0.000345 (n=3) |
| RMA+ [rule: beta1] | hopper | 2,102.2 (n=1: 2,102.2) | 2,095.2 (n=1: 2,095.2) | 302.1 (n=1: 302.1) | 2,096.3 (n=1: 2,096.3) | 2,099.1 (n=1: 2,099.1) | 1.26e-11 (n=1) |
| RMA+ [rule: beta1] | halfcheetah | 9,862.9 (n=3: 9,798.2 / 10,000.0 / 9,790.6) | 9,867.6 (n=3: 9,802.1 / 9,949.6 / 9,851.1) | 1,714.3 (n=3: 3,487.6 / 2,023.0 / -367.7) | 9,851.4 (n=3: 9,787.5 / 9,923.3 / 9,843.3) | 9,865.4 (n=3: 9,810.0 / 9,966.2 / 9,820.2) | 2.36e-15 (n=3) |

Paired contrasts of each intervention against the normal evaluation of the same checkpoints (difference = intervention − normal).

| arm | contrast | task | left mean (n) | right mean (n) | difference | 95% t interval | t (df) | p | p Holm | per-seed |
|---|---|---|---|---|---|---|---|---|---|---|
| Full | zfreeze − normal | hopper | 1,985.8 (n=5) | 2,415.0 (n=5) | -429.3 | [-614.8, -243.7] | -6.42 (4) | 0.0030 | 0.1028 | Δ -239.1 / -617.3 / -329.2 / -516.4 / -444.2 |
| Full | zzero − normal | hopper | 59.3 (n=5) | 2,415.0 (n=5) | -2,355.7 | [-2,682.6, -2,028.8] | -20.01 (4) | <0.0001 | 0.0014 | Δ -2,384.8 / -2,661.2 / -2,554.4 / -2,116.7 / -2,061.7 |
| Full | zcell − normal | hopper | 2,304.9 (n=5) | 2,415.0 (n=5) | -110.2 | [-418.9, 198.5] | -0.99 (4) | 0.3778 | 1.0000 | Δ -116.8 / +6.5 / +53.8 / -538.0 / +43.6 |
| Full | zshuffle − normal | hopper | 1,366.3 (n=5) | 2,415.0 (n=5) | -1,048.7 | [-1,445.4, -652.0] | -7.34 (4) | 0.0018 | 0.0674 | Δ -700.4 / -1,248.8 / -1,497.5 / -912.2 / -884.5 |
| Full | zfreeze − normal | halfcheetah | 9,519.4 (n=5) | 9,748.7 (n=5) | -229.3 | [-540.2, 81.6] | -2.05 (4) | 0.1100 | 1.0000 | Δ -0.5 / -277.1 / -615.1 / -12.0 / -241.7 |
| Full | zzero − normal | halfcheetah | -405.0 (n=5) | 9,748.7 (n=5) | -10,153.7 | [-11,217.9, -9,089.6] | -26.49 (4) | <0.0001 | 0.0005 | Δ -9,974.5 / -9,946.4 / -11,453.5 / -10,312.1 / -9,082.1 |
| Full | zcell − normal | halfcheetah | 9,810.1 (n=5) | 9,748.7 (n=5) | +61.4 | [-236.5, 359.2] | 0.57 (4) | 0.5978 | 1.0000 | Δ +457.9 / -125.9 / +72.4 / +33.4 / -130.9 |
| Full | zshuffle − normal | halfcheetah | 9,212.6 (n=5) | 9,748.7 (n=5) | -536.1 | [-1,004.5, -67.7] | -3.18 (4) | 0.0336 | 0.8308 | Δ -730.7 / -353.7 / -1,071.6 / -437.7 / -87.1 |
| Full | zfreeze − normal | walker2d | 5,196.4 (n=5) | 5,999.8 (n=5) | -803.4 | [-1,205.2, -401.6] | -5.55 (4) | 0.0052 | 0.1649 | Δ -432.6 / -939.8 / -1,125.8 / -481.0 / -1,037.8 |
| Full | zzero − normal | walker2d | -10.4 (n=5) | 5,999.8 (n=5) | -6,010.2 | [-6,654.8, -5,365.6] | -25.89 (4) | <0.0001 | 0.0005 | Δ -5,368.2 / -5,802.3 / -5,802.8 / -6,436.9 / -6,640.7 |
| Full | zcell − normal | walker2d | 5,382.1 (n=5) | 5,999.8 (n=5) | -617.7 | [-850.9, -384.4] | -7.35 (4) | 0.0018 | 0.0674 | Δ -448.9 / -641.7 / -927.9 / -502.2 / -567.6 |
| Full | zshuffle − normal | walker2d | 5,225.0 (n=5) | 5,999.8 (n=5) | -774.8 | [-1,202.2, -347.3] | -5.03 (4) | 0.0073 | 0.2270 | Δ -519.6 / -660.7 / -870.9 / -493.3 / -1,329.3 |
| nodyn | zfreeze − normal | hopper | 2,403.1 (n=3) | 2,638.9 (n=3) | -235.7 | [-457.8, -13.7] | -4.57 (2) | 0.0447 | 1.0000 | Δ -237.6 / -145.5 / -324.2 |
| nodyn | zzero − normal | hopper | 1,413.0 (n=3) | 2,638.9 (n=3) | -1,225.9 | [-3,671.5, 1,219.7] | -2.16 (2) | 0.1637 | 1.0000 | Δ -91.1 / -1,735.3 / -1,851.3 |
| nodyn | zcell − normal | hopper | 2,680.6 (n=3) | 2,638.9 (n=3) | +41.7 | [-176.5, 260.0] | 0.82 (2) | 0.4971 | 1.0000 | Δ +35.5 / -42.9 / +132.5 |
| nodyn | zshuffle − normal | hopper | 2,151.9 (n=3) | 2,638.9 (n=3) | -487.0 | [-878.8, -95.2] | -5.35 (2) | 0.0332 | 0.8308 | Δ -323.0 / -637.6 / -500.3 |
| nodyn | zfreeze − normal | halfcheetah | 10,054.2 (n=3) | 10,307.1 (n=3) | -253.0 | [-744.4, 238.5] | -2.21 (2) | 0.1572 | 1.0000 | Δ -60.3 / -455.6 / -243.0 |
| nodyn | zzero − normal | halfcheetah | 238.4 (n=3) | 10,307.1 (n=3) | -10,068.8 | [-12,285.6, -7,851.9] | -19.54 (2) | 0.0026 | 0.0913 | Δ -9,038.9 / -10,553.0 / -10,614.3 |
| nodyn | zcell − normal | halfcheetah | 10,333.2 (n=3) | 10,307.1 (n=3) | +26.0 | [-115.4, 167.5] | 0.79 (2) | 0.5113 | 1.0000 | Δ -31.0 / +82.9 / +26.3 |
| nodyn | zshuffle − normal | halfcheetah | 9,619.8 (n=3) | 10,307.1 (n=3) | -687.3 | [-1,508.2, 133.7] | -3.60 (2) | 0.0692 | 1.0000 | Δ -308.4 / -916.3 / -837.2 |
| nodyn | zfreeze − normal | walker2d | 5,298.6 (n=3) | 5,336.6 (n=3) | -38.0 | [-125.4, 49.4] | -1.87 (2) | 0.2021 | 1.0000 | Δ -6.0 / -75.7 / -32.4 |
| nodyn | zzero − normal | walker2d | 66.4 (n=3) | 5,336.6 (n=3) | -5,270.2 | [-7,858.6, -2,681.7] | -8.76 (2) | 0.0128 | 0.3579 | Δ -6,041.7 / -5,684.0 / -4,084.8 |
| nodyn | zcell − normal | walker2d | 5,317.3 (n=3) | 5,336.6 (n=3) | -19.3 | [-105.5, 67.0] | -0.96 (2) | 0.4379 | 1.0000 | Δ +20.8 / -37.1 / -41.5 |
| nodyn | zshuffle − normal | walker2d | 5,279.4 (n=3) | 5,336.6 (n=3) | -57.1 | [-220.5, 106.3] | -1.50 (2) | 0.2714 | 1.0000 | Δ -5.5 / -34.7 / -131.2 |
| noprobe | zfreeze − normal | hopper | 2,225.2 (n=3) | 2,415.5 (n=3) | -190.2 | [-473.2, 92.7] | -2.89 (2) | 0.1016 | 1.0000 | Δ -183.7 / -79.7 / -307.2 |
| noprobe | zzero − normal | hopper | 97.8 (n=3) | 2,415.5 (n=3) | -2,317.6 | [-3,329.7, -1,305.6] | -9.85 (2) | 0.0101 | 0.2942 | Δ -2,067.2 / -2,787.7 / -2,098.0 |
| noprobe | zcell − normal | hopper | 2,307.2 (n=3) | 2,415.5 (n=3) | -108.3 | [-216.6, 0.0] | -4.30 (2) | 0.0500 | 1.0000 | Δ -155.5 / -69.6 / -99.8 |
| noprobe | zshuffle − normal | hopper | 2,261.8 (n=3) | 2,415.5 (n=3) | -153.6 | [-253.6, -53.7] | -6.61 (2) | 0.0221 | 0.5747 | Δ -108.3 / -167.3 / -185.3 |
| noprobe | zfreeze − normal | halfcheetah | 9,212.0 (n=3) | 9,557.6 (n=3) | -345.6 | [-1,165.4, 474.2] | -1.81 (2) | 0.2114 | 1.0000 | Δ -714.9 / -79.5 / -242.3 |
| noprobe | zzero − normal | halfcheetah | -256.2 (n=3) | 9,557.6 (n=3) | -9,813.7 | [-12,443.3, -7,184.2] | -16.06 (2) | 0.0039 | 0.1272 | Δ -8,601.7 / -10,556.6 / -10,283.0 |
| noprobe | zcell − normal | halfcheetah | 9,416.8 (n=3) | 9,557.6 (n=3) | -140.8 | [-1,342.8, 1,061.2] | -0.50 (2) | 0.6643 | 1.0000 | Δ -695.3 / +77.2 / +195.7 |
| noprobe | zshuffle − normal | halfcheetah | 9,205.7 (n=3) | 9,557.6 (n=3) | -351.9 | [-1,575.1, 871.4] | -1.24 (2) | 0.3414 | 1.0000 | Δ -920.1 / -50.6 / -84.9 |
| noprobe | zfreeze − normal | walker2d | 4,493.7 (n=3) | 4,769.1 (n=3) | -275.4 | [-661.4, 110.7] | -3.07 (2) | 0.0918 | 1.0000 | Δ -178.0 / -454.6 / -193.5 |
| noprobe | zzero − normal | walker2d | -8.1 (n=3) | 4,769.1 (n=3) | -4,777.2 | [-6,748.8, -2,805.5] | -10.43 (2) | 0.0091 | 0.2723 | Δ -3,948.3 / -4,852.9 / -5,530.3 |
| noprobe | zcell − normal | walker2d | 4,577.3 (n=3) | 4,769.1 (n=3) | -191.8 | [-640.3, 256.6] | -1.84 (2) | 0.2070 | 1.0000 | Δ +0.9 / -356.9 / -219.5 |
| noprobe | zshuffle − normal | walker2d | 4,644.7 (n=3) | 4,769.1 (n=3) | -124.4 | [-354.6, 105.9] | -2.32 (2) | 0.1457 | 1.0000 | Δ -150.5 / -21.4 / -201.2 |
| RMA+ | zfreeze − normal | hopper | 2,095.2 (n=1) | 2,102.2 (n=1) | -7.0 | — | — | — | — | Δ -7.0 |
| RMA+ | zzero − normal | hopper | 302.1 (n=1) | 2,102.2 (n=1) | -1,800.1 | — | — | — | — | Δ -1,800.1 |
| RMA+ | zcell − normal | hopper | 2,096.3 (n=1) | 2,102.2 (n=1) | -5.9 | — | — | — | — | Δ -5.9 |
| RMA+ | zshuffle − normal | hopper | 2,099.1 (n=1) | 2,102.2 (n=1) | -3.0 | — | — | — | — | Δ -3.0 |
| RMA+ | zfreeze − normal | halfcheetah | 9,867.6 (n=3) | 9,862.9 (n=3) | +4.7 | [-133.1, 142.4] | 0.15 (2) | 0.8977 | 1.0000 | Δ +3.9 / -50.4 / +60.5 |
| RMA+ | zzero − normal | halfcheetah | 1,714.3 (n=3) | 9,862.9 (n=3) | -8,148.6 | [-12,941.9, -3,355.4] | -7.31 (2) | 0.0182 | 0.4909 | Δ -6,310.6 / -7,977.0 / -10,158.3 |
| RMA+ | zcell − normal | halfcheetah | 9,851.4 (n=3) | 9,862.9 (n=3) | -11.6 | [-172.3, 149.2] | -0.31 (2) | 0.7861 | 1.0000 | Δ -10.7 / -76.7 / +52.7 |
| RMA+ | zshuffle − normal | halfcheetah | 9,865.4 (n=3) | 9,862.9 (n=3) | +2.5 | [-78.7, 83.7] | 0.13 (2) | 0.9070 | 1.0000 | Δ +11.7 / -33.8 / +29.6 |

- No test for RMA+ / zfreeze − normal / hopper: needs at least two seeds per side (left 1, right 1).
- No test for RMA+ / zzero − normal / hopper: needs at least two seeds per side (left 1, right 1).
- No test for RMA+ / zcell − normal / hopper: needs at least two seeds per side (left 1, right 1).
- No test for RMA+ / zshuffle − normal / hopper: needs at least two seeds per side (left 1, right 1).
Holm over all 40 (task × contrast) pairs with a test in this table (every arm × task × intervention with a test); 3 rejected at 0.05 after adjustment.

Other metrics of the same contrasts (difference [95% t interval]).

| arm | contrast | task | ood | in_range | nominal | worst10 | termination_rate |
|---|---|---|---|---|---|---|---|
| Full | zfreeze − normal | hopper | -392.9 [-624.5, -161.3] | -756.5 [-1,448.3, -64.7] | -617.0 [-1,868.3, 634.2] | +64.6 [-126.2, 255.3] | +2.8% [-15.2%, 20.8%] |
| Full | zzero − normal | hopper | -2,205.9 [-2,569.8, -1,841.9] | -3,704.5 [-4,036.1, -3,372.9] | -3,923.6 [-4,142.0, -3,705.3] | -341.4 [-480.1, -202.7] | +36.8% [8.4%, 65.2%] |
| Full | zcell − normal | hopper | -70.9 [-322.9, 181.1] | -463.5 [-1,318.0, 390.9] | -617.0 [-1,868.3, 634.2] | +44.8 [-8.0, 97.6] | +1.7% [-2.0%, 5.5%] |
| Full | zshuffle − normal | hopper | -971.1 [-1,485.5, -456.8] | -1,746.6 [-2,538.4, -954.8] | -1,736.0 [-3,216.4, -255.6] | -38.6 [-123.0, 45.8] | +17.4% [-11.4%, 46.3%] |
| Full | zfreeze − normal | halfcheetah | -232.0 [-545.9, 81.8] | -19.7 [-186.9, 147.6] | +47.6 [-89.1, 184.2] | -304.2 [-918.1, 309.8] | +0.0% (no test) |
| Full | zzero − normal | halfcheetah | -10,088.8 [-11,156.8, -9,020.7] | -15,090.3 [-16,211.4, -13,969.1] | -15,072.1 [-16,186.3, -13,958.0] | -2,884.5 [-4,296.0, -1,473.0] | +0.0% (no test) |
| Full | zcell − normal | halfcheetah | +62.5 [-239.2, 364.1] | -20.1 [-65.9, 25.7] | +47.6 [-89.1, 184.2] | -108.5 [-590.8, 373.7] | +0.0% (no test) |
| Full | zshuffle − normal | halfcheetah | -534.4 [-998.9, -69.9] | -669.1 [-1,591.6, 253.4] | -120.8 [-597.0, 355.4] | -375.6 [-1,203.6, 452.4] | +0.0% (no test) |
| Full | zfreeze − normal | walker2d | -808.3 [-1,213.7, -403.0] | -492.5 [-720.4, -264.6] | -491.7 [-725.1, -258.2] | -1,464.5 [-2,679.7, -249.4] | +15.5% [-0.0%, 31.1%] |
| Full | zzero − normal | walker2d | -5,995.8 [-6,644.2, -5,347.3] | -6,919.4 [-7,347.0, -6,491.7] | -6,918.1 [-7,344.9, -6,491.4] | -3,656.9 [-5,162.5, -2,151.3] | +90.6% [82.2%, 99.0%] |
| Full | zcell − normal | walker2d | -618.1 [-849.1, -387.2] | -586.6 [-999.3, -174.0] | -491.7 [-725.1, -258.2] | -1,011.9 [-2,184.8, 160.9] | +10.3% [-0.3%, 20.9%] |
| Full | zshuffle − normal | walker2d | -776.5 [-1,211.4, -341.7] | -662.7 [-1,176.6, -148.8] | -706.2 [-1,242.1, -170.2] | -1,492.0 [-3,164.9, 181.0] | +11.8% [-1.6%, 25.1%] |
| nodyn | zfreeze − normal | hopper | -247.0 [-454.2, -39.7] | -134.7 [-495.1, 225.7] | -7.4 [-61.2, 46.4] | -22.4 [-47.3, 2.5] | +8.8% [1.0%, 16.7%] |
| nodyn | zzero − normal | hopper | -1,159.7 [-3,482.3, 1,162.9] | -1,821.2 [-5,435.3, 1,792.9] | -1,870.0 [-5,568.4, 1,828.4] | -31.3 [-300.8, 238.1] | +39.1% [-46.6%, 124.9%] |
| nodyn | zcell − normal | hopper | +46.6 [-198.4, 291.6] | -2.2 [-26.7, 22.3] | -7.4 [-61.2, 46.4] | +5.8 [-20.9, 32.5] | -1.5% [-15.5%, 12.6%] |
| nodyn | zshuffle − normal | hopper | -467.8 [-867.3, -68.3] | -659.5 [-1,308.6, -10.4] | -353.7 [-1,892.6, 1,185.3] | -34.1 [-61.2, -7.0] | +19.1% [3.2%, 35.1%] |
| nodyn | zfreeze − normal | halfcheetah | -256.9 [-758.3, 244.5] | +45.6 [-258.6, 349.8] | +25.3 [-56.1, 106.6] | -126.6 [-1,785.8, 1,532.7] | +0.0% (no test) |
| nodyn | zzero − normal | halfcheetah | -10,012.8 [-12,227.4, -7,798.1] | -14,323.8 [-16,865.8, -11,781.9] | -14,350.8 [-17,108.3, -11,593.3] | -3,413.8 [-5,939.2, -888.4] | +0.0% (no test) |
| nodyn | zcell − normal | halfcheetah | +25.5 [-114.2, 165.1] | +69.5 [-238.3, 377.3] | +25.3 [-56.1, 106.6] | -153.0 [-245.5, -60.5] | +0.0% (no test) |
| nodyn | zshuffle − normal | halfcheetah | -692.8 [-1,519.7, 134.2] | -271.3 [-749.3, 206.6] | -148.0 [-758.8, 462.8] | -853.4 [-3,300.3, 1,593.6] | +0.0% (no test) |
| nodyn | zfreeze − normal | walker2d | -38.2 [-127.0, 50.5] | -26.3 [-53.4, 0.9] | -12.7 [-81.0, 55.6] | -234.2 [-1,122.5, 654.1] | +0.7% [-1.1%, 2.6%] |
| nodyn | zzero − normal | walker2d | -5,257.5 [-7,863.5, -2,651.5] | -6,068.6 [-7,595.5, -4,541.7] | -6,055.8 [-7,628.8, -4,482.7] | -3,642.4 [-10,945.0, 3,660.1] | +90.7% [56.3%, 125.2%] |
| nodyn | zcell − normal | walker2d | -19.2 [-106.6, 68.3] | -25.0 [-54.9, 4.9] | -12.7 [-81.0, 55.6] | -55.7 [-244.7, 133.4] | +0.3% [-1.2%, 1.8%] |
| nodyn | zshuffle − normal | walker2d | -56.9 [-223.4, 109.6] | -73.6 [-322.3, 175.2] | -60.1 [-358.6, 238.4] | -56.0 [-287.1, 175.2] | +1.1% [-3.5%, 5.6%] |
| noprobe | zfreeze − normal | hopper | -183.9 [-419.4, 51.6] | -247.1 [-1,001.6, 507.4] | -356.7 [-1,811.5, 1,098.2] | +58.4 [-338.2, 455.0] | +4.8% [-7.1%, 16.7%] |
| noprobe | zzero − normal | hopper | -2,165.3 [-3,273.3, -1,057.4] | -3,688.4 [-4,159.0, -3,217.8] | -3,682.6 [-4,261.8, -3,103.4] | -400.3 [-669.4, -131.1] | +45.1% [-7.4%, 97.6%] |
| noprobe | zcell − normal | hopper | -94.7 [-186.9, -2.6] | -230.3 [-689.9, 229.4] | -356.7 [-1,811.5, 1,098.2] | -34.2 [-142.2, 73.7] | +2.8% [-4.4%, 9.9%] |
| noprobe | zshuffle − normal | hopper | -124.9 [-279.4, 29.6] | -412.3 [-1,230.3, 405.6] | -601.5 [-3,187.6, 1,984.5] | +23.6 [-336.7, 383.9] | -2.7% [-24.3%, 18.9%] |
| noprobe | zfreeze − normal | halfcheetah | -342.0 [-1,141.2, 457.2] | -617.0 [-3,041.2, 1,807.1] | -633.0 [-3,224.1, 1,958.1] | -191.7 [-196.9, -186.5] | +0.0% (no test) |
| noprobe | zzero − normal | halfcheetah | -9,751.3 [-12,400.4, -7,102.2] | -14,560.1 [-18,507.6, -10,612.5] | -14,537.3 [-18,562.4, -10,512.1] | -4,224.9 [-7,491.9, -957.8] | +0.0% (no test) |
| noprobe | zcell − normal | halfcheetah | -134.8 [-1,322.5, 1,052.9] | -594.6 [-2,933.9, 1,744.7] | -633.0 [-3,224.1, 1,958.1] | +81.0 [-736.6, 898.6] | +0.0% (no test) |
| noprobe | zshuffle − normal | halfcheetah | -344.2 [-1,568.4, 880.0] | -932.0 [-3,081.1, 1,217.1] | -684.8 [-1,957.8, 588.1] | -234.8 [-477.9, 8.2] | +0.0% (no test) |
| noprobe | zfreeze − normal | walker2d | -278.1 [-664.6, 108.5] | -105.3 [-641.7, 431.1] | -106.5 [-670.7, 457.6] | -91.0 [-104.0, -77.9] | +7.4% [3.2%, 11.7%] |
| noprobe | zzero − normal | walker2d | -4,754.7 [-6,717.6, -2,791.9] | -6,188.7 [-8,718.7, -3,658.7] | -6,140.2 [-8,636.1, -3,644.3] | -1,006.8 [-2,578.4, 564.8] | +80.6% [75.9%, 85.2%] |
| noprobe | zcell − normal | walker2d | -193.2 [-647.5, 261.1] | -105.8 [-654.6, 442.9] | -106.5 [-670.7, 457.6] | +100.4 [-1,165.8, 1,366.7] | +3.9% [-10.8%, 18.5%] |
| noprobe | zshuffle − normal | walker2d | -123.4 [-357.3, 110.6] | -187.7 [-916.7, 541.3] | -180.8 [-830.2, 468.5] | +257.3 [-484.8, 999.3] | +2.5% [-3.0%, 8.1%] |
| RMA+ | zfreeze − normal | hopper | -5.7 (no test) | -18.8 (no test) | +1.6 (no test) | -1.1 (no test) | +0.2% (no test) |
| RMA+ | zzero − normal | hopper | -1,644.8 (no test) | -3,198.1 (no test) | -3,503.8 (no test) | -308.7 (no test) | +27.4% (no test) |
| RMA+ | zcell − normal | hopper | -4.4 (no test) | -19.2 (no test) | +1.6 (no test) | -0.0 (no test) | +0.4% (no test) |
| RMA+ | zshuffle − normal | hopper | -1.7 (no test) | -14.9 (no test) | -0.4 (no test) | -0.5 (no test) | +0.1% (no test) |
| RMA+ | zfreeze − normal | halfcheetah | +4.6 [-134.7, 143.9] | +10.9 [-32.9, 54.6] | +6.6 [-54.6, 67.8] | -89.1 [-619.3, 441.0] | +0.0% (no test) |
| RMA+ | zzero − normal | halfcheetah | -8,089.5 [-12,829.8, -3,349.2] | -12,642.9 [-21,580.1, -3,705.8] | -12,484.1 [-21,779.8, -3,188.4] | -2,046.0 [-4,154.2, 62.1] | +0.0% (no test) |
| RMA+ | zcell − normal | halfcheetah | -11.8 [-174.4, 150.8] | +6.1 [-23.1, 35.2] | +6.6 [-54.6, 67.8] | -64.5 [-514.9, 385.9] | +0.0% (no test) |
| RMA+ | zshuffle − normal | halfcheetah | +2.3 [-79.6, 84.3] | +14.8 [-34.5, 64.1] | +0.7 [-28.9, 30.3] | -27.3 [-312.7, 258.1] | +0.0% (no test) |

Per-seed values of `full`.

| arm | task | seed | normal | zfreeze | zzero | zcell | zshuffle |
|---|---|---|---|---|---|---|---|
| Full | hopper | 0 | 2,387.8 | 2,148.7 | 3.1 | 2,271.0 | 1,687.4 |
| Full | hopper | 1 | 2,808.8 | 2,191.5 | 147.6 | 2,815.3 | 1,560.0 |
| Full | hopper | 2 | 2,563.8 | 2,234.6 | 9.4 | 2,617.6 | 1,066.3 |
| Full | hopper | 3 | 2,121.3 | 1,604.9 | 4.6 | 1,583.3 | 1,209.1 |
| Full | hopper | 4 | 2,193.4 | 1,749.2 | 131.7 | 2,237.0 | 1,308.9 |
| Full | halfcheetah | 0 | 9,105.4 | 9,104.9 | -869.2 | 9,563.3 | 8,374.7 |
| Full | halfcheetah | 1 | 9,866.3 | 9,589.2 | -80.1 | 9,740.4 | 9,512.7 |
| Full | halfcheetah | 2 | 11,265.7 | 10,650.6 | -187.8 | 11,338.1 | 10,194.1 |
| Full | halfcheetah | 3 | 9,803.1 | 9,791.1 | -509.1 | 9,836.5 | 9,365.4 |
| Full | halfcheetah | 4 | 8,703.1 | 8,461.4 | -379.0 | 8,572.2 | 8,616.0 |
| Full | walker2d | 0 | 5,362.7 | 4,930.2 | -5.5 | 4,913.8 | 4,843.1 |
| Full | walker2d | 1 | 5,791.9 | 4,852.0 | -10.4 | 5,150.2 | 5,131.2 |
| Full | walker2d | 2 | 5,788.3 | 4,662.5 | -14.5 | 4,860.4 | 4,917.4 |
| Full | walker2d | 3 | 6,429.3 | 5,948.3 | -7.7 | 5,927.0 | 5,935.9 |
| Full | walker2d | 4 | 6,626.7 | 5,588.9 | -14.0 | 6,059.1 | 5,297.4 |
| nodyn | hopper | 0 | 2,702.0 | 2,464.5 | 2,611.0 | 2,737.6 | 2,379.0 |
| nodyn | hopper | 1 | 2,767.7 | 2,622.3 | 1,032.4 | 2,724.9 | 2,130.1 |
| nodyn | hopper | 2 | 2,446.8 | 2,122.6 | 595.6 | 2,579.4 | 1,946.5 |
| nodyn | halfcheetah | 0 | 9,282.0 | 9,221.7 | 243.1 | 9,251.0 | 8,973.6 |
| nodyn | halfcheetah | 1 | 10,545.8 | 10,090.2 | -7.3 | 10,628.6 | 9,629.5 |
| nodyn | halfcheetah | 2 | 11,093.6 | 10,850.6 | 479.3 | 11,119.9 | 10,256.5 |
| nodyn | walker2d | 0 | 6,179.1 | 6,173.2 | 137.4 | 6,199.9 | 6,173.7 |
| nodyn | walker2d | 1 | 5,719.8 | 5,644.1 | 35.8 | 5,682.7 | 5,685.0 |
| nodyn | walker2d | 2 | 4,110.8 | 4,078.4 | 26.0 | 4,069.3 | 3,979.6 |
| noprobe | hopper | 0 | 2,071.0 | 1,887.3 | 3.8 | 1,915.5 | 1,962.7 |
| noprobe | hopper | 1 | 2,790.2 | 2,710.5 | 2.5 | 2,720.7 | 2,622.9 |
| noprobe | hopper | 2 | 2,385.2 | 2,077.9 | 287.2 | 2,285.4 | 2,199.9 |
| noprobe | halfcheetah | 0 | 8,390.6 | 7,675.7 | -211.1 | 7,695.3 | 7,470.5 |
| noprobe | halfcheetah | 1 | 10,513.0 | 10,433.5 | -43.5 | 10,590.3 | 10,462.4 |
| noprobe | halfcheetah | 2 | 9,769.1 | 9,526.8 | -513.9 | 9,964.8 | 9,684.2 |
| noprobe | walker2d | 0 | 3,933.3 | 3,755.3 | -15.1 | 3,934.2 | 3,782.8 |
| noprobe | walker2d | 1 | 4,847.5 | 4,393.0 | -5.3 | 4,490.6 | 4,826.1 |
| noprobe | walker2d | 2 | 5,526.5 | 5,332.9 | -3.8 | 5,306.9 | 5,325.3 |
| RMA+ | hopper | 1 | 2,102.2 | 2,095.2 | 302.1 | 2,096.3 | 2,099.1 |
| RMA+ | halfcheetah | 0 | 9,798.2 | 9,802.1 | 3,487.6 | 9,787.5 | 9,810.0 |
| RMA+ | halfcheetah | 1 | 10,000.0 | 9,949.6 | 2,023.0 | 9,923.3 | 9,966.2 |
| RMA+ | halfcheetah | 2 | 9,790.6 | 9,851.1 | -367.7 | 9,843.3 | 9,820.2 |

## T-decodability — is the context decodable from z?

Per arm and task, mean over the training seeds: the between-cell share of the variance of z; the out-of-sample R² of a ridge probe from z to the normalized (mass, friction) context, over all held-out cells, the in-range cells and the out-of-range cells; and the R² of the checkpoint's own probe head. Source: `z_decode_manifest.jsonl` (or the per-checkpoint files while the manifest is still being written).

| arm | task | seeds | between-cell variance fraction | ridge R², all cells | ridge R², in-range cells | ridge R², out-of-range cells | probe-head R², mass | probe-head R², friction | note |
|---|---|---|---|---|---|---|---|---|---|
| sr_full | halfcheetah | 0, 1, 2, 3, 4 | 7.27e-05 | 0.593 | — | 0.594 | 0.388 | -1.55 |  |
| sr_full | hopper | 0, 1, 2, 3, 4 | 0.00017 | 0.729 | 0.618 | 0.73 | 0.739 | 0.52 |  |
| sr_full | walker2d | 0, 1, 2, 3, 4 | 8.04e-05 | 0.498 | — | 0.499 | 0.19 | 0.21 |  |
| sr_full_nodyn | halfcheetah | 0, 1, 2 | 7.95e-05 | 0.545 | — | 0.557 | 0.45 | -1.52 |  |
| sr_full_nodyn | hopper | 0, 1, 2 | 0.000125 | 0.692 | 0.735 | 0.694 | 0.655 | 0.555 |  |
| sr_full_nodyn | walker2d | 0, 1, 2 | 5.86e-05 | 0.294 | — | 0.297 | 0.115 | 0.0488 |  |
| sr_full_noprobe | halfcheetah | 0, 1, 2 | 2.28e-05 | 0.293 | — | 0.291 | -0.0103 | -1.53 | probe head untrained (lambda_probe = 0): its R² is not informative |
| sr_full_noprobe | hopper | 0, 1, 2 | 5.27e-05 | 0.389 | 0.199 | 0.396 | -0.189 | -0.234 | probe head untrained (lambda_probe = 0): its R² is not informative |
| sr_full_noprobe | walker2d | 0, 1, 2 | 1.19e-05 | 0.179 | — | 0.18 | -0.0967 | -0.102 | probe head untrained (lambda_probe = 0): its R² is not informative |
| sr_rma_plus | halfcheetah | 0, 1, 2 | 1.28e-12 | 1.36e-05 | — | 1.3e-05 | -0.00282 | -1.58 | probe head untrained (lambda_probe = 0): its R² is not informative |
| sr_rma_plus | hopper | 1 | 2.1e-08 | -3.65e-06 | -2.03e-14 | -3.27e-07 | -0.0613 | -0.0661 | probe head untrained (lambda_probe = 0): its R² is not informative |

## T-external — perturbation families outside the training distribution

Cells: seed-averaged plain mean return at the perturbation level (n seeds in the row label). `*` marks the all-nominal cell of the family.

### ext_gain — uniform action gain (executed action = clip(gain x a)), 7 levels

**hopper**

| arm | gain 0.4 | gain 0.6 | gain 0.8 | gain 1 | gain 1.2 | gain 1.4 | gain 1.6 |
|---|---|---|---|---|---|---|---|
| sr_full (n=5) | 332.2 | 881.1 | 2,271.0 | 3,967.1 * | 3,645.9 | 3,443.4 | 3,275.7 |
| sr_full_nodyn (n=3) | 333.2 | 846.6 | 2,467.9 | 3,653.6 * | 3,641.4 | 3,604.8 | 3,623.5 |
| sr_full_noprobe (n=3) | 325.1 | 748.1 | 2,317.5 | 3,802.0 * | 3,794.7 | 3,784.2 | 3,607.7 |
| sr_rma_plus (n=1) | 19.1 | 386.1 | 1,927.6 | 3,817.5 * | 3,698.5 | 3,085.1 | 2,785.0 |


**halfcheetah**

| arm | gain 0.4 | gain 0.6 | gain 0.8 | gain 1 | gain 1.2 | gain 1.4 | gain 1.6 |
|---|---|---|---|---|---|---|---|
| sr_full (n=5) | 1,355.2 | 4,437.0 | 11,493.2 | 14,603.5 * | 14,639.3 | 13,410.5 | 11,918.4 |
| sr_full_nodyn (n=3) | 751.5 | 4,799.4 | 11,145.6 | 14,678.8 * | 14,679.8 | 13,446.1 | 12,164.8 |
| sr_full_noprobe (n=3) | 488.2 | 4,615.3 | 10,776.1 | 14,210.4 * | 13,867.7 | 13,198.1 | 12,017.1 |
| sr_rma_plus (n=3) | 1,387.7 | 4,576.1 | 11,546.6 | 14,759.7 * | 14,630.2 | 13,009.7 | 11,677.1 |


**walker2d**

| arm | gain 0.4 | gain 0.6 | gain 0.8 | gain 1 | gain 1.2 | gain 1.4 | gain 1.6 |
|---|---|---|---|---|---|---|---|
| sr_full (n=5) | 391.3 | 5,298.3 | 6,381.7 | 6,906.8 * | 6,754.7 | 6,500.4 | 6,333.1 |
| sr_full_nodyn (n=3) | 500.0 | 4,756.5 | 5,706.8 | 6,082.3 * | 5,995.1 | 5,932.4 | 5,887.6 |
| sr_full_noprobe (n=3) | 499.6 | 4,331.4 | 5,538.9 | 6,131.5 * | 6,071.3 | 6,033.0 | 6,000.6 |


### ext_damping — joint damping x {0.25, 0.5, 1, 2, 4} and friction x {0.5, 1, 2}

**hopper**

| arm | damping | friction 0.5 | friction 1 | friction 2 |
|---|---|---|---|---|
| sr_full (n=5) | 0.25 | 2,009.4 | 3,656.0 | 215.5 |
| sr_full (n=5) | 0.5 | 1,999.1 | 3,830.6 | 212.3 |
| sr_full (n=5) | 1 | 1,952.7 | 3,967.1 * | 218.1 |
| sr_full (n=5) | 2 | 2,081.4 | 3,522.6 | 227.6 |
| sr_full (n=5) | 4 | 1,737.2 | 2,710.1 | 240.1 |
| sr_full_nodyn (n=3) | 0.25 | 2,506.1 | 3,716.1 | 289.1 |
| sr_full_nodyn (n=3) | 0.5 | 2,278.3 | 3,684.5 | 289.3 |
| sr_full_nodyn (n=3) | 1 | 2,088.0 | 3,653.6 * | 290.2 |
| sr_full_nodyn (n=3) | 2 | 2,119.4 | 3,561.4 | 293.1 |
| sr_full_nodyn (n=3) | 4 | 1,902.6 | 2,580.2 | 292.4 |
| sr_full_noprobe (n=3) | 0.25 | 1,803.4 | 3,874.5 | 151.5 |
| sr_full_noprobe (n=3) | 0.5 | 1,803.3 | 3,847.7 | 151.4 |
| sr_full_noprobe (n=3) | 1 | 1,791.5 | 3,802.0 * | 151.1 |
| sr_full_noprobe (n=3) | 2 | 1,776.4 | 3,605.5 | 153.3 |
| sr_full_noprobe (n=3) | 4 | 1,546.0 | 2,849.0 | 162.6 |
| sr_rma_plus (n=1) | 0.25 | 1,047.0 | 3,833.9 | 156.9 |
| sr_rma_plus (n=1) | 0.5 | 1,025.3 | 3,826.7 | 156.9 |
| sr_rma_plus (n=1) | 1 | 1,003.0 | 3,817.5 * | 157.4 |
| sr_rma_plus (n=1) | 2 | 958.6 | 3,869.5 | 158.4 |
| sr_rma_plus (n=1) | 4 | 1,122.6 | 2,169.2 | 201.1 |


**halfcheetah**

| arm | damping | friction 0.5 | friction 1 | friction 2 |
|---|---|---|---|---|
| sr_full (n=5) | 0.25 | 7,170.4 | 5,115.8 | 2,372.9 |
| sr_full (n=5) | 0.5 | 12,415.6 | 10,038.4 | 5,049.7 |
| sr_full (n=5) | 1 | 14,040.9 | 14,603.5 * | 13,623.3 |
| sr_full (n=5) | 2 | 5,014.8 | 5,308.4 | 5,389.4 |
| sr_full (n=5) | 4 | 1,137.1 | 1,231.9 | 1,157.0 |
| sr_full_nodyn (n=3) | 0.25 | 6,346.0 | 4,873.9 | 2,593.5 |
| sr_full_nodyn (n=3) | 0.5 | 11,051.4 | 8,914.0 | 4,953.3 |
| sr_full_nodyn (n=3) | 1 | 14,685.7 | 14,678.8 * | 13,469.8 |
| sr_full_nodyn (n=3) | 2 | 4,691.1 | 4,794.6 | 4,873.9 |
| sr_full_nodyn (n=3) | 4 | 1,732.5 | 1,682.7 | 1,552.6 |
| sr_full_noprobe (n=3) | 0.25 | 6,557.4 | 3,987.7 | 2,424.0 |
| sr_full_noprobe (n=3) | 0.5 | 12,566.0 | 9,312.8 | 5,367.1 |
| sr_full_noprobe (n=3) | 1 | 13,682.5 | 14,210.4 * | 12,695.6 |
| sr_full_noprobe (n=3) | 2 | 4,923.1 | 5,027.7 | 4,670.7 |
| sr_full_noprobe (n=3) | 4 | 614.6 | 726.4 | 599.1 |
| sr_rma_plus (n=3) | 0.25 | 7,832.2 | 4,969.0 | 1,981.8 |
| sr_rma_plus (n=3) | 0.5 | 11,051.6 | 7,868.6 | 4,990.8 |
| sr_rma_plus (n=3) | 1 | 14,446.4 | 14,759.7 * | 14,144.7 |
| sr_rma_plus (n=3) | 2 | 4,572.4 | 4,652.7 | 4,822.7 |
| sr_rma_plus (n=3) | 4 | 1,581.4 | 1,612.2 | 1,735.5 |


**walker2d**

| arm | damping | friction 0.5 | friction 1 | friction 2 |
|---|---|---|---|---|
| sr_full (n=5) | 0.25 | 6,504.6 | 6,894.2 | 4,368.9 |
| sr_full (n=5) | 0.5 | 6,497.0 | 6,899.7 | 4,280.0 |
| sr_full (n=5) | 1 | 6,492.4 | 6,906.8 * | 4,376.7 |
| sr_full (n=5) | 2 | 6,480.8 | 6,910.0 | 4,528.8 |
| sr_full (n=5) | 4 | 6,429.0 | 6,870.0 | 4,677.0 |
| sr_full_nodyn (n=3) | 0.25 | 5,834.7 | 6,073.5 | 4,422.1 |
| sr_full_nodyn (n=3) | 0.5 | 5,829.2 | 6,084.9 | 4,578.7 |
| sr_full_nodyn (n=3) | 1 | 5,847.8 | 6,082.3 * | 4,664.6 |
| sr_full_nodyn (n=3) | 2 | 5,854.3 | 6,087.1 | 4,999.5 |
| sr_full_nodyn (n=3) | 4 | 5,866.0 | 6,073.3 | 5,293.0 |
| sr_full_noprobe (n=3) | 0.25 | 5,678.7 | 6,137.8 | 4,693.1 |
| sr_full_noprobe (n=3) | 0.5 | 5,675.1 | 6,135.8 | 4,531.9 |
| sr_full_noprobe (n=3) | 1 | 5,678.6 | 6,131.5 * | 4,538.5 |
| sr_full_noprobe (n=3) | 2 | 5,672.6 | 6,123.8 | 4,254.9 |
| sr_full_noprobe (n=3) | 4 | 5,675.7 | 6,080.9 | 3,881.5 |


### ext_gravity — gravity x {0.7, 0.85, 1, 1.15, 1.3} and torso mass x {0.7, 1, 1.3}

**hopper**

| arm | gravity | mass 0.7 | mass 1 | mass 1.3 |
|---|---|---|---|---|
| sr_full (n=5) | 0.7 | 2,248.0 | 1,634.0 | 1,203.7 |
| sr_full (n=5) | 0.85 | 2,488.0 | 3,205.1 | 2,997.8 |
| sr_full (n=5) | 1 | 2,818.7 | 3,967.1 * | 3,867.8 |
| sr_full (n=5) | 1.15 | 3,216.8 | 3,231.2 | 3,390.0 |
| sr_full (n=5) | 1.3 | 2,932.2 | 2,752.5 | 2,867.7 |
| sr_full_nodyn (n=3) | 0.7 | 2,373.3 | 2,278.6 | 1,493.0 |
| sr_full_nodyn (n=3) | 0.85 | 3,455.8 | 3,644.4 | 3,157.7 |
| sr_full_nodyn (n=3) | 1 | 3,444.4 | 3,653.6 * | 3,058.9 |
| sr_full_nodyn (n=3) | 1.15 | 3,416.7 | 3,661.0 | 3,248.5 |
| sr_full_nodyn (n=3) | 1.3 | 3,401.2 | 3,380.4 | 2,461.4 |
| sr_full_noprobe (n=3) | 0.7 | 2,576.3 | 2,331.7 | 937.8 |
| sr_full_noprobe (n=3) | 0.85 | 3,350.2 | 2,891.9 | 2,920.0 |
| sr_full_noprobe (n=3) | 1 | 3,580.9 | 3,802.0 * | 2,607.9 |
| sr_full_noprobe (n=3) | 1.15 | 3,500.1 | 3,776.0 | 2,591.4 |
| sr_full_noprobe (n=3) | 1.3 | 3,467.2 | 2,549.6 | 2,318.7 |
| sr_rma_plus (n=1) | 0.7 | 2,845.9 | 3,598.9 | 2,435.3 |
| sr_rma_plus (n=1) | 0.85 | 1,897.0 | 3,706.8 | 2,009.3 |
| sr_rma_plus (n=1) | 1 | 1,970.9 | 3,817.5 * | 3,732.4 |
| sr_rma_plus (n=1) | 1.15 | 1,770.8 | 3,812.4 | 3,736.5 |
| sr_rma_plus (n=1) | 1.3 | 3,381.4 | 3,676.2 | 3,732.9 |


**halfcheetah**

| arm | gravity | mass 0.7 | mass 1 | mass 1.3 |
|---|---|---|---|---|
| sr_full (n=5) | 0.7 | 10,595.3 | 12,182.7 | 12,574.8 |
| sr_full (n=5) | 0.85 | 12,437.7 | 13,799.8 | 14,113.7 |
| sr_full (n=5) | 1 | 13,431.1 | 14,603.5 * | 13,922.9 |
| sr_full (n=5) | 1.15 | 13,866.6 | 13,753.7 | 10,456.4 |
| sr_full (n=5) | 1.3 | 12,598.8 | 10,350.3 | 6,520.7 |
| sr_full_nodyn (n=3) | 0.7 | 9,954.1 | 12,284.7 | 13,015.4 |
| sr_full_nodyn (n=3) | 0.85 | 12,727.7 | 14,441.4 | 14,265.9 |
| sr_full_nodyn (n=3) | 1 | 14,205.1 | 14,678.8 * | 13,957.0 |
| sr_full_nodyn (n=3) | 1.15 | 14,126.5 | 13,637.2 | 11,724.2 |
| sr_full_nodyn (n=3) | 1.3 | 12,319.3 | 11,282.4 | 7,294.9 |
| sr_full_noprobe (n=3) | 0.7 | 10,006.8 | 11,326.2 | 11,708.9 |
| sr_full_noprobe (n=3) | 0.85 | 11,992.4 | 13,062.5 | 13,387.8 |
| sr_full_noprobe (n=3) | 1 | 12,663.2 | 14,210.4 * | 13,360.2 |
| sr_full_noprobe (n=3) | 1.15 | 13,753.6 | 13,511.5 | 11,206.7 |
| sr_full_noprobe (n=3) | 1.3 | 12,766.5 | 10,874.2 | 6,959.3 |
| sr_rma_plus (n=3) | 0.7 | 9,029.6 | 11,773.5 | 13,082.9 |
| sr_rma_plus (n=3) | 0.85 | 11,830.0 | 14,157.7 | 14,676.3 |
| sr_rma_plus (n=3) | 1 | 13,510.0 | 14,759.7 * | 14,171.1 |
| sr_rma_plus (n=3) | 1.15 | 13,976.2 | 14,097.0 | 11,329.9 |
| sr_rma_plus (n=3) | 1.3 | 12,967.6 | 11,160.8 | 7,566.1 |


**walker2d**

| arm | gravity | mass 0.7 | mass 1 | mass 1.3 |
|---|---|---|---|---|
| sr_full (n=5) | 0.7 | 6,037.0 | 6,139.8 | 6,217.6 |
| sr_full (n=5) | 0.85 | 6,580.8 | 6,636.7 | 6,679.3 |
| sr_full (n=5) | 1 | 6,864.5 | 6,906.8 * | 6,906.0 |
| sr_full (n=5) | 1.15 | 6,950.6 | 6,939.5 | 6,923.1 |
| sr_full (n=5) | 1.3 | 6,950.7 | 6,883.0 | 6,787.3 |
| sr_full_nodyn (n=3) | 0.7 | 5,389.3 | 5,400.6 | 5,516.2 |
| sr_full_nodyn (n=3) | 0.85 | 5,708.1 | 5,837.0 | 5,750.5 |
| sr_full_nodyn (n=3) | 1 | 5,994.7 | 6,082.3 * | 6,048.7 |
| sr_full_nodyn (n=3) | 1.15 | 6,113.1 | 6,183.3 | 6,085.9 |
| sr_full_nodyn (n=3) | 1.3 | 6,097.6 | 6,081.2 | 5,991.1 |
| sr_full_noprobe (n=3) | 0.7 | 5,325.5 | 5,496.8 | 5,609.2 |
| sr_full_noprobe (n=3) | 0.85 | 5,647.7 | 5,884.5 | 6,014.5 |
| sr_full_noprobe (n=3) | 1 | 5,906.6 | 6,131.5 * | 6,193.3 |
| sr_full_noprobe (n=3) | 1.15 | 6,057.5 | 6,214.9 | 6,173.1 |
| sr_full_noprobe (n=3) | 1.3 | 6,034.9 | 6,092.3 | 6,000.8 |


## RMA sensitivity — context sensitivity of the original RMA encoder

Parsed from `/root/code/1117动力学/markdown文件-opus/evidence/rma_encoder_probe.log`. Mean |Δa| is the mean absolute change of the action when the context input is replaced: by the corners of the training range (ctx-corner(train)), by the corners of a wider range (ctx-corner(wide)), and by shuffled observations (obs-shuffle).

| task | seed | step | ctx-corner(train) | ctx-corner(wide) | obs-shuffle |
|---|---|---|---|---|---|
| halfcheetah | 0 | 800,000 | 0.0015 | 0.0247 | 0.8189 |
| halfcheetah | 1 | 1,000,000 | 0.0052 | 0.0976 | 0.8589 |
| halfcheetah | 2 | 800,000 | 0.0001 | 0.0476 | 0.8802 |
| halfcheetah | 3 | 800,000 | 0.0057 | 0.1497 | 0.8742 |
| halfcheetah | 4 | 800,000 | 0.0041 | 0.0402 | 0.8374 |
| hopper | 0 | 800,000 | 0.0000 | 0.0100 | 0.7927 |
| hopper | 1 | 800,000 | 0.0000 | 0.0042 | 0.7898 |
| hopper | 2 | 1,000,000 | 0.0000 | 0.0126 | 0.8091 |
| hopper | 3 | 800,000 | 0.0000 | 0.0051 | 0.7581 |
| hopper | 4 | 800,000 | 0.0000 | 0.0103 | 0.8009 |
| walker2d | 0 | 800,000 | 0.0000 | 0.0086 | 0.7390 |
| walker2d | 1 | 800,000 | 0.0000 | 0.0061 | 0.5837 |
| walker2d | 2 | 800,000 | 0.0000 | 0.0149 | 0.6258 |
| walker2d | 3 | 1,000,000 | 0.0000 | 0.0073 | 0.6531 |
| walker2d | 4 | 800,000 | 0.0000 | 0.0369 | 0.6580 |

Mean over the seeds of each task.

| task | n | seeds | steps | ctx-corner(train) | ctx-corner(wide) | obs-shuffle |
|---|---|---|---|---|---|---|
| halfcheetah | 5 | 0, 1, 2, 3, 4 | 800,000, 1,000,000 | 0.0033 | 0.0720 | 0.8539 |
| hopper | 5 | 0, 1, 2, 3, 4 | 800,000, 1,000,000 | 0.0000 | 0.0084 | 0.7901 |
| walker2d | 5 | 0, 1, 2, 3, 4 | 800,000, 1,000,000 | 0.0000 | 0.0148 | 0.6519 |

These numbers describe local phase-1 snapshots taken at 800,000–1,000,000 training steps, not the final 3M-step checkpoints; they are tabulated from the evidence log, not recomputed.

## Gaps

- analysis receipt absent — sr_full_nodyn/halfcheetah: gated: seeds 0, 1, 2.
- analysis receipt absent — sr_full_nodyn/hopper: gated: seeds 0, 1, 2.
- analysis receipt absent — sr_full_nodyn/walker2d: gated: seeds 0, 1, 2.
- analysis receipt absent — sr_full_noprobe/halfcheetah: gated: seeds 0, 1, 2.
- analysis receipt absent — sr_full_noprobe/hopper: gated: seeds 0, 1, 2.
- analysis receipt absent — sr_full_noprobe/walker2d: gated: seeds 0, 1, 2.
- archived evaluation absent — sr_rma_plus/hopper: beta1: seeds 0, 2; betamin: seeds 0, 2.
- archived evaluation absent — sr_rma_plus/walker2d: beta1: seeds 0, 1, 2; betamin: seeds 0, 1, 2.

Data notes (not errors):

- sr_full hopper seed3 zcell: 2 cells fell back to another z
- sr_full hopper seed3 zshuffle: 20 cells fell back to another z
