This directory contains a small AliSim MASA (including internal sequences) used to
check the transducer single-node re-estimation DP against a brute-force calculation
of the optimal assignment.

Precomputed brute-force maxima are stored in `precalculated_brute_force_maxes.csv`
(one line per re-estimation iteration: `iteration,node,logl`). The test reads them
if present and recomputes/appends only when a value is missing. To force a full
recomputation, run the test with the `recompute-brute-force-asr` feature:

    cargo test --lib transducer --features recompute-brute-force-asr
