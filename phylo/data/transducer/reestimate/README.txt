This directory contains a small AliSim MASA (including internal sequences) used to
check the transducer single-node re-estimation DP against a brute-force calculation
of the optimal assignment.

Precomputed brute-force maxima are stored in `precalculated_brute_force_maxes.csv`
(one line per re-estimation iteration: `iteration,node,logl`). The test reads them
if present and recomputes/appends only when a value is missing. To force a full
recomputation, run the test with the `recompute-brute-force-asr` feature:

    cargo test --lib transducer --features recompute-brute-force-asr

The pair re-estimation DP has a second, larger brute-force cache in
`pair_precalculated_brute_force_maxes.csv` (one line per pair re-estimation:
`iteration,dataset,v1,v2,logl`). The datasets are generated deterministically
(varying balanced/caterpillar trees with 6-12 leaves and 30-32 columns), so the
cache stays valid across runs. The first pass computes every brute-force maximum
and takes about one hour; later runs only read the cache and are fast. The same
`recompute-brute-force-asr` feature deletes this file as well. Set
`TRANSDUCER_PAIR_DATASETS=<n>` to run only the first `n` datasets (useful for
resuming or for a shorter local check).
