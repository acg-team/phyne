Golden values from the ALIFRITZ 1.0 implementation (Fleissner 2005).

Source files: `indel.cc`, `seqcode.cc`, `random.cc`, `util.c` from the
ALIFRITZ 1.0 tarball. A small C++ driver was compiled against them and called

    indel id({lambda, mu, r}, TKF2);
    id.fillP(time);
    id.retlnprob(from, to);
    id.logprob_of_seqlen(length);

for a grid of branch lengths and TKF92 parameters. `fill_p_golden.csv` stores
the resulting log start/transition/end weights (with state order
Match=PAIR, Insert=INSERTION, Delete=DELETION) and the marginal
`logprob_of_seqlen` values for lengths 0..=4.

`tkf92_alifritz.rs` checks our Rust `AlifritzMachine` and `SeqLenPrior` against
these compiled-ALIFRITZ values.
