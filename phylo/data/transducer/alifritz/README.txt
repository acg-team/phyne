Golden values from the ALIFRITZ 1.0 implementation (Fleissner 2005).

Where the code came from
------------------------
The ALIFRITZ 1.0 source tarball was downloaded from the Wayback Machine
snapshot of the original CIBIV URL:

    https://web.archive.org/web/2008id_/http://www.cibiv.at/software/alifritz/alifritz_src_1.0.tgz

The extracted source tree contains `alifritz.cc`, `mult_align.cc`, `indel.cc`,
`seqcode.cc`, `random.cc`, `util.c`, headers, and the original `Makefile`.
It has no bundled tests or example data.

How the golden values were generated
------------------------------------
A small C++11 oracle driver (written for this check, not part of the ALIFRITZ
distribution) was compiled inside the extracted source directory:

    g++ -std=c++11 -O2 -w -I. \
        alifritz_oracle.cc indel.cc seqcode.cc random.cc util.c \
        -o alifritz_oracle

The driver read lines of the form `time lambda mu r`, constructed the model
with `indel id({lambda, mu, r}, TKF2)`, called `id.fillP(time)`, and printed
`id.retlnprob(from, to)` for the Match/Insert/Delete/Start/End states plus
`id.logprob_of_seqlen(length)` for lengths 0..=4. Its input grid was:

    0.01 0.5  1.1   0.3
    0.7  0.5  1.1   0.3
    1.0  1.0  1.1   0.5
    2.5  1.0  1.1   0.5
    0.7  0.2  0.5   0.7
    1.0  0.2  0.5   0.7
    0.3  0.01 0.011 0.8
    1.5  0.01 0.011 0.8
    5.0  0.5  1.1   0.1
    0.2  1.2  1.5   0.9

`fill_p_golden.csv` stores the resulting log start/transition/end weights
(with state order Match=PAIR, Insert=INSERTION, Delete=DELETION) and the
marginal `logprob_of_seqlen` values for lengths 0..=4.

`tkf92_alifritz.rs` checks our Rust `AlifritzMachine` and `SeqLenPrior` against
these compiled-ALIFRITZ values.
