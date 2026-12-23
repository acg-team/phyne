# H20 goldens (Holmes 2020)

Golden values for the H20 indel pair-HMM approximation of the general geometric
indel (GGI) model, generated from Ian Holmes's reference implementation
`https://github.com/ihh/trajectory-likelihood`.

## Upstream provenance

- Repository: <https://github.com/ihh/trajectory-likelihood>
- Pinned commit: `ec1528ed1f4b4e98924c9283dd9a10da90a2978d` (`master`)
- License: MIT
- Relevant upstream files: `moments.h`, `moments.cpp`, `rk4.h`, `rk4.cpp`,
  `mid.h`, `mid.cpp`, `trajec.h`, `trajec.cpp`, `util.h`, `util.cpp`.

`moments.cpp` is the H20 "renormalised moment-matching" model. It integrates the
ODE for the expected transition counts `T = (T_MM, T_MI, T_IM, T_DI)` with a
fixed-step classical RK4 on a uniform grid `0, dt, ..., t` (`RungeKutta4`, one
`step` from `t = dt*(i-1)` to `t = dt*i`), then derives the 9 transition
probabilities `a,b,c,f,g,h,p,q,r` of the three-state Match/Insert/Delete pair
HMM (`moments.h`). `chopZoneLikelihoods` (`mid.cpp`) computes the internal
chop-zone probability matrix from those transitions.

The H20 *finite-sequence heuristic* for the pair HMM (start in match; end
weights `1-b` from Match, `1-g` from Insert, `1-q` from Delete) is in footnote 1
of the main paper's Supplementary Material (`supplement.pdf`, "Using the model
for alignment"); it is not implemented in the upstream `moments.cpp` driver.

## Parameter mapping

`trajectory-likelihood` uses the long-indel scaling internally, but the driver
takes GGI parameters and converts exactly as upstream `trajeclike.cpp` does:

```
mu_LI    = mu / (1 - y)
gamma_LI = lambda * (1 - x) / (mu * (1 - y))
IndelParams params(gamma_LI, mu_LI, y, x);
```

With this construction `params.totalInsertionRatePerSite() == lambda` and
`params.totalRightwardDeletionRatePerSite() == mu`, matching the GGI parameters
`(lambda, mu, x, y)` used by H20.

## Oracle driver and regeneration

`h20_oracle.cc` is a small C++ driver written for this check. It reads case
lines, constructs `Moments(params, time, dt, 0)` and either prints raw moments
and derived transitions (`moments` mode) or the `MID_HMM` chop-zone matrix
(`chop` mode). `generate_golden.sh` downloads the pinned upstream tarball into a
temporary directory, compiles the driver against it with:

```
c++ -std=c++11 -O3 -I<upstream> \
    h20_oracle.cc moments.cpp rk4.cpp mid.cpp trajec.cpp util.cpp \
    -o h20_oracle
```

and regenerates both CSVs:

```
bash generate_golden.sh
```

## Grid and files

All cases use `dt = 1/4096 = 0.000244140625` and times that are exact dyadic
multiples of `dt`, so the upstream grid has an integer number of steps and
`T.back()` sits exactly at the requested time. The grid in
`h20_cases_moments.txt` covers: baseline `lambda=mu=1, x=y=0.5` over short to
long divergence; rate variations; asymmetric `x != y`; the TKF91 limit
`x = y = 0`; extension parameters near 1; large-divergence/near-saturation
cases (large `SI`/`SD`); and zero branch length.

- `moments_golden.csv`: header
  `lambda,mu,x,y,time,dt,TMM,TMI,TIM,TDI,a,b,c,f,g,h,p,q,r`.
  `T` columns are the raw ODE state; `a..r` are the reference derived
  transitions (`TMD = 1 - TMM - TMI`, etc.).
- `chopzone_golden.csv`: header
  `lambda,mu,x,y,time,dt,max_len,n_ins,n_del,prob`, one row per
  `(n_ins, n_del)` entry of `Moments::chopZoneLikelihoods(max_len)` for six
  selected cases with `max_len = 8`.

These golden values validate both the direct ODE solution/moments and the
derived pair-HMM transition weights; the chop-zone matrix is an end-to-end check
of the transition semantics. Boundary/start-end weights cannot be checked
against upstream because `moments.cpp` only implements internal chop zones.

## How the Rust tests use these values

`phylo/src/transducer/h20.rs` implements the H20 model with adaptive DOPRI5
(`ode_solvers::Dopri5` + `ContinuousOutputModel`, cached per parameter vector;
see `H20Machine`). The tests compare in two tiers:

1. **Equation/RHS check**: our `H20System` integrated with fixed-step
   `ode_solvers::Rk4` on the same grid and `dt` reproduces both the raw `T`
   columns and the derived `a..r` transitions of `moments_golden.csv` (this
   isolates formula/RHS correctness from solver truncation error).
2. **Production solver check**: the adaptive `Dopri5` moments and all log
   weights of the built `EdgeMachine` are compared against the golden rows,
   including the near-singular/saturated cases; the chop-zone DP is compared
   against `chopzone_golden.csv`; the tree likelihood is checked against a
   manual product of golden transitions.

The transition-matrix golden check does not involve any start/end convention:
it only compares the 9 transition probabilities. The H20 supplementary
finite-sequence heuristic (start in Match, end weights `1-b`, `1-g`, `1-q`) is
only exercised in the higher-order edge/tree tests.
