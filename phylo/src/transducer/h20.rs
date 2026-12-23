//! H20 (Holmes 2020) pair transducer for the general geometric indel (GGI) model.
//!
//! The H20 approximation describes a three-state Match/Insert/Delete pair HMM
//! whose transition probabilities are functions of evolutionary time `t` and the
//! GGI parameters `(lambda, mu, x, y)`. They are obtained by numerically solving
//! four ordinary differential equations for the expected transition counts
//! `(T_MM, T_MI, T_IM, T_DI)` derived by Holmes (2020), and then turning those
//! counts into the pair-HMM probabilities `a..r`:
//!
//! ```text
//! T(t) = (T_MM, T_MI, T_IM, T_DI),  T(0) = (1, 0, 0, 0)
//! SI(t) = exp(lambda*t/(1-x)) - 1
//! SD(t) = exp(mu*t/(1-y)) - 1
//! ```
//!
//! The finite-sequence boundary heuristic is the one from the paper's
//! supplementary material: start in Match and allow termination with weights
//! `1-b` (Match), `1-g` (Insert), `1-q` (Delete). A first column of any type is
//! obtained by the first transition out of Match, so `ln_start` is the log of
//! Match's transition row `[a, b, c]`.
//!
//! This is a conditional per-edge transducer with no extra root/parent
//! normalisation (`H20ZeroPrior`), matching the pair-HMM interpretation where
//! the ancestral sequence is observed in the MASA.

use std::cell::RefCell;
use std::fmt::Display;

use log::warn;
use ode_solvers::continuous_output_model::ContinuousOutputModel;
use ode_solvers::{Dopri5, System, Vector4};

use crate::alignment::Mapping;
use crate::likelihood::{ParamRange, PARAM_RANGE_POSITIVE};
use crate::transducer::{
    ComposedTransducer, EdgeMachine, NodePrior, PairMachine, PairState, TransducerParams,
};

/// Default GGI parameters used when invalid/partial input is supplied.
const DEFAULT_LAMBDA: f64 = 1.0;
const DEFAULT_MU: f64 = 1.0;
const DEFAULT_X: f64 = 0.5;
const DEFAULT_Y: f64 = 0.5;
/// `x`, `y` live in `[0, 1)`.
const EXTENSION_RANGE: ParamRange = (0.0, 1.0 - f64::EPSILON);

/// Adaptive DOPRI5 tolerances for the four-dimensional moments ODE.
const RTOL: f64 = 1e-11;
const ATOL: f64 = 1e-22;

/// The GGI/H20 parameters `[lambda, mu, x, y]`.
///
/// `lambda` and `mu` are positive insertion/deletion rates; `x` and `y` are
/// the geometric insertion/deletion extension probabilities in `[0, 1)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H20Params([f64; 4]);

impl H20Params {
    /// Insertion rate `lambda`.
    pub fn lambda(&self) -> f64 {
        self.0[0]
    }

    /// Deletion rate `mu`.
    pub fn mu(&self) -> f64 {
        self.0[1]
    }

    /// Insertion length extension probability `x`.
    pub fn x(&self) -> f64 {
        self.0[2]
    }

    /// Deletion length extension probability `y`.
    pub fn y(&self) -> f64 {
        self.0[3]
    }
}

impl TransducerParams for H20Params {
    /// Invalid parameters are replaced by defaults (with a warning).
    fn from_slice(params: &[f64]) -> Self {
        if params.len() != 4 {
            warn!(
                "Expected 4 parameters for H20 model (lambda, mu, x, y), but got {}. \
                 Falling back to default values.",
                params.len()
            );
            return Self::default();
        }
        let mut values = [params[0], params[1], params[2], params[3]];
        if !(values[0].is_finite() && values[0] > 0.0) {
            warn!(
                "Invalid H20 insertion rate lambda = {}. Setting it to {}.",
                values[0], DEFAULT_LAMBDA
            );
            values[0] = DEFAULT_LAMBDA;
        }
        if !(values[1].is_finite() && values[1] > 0.0) {
            warn!(
                "Invalid H20 deletion rate mu = {}. Setting it to {}.",
                values[1], DEFAULT_MU
            );
            values[1] = DEFAULT_MU;
        }
        if !(values[2].is_finite() && (0.0..1.0).contains(&values[2])) {
            warn!(
                "Invalid H20 insertion extension x = {}. Setting it to {}.",
                values[2], DEFAULT_X
            );
            values[2] = DEFAULT_X;
        }
        if !(values[3].is_finite() && (0.0..1.0).contains(&values[3])) {
            warn!(
                "Invalid H20 deletion extension y = {}. Setting it to {}.",
                values[3], DEFAULT_Y
            );
            values[3] = DEFAULT_Y;
        }
        Self(values)
    }

    fn as_slice(&self) -> &[f64] {
        &self.0
    }

    fn set(&mut self, idx: usize, value: f64) {
        self.0[idx] = value;
    }

    fn range(&self, idx: usize) -> ParamRange {
        match idx {
            0 | 1 => PARAM_RANGE_POSITIVE,
            2 | 3 => EXTENSION_RANGE,
            _ => panic!("invalid H20 parameter index: {idx}"),
        }
    }
}

impl Default for H20Params {
    fn default() -> Self {
        Self([DEFAULT_LAMBDA, DEFAULT_MU, DEFAULT_X, DEFAULT_Y])
    }
}

impl Display for H20Params {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "H20: lambda = {}, mu = {}, x = {}, y = {}",
            self.lambda(),
            self.mu(),
            self.x(),
            self.y()
        )
    }
}

/// The derived transitions of the H20 three-state pair HMM.
#[derive(Clone, Copy, Debug, PartialEq)]
struct H20Transitions {
    a: f64,
    b: f64,
    c: f64,
    f: f64,
    g: f64,
    h: f64,
    p: f64,
    q: f64,
    r: f64,
}

/// Differential-equation right-hand side of the H20 expected transition counts.
#[derive(Clone, Copy, Debug)]
struct H20System {
    lambda: f64,
    mu: f64,
    x: f64,
    y: f64,
}

impl H20System {
    fn from_params(params: &H20Params) -> Self {
        Self {
            lambda: params.lambda(),
            mu: params.mu(),
            x: params.x(),
            y: params.y(),
        }
    }
}

impl System<f64, Vector4<f64>> for H20System {
    fn system(&self, t: f64, state: &Vector4<f64>, dy: &mut Vector4<f64>) {
        let (_, b, c, f, _, h, p, q, _) =
            ratios_at_derivative_time(self.lambda, self.mu, self.x, self.y, t, state);
        let lambda = self.lambda;
        let mu = self.mu;
        let y = self.y;
        let denom = 1.0 + (-1.0 + f + h) * y;
        let p_plus_q = p + q;
        let hp_fpq = h * p + f * p_plus_q;
        dy[0] = (-1.0 + b + c) * (lambda + mu) - b * f * mu * (-1.0 + y) / denom;
        dy[1] = lambda - b * lambda - b * (f + h) * mu / denom;
        dy[2] =
            -(-1.0 + b + c) * lambda - f * (f + h) * mu * (c * q + b * p_plus_q) / (hp_fpq * denom);
        dy[3] =
            (f + h) * mu * (-c * (-1.0 + f + h) * q + b * (p_plus_q - h * q)) / (hp_fpq * denom);
    }
}

/// Derives the nine ratio quantities used by the ODE right-hand side from the
/// state and time. Mirrors `moments.h`'s inline helpers, including the exact
/// `t == 0` limit.
fn ratios_at_derivative_time(
    lambda: f64,
    mu: f64,
    x: f64,
    y: f64,
    t: f64,
    state: &Vector4<f64>,
) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    let (tmm, tmi, tim, tdi) = (state[0], state[1], state[2], state[3]);
    let a = tmm;
    let b = tmi;
    let c = 1.0 - tmm - tmi;
    if t > 0.0 {
        let si = (lambda * t / (1.0 - x)).exp() - 1.0;
        let sd = (mu * t / (1.0 - y)).exp() - 1.0;
        let tii = si - tmi - tdi;
        let tid = tmi + tdi - tim;
        let tdm = 1.0 - tmm - tim;
        let tdd = sd + tmm + tim - tdi - 1.0;
        (
            a,
            b,
            c,
            tim / si,
            tii / si,
            tid / si,
            tdm / sd,
            tdi / sd,
            tdd / sd,
        )
    } else {
        // Exact t -> 0 limits in moments.h.
        (a, b, c, 1.0 - x, x, 0.0, 1.0 - y, y, 0.0)
    }
}

/// Derives the pair-HMM transition probabilities from the ODE state at `t`.
fn transitions_at(
    lambda: f64,
    mu: f64,
    x: f64,
    y: f64,
    t: f64,
    state: &[f64; 4],
) -> H20Transitions {
    let state = Vector4::new(state[0], state[1], state[2], state[3]);
    let (a, b, c, f, g, h, p, q, r) = ratios_at_derivative_time(lambda, mu, x, y, t, &state);
    H20Transitions {
        a,
        b,
        c,
        f,
        g,
        h,
        p,
        q,
        r,
    }
}

fn log_prob(value: f64) -> f64 {
    if value > 0.0 {
        value.ln()
    } else {
        // Probabilities should be non-negative; tiny negative round-off is
        // treated as an exact zero.
        debug_assert!(value >= -1e-12, "negative transition probability: {value}");
        f64::NEG_INFINITY
    }
}

fn machine_from_transitions(tr: H20Transitions) -> EdgeMachine {
    let class = vec![PairState::Match, PairState::Insert, PairState::Delete];
    let ln_start = vec![log_prob(tr.a), log_prob(tr.b), log_prob(tr.c)];
    let ln_trans = vec![
        log_prob(tr.a),
        log_prob(tr.b),
        log_prob(tr.c),
        log_prob(tr.f),
        log_prob(tr.g),
        log_prob(tr.h),
        log_prob(tr.p),
        log_prob(tr.q),
        log_prob(tr.r),
    ];
    // H20 supplementary finite-sequence heuristic: end weights 1-b from Match,
    // 1-g from Insert, 1-q from Delete.
    let ln_end = vec![
        log_prob(1.0 - tr.b),
        log_prob(1.0 - tr.g),
        log_prob(1.0 - tr.q),
    ];
    EdgeMachine::new(class, ln_start, ln_trans, ln_end, log_prob(1.0 - tr.b))
}

fn integrate_h20(params: &H20Params, time: f64) -> ContinuousOutputModel<f64, Vector4<f64>> {
    let system = H20System::from_params(params);
    let initial = Vector4::new(1.0, 0.0, 0.0, 0.0);
    let mut stepper = Dopri5::new(system, 0.0, time, time, initial, RTOL, ATOL);
    let mut solution = ContinuousOutputModel::default();
    stepper
        .integrate_with_continuous_output_model(&mut solution)
        .expect("H20 ODE integration failed");
    solution
}

/// Cached dense ODE solution for a single parameter vector and horizon.
#[derive(Debug, Clone)]
struct H20SolutionCache {
    params: H20Params,
    solution: ContinuousOutputModel<f64, Vector4<f64>>,
    t_max: f64,
}

/// Pair-machine strategy for the H20 three-state pair HMM.
///
/// The strategy caches one dense ODE solution per parameter vector up to the
/// largest branch length requested; evaluating another shorter edge length is
/// an interpolation lookup.
pub struct H20Machine {
    cache: RefCell<Option<H20SolutionCache>>,
}

impl Default for H20Machine {
    fn default() -> Self {
        Self {
            cache: RefCell::new(None),
        }
    }
}

impl Clone for H20Machine {
    fn clone(&self) -> Self {
        // The cache is derived from the parameters passed to `for_edge`; a
        // fresh cache produces identical machines.
        Self::default()
    }
}

impl std::fmt::Debug for H20Machine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("H20Machine").finish_non_exhaustive()
    }
}

impl Display for H20Machine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "H20 machine")
    }
}

impl PairMachine for H20Machine {
    type Params = H20Params;

    fn for_edge(&self, time: f64, params: &H20Params) -> EdgeMachine {
        assert!(
            time.is_finite() && time >= 0.0,
            "H20 branch length must be finite and non-negative, got {time}"
        );
        if time == 0.0 {
            let state = [1.0, 0.0, 0.0, 0.0];
            let tr = transitions_at(
                params.lambda(),
                params.mu(),
                params.x(),
                params.y(),
                0.0,
                &state,
            );
            return machine_from_transitions(tr);
        }

        let mut cache = self.cache.borrow_mut();
        let needs_solution = match cache.as_ref() {
            Some(entry) => entry.params != *params || time > entry.t_max,
            None => true,
        };
        if needs_solution {
            let solution = integrate_h20(params, time);
            *cache = Some(H20SolutionCache {
                params: *params,
                solution,
                t_max: time,
            });
        }
        let entry = cache.as_ref().expect("cache was populated above");
        let state = entry
            .solution
            .evaluate(time)
            .expect("cached H20 solution covers the requested branch length");
        let state = [state[0], state[1], state[2], state[3]];
        let tr = transitions_at(
            params.lambda(),
            params.mu(),
            params.x(),
            params.y(),
            time,
            &state,
        );
        machine_from_transitions(tr)
    }
}

/// Zero sequence prior, used as both root and parent prior for H20.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct H20ZeroPrior;

impl NodePrior for H20ZeroPrior {
    type Params = H20Params;

    fn ln_prior(&self, _mapping: &Mapping, _params: &H20Params) -> f64 {
        0.0
    }

    fn base(&self, _params: &H20Params) -> f64 {
        0.0
    }

    fn start(&self, _params: &H20Params) -> f64 {
        0.0
    }

    fn step(&self, _params: &H20Params) -> f64 {
        0.0
    }

    fn context_bits(&self) -> usize {
        0
    }

    fn next_context(&self, prev_context: usize, _has_char: bool) -> usize {
        prev_context
    }
}

impl Display for H20ZeroPrior {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "no prior")
    }
}

/// H20 transducer: three-state pair machine with zero root and parent priors.
pub type H20Transducer = ComposedTransducer<H20Machine, H20ZeroPrior, H20ZeroPrior>;

impl H20Transducer {
    /// Creates the H20 transducer from `[lambda, mu, x, y]`, replacing invalid
    /// parameters by defaults.
    pub fn new(params: &[f64]) -> Self {
        ComposedTransducer::compose(H20Machine::default(), H20ZeroPrior, H20ZeroPrior, params)
    }
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use std::collections::BTreeMap;

    use approx::assert_relative_eq;
    use rstest::rstest;

    use super::*;
    use crate::alignment::{AncestralAlignment, Sequences, MASA};
    use crate::phylo_info::PhyloInfo;
    use crate::transducer::{ln_path_score, Accum, Transducer, TransducerIndelCostBuilder};
    use crate::{record_wo_desc as record, tree};

    fn golden_moments() -> Vec<Vec<f64>> {
        let csv = include_str!("../../data/transducer/h20/moments_golden.csv");
        let mut rows = Vec::new();
        for line in csv.lines().skip(1).filter(|l| !l.trim().is_empty()) {
            let values: Vec<f64> = line
                .split(',')
                .map(|v| v.parse().expect("valid golden value"))
                .collect();
            assert_eq!(values.len(), 19, "unexpected golden row width");
            rows.push(values);
        }
        assert_eq!(rows.len(), 38);
        rows
    }

    /// Compares a log-probability against a golden *probability*.
    ///
    /// Probability-space absolute tolerance is important for near-saturated
    /// cases where a transition probability can be ~1e-17 (e.g. T_MM at
    /// lambda=mu=1, x=y=0.5, t=20); absolute solver tolerance can only give a
    /// modest relative accuracy there, while the contribution to a log
    /// likelihood is negligible.
    fn assert_ln_prob_matches(golden_prob: f64, actual_ln: f64, eps: f64, max_relative: f64) {
        if golden_prob <= 0.0 {
            assert!(
                !actual_ln.is_finite() || actual_ln <= -700.0,
                "expected ~0 probability (ln <= -700), got {actual_ln}"
            );
        } else {
            let actual = actual_ln.exp();
            assert_relative_eq!(
                actual,
                golden_prob,
                epsilon = eps,
                max_relative = max_relative
            );
        }
    }

    /// Fixed-step RK4 integration of the H20 moments, used to match the
    /// upstream `Moments` implementation at the same grid step.
    fn integrate_rk4_moments(params: &H20Params, time: f64, dt: f64) -> [f64; 4] {
        let system = H20System::from_params(params);
        let initial = Vector4::new(1.0, 0.0, 0.0, 0.0);
        let mut stepper = ode_solvers::Rk4::new(system, 0.0, initial, time, dt);
        stepper.integrate().expect("RK4 integration failed");
        let y = stepper
            .y_out()
            .last()
            .expect("RK4 produced at least the initial state");
        [y[0], y[1], y[2], y[3]]
    }

    #[test]
    fn golden_moments_and_transitions_match_reference() {
        for row in golden_moments() {
            let (lambda, mu, x, y, time, dt) = (row[0], row[1], row[2], row[3], row[4], row[5]);
            let golden_state = [row[6], row[7], row[8], row[9]];
            let golden_probs = &row[10..19];
            // golden_probs order: a, b, c, f, g, h, p, q, r.

            let params = H20Params::from_slice(&[lambda, mu, x, y]);
            assert_eq!(
                params.as_slice(),
                &[lambda, mu, x, y],
                "valid golden parameters must be preserved"
            );

            // 1. Equation/RHS check at the reference fixed step: our RK4 with
            // the same grid must reproduce the upstream `Moments` state.
            let rk_state = integrate_rk4_moments(&params, time, dt);
            for (idx, (&actual, &expected)) in rk_state.iter().zip(golden_state.iter()).enumerate()
            {
                assert_relative_eq!(actual, expected, epsilon = 1e-10, max_relative = 1e-10);
                let _ = idx;
            }
            let rk_trans = transitions_at(lambda, mu, x, y, time, &rk_state);
            let rk_probs = [
                rk_trans.a, rk_trans.b, rk_trans.c, rk_trans.f, rk_trans.g, rk_trans.h, rk_trans.p,
                rk_trans.q, rk_trans.r,
            ];
            for (&actual, &expected) in rk_probs.iter().zip(golden_probs.iter()) {
                assert_relative_eq!(actual, expected, epsilon = 1e-10, max_relative = 1e-10);
            }

            // 2. Production adaptive DOPRI5 solve: raw moments and all log
            // weights of our edge machine.
            let solution = if time == 0.0 {
                None
            } else {
                Some(integrate_h20(&params, time))
            };
            let state = match &solution {
                Some(model) => {
                    let value = model.evaluate(time).expect("time is in range");
                    [value[0], value[1], value[2], value[3]]
                }
                None => [1.0, 0.0, 0.0, 0.0],
            };
            for (&actual, &expected) in state.iter().zip(golden_state.iter()) {
                assert_relative_eq!(actual, expected, epsilon = 1e-9, max_relative = 1e-9);
            }

            let machine = H20Machine::default().for_edge(time, &params);
            let (a, b, c, f, g, h, p, q, r) = (
                golden_probs[0],
                golden_probs[1],
                golden_probs[2],
                golden_probs[3],
                golden_probs[4],
                golden_probs[5],
                golden_probs[6],
                golden_probs[7],
                golden_probs[8],
            );
            // Start row is Match's transition row.
            for (state_idx, expected) in [a, b, c].into_iter().enumerate() {
                assert_ln_prob_matches(expected, machine.ln_start(state_idx), 1e-9, 1e-7);
            }
            let expected_trans = [a, b, c, f, g, h, p, q, r];
            for src in 0..3 {
                for dest in 0..3 {
                    assert_ln_prob_matches(
                        expected_trans[src * 3 + dest],
                        machine.ln_trans(src, dest),
                        1e-9,
                        1e-7,
                    );
                }
            }
            // Finite-sequence heuristic end weights: 1-b, 1-g, 1-q; empty path 1-b.
            for (state_idx, expected) in [1.0 - b, 1.0 - g, 1.0 - q].into_iter().enumerate() {
                assert_ln_prob_matches(expected, machine.ln_end(state_idx), 1e-9, 1e-7);
            }
            assert_ln_prob_matches(1.0 - b, machine.ln_start_to_end(), 1e-9, 1e-7);
        }
    }

    #[test]
    fn chopzone_probabilities_match_golden_reference() {
        let csv = include_str!("../../data/transducer/h20/chopzone_golden.csv");
        // Group by (lambda, mu, x, y, time, dt, max_len).
        type Key = (u64, u64, u64, u64, u64, u64, usize);
        let mut groups: BTreeMap<Key, Vec<(usize, usize, f64)>> = BTreeMap::new();
        for line in csv.lines().skip(1).filter(|l| !l.trim().is_empty()) {
            let fields: Vec<&str> = line.split(',').collect();
            assert_eq!(fields.len(), 10);
            let values: Vec<f64> = fields[..6].iter().map(|v| v.parse().unwrap()).collect();
            let key: Key = (
                values[0].to_bits(),
                values[1].to_bits(),
                values[2].to_bits(),
                values[3].to_bits(),
                values[4].to_bits(),
                values[5].to_bits(),
                fields[6].parse().unwrap(),
            );
            groups.entry(key).or_default().push((
                fields[7].parse().unwrap(),
                fields[8].parse().unwrap(),
                fields[9].parse().unwrap(),
            ));
        }
        assert_eq!(groups.len(), 6);

        for ((lb, mb, xb, yb, tb, dtb, max_len), entries) in groups {
            let lambda = f64::from_bits(lb);
            let mu = f64::from_bits(mb);
            let x = f64::from_bits(xb);
            let y = f64::from_bits(yb);
            let time = f64::from_bits(tb);
            let _dt = f64::from_bits(dtb);
            let params = H20Params::from_slice(&[lambda, mu, x, y]);
            let machine = H20Machine::default().for_edge(time, &params);
            let computed = chop_zone_probs(&machine, max_len);
            let mut seen = vec![vec![false; max_len + 1]; max_len + 1];
            for (i, j, expected) in entries {
                seen[i][j] = true;
                assert_relative_eq!(
                    computed[i][j],
                    expected,
                    epsilon = 1e-8,
                    max_relative = 1e-8
                );
            }
            assert!(seen.iter().flatten().all(|&s| s));
        }
    }

    /// Reimplementation of upstream `MID_HMM::chopZoneLikelihoods` from the
    /// machine transitions, used to compare against the golden chop-zone CSVs.
    fn chop_zone_probs(machine: &EdgeMachine, max_len: usize) -> Vec<Vec<f64>> {
        let p = |src, dst| match machine.ln_trans(src, dst) {
            f64::NEG_INFINITY => 0.0,
            v => v.exp(),
        };
        let a = p(0, 0);
        let b = p(0, 1);
        let c = p(0, 2);
        let f = p(1, 0);
        let g = p(1, 1);
        let h = p(1, 2);
        let pp = p(2, 0);
        let q = p(2, 1);
        let r = p(2, 2);

        let mut p_gap = vec![vec![0.0; max_len + 1]; max_len + 1];
        let mut fwd = vec![vec![[0.0f64; 2]; max_len + 1]; 2];
        for i in 0..=max_len {
            let row = i % 2;
            for j in 0..=max_len {
                let ins = if i == 0 {
                    0.0
                } else {
                    let prev = (i - 1) % 2;
                    let base = if i == 1 && j == 0 { b } else { 0.0 };
                    base + fwd[prev][j][1] * q + fwd[prev][j][0] * g
                };
                fwd[row][j][0] = ins;
                let del = if j == 0 {
                    0.0
                } else {
                    let base = if j == 1 && i == 0 { c } else { 0.0 };
                    base + fwd[row][j - 1][0] * h + fwd[row][j - 1][1] * r
                };
                fwd[row][j][1] = del;
                p_gap[i][j] = if i == 0 && j == 0 {
                    a
                } else {
                    fwd[row][j][0] * f + fwd[row][j][1] * pp
                };
            }
        }
        p_gap
    }

    #[rstest]
    #[case(0.5, 1.1, 0.5)]
    #[case(0.5, 1.1, 2.0)]
    #[case(2.0, 0.4, 0.25)]
    #[case(1.0, 1.0, 1.0)]
    fn tkf91_limit_matches_closed_form(#[case] lambda: f64, #[case] mu: f64, #[case] time: f64) {
        let params = H20Params::from_slice(&[lambda, mu, 0.0, 0.0]);
        let machine = H20Machine::default().for_edge(time, &params);

        let alpha = (-mu * time).exp();
        let beta = if (lambda - mu).abs() < 1e-12 {
            lambda * time / (1.0 + lambda * time)
        } else {
            lambda * ((-lambda * time).exp() - (-mu * time).exp())
                / (mu * (-lambda * time).exp() - lambda * (-mu * time).exp())
        };
        let gamma = 1.0 - mu * beta / (lambda * (1.0 - alpha));
        let expected = [
            (1.0 - beta) * alpha,          // a
            beta,                          // b
            (1.0 - beta) * (1.0 - alpha),  // c
            (1.0 - beta) * alpha,          // f
            beta,                          // g
            (1.0 - beta) * (1.0 - alpha),  // h
            (1.0 - gamma) * alpha,         // p
            gamma,                         // q
            (1.0 - gamma) * (1.0 - alpha), // r
        ];
        for src in 0..3 {
            for dest in 0..3 {
                assert_ln_prob_matches(
                    expected[src * 3 + dest],
                    machine.ln_trans(src, dest),
                    1e-8,
                    1e-7,
                );
            }
        }
        for (state_idx, expected_start) in [expected[0], expected[1], expected[2]]
            .into_iter()
            .enumerate()
        {
            assert_ln_prob_matches(expected_start, machine.ln_start(state_idx), 1e-8, 1e-7);
        }
    }

    #[test]
    fn zero_branch_length_is_identity_on_matches() {
        let params = H20Params::default();
        let machine = H20Machine::default().for_edge(0.0, &params);
        // All-match alignment gets probability 1: start a=1, M->M a=1, end 1-b=1.
        assert_relative_eq!(
            ln_path_score(
                &machine,
                &[PairState::Match, PairState::Match, PairState::Match],
                Accum::Forward
            ),
            0.0,
            epsilon = 1e-12
        );
        // First column cannot be Insert/Delete at t=0.
        assert_eq!(
            ln_path_score(&machine, &[PairState::Insert], Accum::Forward),
            f64::NEG_INFINITY
        );
        assert_eq!(
            ln_path_score(&machine, &[PairState::Delete], Accum::Forward),
            f64::NEG_INFINITY
        );
        assert_eq!(
            ln_path_score(
                &machine,
                &[PairState::Match, PairState::Delete],
                Accum::Forward
            ),
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn machine_cache_reuses_and_invalidates_solution() {
        let p1 = H20Params::default();
        let p2 = H20Params::from_slice(&[0.5, 1.1, 0.3, 0.7]);
        let machine = H20Machine::default();
        let first = machine.for_edge(0.5, &p1);
        let again = machine.for_edge(0.5, &p1);
        assert_eq!(first, again);

        let cached_shorter = machine.for_edge(0.25, &p1);
        let fresh_shorter = H20Machine::default().for_edge(0.25, &p1);
        for src in 0..3 {
            for dest in 0..3 {
                let a = cached_shorter.ln_trans(src, dest);
                let b = fresh_shorter.ln_trans(src, dest);
                if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
                    assert_eq!(a, b);
                } else {
                    assert_relative_eq!(a, b, epsilon = 1e-8, max_relative = 1e-8);
                }
            }
        }

        // Changing parameters must not reuse the previous parameter's solution.
        let changed = machine.for_edge(0.5, &p2);
        let fresh_changed = H20Machine::default().for_edge(0.5, &p2);
        for src in 0..3 {
            for dest in 0..3 {
                let a = changed.ln_trans(src, dest);
                let b = fresh_changed.ln_trans(src, dest);
                if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
                    assert_eq!(a, b);
                } else {
                    assert_relative_eq!(a, b, epsilon = 1e-8, max_relative = 1e-8);
                }
            }
        }
    }

    #[test]
    fn params_validation_defaults_and_ranges() {
        let default = H20Params::default();
        assert_eq!(default.lambda(), 1.0);
        assert_eq!(default.mu(), 1.0);
        assert_eq!(default.x(), 0.5);
        assert_eq!(default.y(), 0.5);

        // Wrong length falls back to defaults.
        assert_eq!(H20Params::from_slice(&[2.0, 3.0]), H20Params::default());
        // Invalid fields individually fall back.
        let p = H20Params::from_slice(&[-1.0, 0.0, 1.0, 0.0]);
        assert_eq!(p.lambda(), 1.0);
        assert_eq!(p.mu(), 1.0);
        assert_eq!(p.x(), 0.5);
        assert_eq!(p.y(), 0.0);

        let mut p = H20Params::default();
        p.set(0, 2.0);
        assert_eq!(p.lambda(), 2.0);
        assert_eq!(p.range(0), PARAM_RANGE_POSITIVE);
        assert_eq!(p.range(1), PARAM_RANGE_POSITIVE);
        assert_eq!(p.range(2), EXTENSION_RANGE);
        assert_eq!(p.range(3), EXTENSION_RANGE);
    }

    #[test]
    #[should_panic]
    fn params_invalid_index_panics() {
        let p = H20Params::default();
        let _ = p.range(4);
    }

    /// Tree likelihood is the sum of edge pair-HMM scores with zero root and
    /// parent priors; check it against a manual product of golden transitions.
    #[test]
    fn tree_logl_matches_manual_golden_transition_product() {
        let tree = tree!("(A:0.5,B:0.5)R;");
        // R -> A projection: M, I, M, D, M; R -> B projection: M, M, M, M.
        let seqs = Sequences::new_unchecked(vec![
            record!("R", b"A-AAA"),
            record!("A", b"AAA-A"),
            record!("B", b"A-AAA"),
        ]);
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        let phylo = PhyloInfo { msa, tree };
        let params = [1.0, 1.0, 0.5, 0.5];
        let model = H20Transducer::new(&params);
        let cost = TransducerIndelCostBuilder::new(model.clone(), phylo.clone()).build();
        let logl = cost.logl();

        // Find the golden row for lambda=mu=1, x=y=0.5, time=0.5.
        let golden = golden_moments()
            .into_iter()
            .find(|row| {
                row[0] == 1.0 && row[1] == 1.0 && row[2] == 0.5 && row[3] == 0.5 && row[4] == 0.5
            })
            .expect("golden row for baseline t=0.5");
        let a = golden[10];
        let b = golden[11];
        let c = golden[12];
        let f = golden[13];
        let p = golden[16];
        // Edge R->B: [M,M,M,M] => start a, 3 transitions M->M (a),
        // end 1-b.
        let edge_rb = a.ln() + 3.0 * a.ln() + (1.0 - b).ln();
        // Edge R->A: [M,I,M,D,M] => start a, M->I b, I->M f, M->D c,
        // D->M p, end 1-b.
        let edge_ra = a.ln() + b.ln() + f.ln() + c.ln() + p.ln() + (1.0 - b).ln();
        assert_relative_eq!(logl, edge_rb + edge_ra, epsilon = 1e-8);

        // Root and parent priors of H20 are zero.
        let root_mapping = phylo.msa.ancestral_map(&phylo.tree.root);
        assert_eq!(model.root_ln_prior(root_mapping), 0.0);
        assert_eq!(model.parent_ln_prior(root_mapping), 0.0);
    }

    #[test]
    fn model_display_and_defaults() {
        let model = H20Transducer::default();
        assert_eq!(model.params().lambda(), 1.0);
        assert!(!format!("{model}").is_empty());
        assert_eq!(format!("{}", H20ZeroPrior), "no prior");
        assert_eq!(format!("{}", H20Machine::default()), "H20 machine");
    }
}
