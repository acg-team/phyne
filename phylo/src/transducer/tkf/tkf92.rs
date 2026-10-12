//! The TKF92 indel model expressed as an exact per-edge pair [`TransducerModel`].
//!
//! TKF92 is TKF91 on an alphabet of indivisible, geometrically-distributed
//! fragments. On a single edge the exact probability of an event run of length
//! `L` with per-site event factor `f` is `e^f * (1 + e^f)^(L-1) * r^L`, which
//! decomposes onto per-site transducer weights:
//!
//! * start a run:  `r * e^f`
//! * continue a run: `r * (1 + e^f)`
//! * start a new run of a different event: `r * e^{f'}`
//!
//! and an `eta` correction when an insertion immediately follows a deletion.
//! There is no block structure: every pairwise-alignment column contributes one
//! transition.

use std::fmt::Display;

use crate::likelihood::{ParamRange, PARAM_RANGE_UNIT_INTERVAL_EXCLUSIVE};
use crate::transducer::{PairMachine, PairState, TransducerModel};

/// Default `lambda` if an invalid value is provided.
pub const DEFAULT_LAMBDA: f64 = 1.0;
/// Default `mu` if an invalid value is provided.
pub const DEFAULT_MU: f64 = 1.1;
/// Default `r` if an invalid value is provided.
pub const DEFAULT_R: f64 = 0.5;

/// For the function [`u`]: only for shorter times than this we use the Taylor approximation.
static SHORT_TIME_U: f64 = 1e-5;
/// The critical threshold used for condition 4 of [`u`].
static X86_CRITICAL_THRESHOLD_U: f64 = 1e-11;

/// TKF92 indel model, parameterised by `lambda`, `mu` and `r`, implemented as an
/// exact per-edge pair transducer.
#[derive(Clone, Debug, PartialEq)]
pub struct TKF92Transducer {
    /// `[lambda, mu, r]`.
    params: Vec<f64>,
    /// precomputed `ln(r)`.
    ln_r: f64,
    /// precomputed `ln((1 - r) / r)`.
    ln_one_minus_r_over_r: f64,
}

impl TKF92Transducer {
    /// Creates a TKF92 transducer from `[lambda, mu, r]`. Invalid parameters are
    /// replaced by defaults.
    pub fn new(params: &[f64]) -> Self {
        let mut params = params.to_vec();
        params.resize(3, 0.0);
        validate_lambda_mu(&mut params);
        validate_r(&mut params);
        let r = params[2];
        Self {
            params,
            ln_r: r.ln(),
            ln_one_minus_r_over_r: ((-r).ln_1p()) - r.ln(),
        }
    }

    /// The insertion rate `lambda`.
    pub fn lambda(&self) -> f64 {
        self.params[0]
    }

    /// The deletion rate `mu`.
    pub fn mu(&self) -> f64 {
        self.params[1]
    }

    /// The fragment length parameter `r`.
    pub fn r(&self) -> f64 {
        self.params[2]
    }
}

impl TransducerModel for TKF92Transducer {
    fn machine(&self, time: f64) -> PairMachine {
        let lambda = self.lambda();
        let mu = self.mu();
        let ln_beta = ln_beta(lambda, mu, time);
        let ln_h1 = ln_h1(lambda, mu, ln_beta, time);
        let ln_n0 = ln_n0(mu, ln_beta);
        let ln_insertion = lambda.ln() + ln_beta + self.ln_one_minus_r_over_r;
        let ln_eta = eta(lambda, mu, ln_beta, time);
        let ln_r = self.ln_r;
        // Immortal-link factor of the child sequence (see TKF links model). It is
        // a per-edge constant, so adding it to every start (and to the empty path)
        // multiplies the whole edge score by `1 - lambda * beta` exactly once.
        let ln_immortal_link = ln_i1(lambda, ln_beta);

        // states: 0 = Match, 1 = Insert, 2 = Delete
        let factors = [ln_h1, ln_insertion, ln_n0];
        let class = vec![PairState::Match, PairState::Insert, PairState::Delete];
        let ln_start = vec![
            ln_immortal_link + ln_r + factors[0],
            ln_immortal_link + ln_r + factors[1],
            ln_immortal_link + ln_r + factors[2],
        ];
        let ln_end = vec![0.0; 3];
        let ln_start_to_end = ln_immortal_link;

        PairMachine::from_fn(
            class,
            ln_start,
            ln_end,
            |src, dest| {
                let base = if src == dest {
                    ln_r + factors[src].exp().ln_1p()
                } else {
                    ln_r + factors[dest]
                };
                // insertion immediately following a deletion
                if src == 2 && dest == 1 {
                    base + ln_eta
                } else {
                    base
                }
            },
            ln_start_to_end,
        )
    }

    fn ln_root_prior(&self, root_len: usize) -> f64 {
        // TKF92 root length distribution: the number of fragments is geometric
        // (parameter `1 - lambda/mu`), each fragment has a geometric length
        // (parameter `1 - r`), and the root contains at least one fragment.
        // Marginalising out the number of fragments gives a geometric
        // distribution on the length m >= 1:
        //     P(l = m) = p * (1 - p)^(m - 1),   p = (1 - lambda/mu) * (1 - r).
        // An empty root corresponds to the immortal link not spawning a fragment,
        // which has probability `1 - lambda/mu`.
        if root_len == 0 {
            return (1.0 - self.lambda() / self.mu()).ln();
        }
        let p = (1.0 - self.lambda() / self.mu()) * (1.0 - self.r());
        p.ln() + (root_len as f64 - 1.0) * (1.0 - p).ln()
    }

    fn params(&self) -> &[f64] {
        &self.params
    }

    fn set_param(&mut self, idx: usize, value: f64) {
        self.params[idx] = value;
        if idx == 2 {
            self.ln_r = value.ln();
            self.ln_one_minus_r_over_r = (-value).ln_1p() - value.ln();
        }
    }

    fn param_range(&self, idx: usize) -> ParamRange {
        match idx {
            0 => (f64::EPSILON, self.mu() - f64::EPSILON),
            1 => (self.lambda() + f64::EPSILON, f64::MAX),
            2 => PARAM_RANGE_UNIT_INTERVAL_EXCLUSIVE,
            _ => panic!("invalid TKF92 parameter index: {idx}"),
        }
    }
}

impl Display for TKF92Transducer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "TKF92 transducer with lambda = {}, mu = {}, r = {}",
            self.lambda(),
            self.mu(),
            self.r()
        )
    }
}

/// Validates `lambda` and `mu`, replacing invalid values by defaults.
fn validate_lambda_mu(params: &mut [f64]) {
    let lambda = params[0];
    let mu = params[1];
    if lambda <= 0.0 && mu <= 0.0 {
        params[0] = DEFAULT_LAMBDA;
        params[1] = DEFAULT_MU;
    } else if lambda <= 0.0 {
        params[0] = 0.9 * mu;
    } else if mu <= lambda {
        params[1] = lambda / 0.9;
    }
}

/// Validates `r`, replacing invalid values by the default.
fn validate_r(params: &mut [f64]) {
    if params[2] <= 0.0 || params[2] >= 1.0 {
        params[2] = DEFAULT_R;
    }
}

/// Returns `ln(1 - exp(x))` in a numerically stable way for `x <= 0`.
fn ln1mexp(x: f64) -> f64 {
    assert!(x <= 0.0, "ln1mexp is only defined for x <= 0 but x is {x}");
    if x < -std::f64::consts::LN_2 {
        (-x.exp()).ln_1p()
    } else {
        (-x.exp_m1()).ln()
    }
}

/// Returns `ln(beta(t))` for a branch of length `t`.
fn ln_beta(lambda: f64, mu: f64, time: f64) -> f64 {
    let expo = (lambda - mu) * time;
    let term1 = ln1mexp(expo);
    let ln_ratio = expo + lambda.ln() - mu.ln();
    let term2 = mu.ln() + ln1mexp(ln_ratio);
    term1 - term2
}

/// Returns `ln(p''_1)`, the immortal-link insertion factor.
fn ln_i1(lambda: f64, ln_beta: f64) -> f64 {
    ln1mexp(ln_beta + lambda.ln())
}

/// Returns `ln(p_1)`, the homologous character survival factor.
fn ln_h1(lambda: f64, mu: f64, ln_beta: f64, time: f64) -> f64 {
    -mu * time + ln_i1(lambda, ln_beta)
}

/// Returns `ln(p'_0)`, the deletion factor.
fn ln_n0(mu: f64, ln_beta: f64) -> f64 {
    let x = mu.ln() + ln_beta;
    if x > 0.0 {
        0.0
    } else {
        x
    }
}

/// Returns the `eta` correction used when an insertion follows a deletion.
fn eta(lambda: f64, mu: f64, ln_beta: f64, time: f64) -> f64 {
    if time == 0.0 {
        return -std::f64::consts::LN_2;
    }
    u(lambda, mu, time) + ln_i1(lambda, ln_beta) - ln_n0(mu, ln_beta) - lambda.ln() - ln_beta
}

/// Returns `ln(1 - e^{-mu*t} - mu*beta)`.
fn u(lambda: f64, mu: f64, time: f64) -> f64 {
    let critical = (-lambda * time).exp() == 1.0
        || (-mu * time).exp() == 1.0
        || ((lambda - mu) * time).exp() == 1.0
        || ((mu - lambda) - mu * (-lambda * time).exp() + lambda * (-mu * time).exp()).abs()
            <= X86_CRITICAL_THRESHOLD_U;
    if critical && time < SHORT_TIME_U {
        return lambda.ln() + mu.ln() + 2.0 * time.ln() - 2.0f64.ln()
            + (-(lambda + 4.0 * mu) * time / 3.0).ln_1p();
    }
    let term1 = (lambda - mu) * time;
    let term2 = ((mu - lambda) - mu * (-lambda * time).exp() + lambda * (-mu * time).exp()).ln();
    let term3 = -(mu - lambda * ((lambda - mu) * time).exp()).ln();
    term1 + term2 + term3
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use approx::assert_relative_eq;

    use super::*;

    #[test]
    fn machine_has_three_emitting_states() {
        let model = TKF92Transducer::new(&[1.0, 1.1, 0.5]);
        let machine = model.machine(1.0);
        assert_eq!(machine.n_states(), 3);
        assert_eq!(machine.class(0), PairState::Match);
        assert_eq!(machine.class(1), PairState::Insert);
        assert_eq!(machine.class(2), PairState::Delete);
    }

    #[test]
    fn machine_weights_are_finite() {
        let model = TKF92Transducer::new(&[1.0, 1.1, 0.5]);
        let machine = model.machine(0.3);
        for src in 0..machine.n_states() {
            assert!(machine.ln_start(src).is_finite());
            assert!(machine.ln_end(src).is_finite());
            for dest in 0..machine.n_states() {
                assert!(machine.ln_trans(src, dest).is_finite());
            }
        }
    }

    #[test]
    fn insert_after_delete_includes_eta() {
        let model = TKF92Transducer::new(&[1.0, 1.1, 0.5]);
        let time = 0.7;
        let machine = model.machine(time);
        let ln_beta = ln_beta(model.lambda(), model.mu(), time);
        let ln_eta = eta(model.lambda(), model.mu(), ln_beta, time);
        // D -> I should differ from the baseline other-state transition by eta.
        assert_relative_eq!(
            machine.ln_trans(2, 1),
            machine.ln_trans(0, 1) + ln_eta,
            epsilon = 1e-12
        );
    }

    #[test]
    fn immortal_link_term_is_applied() {
        let model = TKF92Transducer::new(&[1.0, 1.1, 0.5]);
        let time = 0.7;
        let machine = model.machine(time);
        let ln_beta = ln_beta(model.lambda(), model.mu(), time);
        let ln_immortal = ln_i1(model.lambda(), ln_beta);
        assert!(ln_immortal < 0.0);
        // The empty pairwise alignment contributes exactly the immortal-link term.
        assert_relative_eq!(machine.ln_start_to_end(), ln_immortal, epsilon = 1e-12);
        // Every start includes the immortal-link term once.
        let expected_match =
            ln_immortal + model.ln_r + ln_h1(model.lambda(), model.mu(), ln_beta, time);
        assert_relative_eq!(machine.ln_start(0), expected_match, epsilon = 1e-12);
    }

    fn binomial(n: usize, k: usize) -> f64 {
        let mut result = 1.0;
        for i in 0..k {
            result *= (n - i) as f64 / (i + 1) as f64;
        }
        result
    }

    #[test]
    fn root_length_prior_matches_fragment_mixture() {
        let model = TKF92Transducer::new(&[1.0, 1.1, 0.5]);
        let q = model.lambda() / model.mu();
        let r = model.r();
        let p = (1.0 - q) * (1.0 - r);
        for m in 1..8usize {
            let mut mixture = 0.0;
            for n in 1..=m {
                mixture += (1.0 - q)
                    * q.powi((n - 1) as i32)
                    * binomial(m - 1, n - 1)
                    * (1.0 - r).powi(n as i32)
                    * r.powi((m - n) as i32);
            }
            let closed = p * (1.0 - p).powi((m - 1) as i32);
            assert_relative_eq!(mixture, closed, epsilon = 1e-12);
            assert_relative_eq!(model.ln_root_prior(m).exp(), closed, epsilon = 1e-12);
        }
        assert_relative_eq!(
            model.ln_root_prior(0),
            (1.0 - model.lambda() / model.mu()).ln(),
            epsilon = 1e-12
        );
    }
}
