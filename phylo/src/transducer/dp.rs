//! Generic dynamic programming over the columns of a pairwise alignment.

use crate::transducer::machine::{PairMachine, PairState};

/// How to accumulate over the hidden state paths of a transducer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Accum {
    /// Sum over hidden state paths (the forward algorithm). In log-space this is
    /// a `logsumexp`, yielding the marginal log-probability of the alignment.
    Forward,
    /// Keep only the best hidden state path (the Viterbi algorithm), i.e. decode.
    Viterbi,
}

/// Returns `ln(exp(a) + exp(b))` without overflow or underflow.
#[inline]
pub fn logsumexp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    hi + (lo - hi).exp().ln_1p()
}

#[inline]
fn combine(accum: Accum, a: f64, b: f64) -> f64 {
    match accum {
        Accum::Forward => logsumexp(a, b),
        Accum::Viterbi => a.max(b),
    }
}

/// Computes the log score of a pairwise alignment, given as the sequence of
/// [`PairState`] columns (both-gap columns already removed), under `machine`.
///
/// For [`Accum::Forward`] this is the marginal log-probability over all hidden
/// state paths that emit exactly these columns; for [`Accum::Viterbi`] it is the
/// log score of the single best such path.
pub fn ln_path_score(machine: &PairMachine, columns: &[PairState], accum: Accum) -> f64 {
    if columns.is_empty() {
        return machine.ln_start_to_end();
    }
    let n = machine.n_states();
    let mut current = vec![f64::NEG_INFINITY; n];
    for (state, value) in current.iter_mut().enumerate() {
        if machine.class(state) == columns[0] {
            *value = machine.ln_start(state);
        }
    }
    for &column in &columns[1..] {
        let mut next = vec![f64::NEG_INFINITY; n];
        for (dest, dest_value) in next.iter_mut().enumerate() {
            if machine.class(dest) != column {
                continue;
            }
            let mut acc = f64::NEG_INFINITY;
            for (src, &src_value) in current.iter().enumerate() {
                if src_value == f64::NEG_INFINITY {
                    continue;
                }
                acc = combine(accum, acc, src_value + machine.ln_trans(src, dest));
            }
            *dest_value = acc;
        }
        current = next;
    }
    let mut total = f64::NEG_INFINITY;
    for (state, &value) in current.iter().enumerate() {
        if value == f64::NEG_INFINITY {
            continue;
        }
        total = combine(accum, total, value + machine.ln_end(state));
    }
    total
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use approx::assert_relative_eq;

    use super::*;

    /// Reference implementation that explicitly enumerates all hidden state paths.
    fn brute_force(machine: &PairMachine, columns: &[PairState], accum: Accum) -> f64 {
        fn recurse(
            machine: &PairMachine,
            columns: &[PairState],
            idx: usize,
            previous: Option<usize>,
            accum: Accum,
        ) -> f64 {
            if idx == columns.len() {
                return match previous {
                    None => machine.ln_start_to_end(),
                    Some(state) => machine.ln_end(state),
                };
            }
            let mut total = f64::NEG_INFINITY;
            for state in 0..machine.n_states() {
                if machine.class(state) != columns[idx] {
                    continue;
                }
                let step = match previous {
                    None => machine.ln_start(state),
                    Some(prev) => machine.ln_trans(prev, state),
                };
                if step == f64::NEG_INFINITY {
                    continue;
                }
                let rest = recurse(machine, columns, idx + 1, Some(state), accum);
                if rest == f64::NEG_INFINITY {
                    continue;
                }
                total = combine(accum, total, step + rest);
            }
            total
        }
        recurse(machine, columns, 0, None, accum)
    }

    fn test_machine() -> PairMachine {
        let class = vec![PairState::Match, PairState::Insert, PairState::Delete];
        let ln_start = vec![0.8f64.ln(), 0.1f64.ln(), 0.1f64.ln()];
        let ln_end = vec![0.9f64.ln(), 0.05f64.ln(), 0.05f64.ln()];
        let transitions: [[f64; 3]; 3] = [[0.7, 0.2, 0.1], [0.5, 0.4, 0.1], [0.6, 0.3, 0.1]];
        PairMachine::from_fn(
            class,
            ln_start,
            ln_end,
            |src, dest| transitions[src][dest].ln(),
            0.01f64.ln(),
        )
    }

    #[test]
    fn ln_path_score_matches_brute_force_forward() {
        let machine = test_machine();
        let cases = [
            vec![],
            vec![PairState::Match],
            vec![PairState::Insert],
            vec![PairState::Delete],
            vec![PairState::Match, PairState::Insert, PairState::Match],
            vec![PairState::Delete, PairState::Delete],
            vec![PairState::Insert, PairState::Delete, PairState::Match],
            vec![
                PairState::Match,
                PairState::Match,
                PairState::Insert,
                PairState::Delete,
                PairState::Match,
            ],
        ];
        for columns in cases {
            assert_relative_eq!(
                ln_path_score(&machine, &columns, Accum::Forward),
                brute_force(&machine, &columns, Accum::Forward)
            );
            assert_relative_eq!(
                ln_path_score(&machine, &columns, Accum::Viterbi),
                brute_force(&machine, &columns, Accum::Viterbi)
            );
        }
    }

    #[test]
    fn viterbi_is_at_most_forward() {
        let machine = test_machine();
        let columns = vec![
            PairState::Match,
            PairState::Insert,
            PairState::Match,
            PairState::Delete,
            PairState::Match,
        ];
        assert!(
            ln_path_score(&machine, &columns, Accum::Viterbi)
                <= ln_path_score(&machine, &columns, Accum::Forward)
        );
    }

    #[test]
    fn logsumexp_handles_infinities_and_order() {
        assert_eq!(logsumexp(f64::NEG_INFINITY, 3.0), 3.0);
        assert_eq!(logsumexp(3.0, f64::NEG_INFINITY), 3.0);
        assert_relative_eq!(
            logsumexp(-2.0f64.ln(), -2.0f64.ln()),
            -0.0f64,
            epsilon = 1e-12
        );
        assert_relative_eq!(logsumexp(1.0, 2.0), logsumexp(2.0, 1.0));
    }

    #[test]
    fn deterministic_machine_behaves_like_single_path() {
        // A machine whose only reachable path for a valid column sequence is unique
        // should give the same score for Forward and Viterbi.
        let class = vec![PairState::Match];
        let machine =
            PairMachine::from_fn(class, vec![(-1.0f64)], vec![(-2.0f64)], |_, _| -0.5, 0.0);
        let columns = vec![PairState::Match; 4];
        let expected = -1.0 + (-0.5) * 3.0 - 2.0;
        assert_relative_eq!(ln_path_score(&machine, &columns, Accum::Forward), expected);
        assert_relative_eq!(ln_path_score(&machine, &columns, Accum::Viterbi), expected);
    }
}
