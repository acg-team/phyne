//! Core types for finite pair transducers used in evolutionary indel models.
//!
//! An [`EdgeMachine`] is a conditionally-normalised pair HMM (a transducer) that
//! reads a parent sequence and emits a child sequence. It is built for a fixed
//! branch length by a [`TransducerModel`](crate::transducer::TransducerModel) and
//! then scored column by column by
//! [`ln_path_score`](crate::transducer::ln_path_score).

/// The emission class of a transducer state, i.e. which of the two sequences the
/// state emits a character for. There are no silent states.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PairState {
    /// Both the parent and the child emit a character (a homology/match column).
    Match,
    /// Only the child emits a character (an insertion in the descendant).
    Insert,
    /// Only the parent emits a character (a deletion in the descendant).
    Delete,
}

impl PairState {
    /// Determines the [`PairState`] from the presence of a character at the same
    /// column in the parent and child sequences. Returns `None` for a both-gap
    /// column, which can be dropped from a pairwise alignment.
    pub fn from_presence(parent_has_char: bool, child_has_char: bool) -> Option<Self> {
        match (parent_has_char, child_has_char) {
            (true, true) => Some(PairState::Match),
            (false, true) => Some(PairState::Insert),
            (true, false) => Some(PairState::Delete),
            (false, false) => None,
        }
    }
}

/// A concrete, time-parameterised pair transducer for one edge.
///
/// Holds the log-space start, transition and end weights over a finite set of
/// emitting states. All weights are natural logarithms; [`f64::NEG_INFINITY`]
/// denotes a forbidden transition. The transition matrix is stored row-major and
/// is indexed by state indices, where the emission class of a state is given by
/// [`EdgeMachine::class`].
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeMachine {
    class: Vec<PairState>,
    /// `ln_start[state]` = log weight of emitting the first column in `state`.
    ln_start: Vec<f64>,
    /// Row-major `n_states x n_states` log transition matrix.
    ln_trans: Vec<f64>,
    /// `ln_end[state]` = log weight of finishing from `state`.
    ln_end: Vec<f64>,
    /// Log weight of the empty pairwise alignment (start directly to end).
    ln_start_to_end: f64,
}

impl EdgeMachine {
    /// Creates a machine from its parts.
    ///
    /// # Panics
    /// Panics if the dimensions are inconsistent, i.e. if `ln_start`/`ln_end` do
    /// not have length `class.len()`, or `ln_trans` is not `n_states * n_states`.
    pub fn new(
        class: Vec<PairState>,
        ln_start: Vec<f64>,
        ln_trans: Vec<f64>,
        ln_end: Vec<f64>,
        ln_start_to_end: f64,
    ) -> Self {
        let n = class.len();
        assert!(n > 0, "a transducer machine must have at least one state");
        assert_eq!(ln_start.len(), n, "ln_start must have length n_states");
        assert_eq!(ln_end.len(), n, "ln_end must have length n_states");
        assert_eq!(
            ln_trans.len(),
            n * n,
            "ln_trans must be a dense n_states x n_states matrix"
        );
        EdgeMachine {
            class,
            ln_start,
            ln_trans,
            ln_end,
            ln_start_to_end,
        }
    }

    /// Creates a machine from a transition-weight closure, which is evaluated for
    /// every ordered pair of states. This avoids having to build the row-major
    /// matrix by hand.
    pub fn from_fn<F>(
        class: Vec<PairState>,
        ln_start: Vec<f64>,
        ln_end: Vec<f64>,
        ln_trans: F,
        ln_start_to_end: f64,
    ) -> Self
    where
        F: Fn(usize, usize) -> f64,
    {
        let n = class.len();
        let mut matrix = vec![f64::NEG_INFINITY; n * n];
        for src in 0..n {
            for dest in 0..n {
                matrix[src * n + dest] = ln_trans(src, dest);
            }
        }
        Self::new(class, ln_start, matrix, ln_end, ln_start_to_end)
    }

    /// The number of states.
    pub fn n_states(&self) -> usize {
        self.class.len()
    }

    /// The emission class of `state`.
    pub fn class(&self, state: usize) -> PairState {
        self.class[state]
    }

    /// Log weight of emitting the first column in `state`.
    pub fn ln_start(&self, state: usize) -> f64 {
        self.ln_start[state]
    }

    /// Log transition weight from `src` to `dest`.
    pub fn ln_trans(&self, src: usize, dest: usize) -> f64 {
        self.ln_trans[src * self.n_states() + dest]
    }

    /// Log weight of finishing from `state`.
    pub fn ln_end(&self, state: usize) -> f64 {
        self.ln_end[state]
    }

    /// Log weight of the empty pairwise alignment.
    pub fn ln_start_to_end(&self) -> f64 {
        self.ln_start_to_end
    }
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use super::*;

    #[test]
    fn pair_state_from_presence() {
        assert_eq!(PairState::from_presence(true, true), Some(PairState::Match));
        assert_eq!(
            PairState::from_presence(false, true),
            Some(PairState::Insert)
        );
        assert_eq!(
            PairState::from_presence(true, false),
            Some(PairState::Delete)
        );
        assert_eq!(PairState::from_presence(false, false), None);
    }

    #[test]
    fn pair_machine_from_fn_matches_new() {
        let class = vec![PairState::Match, PairState::Insert, PairState::Delete];
        let ln_start = vec![-1.0, -2.0, -3.0];
        let ln_end = vec![-0.5, -0.6, -0.7];
        let by_fn = EdgeMachine::from_fn(
            class.clone(),
            ln_start.clone(),
            ln_end.clone(),
            |s, d| -((s * 3 + d) as f64),
            -9.0,
        );
        let matrix = vec![0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0];
        let by_new = EdgeMachine::new(class, ln_start, matrix, ln_end, -9.0);
        assert_eq!(by_fn, by_new);
    }

    #[test]
    #[should_panic]
    fn pair_machine_rejects_bad_dimensions() {
        EdgeMachine::new(
            vec![PairState::Match],
            vec![0.0, 0.0],
            vec![0.0],
            vec![0.0],
            0.0,
        );
    }
}
