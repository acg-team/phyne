use super::QMatrix;
use crate::bug;
use nalgebra::{DMatrix, DVector};

#[derive(Clone, Debug, PartialEq)]

/// Spectral decomposition of a reversible substitution rate matrix `Q`.
///
/// Assumes that `Q` is time-reversible with respect to a strictly positive
/// stationary distribution `π`, satisfying the detailed balance condition
/// `π[i] * Q[i, j] = π[j] * Q[j, i]`.
///
/// Let `D = diag(π)`. Reversibility ensures that the similarity transform
/// `S = D^(1/2) Q D^(-1/2)` is symmetric and therefore admits an orthogonal
/// eigendecomposition `S = U Λ Uᵀ`.
///
/// The resulting decomposition `Q = L Λ R` is stored to allow efficient
/// computation of transition probability matrices for different branch lengths.
pub(crate) struct Decomposition {
    /// Matrix of right eigenvectors `L = D^(-1/2) U`.
    eigenvectors: DMatrix<f64>,
    /// Inverse eigenvector matrix `R = Uᵀ D^(1/2)`.
    eigenvectors_inv: DMatrix<f64>,
    /// Eigenvalues of `Q`, corresponding to the diagonal entries of `Λ`.
    eigenvalues: DVector<f64>,
}

impl Decomposition {
    /// Computes the spectral decomposition of a reversible rate matrix.
    ///
    /// Transforms `Q` into a symmetric matrix using its stationary frequencies,
    /// diagonalizes it using the cyclic Jacobi algorithm, and transforms the
    /// eigenvectors back to the original basis.
    ///
    /// Assumes that all stationary frequencies are strictly positive and that
    /// `Q` satisfies detailed balance. These conditions are not checked here.
    pub(crate) fn new<Q: QMatrix>(qmatrix: &Q) -> Decomposition {
        let freqs = qmatrix.freqs();
        let q = qmatrix.q();
        let sqrt_pi = freqs.map(|pi| pi.sqrt());
        let n = freqs.len();
        // Construct the symmetric matrix S = D^(1/2) Q D^(-1/2).
        let symmetric = DMatrix::from_fn(n, n, |i, j| q[(i, j)] * sqrt_pi[i] / sqrt_pi[j]);

        let (u, eigenvalues) = jacobi_eigen(symmetric);

        Self {
            eigenvectors: DMatrix::from_fn(n, n, |i, k| u[(i, k)] / sqrt_pi[i]),
            eigenvectors_inv: DMatrix::from_fn(n, n, |k, j| u[(j, k)] * sqrt_pi[j]),
            eigenvalues,
        }
    }

    /// Computes the transition probability matrix `P(t) = exp(Qt)` for a
    /// finite, non-negative branch length `t`.
    ///
    /// Since `LR = I`, the matrix exponential can be expressed as
    /// `P(t) = I + L (exp(Λt) - I) R`.
    ///
    /// Computing the diagonal entries of `exp(Λt) - I` using [`f64::exp_m1`]
    /// reduces numerical cancellation for short branch lengths, where
    /// `P(t)` is close to the identity matrix.
    pub(super) fn exp(&self, time: f64) -> DMatrix<f64> {
        let mut scaled_left = self.eigenvectors.clone();

        // Scale each eigenvector by exp(λt) - 1.
        for (k, &lambda) in self.eigenvalues.iter().enumerate() {
            scaled_left
                .column_mut(k)
                .scale_mut((lambda * time).exp_m1());
        }

        let mut p = scaled_left * &self.eigenvectors_inv;

        // Add the identity matrix.
        for i in 0..p.nrows() {
            p[(i, i)] += 1.0;
        }

        debug_assert!(
            p.iter().all(|&prob| prob.is_finite() && prob >= 0.0),
            "Invalid transition probability at t={time:e}: {p}"
        );
        debug_assert!(
            p.row_iter().all(|row| (row.sum() - 1.0).abs() < 1e-10),
            "Transition probabilities do not sum to 1 at t={time:e}: {p}"
        );

        p
    }
}

/// Computes the eigendecomposition of a real symmetric matrix using
/// the cyclic Jacobi algorithm.
///
/// Returns an orthogonal matrix `U` whose columns are eigenvectors and a
/// vector of corresponding eigenvalues `λ`, such that `S = U diag(λ) Uᵀ`.
///
/// Each sweep applies plane rotations to eliminate off-diagonal entries.
/// Convergence is reached when all off-diagonal entries of the normalized
/// matrix have absolute values no greater than [`f64::EPSILON`].
///
/// Assumes that the input matrix is square, symmetric and nonzero.
///
/// # Panics
///
/// Panics if the algorithm fails to converge within the sweep limit.
fn jacobi_eigen(mut sym: DMatrix<f64>) -> (DMatrix<f64>, DVector<f64>) {
    let n = sym.nrows();
    let mut u = DMatrix::<f64>::identity(n, n);

    // Normalize the matrix for numerical stability.
    let scale = sym.amax();
    sym /= scale;

    // Limit the number of sweeps to guard against non-convergence.
    const SWEEPING_LIMIT: i32 = 64;

    for _ in 0..SWEEPING_LIMIT {
        let mut changed = false;

        // Visit each off-diagonal pair once per sweep..
        for p in 0..n {
            for q in (p + 1)..n {
                if sym[(p, q)].abs() > f64::EPSILON {
                    jacobi_rotate(&mut sym, &mut u, p, q);
                    changed = true;
                }
            }
        }

        // Return eigenvalues at their original scale upon convergence.
        if !changed {
            return (u, sym.diagonal() * scale);
        }
    }
    bug!("Circular Jacobi was not able to converge");
}

/// Applies a Jacobi plane rotation to eliminate the symmetric off-diagonal
/// entries `sym[(p, q)]` and `sym[(q, p)]`.
///
/// Updates the symmetric matrix as `S ← Jᵀ S J` and accumulates the rotation
/// in the eigenvector matrix as `U ← U J`, where `J` is an orthogonal
/// rotation in the `(p, q)` plane.
///
/// Assumes that `p` and `q` are distinct and `sym[(p, q)]` is nonzero.
fn jacobi_rotate(sym: &mut DMatrix<f64>, u: &mut DMatrix<f64>, p: usize, q: usize) {
    // Compute numerically stable rotation parameters.

    // Off-diagonal element
    let b = sym[(p, q)];
    // half of diagonal difference
    let h = (sym[(q, q)] - sym[(p, p)]) * 0.5;
    // tangent of rotation angle
    let t = b / (h + h.hypot(b).copysign(h));
    // cosine of the rotation angle
    let c = 1.0 / 1.0_f64.hypot(t);
    // sine of the rotation angle
    let s = t * c;

    // Diagonalize the selected 2x2 block.
    sym[(p, p)] -= t * b;
    sym[(q, q)] += t * b;
    sym[(p, q)] = 0.0;
    sym[(q, p)] = 0.0;

    for i in 0..sym.nrows() {
        // Rotate remaining elements while preserving symmetry.
        if i != p && i != q {
            let x = sym[(i, p)];
            let y = sym[(i, q)];

            sym[(i, p)] = c * x - s * y;
            sym[(i, q)] = s * x + c * y;
            sym[(p, i)] = sym[(i, p)];
            sym[(q, i)] = sym[(i, q)];
        }

        // Accumulate the rotation in the eigenvector matrix.
        let x = u[(i, p)];
        let y = u[(i, q)];
        u[(i, p)] = c * x - s * y;
        u[(i, q)] = s * x + c * y;
    }
}
