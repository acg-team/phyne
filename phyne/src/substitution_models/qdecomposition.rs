use super::QMatrix;
use crate::bug;
use nalgebra::{DMatrix, DVector};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Decomposition {
    left: DMatrix<f64>,
    right: DMatrix<f64>,
    eigenvalues: DVector<f64>,
}

impl Decomposition {
    pub(crate) fn new<Q: QMatrix>(qmatrix: &Q) -> Decomposition {
        let freqs = qmatrix.freqs();
        let q = qmatrix.q();
        let sqrt_pi = freqs.map(|pi| pi.sqrt());
        let n = freqs.len();
        let symmetric = DMatrix::from_fn(n, n, |i, j| q[(i, j)] * sqrt_pi[i] / sqrt_pi[j]);

        let (u, eigenvalues) = jacobi_eigen(symmetric);

        Self {
            left: DMatrix::from_fn(n, n, |i, k| u[(i, k)] / sqrt_pi[i]),
            right: DMatrix::from_fn(n, n, |k, j| u[(j, k)] * sqrt_pi[j]),
            eigenvalues,
        }
    }

    pub(super) fn exp(&self, time: f64) -> DMatrix<f64> {
        let mut scaled_left = self.left.clone();

        for (k, &lambda) in self.eigenvalues.iter().enumerate() {
            scaled_left
                .column_mut(k)
                .scale_mut((lambda * time).exp_m1());
        }

        let mut p = scaled_left * &self.right;

        for i in 0..p.nrows() {
            p[(i, i)] += 1.0;
        }

        p
    }
}

/// Diagonalizes a symmetric matrix and returns its eigenvectors and eigenvalues.
fn jacobi_eigen(mut sym: DMatrix<f64>) -> (DMatrix<f64>, DVector<f64>) {
    let n = sym.nrows();
    let mut u = DMatrix::<f64>::identity(n, n);

    // Normalize the matrix for numerical stability.
    let scale = sym.amax();
    sym /= scale;

    // Performs sweeps until convergence. Aborts if it does not converge within an arbitrary 64 iterations.
    for _ in 0..64 {
        let mut changed = false;

        // Sweep over all off-diagonal elements.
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

/// Eliminates sym[(p, r)] and updates the eigenvector matrix.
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
