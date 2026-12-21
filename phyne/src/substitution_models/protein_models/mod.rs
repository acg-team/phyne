use std::fmt::Display;

use approx::relative_eq;
use nalgebra::DMatrix;

use crate::alphabets::{Alphabet, AMINOACID_INDEX};
use crate::evolutionary_models::{FreqVector, RateMatrix};
use crate::optimisers::{ParamRange, PARAM_RANGE_DUMMY};
use crate::substitution_models::{QMatrix, QMatrixMaker, FREQUENCY_EPSILON};
use crate::{bail, frequencies, Result};

pub(crate) mod protein_generics;
pub(crate) use protein_generics::*;

const PROTEIN_N: usize = 20;

pub fn make_exchangeability(lower_triangle: &ProteinExchLowerTriangle) -> ProteinExch {
    let mut exch = [0.0; 400];
    let mut idx = 0;
    for i in 1..20 {
        for j in 0..i {
            exch[i * 20 + j] = lower_triangle[idx];
            exch[j * 20 + i] = lower_triangle[idx];
            idx += 1;
        }
    }
    exch
}

fn make_protein_q(exchangeability: &RateMatrix, freqs: &FreqVector) -> RateMatrix {
    let mut q = exchangeability * RateMatrix::from_diagonal(freqs);
    for i in 0..PROTEIN_N {
        q[(i, i)] = -q.row(i).sum();
    }
    let scaler = -1.0 / q.diagonal().component_mul(freqs).sum();
    q.scale_mut(scaler);
    q
}

fn validate_protein_frequencies(freqs: &FreqVector) -> Result<()> {
    if freqs.len() != PROTEIN_N {
        bail!(
            SubstitutionModel,
            FrequencyCount,
            "protein",
            PROTEIN_N,
            freqs.len()
        );
    } else if freqs.iter().any(|x| *x < 0.0) {
        bail!(SubstitutionModel, NegativeFrequency, "protein");
    } else if !relative_eq!(
        freqs.iter().sum::<f64>().abs(),
        1.0,
        epsilon = FREQUENCY_EPSILON
    ) {
        bail!(SubstitutionModel, FrequencySum, "protein");
    } else if freqs.iter().filter(|x| **x == 0.0).count() == PROTEIN_N - 1 {
        bail!(SubstitutionModel, DegenerateFrequencies, "protein");
    }
    Ok(())
}

macro_rules! define_protein_model {
    ($name:ident, $pi:ident, $exch:expr) => {
        #[derive(Clone, Debug, PartialEq)]
        #[allow(clippy::upper_case_acronyms)]
        pub struct $name {
            freqs: FreqVector,
            q: RateMatrix,
            exchangeability: DMatrix<f64>,
        }

        impl Default for $name {
            fn default() -> Self {
                let freqs = frequencies!($pi.as_slice());
                let exchangeability = RateMatrix::from_row_slice(PROTEIN_N, PROTEIN_N, &$exch);
                let q = make_protein_q(&exchangeability, &freqs);
                $name {
                    freqs,
                    q,
                    exchangeability,
                }
            }
        }

        impl QMatrixMaker for $name {
            fn create(freqs: &[f64], params: &[f64]) -> Result<$name> {
                let freqs = frequencies!(freqs);
                validate_protein_frequencies(&freqs)?;

                if !params.is_empty() {
                    bail!(
                        SubstitutionModel,
                        ParameterCount,
                        stringify!($name),
                        0,
                        params.len()
                    );
                }

                let exchangeability = RateMatrix::from_row_slice(PROTEIN_N, PROTEIN_N, &$exch);
                let q = make_protein_q(&exchangeability, &freqs);
                Ok($name {
                    freqs,
                    q,
                    exchangeability,
                })
            }
        }

        impl QMatrix for $name {
            fn new(freqs: &[f64], params: &[f64]) -> Result<$name> {
                let freqs = frequencies!(freqs);
                validate_protein_frequencies(&freqs)?;

                if !params.is_empty() {
                    bail!(
                        SubstitutionModel,
                        ParameterCount,
                        stringify!($name),
                        0,
                        params.len()
                    );
                }

                let exchangeability = RateMatrix::from_row_slice(PROTEIN_N, PROTEIN_N, &$exch);
                let q = make_protein_q(&exchangeability, &freqs);
                Ok($name {
                    freqs,
                    q,
                    exchangeability,
                })
            }
            fn name() -> &'static str {
                stringify!($name)
            }
            fn q(&self) -> &RateMatrix {
                &self.q
            }

            fn freqs(&self) -> &FreqVector {
                &self.freqs
            }

            fn set_freqs(&mut self, freqs: FreqVector) -> Result<()> {
                validate_protein_frequencies(&freqs)?;
                self.freqs = freqs;
                self.q = make_protein_q(&self.exchangeability, &self.freqs);
                Ok(())
            }

            fn param_count() -> usize {
                0
            }

            fn param_range(_: usize) -> ParamRange {
                PARAM_RANGE_DUMMY
            }

            fn set_param(&mut self, param: usize, value: f64) -> Result<()> {
                Self::validate_param(param, value)
            }

            fn params(&self) -> &[f64] {
                &[]
            }

            fn n() -> usize {
                PROTEIN_N
            }

            fn rate(&self, i: u8, j: u8) -> f64 {
                self.q[(AMINOACID_INDEX[i as usize], AMINOACID_INDEX[j as usize])]
            }

            fn alphabet() -> &'static Alphabet {
                Alphabet::protein()
            }
        }

        impl Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(
                    f,
                    "{} with [pi = {:?}]",
                    Self::name(),
                    self.freqs().as_slice()
                )
            }
        }
    };
}

define_protein_model!(WAG, WAG_PI, WAG_EXCH);
define_protein_model!(HIVB, HIVB_PI, make_exchangeability(&HIVB_EXCH_LOWER_TRIAG));
define_protein_model!(BLOSUM, BLOSUM_PI, BLOSUM_EXCH);

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod tests {
    use assert_matches::assert_matches;
    use rstest::rstest;

    use crate::{frequencies, Error, SubstitutionModelError};

    use super::*;

    #[rstest]
    #[case::negative_sum_1(&[
        -10.0, 10.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    ])]
    #[case::all_negative(&[-0.1; 20])]
    #[case::one_negative_sum_1(&[-0.1, 0.5, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])]
    fn negative_frequencies(#[case] freqs: &[f64]) {
        assert_matches!(
            validate_protein_frequencies(&frequencies!(freqs)),
            Err(Error::SubstitutionModel(
                SubstitutionModelError::NegativeFrequency { .. }
            ))
        );
    }

    #[rstest]
    #[case::too_few_but_sum_1(&[1.0/19.0; 19])]
    #[case::valid_dna(&[1.0/4.0; 4])]
    #[case::too_few(&[0.1, 0.4, 0.0])]
    #[case::empty(&[])]
    #[case::one_too_many_but_sum_1(&[1.0/21.0; 21])]
    #[case::too_many(&[0.1; 30])]
    fn wrong_number_of_frequencies(#[case] freqs: &[f64]) {
        match validate_protein_frequencies(&frequencies!(freqs)) {
            Err(Error::SubstitutionModel(SubstitutionModelError::FrequencyCount {
                name,
                actual,
                expected,
            })) => {
                assert_eq!(name, "protein");
                assert_eq!(actual, freqs.len());
                assert_eq!(expected, 20);
            }
            _ => panic!(
                "Expected FrequencyCount error for protein with actual = {} and expected = 20",
                freqs.len()
            ),
        }
    }

    #[rstest]
    #[case::sum_below_1(&[0.001; 20])]
    #[case::sum_above_1(&[0.1; 20])]
    #[case::sum_above_1_large(&[1.1; 20])]
    fn frequencies_dont_sum_to_1(#[case] freqs: &[f64]) {
        match validate_protein_frequencies(&frequencies!(freqs)) {
            Err(Error::SubstitutionModel(SubstitutionModelError::FrequencySum { name })) => {
                assert_eq!(name, "protein");
            }
            _ => panic!("Expected FrequencySum error for protein"),
        }
    }

    #[test]
    fn degenerate_frequencies() {
        for i in 0..PROTEIN_N {
            let mut degenerate_freqs = vec![0.0; PROTEIN_N];
            degenerate_freqs[i] = 1.0;

            match validate_protein_frequencies(&frequencies!(&degenerate_freqs)) {
                Err(Error::SubstitutionModel(SubstitutionModelError::DegenerateFrequencies {
                    name,
                })) => {
                    assert_eq!(name, "protein");
                }
                _ => panic!("Expected DegenerateFrequencies error for proteins"),
            }
        }
    }

    #[test]
    fn wag_default_params() {
        let model = WAG::default();
        assert_eq!(model.freqs().as_slice(), WAG_PI.as_slice());
        assert!(model.params().is_empty());
        assert_eq!(model.params().len(), WAG::param_count());
    }

    #[rstest]
    #[case::one_parameter(&[0.01; 1])]
    #[case::four_parameters(&[0.1; 4])]
    #[case::ten_parameters(&[1.1; 10])]
    fn wag_too_many_params(#[case] params: &[f64]) {
        let error = WAG::new(&[1.0 / 20.0; 20], params).unwrap_err();
        assert_matches!(
            error,
            Error::SubstitutionModel(SubstitutionModelError::ParameterCount {
                name,
                actual,
                expected,
            }) if name == "WAG" && actual == params.len() && expected == 0
        );
    }

    #[test]
    fn hivb_default_params() {
        let model = HIVB::default();
        assert_eq!(model.freqs().as_slice(), HIVB_PI.as_slice());
        assert!(model.params().is_empty());
        assert_eq!(model.params().len(), HIVB::param_count());
    }

    #[rstest]
    #[case::one_parameter(&[0.01; 1])]
    #[case::four_parameters(&[0.1; 4])]
    #[case::ten_parameters(&[1.1; 10])]
    fn hivb_too_many_params(#[case] params: &[f64]) {
        let error = HIVB::new(&[1.0 / 20.0; 20], params).unwrap_err();
        assert_matches!(
            error,
            Error::SubstitutionModel(SubstitutionModelError::ParameterCount {
                name,
                actual,
                expected,
            }) if name == "HIVB" && actual == params.len() && expected == 0
        );
    }

    #[test]
    fn blosum_default_params() {
        let model = BLOSUM::default();
        assert_eq!(model.freqs().as_slice(), BLOSUM_PI.as_slice());
        assert!(model.params().is_empty());
        assert_eq!(model.params().len(), BLOSUM::param_count());
    }

    #[rstest]
    #[case::one_parameter(&[0.01; 1])]
    #[case::four_parameters(&[0.1; 4])]
    #[case::ten_parameters(&[1.1; 10])]
    fn blosum_too_many_params(#[case] params: &[f64]) {
        let error = BLOSUM::new(&[1.0 / 20.0; 20], params).unwrap_err();
        assert_matches!(
            error,
            Error::SubstitutionModel(SubstitutionModelError::ParameterCount {
                name,
                actual,
                expected,
            }) if name == "BLOSUM" && actual == params.len() && expected == 0
        );
    }
}
