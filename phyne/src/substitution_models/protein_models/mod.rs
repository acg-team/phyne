use std::fmt::Display;

use nalgebra::DMatrix;

use crate::alphabets::{Alphabet, AMINOACID_INDEX};
use crate::evolutionary_models::{FreqVector, RateMatrix};
use crate::optimisers::{ParamRange, PARAM_RANGE_DUMMY};
use crate::substitution_models::QMatrix;
use crate::{frequencies, Result};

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

        impl QMatrix for $name {
            fn new(freqs: &[f64], params: &[f64]) -> Result<$name> {
                let freqs = frequencies!(freqs);
                Self::validate_freqs(&freqs)?;

                Self::validate_parameters(params)?;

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
                Self::validate_freqs(&freqs)?;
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

    use crate::{Error, SubstitutionModelError};

    use super::*;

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

    fn assert_creation_error_wrong_number_of_frequencies<Q: QMatrix>(freqs: &[f64]) {
        let error = Q::new(freqs, &[]).unwrap_err();
        assert_matches!(
            error,
            Error::SubstitutionModel(SubstitutionModelError::FrequencyCount { name, actual, expected })
                if name == Q::name() && actual == freqs.len() && expected == Q::alphabet().len()
        );
    }

    #[rstest]
    #[case::too_few_but_sum_1(&[1.0/19.0; 19])]
    #[case::valid_dna(&[1.0/4.0; 4])]
    #[case::too_few(&[0.1, 0.4, 0.0])]
    #[case::empty(&[])]
    #[case::one_too_many_but_sum_1(&[1.0/21.0; 21])]
    #[case::too_many(&[0.1; 30])]
    fn protein_creation_wrong_number_of_frequencies(#[case] freqs: &[f64]) {
        assert_creation_error_wrong_number_of_frequencies::<WAG>(freqs);
        assert_creation_error_wrong_number_of_frequencies::<HIVB>(freqs);
        assert_creation_error_wrong_number_of_frequencies::<BLOSUM>(freqs);
    }

    fn assert_setter_error_wrong_number_of_frequencies<Q: QMatrix + Default>(freqs: &FreqVector) {
        let error = Q::default().set_freqs(freqs.clone()).unwrap_err();
        assert_matches!(
            error,
            Error::SubstitutionModel(SubstitutionModelError::FrequencyCount { name, actual, expected })
                if name == Q::name() && actual == freqs.len() && expected == Q::alphabet().len()
        );
    }

    #[rstest]
    #[case::too_few_but_sum_1(&[1.0/19.0; 19])]
    #[case::valid_dna(&[1.0/4.0; 4])]
    #[case::too_few(&[0.1, 0.4, 0.0])]
    #[case::empty(&[])]
    #[case::one_too_many_but_sum_1(&[1.0/21.0; 21])]
    #[case::too_many(&[0.1; 30])]
    fn protein_setter_wrong_number_of_frequencies(#[case] freqs: &[f64]) {
        let freqs = &frequencies!(freqs);
        assert_setter_error_wrong_number_of_frequencies::<WAG>(freqs);
        assert_setter_error_wrong_number_of_frequencies::<HIVB>(freqs);
        assert_setter_error_wrong_number_of_frequencies::<BLOSUM>(freqs);
    }

    fn assert_creation_error_frequencies_negative<Q: QMatrix>() {
        for i in 0..PROTEIN_N {
            let mut freqs = vec![1.0 / PROTEIN_N as f64; PROTEIN_N];
            freqs[i] = -1.0;
            let error = Q::new(&freqs, &[]).unwrap_err();

            assert_matches!(
                error,
                Error::SubstitutionModel(SubstitutionModelError::NegativeFrequency { name }) if name == Q::name()
            );
        }
    }

    #[test]
    fn protein_creation_negative_frequencies_fail() {
        assert_creation_error_frequencies_negative::<WAG>();
        assert_creation_error_frequencies_negative::<HIVB>();
        assert_creation_error_frequencies_negative::<BLOSUM>();
    }

    fn assert_setter_error_frequencies_negative<Q: QMatrix + Default>() {
        for i in 0..PROTEIN_N {
            let mut freqs = vec![1.0 / PROTEIN_N as f64; PROTEIN_N];
            freqs[i] = -1.0;
            let error = Q::default().set_freqs(frequencies!(&freqs)).unwrap_err();

            assert_matches!(
                error,
                Error::SubstitutionModel(SubstitutionModelError::NegativeFrequency { name }) if name == Q::name()
            );
        }
    }

    #[test]
    fn protein_setter_negative_frequencies_fail() {
        assert_setter_error_frequencies_negative::<WAG>();
        assert_setter_error_frequencies_negative::<HIVB>();
        assert_setter_error_frequencies_negative::<BLOSUM>();
    }

    fn assert_creation_error_frequencies_dont_sum_to_1<Q: QMatrix>(freqs: &[f64]) {
        let error = Q::new(freqs, &[]).unwrap_err();
        assert_matches!(
            error,
            Error::SubstitutionModel(SubstitutionModelError::FrequencySum { name }) if name == Q::name()
        );
    }

    #[rstest]
    #[case::sum_below_1(&[0.001; 20])]
    #[case::sum_above_1(&[0.1; 20])]
    #[case::sum_above_1_large(&[1.1; 20])]
    fn protein_creation_frequencies_wrong_sum_fails(#[case] freqs: &[f64]) {
        assert_creation_error_frequencies_dont_sum_to_1::<WAG>(freqs);
        assert_creation_error_frequencies_dont_sum_to_1::<HIVB>(freqs);
        assert_creation_error_frequencies_dont_sum_to_1::<BLOSUM>(freqs);
    }

    fn assert_setter_error_frequencies_dont_sum_to_1<Q: QMatrix + Default>(freqs: &[f64]) {
        let error = Q::default().set_freqs(frequencies!(&freqs)).unwrap_err();
        assert_matches!(
            error,
            Error::SubstitutionModel(SubstitutionModelError::FrequencySum { name }) if name == Q::name()
        );
    }

    #[rstest]
    #[case::sum_below_1(&[0.001; 20])]
    #[case::sum_above_1(&[0.1; 20])]
    #[case::sum_above_1_large(&[1.1; 20])]
    fn protein_setter_frequencies_wrong_sum_fails(#[case] freqs: &[f64]) {
        assert_setter_error_frequencies_dont_sum_to_1::<WAG>(freqs);
        assert_setter_error_frequencies_dont_sum_to_1::<HIVB>(freqs);
        assert_setter_error_frequencies_dont_sum_to_1::<BLOSUM>(freqs);
    }

    fn assert_creation_error_degenerate_frequencies<Q: QMatrix>() {
        for i in 0..PROTEIN_N {
            let mut degenerate_freqs = vec![0.0; PROTEIN_N];
            degenerate_freqs[i] = 1.0;
            let error = Q::new(&degenerate_freqs, &[]).unwrap_err();

            assert_matches!(
                error,
                Error::SubstitutionModel(SubstitutionModelError::DegenerateFrequencies { name }) if name == Q::name()
            );
        }
    }

    #[test]
    fn protein_creation_degenerate_frequencies_fail() {
        assert_creation_error_degenerate_frequencies::<WAG>();
        assert_creation_error_degenerate_frequencies::<HIVB>();
        assert_creation_error_degenerate_frequencies::<BLOSUM>();
    }

    fn assert_setter_error_degenerate_frequencies<Q: QMatrix + Default>() {
        for i in 0..PROTEIN_N {
            let mut degenerate_freqs = vec![0.0; PROTEIN_N];
            degenerate_freqs[i] = 1.0;
            let error = Q::default()
                .set_freqs(frequencies!(&degenerate_freqs))
                .unwrap_err();

            assert_matches!(
                error,
                Error::SubstitutionModel(SubstitutionModelError::DegenerateFrequencies { name }) if name == Q::name()
            );
        }
    }

    #[test]
    fn protein_setter_degenerate_frequencies_fail() {
        assert_setter_error_degenerate_frequencies::<WAG>();
        assert_setter_error_degenerate_frequencies::<HIVB>();
        assert_setter_error_degenerate_frequencies::<BLOSUM>();
    }
}
