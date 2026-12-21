use std::fmt::Display;

use crate::alphabets::{Alphabet, NUCLEOTIDE_INDEX};
use crate::evolutionary_models::{FreqVector, RateMatrix};
use crate::optimisers::{ParamRange, PARAM_RANGE_DUMMY, PARAM_RANGE_POSITIVE};
use crate::substitution_models::QMatrix;
use crate::{bail, frequencies, Result};

const DNA_N: usize = 4;
const EQUAL_FREQS: [f64; DNA_N] = [0.25, 0.25, 0.25, 0.25];

pub(super) const JC69_PARAM_N: usize = 0;
pub(super) const K80_PARAM_N: usize = 1;
pub(super) const HKY_PARAM_N: usize = 1;
pub(super) const TN93_PARAM_N: usize = 2;
pub(super) const GTR_PARAM_N: usize = 5;

// Default transition/transversion ratio for K80 and HKY models
pub(super) const DEFAULT_TS_TV_RATIO: f64 = 2.0;
pub(super) const DEFAULT_GTR_RATES: [f64; GTR_PARAM_N] = [1.0, 1.0, 1.0, 1.0, 1.0];
pub(super) const DEFAULT_TN93_RATES: [f64; TN93_PARAM_N] = [1.0, 1.0];

#[derive(Clone, Debug, PartialEq)]
pub struct JC69 {
    freqs: FreqVector,
    q: RateMatrix,
}

impl Default for JC69 {
    fn default() -> Self {
        let r = 1.0 / 3.0;
        let q = RateMatrix::from_row_slice(
            DNA_N,
            DNA_N,
            &[-1.0, r, r, r, r, -1.0, r, r, r, r, -1.0, r, r, r, r, -1.0],
        );
        JC69 {
            freqs: frequencies!(&EQUAL_FREQS),
            q,
        }
    }
}

impl QMatrix for JC69 {
    fn new(frequencies: &[f64], params: &[f64]) -> Result<Self> {
        let freqs = frequencies!(frequencies);
        Self::validate_freqs(&freqs)?;
        if freqs != frequencies!(&EQUAL_FREQS) {
            bail!(SubstitutionModel, UnequalFrequencies, Self::name());
        }

        Self::validate_parameters(params)?;
        Ok(JC69::default())
    }
    fn name() -> &'static str {
        "JC69"
    }
    fn q(&self) -> &RateMatrix {
        &self.q
    }
    fn rate(&self, i: u8, j: u8) -> f64 {
        self.q[(NUCLEOTIDE_INDEX[i as usize], NUCLEOTIDE_INDEX[j as usize])]
    }
    fn param_count() -> usize {
        JC69_PARAM_N
    }
    fn params(&self) -> &[f64] {
        &[]
    }
    fn set_param(&mut self, param: usize, value: f64) -> Result<()> {
        Self::validate_param(param, value)
    }
    fn param_range(_: usize) -> ParamRange {
        PARAM_RANGE_DUMMY
    }
    fn freqs(&self) -> &FreqVector {
        &self.freqs
    }
    fn set_freqs(&mut self, freqs: FreqVector) -> Result<()> {
        Self::validate_freqs(&freqs)?;
        if freqs != frequencies!(&EQUAL_FREQS) {
            bail!(SubstitutionModel, UnequalFrequencies, Self::name());
        }
        Ok(())
    }
    fn n() -> usize {
        DNA_N
    }
    fn alphabet() -> &'static Alphabet {
        Alphabet::dna()
    }
}

impl Display for JC69 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", Self::name())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct K80 {
    freqs: FreqVector,
    q: RateMatrix,
    kappa: Vec<f64>,
}

impl Default for K80 {
    fn default() -> Self {
        let kappa = DEFAULT_TS_TV_RATIO;
        let mut q = RateMatrix::zeros(DNA_N, DNA_N);
        k80_q(&mut q, kappa);
        K80 {
            freqs: frequencies!(&EQUAL_FREQS),
            q,
            kappa: vec![kappa],
        }
    }
}

impl QMatrix for K80 {
    fn new(freqs: &[f64], params: &[f64]) -> Result<K80> {
        let freqs = frequencies!(freqs);
        Self::validate_freqs(&freqs)?;

        if freqs != frequencies!(&EQUAL_FREQS) {
            bail!(SubstitutionModel, UnequalFrequencies, Self::name());
        }

        Self::validate_parameters(params)?;
        let kappa = params[0];

        let mut q = RateMatrix::zeros(DNA_N, DNA_N);
        k80_q(&mut q, kappa);
        Ok(K80 {
            freqs: frequencies!(&EQUAL_FREQS),
            q,
            kappa: vec![kappa],
        })
    }
    fn name() -> &'static str {
        "K80"
    }
    fn q(&self) -> &RateMatrix {
        &self.q
    }
    fn rate(&self, i: u8, j: u8) -> f64 {
        self.q[(NUCLEOTIDE_INDEX[i as usize], NUCLEOTIDE_INDEX[j as usize])]
    }
    fn param_count() -> usize {
        K80_PARAM_N
    }
    fn params(&self) -> &[f64] {
        &self.kappa
    }
    fn set_param(&mut self, param: usize, value: f64) -> Result<()> {
        Self::validate_param(param, value)?;
        self.kappa[0] = value;
        k80_q(&mut self.q, value);
        Ok(())
    }
    fn param_range(_: usize) -> ParamRange {
        PARAM_RANGE_POSITIVE
    }
    fn freqs(&self) -> &FreqVector {
        &self.freqs
    }
    fn set_freqs(&mut self, freqs: FreqVector) -> Result<()> {
        Self::validate_freqs(&freqs)?;
        if freqs != frequencies!(&EQUAL_FREQS) {
            bail!(SubstitutionModel, UnequalFrequencies, Self::name());
        }
        Ok(())
    }
    fn n() -> usize {
        DNA_N
    }
    fn alphabet() -> &'static Alphabet {
        Alphabet::dna()
    }
}

impl Display for K80 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} with [kappa = {:.5}]", Self::name(), self.kappa[0])
    }
}

fn k80_q(q: &mut RateMatrix, k: f64) {
    let scaler = 1.0 / (k * 0.25 + 0.5);
    q[(0, 0)] = -(k * 0.25 + 0.5);
    q[(0, 1)] = k * 0.25;
    q[(0, 2)] = 0.25;
    q[(0, 3)] = 0.25;

    q[(1, 0)] = k * 0.25;
    q[(1, 1)] = -(k * 0.25 + 0.5);
    q[(1, 2)] = 0.25;
    q[(1, 3)] = 0.25;

    q[(2, 0)] = 0.25;
    q[(2, 1)] = 0.25;
    q[(2, 2)] = -(0.5 + k * 0.25);
    q[(2, 3)] = k * 0.25;

    q[(3, 0)] = 0.25;
    q[(3, 1)] = 0.25;
    q[(3, 2)] = k * 0.25;
    q[(3, 3)] = -(0.5 + k * 0.25);
    q.scale_mut(scaler);
}

#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::upper_case_acronyms)]
pub struct HKY {
    freqs: FreqVector,
    q: RateMatrix,
    kappa: Vec<f64>,
}

impl Default for HKY {
    fn default() -> Self {
        let kappa = DEFAULT_TS_TV_RATIO;
        let freqs = frequencies!(&EQUAL_FREQS);
        let mut q = RateMatrix::zeros(DNA_N, DNA_N);
        hky_q(&mut q, &freqs, kappa);
        HKY {
            freqs,
            q,
            kappa: vec![kappa; Self::param_count()],
        }
    }
}

impl QMatrix for HKY {
    fn new(freqs: &[f64], params: &[f64]) -> Result<HKY> {
        let freqs = frequencies!(freqs);
        Self::validate_freqs(&freqs)?;

        Self::validate_parameters(params)?;
        let kappa = params[0];

        let mut q = RateMatrix::zeros(DNA_N, DNA_N);
        hky_q(&mut q, &freqs, kappa);
        Ok(HKY {
            freqs,
            q,
            kappa: vec![kappa; Self::param_count()],
        })
    }
    fn name() -> &'static str {
        "HKY"
    }
    fn q(&self) -> &RateMatrix {
        &self.q
    }
    fn rate(&self, i: u8, j: u8) -> f64 {
        self.q[(NUCLEOTIDE_INDEX[i as usize], NUCLEOTIDE_INDEX[j as usize])]
    }
    fn param_count() -> usize {
        HKY_PARAM_N
    }
    fn params(&self) -> &[f64] {
        &self.kappa
    }
    fn set_param(&mut self, param: usize, value: f64) -> Result<()> {
        Self::validate_param(param, value)?;
        self.kappa[param] = value;
        hky_q(&mut self.q, &self.freqs, self.kappa[0]);
        Ok(())
    }
    fn param_range(_: usize) -> ParamRange {
        PARAM_RANGE_POSITIVE
    }
    fn freqs(&self) -> &FreqVector {
        &self.freqs
    }
    fn set_freqs(&mut self, freqs: FreqVector) -> Result<()> {
        Self::validate_freqs(&freqs)?;
        self.freqs = freqs;
        hky_q(&mut self.q, &self.freqs, self.kappa[0]);
        Ok(())
    }
    fn n() -> usize {
        DNA_N
    }
    fn alphabet() -> &'static Alphabet {
        Alphabet::dna()
    }
}

fn hky_q(q: &mut RateMatrix, pi: &FreqVector, k: f64) {
    let ft = pi[0];
    let fc = pi[1];
    let fa = pi[2];
    let fg = pi[3];
    let scaler = 1.0
        / ((k * fc + (fa + fg)) * ft
            + (k * ft + (fa + fg)) * fc
            + ((ft + fc) + k * fg) * fa
            + ((ft + fc) + k * fa) * fg);
    q[(0, 0)] = -(k * fc + (fa + fg));
    q[(0, 1)] = k * fc;
    q[(0, 2)] = fa;
    q[(0, 3)] = fg;

    q[(1, 0)] = k * ft;
    q[(1, 1)] = -(k * ft + (fa + fg));
    q[(1, 2)] = fa;
    q[(1, 3)] = fg;

    q[(2, 0)] = ft;
    q[(2, 1)] = fc;
    q[(2, 2)] = -((ft + fc) + k * fg);
    q[(2, 3)] = k * fg;

    q[(3, 0)] = ft;
    q[(3, 1)] = fc;
    q[(3, 2)] = k * fa;
    q[(3, 3)] = -((ft + fc) + k * fa);
    q.scale_mut(scaler);
}

impl Display for HKY {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} with [kappa = {:.5}, freqs = {}]",
            Self::name(),
            self.kappa[0],
            self.freqs
        )
    }
}

/// Tamura-Nei 1993 (TN93) DNA substitution model.
///
/// This model allows for different rates of two different types of transitions (A <-> G and C <-> T).
/// Transversion rates are assumed to be equal and fixed to 1.0 to simplify parameter estimation as
/// the substitution matrix is normalised so that the average substitution rate is 1.0.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::upper_case_acronyms)]
pub struct TN93 {
    freqs: FreqVector,
    pub(crate) q: RateMatrix,
    params: Vec<f64>,
}

impl Default for TN93 {
    fn default() -> Self {
        let params = DEFAULT_TN93_RATES.to_vec();
        let freqs = frequencies!(&EQUAL_FREQS);
        let mut q = RateMatrix::zeros(DNA_N, DNA_N);
        tn93_q(&mut q, &freqs, &params);
        TN93 { freqs, q, params }
    }
}

impl QMatrix for TN93 {
    fn new(frequencies: &[f64], params: &[f64]) -> Result<TN93> {
        let freqs = frequencies!(frequencies);
        Self::validate_freqs(&freqs)?;

        Self::validate_parameters(params)?;

        let mut q = RateMatrix::zeros(DNA_N, DNA_N);
        tn93_q(&mut q, &freqs, params);
        Ok(TN93 {
            freqs,
            q,
            params: params.to_vec(),
        })
    }
    fn name() -> &'static str {
        "TN93"
    }
    fn q(&self) -> &RateMatrix {
        &self.q
    }
    fn rate(&self, i: u8, j: u8) -> f64 {
        self.q[(NUCLEOTIDE_INDEX[i as usize], NUCLEOTIDE_INDEX[j as usize])]
    }
    fn param_count() -> usize {
        TN93_PARAM_N
    }
    fn params(&self) -> &[f64] {
        &self.params
    }
    fn set_param(&mut self, param: usize, value: f64) -> Result<()> {
        Self::validate_param(param, value)?;
        self.params[param] = value;
        tn93_q(&mut self.q, &self.freqs, &self.params);
        Ok(())
    }
    fn param_range(_: usize) -> ParamRange {
        PARAM_RANGE_POSITIVE
    }
    fn freqs(&self) -> &FreqVector {
        &self.freqs
    }
    fn set_freqs(&mut self, freqs: FreqVector) -> Result<()> {
        Self::validate_freqs(&freqs)?;
        self.freqs = freqs;
        tn93_q(&mut self.q, &self.freqs, &self.params);
        Ok(())
    }
    fn n() -> usize {
        DNA_N
    }
    fn alphabet() -> &'static Alphabet {
        Alphabet::dna()
    }
}

fn tn93_q(q: &mut RateMatrix, pi: &FreqVector, params: &[f64]) {
    // beta (transversion rate) is fixed to 1.0
    let ft = pi[0];
    let fc = pi[1];
    let fa = pi[2];
    let fg = pi[3];
    let a1 = params[0];
    let a2 = params[1];

    let scaler = 1.0
        / ((a1 * fc + fa + fg) * ft
            + (a1 * ft + fa + fg) * fc
            + (ft + fc + a2 * fg) * fa
            + (ft + fc + a2 * fa) * fg);

    q[(0, 0)] = -(a1 * fc + fa + fg);
    q[(0, 1)] = a1 * fc;
    q[(0, 2)] = fa;
    q[(0, 3)] = fg;

    q[(1, 0)] = a1 * ft;
    q[(1, 1)] = -(a1 * ft + fa + fg);
    q[(1, 2)] = fa;
    q[(1, 3)] = fg;

    q[(2, 0)] = ft;
    q[(2, 1)] = fc;
    q[(2, 2)] = -(ft + fc + a2 * fg);
    q[(2, 3)] = a2 * fg;

    q[(3, 0)] = ft;
    q[(3, 1)] = fc;
    q[(3, 2)] = a2 * fa;
    q[(3, 3)] = -(ft + fc + a2 * fa);

    q.scale_mut(scaler);
}

impl Display for TN93 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} with [kappa1 = {:.5}, kappa2 = {:.5}, freqs = {}]",
            Self::name(),
            self.params[0],
            self.params[1],
            self.freqs
        )
    }
}

/// GTR (General Time Reversible) DNA substitution model.
///
/// This model allows for different rates of all possible nucleotide substitutions.
/// The rate of A <-> G transition is fixed to 1.0 to simplify parameter estimation as
/// the substitution matrix is normalised so that the average substitution rate is 1.0.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::upper_case_acronyms)]
pub struct GTR {
    freqs: FreqVector,
    q: RateMatrix,
    params: Vec<f64>,
}

impl Default for GTR {
    fn default() -> Self {
        let params = DEFAULT_GTR_RATES.to_vec();
        let freqs = frequencies!(&EQUAL_FREQS);
        let mut q = RateMatrix::zeros(DNA_N, DNA_N);
        gtr_q(&mut q, &freqs, &params);
        GTR { freqs, q, params }
    }
}

impl QMatrix for GTR {
    fn new(frequencies: &[f64], params: &[f64]) -> Result<Self> {
        let freqs = frequencies!(frequencies);
        Self::validate_freqs(&freqs)?;

        Self::validate_parameters(params)?;

        let mut q = RateMatrix::zeros(DNA_N, DNA_N);
        gtr_q(&mut q, &freqs, params);
        Ok(GTR {
            freqs,
            q,
            params: params.to_vec(),
        })
    }

    fn name() -> &'static str {
        "GTR"
    }
    fn q(&self) -> &RateMatrix {
        &self.q
    }
    fn rate(&self, i: u8, j: u8) -> f64 {
        self.q[(NUCLEOTIDE_INDEX[i as usize], NUCLEOTIDE_INDEX[j as usize])]
    }
    fn param_count() -> usize {
        GTR_PARAM_N
    }
    fn params(&self) -> &[f64] {
        &self.params
    }
    fn set_param(&mut self, param: usize, value: f64) -> Result<()> {
        Self::validate_param(param, value)?;
        self.params[param] = value;
        gtr_q(&mut self.q, &self.freqs, &self.params);
        Ok(())
    }
    fn param_range(_: usize) -> ParamRange {
        PARAM_RANGE_POSITIVE
    }
    fn freqs(&self) -> &FreqVector {
        &self.freqs
    }
    fn set_freqs(&mut self, freqs: FreqVector) -> Result<()> {
        Self::validate_freqs(&freqs)?;
        self.freqs = freqs;
        gtr_q(&mut self.q, &self.freqs, &self.params);
        Ok(())
    }
    fn n() -> usize {
        DNA_N
    }
    fn alphabet() -> &'static Alphabet {
        Alphabet::dna()
    }
}

fn gtr_q(q: &mut RateMatrix, pi: &FreqVector, params: &[f64]) {
    // A <-> G transition rate is fixed to 1.0 to simplify parameter estimation
    // Left in the code for clarity, even though it is fixed to 1.0.
    let ft = pi[0];
    let fc = pi[1];
    let fa = pi[2];
    let fg = pi[3];
    let rtc = params[0];
    let rta = params[1];
    let rtg = params[2];
    let rca = params[3];
    let rcg = params[4];
    let rag = 1.0;

    let scaler = 1.0
        / ((rtc * fc + rta * fa + rtg * fg) * ft
            + (rtc * ft + rca * fa + rcg * fg) * fc
            + (rta * ft + rca * fc + rag * fg) * fa
            + (rtg * ft + rcg * fc + rag * fa) * fg);

    q[(0, 0)] = -(rtc * fc + rta * fa + rtg * fg);
    q[(0, 1)] = rtc * fc;
    q[(0, 2)] = rta * fa;
    q[(0, 3)] = rtg * fg;

    q[(1, 0)] = rtc * ft;
    q[(1, 1)] = -(rtc * ft + rca * fa + rcg * fg);
    q[(1, 2)] = rca * fa;
    q[(1, 3)] = rcg * fg;

    q[(2, 0)] = rta * ft;
    q[(2, 1)] = rca * fc;
    q[(2, 2)] = -(rta * ft + rca * fc + rag * fg);
    q[(2, 3)] = rag * fg;

    q[(3, 0)] = rtg * ft;
    q[(3, 1)] = rcg * fc;
    q[(3, 2)] = rag * fa;
    q[(3, 3)] = -(rtg * ft + rcg * fc + rag * fa);

    q.scale_mut(scaler);
}

impl Display for GTR {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} with [rtc = {:.5}, rta = {:.5}, rtg = {:.5}, rca = {:.5}, rcg = {:.5}, rag = 1.0, freqs = {}]",
            Self::name(),
            self.params[0], self.params[1], self.params[2],self.params[3],self.params[4], self.freqs
        )
    }
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod tests {
    use assert_matches::assert_matches;
    use rstest::rstest;

    use crate::error::SubstitutionModelError;
    use crate::Error;

    use super::*;

    #[test]
    fn jc69_default_params() {
        let model = JC69::default();
        assert_eq!(model.freqs().as_slice(), &EQUAL_FREQS);
        assert_eq!(model.params().len(), JC69::param_count());
    }

    #[test]
    fn k80_default_params() {
        let model = K80::default();
        assert_eq!(model.freqs().as_slice(), &EQUAL_FREQS);
        assert_eq!(model.params().len(), K80::param_count());
        assert_eq!(model.params(), &[DEFAULT_TS_TV_RATIO]);
    }

    #[test]
    fn hky_default_params() {
        let model = HKY::default();
        assert_eq!(model.freqs().as_slice(), &EQUAL_FREQS);
        assert_eq!(model.params().len(), HKY::param_count());
        assert_eq!(model.params(), &[DEFAULT_TS_TV_RATIO]);
    }

    #[test]
    fn tn93_default_params() {
        let model = TN93::default();
        assert_eq!(model.freqs().as_slice(), &EQUAL_FREQS);
        assert_eq!(model.params().len(), TN93::param_count());
        assert_eq!(model.params(), &DEFAULT_TN93_RATES);
    }

    #[test]
    fn gtr_default_params() {
        let model = GTR::default();
        assert_eq!(model.freqs().as_slice(), &EQUAL_FREQS);
        assert_eq!(model.params().len(), GTR::param_count());
        assert_eq!(model.params(), &DEFAULT_GTR_RATES);
    }

    #[test]
    fn jc69_create_valid() {
        let model = JC69::new(&EQUAL_FREQS, &[]);
        assert!(model.is_ok());
    }

    #[rstest]
    #[case::one(&[0.1])]
    #[case::two(&[0.1, 0.2])]
    #[case::ten(&[0.25; 10])]
    fn jc69_create_with_params(#[case] params: &[f64]) {
        let error = JC69::new(&EQUAL_FREQS, params).unwrap_err();
        assert_matches!(
            error,
            Error::SubstitutionModel(SubstitutionModelError::ParameterCount { name, expected, actual })
                if name == "JC69" && expected == JC69::param_count() && actual == params.len()
        );
    }

    #[test]
    fn k80_create_valid() {
        let model = K80::new(&EQUAL_FREQS, &[0.2]);
        assert!(model.is_ok());
    }

    #[rstest]
    #[case::one_too_many(&[0.1, 0.2])]
    #[case::too_many(&[0.2; 5])]
    #[case::too_few(&[])]
    fn k80_create_with_wrong_param_count(#[case] params: &[f64]) {
        let error = K80::new(&EQUAL_FREQS, params).unwrap_err();
        assert_matches!(
            error,
            Error::SubstitutionModel(SubstitutionModelError::ParameterCount { name, expected, actual })
                if name == "K80" && expected == K80::param_count() && actual == params.len()
        );
    }

    #[test]
    fn hky_create_valid() {
        let model = HKY::new(&EQUAL_FREQS, &[0.2]);
        assert!(model.is_ok());
    }

    #[rstest]
    #[case::one_too_many(&[0.1, 0.2])]
    #[case::too_many(&[0.2; 5])]
    #[case::too_few(&[])]
    fn hky_create_with_wrong_param_count(#[case] params: &[f64]) {
        let error = HKY::new(&EQUAL_FREQS, params).unwrap_err();
        assert_matches!(
            error,
            Error::SubstitutionModel(SubstitutionModelError::ParameterCount { name, expected, actual })
                if name == "HKY" && expected == HKY::param_count() && actual == params.len()
        );
    }

    #[test]
    fn tn93_create_valid() {
        let model = TN93::new(&EQUAL_FREQS, &[0.2; TN93_PARAM_N]);
        assert!(model.is_ok());
    }

    #[rstest]
    #[case::one_too_many(&[0.1, 0.2, 0.3])]
    #[case::too_many(&[0.2; 5])]
    #[case::too_few(&[0.1])]
    fn tn93_create_with_wrong_param_count(#[case] params: &[f64]) {
        let error = TN93::new(&EQUAL_FREQS, params).unwrap_err();
        assert_matches!(
            error,
            Error::SubstitutionModel(SubstitutionModelError::ParameterCount { name, expected, actual })
                if name == "TN93" && expected == TN93::param_count() && actual == params.len()
        );
    }

    #[test]
    fn gtr_create_valid() {
        let model = GTR::new(&EQUAL_FREQS, &[0.2; GTR_PARAM_N]);
        assert!(model.is_ok());
    }

    #[rstest]
    #[case::one_too_many(&[0.1; 6])]
    #[case::too_many(&[0.2; 10])]
    #[case::too_few(&[0.1; 4])]
    fn gtr_create_with_wrong_param_count(#[case] params: &[f64]) {
        let error = GTR::new(&EQUAL_FREQS, params).unwrap_err();
        assert_matches!(
            error,
            Error::SubstitutionModel(SubstitutionModelError::ParameterCount { name, expected, actual })
                if name == "GTR" && expected == GTR::param_count() && actual == params.len()
        );
    }

    #[test]
    fn gtr_max_parameter_index() {
        let error = GTR::default().set_param(usize::MAX, -1.0).unwrap_err();
        assert_matches!(
            error,
            Error::SubstitutionModel(SubstitutionModelError::ParameterCount { name, expected, actual })
                if name == "GTR" && expected == GTR::param_count() && actual == usize::MAX
        );
    }

    #[test]
    fn gtr_extreme_rates_finite_q() {
        let model = GTR::new(
            &[
                1.0 - 3.0 * f64::EPSILON,
                f64::EPSILON,
                f64::EPSILON,
                f64::EPSILON,
            ],
            &[
                f64::EPSILON,
                f64::EPSILON,
                f64::EPSILON,
                f64::EPSILON,
                f64::MAX,
            ],
        )
        .unwrap();
        // is_finite also ensures that the values are not NaN
        assert!(model.q().iter().all(|&x| x.is_finite()));
    }

    fn assert_dna_negative_rate_error<Q: QMatrix>(error: Error) {
        assert_matches!(
            error,
            Error::SubstitutionModel(
                SubstitutionModelError::InvalidParameter {
                ref name,
                index,
                value,
                range,
            }) if name == Q::name() && index < Q::param_count() && value <= 0.0 && !range.contains(&value)
        );
    }

    fn all_parameter_setters_fail_on_negative_rates<Q: QMatrix + Default>() {
        for i in 0..Q::param_count() {
            let error = Q::default().set_param(i, -1.0).unwrap_err();
            assert_dna_negative_rate_error::<Q>(error);
        }
    }

    #[test]
    fn dna_set_negative_param_fails() {
        all_parameter_setters_fail_on_negative_rates::<K80>();
        all_parameter_setters_fail_on_negative_rates::<HKY>();
        all_parameter_setters_fail_on_negative_rates::<TN93>();
        all_parameter_setters_fail_on_negative_rates::<GTR>();
    }

    fn model_creation_fails_on_negative_rates<Q: QMatrix>() {
        for i in 0..Q::param_count() {
            let mut params = vec![0.1; Q::param_count()];
            params[i] = -0.1;
            let error = Q::new(&EQUAL_FREQS, &params).unwrap_err();
            assert_dna_negative_rate_error::<Q>(error);
        }
    }

    #[test]
    fn dna_model_creation_fails_on_negative_rates() {
        model_creation_fails_on_negative_rates::<K80>();
        model_creation_fails_on_negative_rates::<HKY>();
        model_creation_fails_on_negative_rates::<TN93>();
        model_creation_fails_on_negative_rates::<GTR>();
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
    #[case::too_few_but_sum_1(&[0.5, 0.4, 0.1])]
    #[case::too_few(&[0.5, 0.4, 0.0])]
    #[case::empty(&[])]
    #[case::one_too_many_but_sum_1(&[0.4, 0.3, 0.1, 0.1, 0.1])]
    #[case::too_many(&[0.1, 0.1, 0.1, 0.1, 0.1, 0.1])]
    #[case::valid_protein(&[1.0 / 20.0; 20])]
    fn dna_creation_wrong_number_of_frequencies(#[case] freqs: &[f64]) {
        assert_creation_error_wrong_number_of_frequencies::<K80>(freqs);
        assert_creation_error_wrong_number_of_frequencies::<HKY>(freqs);
        assert_creation_error_wrong_number_of_frequencies::<TN93>(freqs);
        assert_creation_error_wrong_number_of_frequencies::<GTR>(freqs);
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
    #[case::too_few_but_sum_1(&[0.5, 0.4, 0.1])]
    #[case::too_few(&[0.5, 0.4, 0.0])]
    #[case::empty(&[])]
    #[case::one_too_many_but_sum_1(&[0.4, 0.3, 0.1, 0.1, 0.1])]
    #[case::too_many(&[0.1, 0.1, 0.1, 0.1, 0.1, 0.1])]
    #[case::valid_protein(&[1.0 / 20.0; 20])]
    fn dna_setter_wrong_number_of_frequencies(#[case] freqs: &[f64]) {
        let freqs = &frequencies!(freqs);
        assert_setter_error_wrong_number_of_frequencies::<JC69>(freqs);
        assert_setter_error_wrong_number_of_frequencies::<K80>(freqs);
        assert_setter_error_wrong_number_of_frequencies::<HKY>(freqs);
        assert_setter_error_wrong_number_of_frequencies::<TN93>(freqs);
        assert_setter_error_wrong_number_of_frequencies::<GTR>(freqs);
    }

    fn assert_creation_error_frequencies_negative<Q: QMatrix>() {
        for i in 0..DNA_N {
            let mut freqs = vec![0.25; DNA_N];
            freqs[i] = -1.0;
            let error = Q::new(&freqs, &[]).unwrap_err();

            assert_matches!(
                error,
                Error::SubstitutionModel(SubstitutionModelError::NegativeFrequency { name }) if name == Q::name()
            );
        }
    }

    #[test]
    fn dna_creation_negative_frequencies_fail() {
        assert_creation_error_frequencies_negative::<K80>();
        assert_creation_error_frequencies_negative::<HKY>();
        assert_creation_error_frequencies_negative::<TN93>();
        assert_creation_error_frequencies_negative::<GTR>();
    }

    fn assert_setter_error_frequencies_negative<Q: QMatrix + Default>() {
        for i in 0..DNA_N {
            let mut freqs = vec![0.25; DNA_N];
            freqs[i] = -1.0;
            let error = Q::default().set_freqs(frequencies!(&freqs)).unwrap_err();

            assert_matches!(
                error,
                Error::SubstitutionModel(SubstitutionModelError::NegativeFrequency { name }) if name == Q::name()
            );
        }
    }

    #[test]
    fn dna_setter_negative_frequencies_fail() {
        assert_setter_error_frequencies_negative::<JC69>();
        assert_setter_error_frequencies_negative::<K80>();
        assert_setter_error_frequencies_negative::<HKY>();
        assert_setter_error_frequencies_negative::<TN93>();
        assert_setter_error_frequencies_negative::<GTR>();
    }

    fn assert_creation_error_frequencies_dont_sum_to_1<Q: QMatrix>(freqs: &[f64]) {
        let error = Q::new(freqs, &[]).unwrap_err();
        assert_matches!(
            error,
            Error::SubstitutionModel(SubstitutionModelError::FrequencySum { name }) if name == Q::name()
        );
    }

    #[rstest]
    #[case::sum_below_1(&[0.1, 0.2, 0.3, 0.1])]
    #[case::sum_above_1(&[0.4, 0.3, 0.2, 0.2])]
    #[case::sum_above_1_large(&[0.4, 1.3, 0.2, 0.2])]
    fn dna_creation_frequencies_wrong_sum_fails(#[case] freqs: &[f64]) {
        assert_creation_error_frequencies_dont_sum_to_1::<JC69>(freqs);
        assert_creation_error_frequencies_dont_sum_to_1::<K80>(freqs);
        assert_creation_error_frequencies_dont_sum_to_1::<HKY>(freqs);
        assert_creation_error_frequencies_dont_sum_to_1::<TN93>(freqs);
        assert_creation_error_frequencies_dont_sum_to_1::<GTR>(freqs);
    }

    fn assert_setter_error_frequencies_dont_sum_to_1<Q: QMatrix + Default>(freqs: &[f64]) {
        let error = Q::default().set_freqs(frequencies!(&freqs)).unwrap_err();
        assert_matches!(
            error,
            Error::SubstitutionModel(SubstitutionModelError::FrequencySum { name }) if name == Q::name()
        );
    }

    #[rstest]
    #[case::sum_below_1(&[0.1, 0.2, 0.3, 0.1])]
    #[case::sum_above_1(&[0.4, 0.3, 0.2, 0.2])]
    #[case::sum_above_1_large(&[0.4, 1.3, 0.2, 0.2])]
    fn dna_setter_frequencies_wrong_sum_fails(#[case] freqs: &[f64]) {
        assert_setter_error_frequencies_dont_sum_to_1::<JC69>(freqs);
        assert_setter_error_frequencies_dont_sum_to_1::<K80>(freqs);
        assert_setter_error_frequencies_dont_sum_to_1::<HKY>(freqs);
        assert_setter_error_frequencies_dont_sum_to_1::<TN93>(freqs);
        assert_setter_error_frequencies_dont_sum_to_1::<GTR>(freqs);
    }

    fn assert_creation_error_degenerate_frequencies<Q: QMatrix>() {
        for i in 0..DNA_N {
            let mut degenerate_freqs = vec![0.0; DNA_N];
            degenerate_freqs[i] = 1.0;
            let error = Q::new(&degenerate_freqs, &[]).unwrap_err();

            assert_matches!(
                error,
                Error::SubstitutionModel(SubstitutionModelError::DegenerateFrequencies { name }) if name == Q::name()
            );
        }
    }

    #[test]
    fn dna_creation_degenerate_frequencies_fail() {
        assert_creation_error_degenerate_frequencies::<JC69>();
        assert_creation_error_degenerate_frequencies::<K80>();
        assert_creation_error_degenerate_frequencies::<HKY>();
        assert_creation_error_degenerate_frequencies::<TN93>();
        assert_creation_error_degenerate_frequencies::<GTR>();
    }

    fn assert_setter_error_degenerate_frequencies<Q: QMatrix + Default>() {
        for i in 0..DNA_N {
            let mut degenerate_freqs = vec![0.0; DNA_N];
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
    fn dna_setter_degenerate_frequencies_fail() {
        assert_setter_error_degenerate_frequencies::<JC69>();
        assert_setter_error_degenerate_frequencies::<K80>();
        assert_setter_error_degenerate_frequencies::<HKY>();
        assert_setter_error_degenerate_frequencies::<TN93>();
        assert_setter_error_degenerate_frequencies::<GTR>();
    }

    fn assert_creation_error_unequal_frequencies<Q: QMatrix>(freqs: &[f64]) {
        let error = Q::new(freqs, &[]).unwrap_err();
        assert_matches!(
            error,
            Error::SubstitutionModel(SubstitutionModelError::UnequalFrequencies { name }) if name == Q::name()
        );
    }

    #[test]
    fn dna_creation_unequal_frequencies_fail() {
        assert_creation_error_unequal_frequencies::<JC69>(&[0.1, 0.2, 0.3, 0.4]);
        assert_creation_error_unequal_frequencies::<K80>(&[0.1, 0.2, 0.3, 0.4]);
    }

    fn assert_setter_error_unequal_frequencies<Q: QMatrix + Default>(freqs: &[f64]) {
        let error = Q::default().set_freqs(frequencies!(freqs)).unwrap_err();
        assert_matches!(
            error,
            Error::SubstitutionModel(SubstitutionModelError::UnequalFrequencies { name }) if name == Q::name()
        );
    }

    #[test]
    fn dna_setter_unequal_frequencies_fail() {
        assert_setter_error_unequal_frequencies::<JC69>(&[0.1, 0.2, 0.3, 0.4]);
        assert_setter_error_unequal_frequencies::<K80>(&[0.1, 0.2, 0.3, 0.4]);
    }
}
