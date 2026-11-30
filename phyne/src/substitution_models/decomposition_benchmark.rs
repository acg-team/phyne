use std::hint::black_box;
use std::time::Instant;

fn main() {
    let model = SubstModel::<WAG>::default();
    let branch_lengths = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0];
    let round = 1_000;
}
