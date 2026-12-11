use std::hint::black_box;
use std::time::Duration;

use criterion::measurement::Measurement;
use criterion::{criterion_group, criterion_main, BenchmarkGroup, Criterion};

use phyne::evolutionary_models::EvoModel;
use phyne::substitution_models::{
    QMatrix, SubstModel, BLOSUM, GTR, HIVB, HKY, JC69, K80, TN93, WAG,
};

mod helpers;

// To save a benchmark baseline, use:
// cargo bench --bench q_decomposition --features no-q-decomposition -- --save-baseline "no_decomposition"
// To compare with the saved baseline, use:
// cargo bench --bench q_decomposition -- --baseline "no_decomposition"
// To run the benchmark normally, use:
// cargo bench --bench q_decomposition
// To profile each benchmark for 20 seconds and generate flamegraphs, use:
// cargo bench --bench q_decomposition -- --profile-time 20

const TIMES: [f64; 7] = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0];

/// Benchmarks a batch of transition probability matrices `P(t)` for model `Q`, registering one benchmark in `group`
/// under `name`.
///
/// Each iteration resets the model frequencies once and computes `P(t)` for 399 branch lengths (the seven values in
/// [`TIMES`] repeated 57 times) simulating the likelihood computation on a tree with 200 tips.
/// In the default build, resetting frequencies recomputes the Q decomposition; with `no-q-decomposition`, `p` uses the
/// matrix exponential fallback (`nalgebra::exp(Q * t)`). This measures the combined model refresh and `P` matrix
/// computation workload, not either operation in isolation.
fn bench_q_decomposition<Q: QMatrix + Default, M: Measurement>(
    group: &mut BenchmarkGroup<M>,
    name: &str,
) {
    let mut model = SubstModel::<Q>::default();
    let freqs = model.freqs().clone();
    let times = TIMES.repeat(57);
    group.bench_function(name, |b| {
        b.iter(|| {
            let _ = model.set_freqs(freqs.clone());
            for t in &times {
                black_box(model.p(black_box(*t)));
            }
        });
    });
}

fn decomposition_dna(c: &mut Criterion) {
    let mut group = c.benchmark_group("q_decomp DNA");
    bench_q_decomposition::<GTR, _>(&mut group, "GTR");
    bench_q_decomposition::<TN93, _>(&mut group, "TN93");
    bench_q_decomposition::<HKY, _>(&mut group, "HKY");
    bench_q_decomposition::<K80, _>(&mut group, "K80");
    bench_q_decomposition::<JC69, _>(&mut group, "JC69");
    group.finish();
}

fn decomposition_protein(c: &mut Criterion) {
    let mut group = c.benchmark_group("q_decomp protein");
    bench_q_decomposition::<WAG, _>(&mut group, "WAG");
    bench_q_decomposition::<HIVB, _>(&mut group, "HIVB");
    bench_q_decomposition::<BLOSUM, _>(&mut group, "BLOSUM");
    group.finish();
}

criterion_group! {
name = dna;
config = helpers::setup_suite().measurement_time(Duration::from_secs(15));
targets = decomposition_dna,
}
criterion_group! {
name = protein;
config = helpers::setup_suite().measurement_time(Duration::from_secs(15));
targets = decomposition_protein,
}
criterion_main!(protein, dna);
