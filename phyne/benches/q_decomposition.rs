use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use phyne::evolutionary_models::EvoModel;
use phyne::substitution_models::{SubstModel, BLOSUM, GTR, HIVB, HKY, JC69, K80, TN93, WAG};
use std::hint::black_box;

// cargo bench --bench q_decomposition to run

fn decomposition_benchmark(c: &mut Criterion) {
    let times = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0];
    let mut group = c.benchmark_group("p_decomp");

    let model = SubstModel::<WAG>::default();
    let name = "WAG";
    for t in times {
        group.bench_with_input(BenchmarkId::new(name, t), &t, |b, &t| {
            b.iter(|| model.p(black_box(t)));
        });
    }

    let model = SubstModel::<HIVB>::default();
    let name = "HIVB";
    for t in times {
        group.bench_with_input(BenchmarkId::new(name, t), &t, |b, &t| {
            b.iter(|| model.p(black_box(t)));
        });
    }

    let model = SubstModel::<BLOSUM>::default();
    let name = "BLOSUM";
    for t in times {
        group.bench_with_input(BenchmarkId::new(name, t), &t, |b, &t| {
            b.iter(|| model.p(black_box(t)));
        });
    }
    let model = SubstModel::<GTR>::default();
    let name = "GTR";
    for t in times {
        group.bench_with_input(BenchmarkId::new(name, t), &t, |b, &t| {
            b.iter(|| model.p(black_box(t)));
        });
    }

    let model = SubstModel::<TN93>::default();
    let name = "TN93";
    for t in times {
        group.bench_with_input(BenchmarkId::new(name, t), &t, |b, &t| {
            b.iter(|| model.p(black_box(t)));
        });
    }

    let model = SubstModel::<HKY>::default();
    let name = "HKY";
    for t in times {
        group.bench_with_input(BenchmarkId::new(name, t), &t, |b, &t| {
            b.iter(|| model.p(black_box(t)));
        });
    }

    let model = SubstModel::<K80>::default();
    let name = "K80";
    for t in times {
        group.bench_with_input(BenchmarkId::new(name, t), &t, |b, &t| {
            b.iter(|| model.p(black_box(t)));
        });
    }

    let model = SubstModel::<JC69>::default();
    let name = "JC69";
    for t in times {
        group.bench_with_input(BenchmarkId::new(name, t), &t, |b, &t| {
            b.iter(|| model.p(black_box(t)));
        });
    }
}

criterion_group!(bench_decomp, decomposition_benchmark);
criterion_main!(bench_decomp);
