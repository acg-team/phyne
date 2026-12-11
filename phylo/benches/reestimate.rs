//! Compares joint two-node re-estimation against the TKF92 quartet
//! re-estimator on the same trees and ancestral alignments.
//!
//! Both benchmarks re-estimate the same adjacent pair `(parent, child)` and
//! include the per-call re-estimator setup, so the numbers are end-to-end
//! "one re-estimation call" timings. The costs are pre-warmed (one `logl()`), so
//! machine/edge caches are populated for both.
//!
//! Datasets:
//! - a 381-taxon, 252-column MASA with ancestors reconstructed by the builder;
//! - a 7-taxon TKF92 simulation (`data/tkf/fixed_fragments`), whose columns are
//!   repeated to get progressively longer alignments. Dollo's constraint is per
//!   column, so repeating columns keeps the data valid.

use std::fs;
use std::time::Duration;

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use phylo::alignment::{Alignment, AncestralAlignment, Sequences, MASA};
use phylo::likelihood::ModelSearchCost;
use phylo::phylo_info::{PhyloInfo, PhyloInfoBuilder};
use phylo::random::FakeGenerator;
use phylo::tkf_model::transducer::MyTKFTransducer;
use phylo::tkf_model::{EdgeSeqsReestimator, TKF92IndelCostBuilder};
use phylo::transducer::{Reestimator, TransducerIndelCostBuilder};
use phylo::tree::{NodeIdx, Tree};
use phylo::{tree, Record};

const PARAMS: [f64; 3] = [1.0, 2.0, 0.3];
const TKF_MASA: &str = "data/tkf/reestimate/masa.fasta";
const TKF_TREE: &str = "data/tkf/reestimate/tree.newick";
const SIM_MASA: &str = "data/tkf/fixed_fragments/masa_dna.fasta";

fn read_replicated(path: &str, repeats: usize) -> Vec<Record> {
    let contents = fs::read_to_string(path).expect("benchmark FASTA should be readable");
    let mut records = Vec::new();
    let mut id: Option<String> = None;
    let mut sequence = Vec::new();
    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(header) = line.strip_prefix('>') {
            if let Some(id) = id.take() {
                records.push(Record::with_attrs(&id, None, &sequence));
            }
            id = Some(
                header
                    .split_whitespace()
                    .next()
                    .expect("FASTA header has an id")
                    .to_string(),
            );
            sequence.clear();
        } else {
            sequence.extend_from_slice(line.as_bytes());
        }
    }
    if let Some(id) = id {
        records.push(Record::with_attrs(&id, None, &sequence));
    }

    records
        .into_iter()
        .map(|record| {
            let mut sequence = Vec::with_capacity(record.seq().len() * repeats);
            for _ in 0..repeats {
                sequence.extend_from_slice(record.seq());
            }
            Record::with_attrs(record.id(), record.desc(), &sequence)
        })
        .collect()
}

fn simulated_phylo(repeats: usize) -> PhyloInfo<MASA> {
    let tree = tree!("((A:0.5,B:0.5)I1:0.7,(C:0.6,D:0.6)I2:0.6)R:1.0;");
    let sequences = Sequences::new(read_replicated(SIM_MASA, repeats))
        .expect("the simulated sequences are valid");
    let msa = MASA::from_aligned_with_ancestral(sequences, &tree)
        .expect("the replicated simulation stays a valid ancestral alignment");
    PhyloInfo { msa, tree }
}

fn bench_pair(c: &mut Criterion, dataset: &str, phylo: PhyloInfo<MASA>, v2_id: &str) {
    let v2 = phylo.tree.by_id(v2_id).idx;
    let v1 = phylo.tree.parent(&v2).expect("v2 is not the root");
    let n_columns = phylo.msa.len();
    let n_nodes = phylo.tree.len();
    eprintln!("{dataset}: {n_nodes} nodes, {n_columns} columns, pair ({v1}, {v2})");

    let mut group = c.benchmark_group(format!("two-node re-estimation/{dataset}"));
    group
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(5));

    let mut transducer_cost =
        TransducerIndelCostBuilder::new(MyTKFTransducer::new(&PARAMS), phylo.clone()).build();
    black_box(transducer_cost.logl());
    let mut transducer = Reestimator::new(&mut transducer_cost);
    group.bench_function("transducer joint pair", |bench| {
        bench.iter(|| black_box(transducer.reestimate_pair(&v1, &v2).unwrap().logl))
    });

    let mut tkf_cost = TKF92IndelCostBuilder::new(&PARAMS, phylo)
        .build()
        .expect("TKF92 cost should build");
    black_box(tkf_cost.cost());
    let mut rng = FakeGenerator::default();
    let mut tkf = EdgeSeqsReestimator::new(&mut tkf_cost, &mut rng);
    group.bench_function("tkf_model pair", |bench| {
        bench.iter(|| black_box(tkf.reestimate_unchecked(&v2)))
    });

    group.finish();
}

/// Internal candidates that both re-estimators support: a non-root internal
/// node with a sibling and exactly two children (the TKF92 quartet shape).
fn candidate_pairs(tree: &Tree) -> Vec<(NodeIdx, NodeIdx)> {
    let mut pairs = Vec::new();
    for node in tree.postorder() {
        if node == &tree.root || matches!(node, NodeIdx::Leaf(_)) {
            continue;
        }
        let Some(parent) = tree.parent(node) else {
            continue;
        };
        if tree.children(&parent).len() < 2 || tree.children(node).len() != 2 {
            continue;
        }
        pairs.push((parent, *node));
    }
    pairs
}

fn bench_all_pairs(c: &mut Criterion, dataset: &str, phylo: PhyloInfo<MASA>) {
    let pairs = candidate_pairs(&phylo.tree);
    eprintln!("{dataset}: {} candidate pairs", pairs.len());
    let mut group = c.benchmark_group(format!("all candidate pairs/{dataset}"));
    group
        .sample_size(10)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(5));

    let mut transducer_cost =
        TransducerIndelCostBuilder::new(MyTKFTransducer::new(&PARAMS), phylo.clone()).build();
    black_box(transducer_cost.logl());
    let mut transducer = Reestimator::new(&mut transducer_cost);
    group.bench_function("transducer all pairs", |bench| {
        bench.iter(|| {
            let mut total = 0.0;
            for (v1, v2) in &pairs {
                total += transducer.reestimate_pair(v1, v2).unwrap().logl;
            }
            black_box(total)
        })
    });

    let mut tkf_cost = TKF92IndelCostBuilder::new(&PARAMS, phylo)
        .build()
        .expect("TKF92 cost should build");
    black_box(tkf_cost.cost());
    let mut rng = FakeGenerator::default();
    let mut tkf = EdgeSeqsReestimator::new(&mut tkf_cost, &mut rng);
    group.bench_function("tkf_model all pairs", |bench| {
        bench.iter(|| {
            let mut total = 0.0;
            for (_, v2) in &pairs {
                total += tkf.reestimate_unchecked(v2);
            }
            black_box(total)
        })
    });
    group.finish();
}

/// A caterpillar tree with `n_internal` internal nodes on one chain
/// (`R - I_n - ... - I_1`) and an arbitrary aligned MSA on it.
fn caterpillar_phylo(n_internal: usize, n_columns: usize) -> PhyloInfo<MASA> {
    let mut newick = "(L0:1.0,L1:1.0)I1".to_string();
    for index in 2..=n_internal {
        newick = format!("({newick}:1.0,L{index}:1.0)I{index}");
    }
    newick = format!("({newick}:1.0,L{}:1.0)R;", n_internal + 1);
    let tree = phylo::tree::tree_parser::from_newick(&newick)
        .expect("caterpillar newick should parse")
        .pop()
        .expect("newick should contain one tree");

    let mut ids: Vec<String> = (0..=n_internal + 1)
        .map(|index| format!("L{index}"))
        .collect();
    ids.extend((1..=n_internal).map(|index| format!("I{index}")));
    ids.push("R".to_string());
    let records: Vec<Record> = ids
        .iter()
        .enumerate()
        .map(|(node, id)| {
            let sequence: Vec<u8> = (0..n_columns)
                .map(|column| {
                    if (column + node) % 5 == 0 {
                        b'-'
                    } else {
                        b"ACGT"[(column + node) % 4]
                    }
                })
                .collect();
            Record::with_attrs(id, None, &sequence)
        })
        .collect();
    let msa = MASA::from_aligned_with_ancestral(
        Sequences::new(records).expect("caterpillar sequences should be valid"),
        &tree,
    )
    .expect("caterpillar alignment should be valid");
    PhyloInfo { msa, tree }
}

fn bench_path_lengths(c: &mut Criterion) {
    let n_internal = 14;
    let n_columns = 200;
    let phylo = caterpillar_phylo(n_internal, n_columns);
    eprintln!("path benchmark: {n_internal} internal chain nodes, {n_columns} columns");
    let mut group = c.benchmark_group("path re-estimation");
    group
        .sample_size(10)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(2));

    for k in 1..=n_internal + 1 {
        let mut nodes: Vec<NodeIdx> = (1..=k.min(n_internal))
            .map(|index| phylo.tree.by_id(&format!("I{index}")).idx)
            .collect();
        if k > n_internal {
            nodes.push(phylo.tree.root);
        }
        let mut cost =
            TransducerIndelCostBuilder::new(MyTKFTransducer::new(&PARAMS), phylo.clone()).build();
        black_box(cost.logl());
        let mut reestimator = Reestimator::new(&mut cost);
        group.bench_function(format!("k={k}"), |bench| {
            bench.iter(|| black_box(reestimator.reestimate_nodes(&nodes).unwrap().logl))
        });
    }
    group.finish();
}

fn reestimate_pair(c: &mut Criterion) {
    let phylo = PhyloInfoBuilder::with_attrs(TKF_MASA, TKF_TREE)
        .build_with_ancestors()
        .expect("TKF92 benchmark data should build");
    // The pair is well below the root, so the prior contexts are static.
    bench_pair(c, "tkf92_381x252", phylo.clone(), "N200");
    bench_all_pairs(c, "tkf92_381x252", phylo);

    // The pair contains the root, so the root prior context is active.
    for &(name, repeats) in &[("sim_7x376", 1), ("sim_7x3760", 10), ("sim_7x15040", 40)] {
        let phylo = simulated_phylo(repeats);
        bench_pair(c, name, phylo.clone(), "I1");
        bench_all_pairs(c, name, phylo);
    }
}

criterion_group!(benches, reestimate_pair, bench_path_lengths);
criterion_main!(benches);
