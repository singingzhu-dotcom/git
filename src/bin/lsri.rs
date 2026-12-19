use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand};
use seismic::configurations::{Configuration, PruningStrategy};
use seismic::{filter_gate, PlainInvertedIndex};
use serde::{Deserialize, Serialize};
use vectorium::{
    Dataset, DatasetGrowable, Distance, DotProduct, IndexSerializer, PlainSparseDataset,
    PlainSparseDatasetGrowable, PlainSparseQuantizer, SpaceUsage, SparseVectorView,
};

type TermId = u16;
type HeadIndex = PlainInvertedIndex<TermId, f32>;

const RESIDUAL_MAGIC_FP32: u64 = 0x3153_4C49_4154_5352; // "RSTAILS1"
const RESIDUAL_MAGIC_Q5B: u64 = 0x3151_4235_5345_5252; // "RRES5BQ1"
const LABELS_MAGIC: u64 = 0x314C_424C_4952_534C; // "LSRILBL1"

#[derive(Parser)]
#[command(
    name = "lsri",
    about = "Label-Stratified Residual Index (LSRI) for Filtered Learned Sparse Retrieval"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Build shared Seismic head index + strictly deduplicated per-label residual index
    Build {
        /// Document sparse vectors (.jsonl or .csr)
        #[arg(long)]
        docs: PathBuf,
        /// Document labels (.jsonl or .tsv)
        #[arg(long)]
        labels: PathBuf,
        /// Output directory for index artifacts
        #[arg(long)]
        output: PathBuf,
        /// Global head index truncation depth (postings per term)
        #[arg(long, default_value_t = 3500)]
        head_lambda: usize,
        /// Per-label residual truncation depth (postings per term per indexed label)
        #[arg(long, default_value_t = 250)]
        residual_lambda: usize,
        /// Minimum label support to build a residual (<=1.0: fraction of corpus; >1.0: doc count).
        /// Filters with <= min_support docs are routed to exact forward-index Pull.
        #[arg(long, default_value_t = 0.10)]
        min_support: f64,
        /// Maximum label support to build a residual (<=1.0: fraction of corpus; >1.0: doc count).
        /// Filters with >= max_support docs are routed to global head only.
        #[arg(long, default_value_t = 0.50)]
        max_support: f64,
        /// Compress residual postings using 5-byte quantization (u32 doc_id + u8 weight + f32 scale)
        #[arg(long, default_value_t = false)]
        quant5b: bool,
        /// Enable reachability-aware global optimal adaptive residual allocation (A2)
        #[arg(long, default_value_t = false)]
        adaptive: bool,
        /// Total residual posting budget B across all (term, label) slots when --adaptive is set.
        /// Defaults to 40% of the uniform --residual-lambda posting count if omitted.
        #[arg(long)]
        adaptive_budget: Option<usize>,
        /// Head-coverage saturation exponent alpha in (h_{t,L} + k + tau)^(-alpha)
        #[arg(long, default_value_t = 0.7)]
        adaptive_alpha: f64,
        /// Inverse-support label fairness exponent beta in (N_ref / S_L)^beta
        #[arg(long, default_value_t = 0.5)]
        adaptive_beta: f64,
        /// Posting weight exponent p in w_{t,L,k}^p
        #[arg(long, default_value_t = 1.5)]
        adaptive_p: f64,
        /// Rank smoothing constant tau in (h_{t,L} + k + tau)^(-alpha)
        #[arg(long, default_value_t = 10.0)]
        adaptive_tau: f64,
        /// Maximum per-slot candidate depth considered during adaptive allocation
        #[arg(long, default_value_t = 2000)]
        adaptive_max_cap: usize,
    },
    /// Search an LSRI index using 3-way routing (Pull / Head+Residual / Head-only)
    Search {
        /// Index directory produced by `lsri build`
        #[arg(long)]
        index: PathBuf,
        /// Queries in JSONL format: {"id": 0, "indices": [...], "values": [...], "filter": [...]}
        #[arg(long)]
        queries: PathBuf,
        /// Output JSONL path
        #[arg(long)]
        output: PathBuf,
        /// Number of top results to return per query
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        /// Residual candidate pool size M before exact forward-index reranking
        #[arg(long, default_value_t = 1000)]
        top_m: usize,
        /// Head query_cut for head+residual route (0 = all query terms)
        #[arg(long, default_value_t = 20)]
        head_cut: usize,
        /// Head heap_factor for head+residual route
        #[arg(long, default_value_t = 0.5)]
        head_hf: f32,
        /// Head query_cut for unfiltered / wide-filter route (0 = all query terms)
        #[arg(long, default_value_t = 10)]
        wide_cut: usize,
        /// Head heap_factor for unfiltered / wide-filter route
        #[arg(long, default_value_t = 0.7)]
        wide_hf: f32,
        /// Override exact Pull threshold (defaults to min_support_docs from meta.json)
        #[arg(long)]
        pull_threshold: Option<usize>,
    },
}

#[derive(Deserialize)]
struct DocJsonl {
    #[serde(default)]
    id: Option<u32>,
    indices: Vec<u32>,
    values: Vec<f32>,
}

#[derive(Deserialize)]
struct LabelJsonl {
    id: u32,
    labels: Vec<String>,
}

#[derive(Deserialize)]
struct QueryJsonl {
    id: usize,
    indices: Vec<u32>,
    values: Vec<f32>,
    #[serde(default)]
    filter: Vec<String>,
}

#[derive(Serialize, Deserialize)]
struct LabelMeta {
    name: String,
    support: usize,
    residual_id: Option<usize>,
}

#[derive(Serialize, Deserialize)]
struct IndexMeta {
    num_docs: usize,
    dim: usize,
    head_lambda: usize,
    residual_lambda: usize,
    min_support_docs: usize,
    max_support_docs: usize,
    quant5b: bool,
    #[serde(default)]
    adaptive: bool,
    #[serde(default)]
    adaptive_postings: Option<usize>,
    #[serde(default)]
    adaptive_zero_slot_pct: Option<f64>,
    #[serde(default)]
    adaptive_max_depth: Option<usize>,
    num_labels: usize,
    num_residual_labels: usize,
    head_index_bytes: usize,
    forward_index_bytes: usize,
    rank_gate_bytes: usize,
    residual_bytes: usize,
    labels: Vec<LabelMeta>,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Posting {
    doc: u32,
    weight: f32,
}

enum ResidualValues {
    Fp32(Vec<Posting>),
    Quant5B {
        ids: Vec<u32>,
        codes: Vec<u8>,
        scales: Vec<f32>,
    },
}

struct ResidualIndex {
    ptr: Vec<u64>,
    values: ResidualValues,
    num_residual_labels: usize,
    dim: usize,
}

impl ResidualIndex {
    fn save(&self, path: &Path, num_docs: usize, quota: usize) {
        let mut w = BufWriter::new(File::create(path).expect("failed to create residual.bin"));
        match &self.values {
            ResidualValues::Fp32(postings) => {
                let header = [
                    RESIDUAL_MAGIC_FP32,
                    num_docs as u64,
                    self.dim as u64,
                    self.num_residual_labels as u64,
                    quota as u64,
                    postings.len() as u64,
                ];
                write_slice(&mut w, &header);
                write_slice(&mut w, &self.ptr);
                write_slice(&mut w, postings);
            }
            ResidualValues::Quant5B { ids, codes, scales } => {
                let header = [
                    RESIDUAL_MAGIC_Q5B,
                    num_docs as u64,
                    self.dim as u64,
                    self.num_residual_labels as u64,
                    quota as u64,
                    ids.len() as u64,
                    255u64,
                    1u64,
                ];
                write_slice(&mut w, &header);
                write_slice(&mut w, &self.ptr);
                write_slice(&mut w, scales);
                write_slice(&mut w, ids);
                write_slice(&mut w, codes);
            }
        }
        w.flush().unwrap();
    }

    fn load(path: &Path) -> Self {
        let mut f = File::open(path).expect("failed to open residual.bin");
        let h = read_vec::<u64>(&mut f, 6);
        let magic = h[0];
        let dim = h[2] as usize;
        let num_residual_labels = h[3] as usize;
        let nz = h[5] as usize;
        let quant = magic == RESIDUAL_MAGIC_Q5B;
        if quant {
            let extra = read_vec::<u64>(&mut f, 2);
            assert_eq!(extra, vec![255, 1], "unsupported 5B residual header");
        } else {
            assert_eq!(magic, RESIDUAL_MAGIC_FP32, "invalid residual.bin magic");
        }
        let slots = dim * num_residual_labels;
        let ptr = read_vec::<u64>(&mut f, slots + 1);
        let values = if quant {
            let scales = read_vec::<f32>(&mut f, slots);
            let ids = read_vec::<u32>(&mut f, nz);
            let codes = read_vec::<u8>(&mut f, nz);
            ResidualValues::Quant5B { ids, codes, scales }
        } else {
            ResidualValues::Fp32(read_vec::<Posting>(&mut f, nz))
        };
        Self {
            ptr,
            values,
            num_residual_labels,
            dim,
        }
    }

    fn bytes(&self) -> usize {
        self.ptr.len() * 8
            + match &self.values {
                ResidualValues::Fp32(v) => v.len() * std::mem::size_of::<Posting>(),
                ResidualValues::Quant5B { ids, codes, scales } => {
                    ids.len() * 4 + codes.len() + scales.len() * 4
                }
            }
    }

    #[inline]
    fn visit<F: FnMut(u32, f64)>(&self, term: usize, res_label: usize, mask: &[u8], mut f: F) {
        if self.num_residual_labels == 0 || term >= self.dim {
            return;
        }
        let slot = term * self.num_residual_labels + res_label;
        let a = self.ptr[slot] as usize;
        let b = self.ptr[slot + 1] as usize;
        match &self.values {
            ResidualValues::Fp32(v) => {
                for p in &v[a..b] {
                    if mask[p.doc as usize] != 0 {
                        f(p.doc, f64::from(p.weight));
                    }
                }
            }
            ResidualValues::Quant5B { ids, codes, scales } => {
                let factor = f64::from(scales[slot]) / 255.0;
                for j in a..b {
                    let doc = ids[j];
                    if mask[doc as usize] != 0 {
                        f(doc, f64::from(codes[j]) * factor);
                    }
                }
            }
        }
    }
}

struct LabelStore {
    ptr: Vec<u64>,
    docs: Vec<u32>,
    name_to_id: HashMap<String, usize>,
    residual_id: Vec<Option<usize>>,
}

impl LabelStore {
    fn save(path: &Path, label_docs: &[Vec<u32>]) {
        let mut ptr = Vec::with_capacity(label_docs.len() + 1);
        let mut flat = Vec::new();
        ptr.push(0u64);
        for list in label_docs {
            flat.extend_from_slice(list);
            ptr.push(flat.len() as u64);
        }
        let mut w = BufWriter::new(File::create(path).expect("failed to create labels.bin"));
        let header = [LABELS_MAGIC, label_docs.len() as u64, flat.len() as u64];
        write_slice(&mut w, &header);
        write_slice(&mut w, &ptr);
        write_slice(&mut w, &flat);
        w.flush().unwrap();
    }

    fn load(path: &Path, meta: &IndexMeta) -> Self {
        let mut f = File::open(path).expect("failed to open labels.bin");
        let h = read_vec::<u64>(&mut f, 3);
        assert_eq!(h[0], LABELS_MAGIC, "invalid labels.bin magic");
        let n_labels = h[1] as usize;
        let n_entries = h[2] as usize;
        assert_eq!(n_labels, meta.labels.len());
        let ptr = read_vec::<u64>(&mut f, n_labels + 1);
        let docs = read_vec::<u32>(&mut f, n_entries);
        let mut name_to_id = HashMap::with_capacity(n_labels);
        let mut residual_id = Vec::with_capacity(n_labels);
        for (i, lm) in meta.labels.iter().enumerate() {
            name_to_id.insert(lm.name.clone(), i);
            residual_id.push(lm.residual_id);
        }
        Self {
            ptr,
            docs,
            name_to_id,
            residual_id,
        }
    }

    fn docs(&self, label_id: usize) -> &[u32] {
        &self.docs[self.ptr[label_id] as usize..self.ptr[label_id + 1] as usize]
    }
}

fn write_slice<T: Copy>(w: &mut BufWriter<File>, data: &[T]) {
    let bytes = unsafe {
        std::slice::from_raw_parts(
            data.as_ptr() as *const u8,
            data.len() * std::mem::size_of::<T>(),
        )
    };
    w.write_all(bytes).expect("write failed");
}

fn read_vec<T: Copy + Default>(f: &mut File, n: usize) -> Vec<T> {
    let mut v = vec![T::default(); n];
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>())
    };
    f.read_exact(bytes).expect("read failed");
    v
}

fn load_docs(path: &Path) -> (PlainSparseDataset<TermId, f32, DotProduct>, usize) {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "csr" {
        let mut f = File::open(path).expect("failed to open .csr file");
        let h = read_vec::<u64>(&mut f, 3);
        let num_docs = h[0] as usize;
        let dim = h[1] as usize;
        let nnz = h[2] as usize;
        assert!(
            dim <= (TermId::MAX as usize) + 1,
            "vocab dim {dim} exceeds u16 limit (65536)"
        );
        let indptr = read_vec::<u64>(&mut f, num_docs + 1);
        let indices = read_vec::<u32>(&mut f, nnz);
        let values = read_vec::<f32>(&mut f, nnz);
        let quantizer = PlainSparseQuantizer::<TermId, f32, DotProduct>::new(dim, dim);
        let mut ds = PlainSparseDatasetGrowable::<TermId, f32, DotProduct>::new(quantizer);
        let mut pairs: Vec<(TermId, f32)> = Vec::new();
        for d in 0..num_docs {
            let a = indptr[d] as usize;
            let b = indptr[d + 1] as usize;
            pairs.clear();
            for j in a..b {
                if values[j] > 0.0 {
                    pairs.push((indices[j] as TermId, values[j]));
                }
            }
            assert!(
                !pairs.is_empty(),
                "doc {d} has no positive entries (Seismic rank gate requires >=1 non-zero per doc)"
            );
            pairs.sort_unstable_by_key(|x| x.0);
            let comps: Vec<TermId> = pairs.iter().map(|x| x.0).collect();
            let vals: Vec<f32> = pairs.iter().map(|x| x.1).collect();
            ds.push(SparseVectorView::new(&comps, &vals));
        }
        (ds.into(), dim)
    } else {
        // JSONL
        let reader = BufReader::new(File::open(path).expect("failed to open docs .jsonl"));
        let mut raw_docs: Vec<(Vec<TermId>, Vec<f32>)> = Vec::new();
        let mut max_term = 0usize;
        for (line_idx, line) in reader.lines().enumerate() {
            let line = line.expect("failed reading docs line");
            if line.trim().is_empty() {
                continue;
            }
            let rec: DocJsonl = serde_json::from_str(&line)
                .unwrap_or_else(|e| panic!("invalid JSON at line {}: {e}", line_idx + 1));
            if let Some(id) = rec.id {
                assert_eq!(
                    id as usize,
                    raw_docs.len(),
                    "docs must be ordered consecutively starting from id=0"
                );
            }
            assert_eq!(rec.indices.len(), rec.values.len());
            let mut pairs: Vec<(TermId, f32)> = rec
                .indices
                .into_iter()
                .zip(rec.values)
                .filter(|&(_, v)| v > 0.0)
                .map(|(t, v)| {
                    assert!(
                        t <= TermId::MAX as u32,
                        "term id {t} exceeds u16 limit (65535)"
                    );
                    max_term = max_term.max(t as usize);
                    (t as TermId, v)
                })
                .collect();
            assert!(
                !pairs.is_empty(),
                "doc {} has no positive entries",
                raw_docs.len()
            );
            pairs.sort_unstable_by_key(|x| x.0);
            let comps: Vec<TermId> = pairs.iter().map(|x| x.0).collect();
            let vals: Vec<f32> = pairs.iter().map(|x| x.1).collect();
            raw_docs.push((comps, vals));
        }
        let dim = max_term + 1;
        let quantizer = PlainSparseQuantizer::<TermId, f32, DotProduct>::new(dim, dim);
        let mut ds = PlainSparseDatasetGrowable::<TermId, f32, DotProduct>::new(quantizer);
        for (comps, vals) in raw_docs {
            ds.push(SparseVectorView::new(&comps, &vals));
        }
        (ds.into(), dim)
    }
}

fn load_labels(path: &Path, num_docs: usize) -> (Vec<String>, Vec<Vec<u32>>) {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let reader = BufReader::new(File::open(path).expect("failed to open labels file"));
    let mut map: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    for (line_idx, line) in reader.lines().enumerate() {
        let line = line.expect("failed reading labels line");
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if ext == "tsv" {
            let mut parts = trimmed.split('\t');
            let doc_id: u32 = parts
                .next()
                .expect("missing doc_id")
                .parse()
                .expect("invalid doc_id");
            assert!((doc_id as usize) < num_docs, "doc_id {doc_id} out of range");
            if let Some(lbls) = parts.next() {
                for l in lbls.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                    map.entry(l.to_string()).or_default().push(doc_id);
                }
            }
        } else {
            let rec: LabelJsonl = serde_json::from_str(trimmed)
                .unwrap_or_else(|e| panic!("invalid label JSON at line {}: {e}", line_idx + 1));
            assert!(
                (rec.id as usize) < num_docs,
                "doc_id {} out of range",
                rec.id
            );
            for l in rec.labels {
                if !l.is_empty() {
                    map.entry(l).or_default().push(rec.id);
                }
            }
        }
    }
    let mut names = Vec::with_capacity(map.len());
    let mut docs = Vec::with_capacity(map.len());
    for (name, mut list) in map {
        list.sort_unstable();
        list.dedup();
        names.push(name);
        docs.push(list);
    }
    (names, docs)
}

fn resolve_threshold(v: f64, num_docs: usize) -> usize {
    if v <= 1.0 {
        ((num_docs as f64) * v).round() as usize
    } else {
        v.round() as usize
    }
}

fn init_rank_gate(index: &HeadIndex) -> usize {
    let starts: Vec<usize> = (0..index.len())
        .map(|d| index.dataset().range_from_id(d as u64).start)
        .collect();
    let end = index.dataset().range_from_id(index.len() as u64 - 1).end;
    filter_gate::init_rank(&starts, end)
}

#[derive(Clone, Copy)]
struct AdaptiveConfig {
    enabled: bool,
    budget: Option<usize>,
    alpha: f64,
    beta: f64,
    p_exp: f64,
    tau: f64,
    max_cap: usize,
}

#[inline]
fn adaptive_utility(gamma: f64, w: f32, h_tl: usize, k1: usize, cfg: AdaptiveConfig) -> f32 {
    let wp = if cfg.p_exp == 0.0 {
        1.0
    } else if cfg.p_exp == 1.0 {
        f64::from(w)
    } else {
        f64::from(w).powf(cfg.p_exp)
    };
    let denom = if cfg.alpha == 0.0 {
        1.0
    } else {
        (h_tl as f64 + k1 as f64 + cfg.tau).powf(cfg.alpha)
    };
    (gamma * wp / denom) as f32
}

fn build_cmd(
    docs_path: &Path,
    labels_path: &Path,
    output_dir: &Path,
    head_lambda: usize,
    residual_lambda: usize,
    min_support: f64,
    max_support: f64,
    quant5b: bool,
    adaptive: AdaptiveConfig,
) {
    let total_start = Instant::now();
    fs::create_dir_all(output_dir).expect("failed to create output directory");

    println!("[1/4] Loading sparse documents from {:?} ...", docs_path);
    let (dataset, dim) = load_docs(docs_path);
    let num_docs = dataset.len();
    println!("      Loaded {num_docs} documents, vocab dim = {dim}");

    println!("[2/4] Loading document labels from {:?} ...", labels_path);
    let (label_names, label_docs) = load_labels(labels_path, num_docs);
    let min_support_docs = resolve_threshold(min_support, num_docs);
    let max_support_docs = resolve_threshold(max_support, num_docs);
    println!(
        "      Found {} unique labels; residual support window = ({}, {})",
        label_names.len(),
        min_support_docs,
        max_support_docs
    );

    let mut label_metas = Vec::with_capacity(label_names.len());
    let mut doc_res_labels: Vec<Vec<usize>> = vec![Vec::new(); num_docs];
    let mut res_label_supports: Vec<usize> = Vec::new();
    let mut num_residual_labels = 0usize;
    for (i, (name, docs)) in label_names.iter().zip(&label_docs).enumerate() {
        let support = docs.len();
        let res_id = if support > min_support_docs && support < max_support_docs {
            let rid = num_residual_labels;
            num_residual_labels += 1;
            res_label_supports.push(support);
            for &d in docs {
                doc_res_labels[d as usize].push(rid);
            }
            Some(rid)
        } else {
            None
        };
        label_metas.push(LabelMeta {
            name: name.clone(),
            support,
            residual_id: res_id,
        });
        let _ = i;
    }
    println!(
        "      Selected {} / {} labels for residual layer",
        num_residual_labels,
        label_names.len()
    );

    println!(
        "[3/4] Building shared Seismic global head index (lambda = {head_lambda}) ..."
    );
    let head_start = Instant::now();
    let head_index = HeadIndex::build(
        dataset,
        Configuration::default().pruning_strategy(PruningStrategy::FixedSize {
            n_postings: head_lambda,
        }),
    );
    let head_path = output_dir.join("head.seismic");
    head_index
        .save_index(head_path.to_str().unwrap())
        .expect("failed to save head.seismic");
    let head_index_bytes = head_index.space_usage_bytes();
    let forward_index_bytes = head_index.dataset().space_usage_bytes();
    let rank_gate_bytes = init_rank_gate(&head_index);
    println!(
        "      Head built in {:.2}s (total head+forward = {:.2} MB)",
        head_start.elapsed().as_secs_f64(),
        (head_index_bytes + rank_gate_bytes) as f64 / 1e6
    );

    if adaptive.enabled {
        println!(
            "[4/4] Building adaptive (A2) deduplicated residuals (alpha={}, beta={}, p={}, tau={}, max_cap={}, quant5b={}) ...",
            adaptive.alpha, adaptive.beta, adaptive.p_exp, adaptive.tau, adaptive.max_cap, quant5b
        );
    } else {
        println!(
            "[4/4] Building strictly deduplicated per-label residuals (lambda = {residual_lambda}, quant5b = {quant5b}) ..."
        );
    }
    let res_start = Instant::now();
    // Build full inverted lists from the forward index for residual construction
    let mut full_inv: Vec<Vec<Posting>> = vec![Vec::new(); dim];
    let build_any = num_residual_labels > 0 && (adaptive.enabled || residual_lambda > 0);
    if build_any {
        for d in 0..num_docs {
            if doc_res_labels[d].is_empty() {
                continue;
            }
            let v = head_index.dataset().get(d as u64);
            for (&t, &w) in v.components().iter().zip(v.values()) {
                if w > 0.0 {
                    full_inv[t as usize].push(Posting {
                        doc: d as u32,
                        weight: w,
                    });
                }
            }
        }
    }

    let total_slots = dim * num_residual_labels;
    let mut ptr = Vec::with_capacity(total_slots + 1);
    ptr.push(0u64);
    let mut fp32_data: Vec<Posting> = Vec::new();
    let mut q5b_ids: Vec<u32> = Vec::new();
    let mut q5b_codes: Vec<u8> = Vec::new();
    let mut q5b_scales: Vec<f32> = if quant5b {
        Vec::with_capacity(total_slots)
    } else {
        Vec::new()
    };

    let mut in_head = vec![0u8; num_docs];
    let mut per_label_buf: Vec<Vec<Posting>> = vec![Vec::new(); num_residual_labels];
    let mut adaptive_zero_slots: usize = 0;
    let mut adaptive_max_depth: usize = 0;
    let mut adaptive_postings_written: usize = 0;

    if adaptive.enabled && num_residual_labels > 0 {
        // Compute scale-free N_ref = mean support of residual-indexed labels
        let n_ref = res_label_supports.iter().sum::<usize>() as f64 / num_residual_labels as f64;
        let gammas: Vec<f64> = res_label_supports
            .iter()
            .map(|&s| (n_ref / (s.max(1) as f64)).powf(adaptive.beta))
            .collect();

        // Log-spaced histogram to find exact global utility threshold theta* in O(M) time, < 2 MB RAM
        const NBINS: usize = 200_000;
        const LOG_MIN: f64 = -25.0;
        const LOG_MAX: f64 = 15.0;
        const INV_SPAN: f64 = (NBINS as f64) / (LOG_MAX - LOG_MIN);
        let bin_of = |u: f32| -> usize {
            if u <= 0.0 {
                return 0;
            }
            let lu = f64::from(u).ln();
            if lu <= LOG_MIN {
                0
            } else if lu >= LOG_MAX {
                NBINS + 1
            } else {
                1 + ((lu - LOG_MIN) * INV_SPAN) as usize
            }
        };

        // Pass 1: filter non-head, sort each term's postings once, and populate utility histogram
        let mut hist = vec![0u64; NBINS + 2];
        let mut h_cnt = vec![0usize; num_residual_labels];
        let mut total_cand: usize = 0;
        let mut uniform_equiv_postings: usize = 0;
        let mut term_h_cnts: Vec<Vec<u32>> = Vec::with_capacity(dim);

        for t in 0..dim {
            let head_docs = head_index.get_doc_ids_in_postings(t);
            h_cnt.fill(0);
            for &d in &head_docs {
                in_head[d] = 1;
                for &rid in &doc_res_labels[d] {
                    h_cnt[rid] += 1;
                }
            }
            term_h_cnts.push(h_cnt.iter().map(|&x| x as u32).collect());

            let postings = &mut full_inv[t];
            postings.retain(|p| in_head[p.doc as usize] == 0);
            postings.sort_unstable_by(|a, b| {
                b.weight
                    .total_cmp(&a.weight)
                    .then_with(|| a.doc.cmp(&b.doc))
            });

            for buf in &mut per_label_buf {
                buf.clear();
            }
            for p in postings.iter() {
                for &rid in &doc_res_labels[p.doc as usize] {
                    if per_label_buf[rid].len() < adaptive.max_cap {
                        per_label_buf[rid].push(*p);
                    }
                }
            }
            for rid in 0..num_residual_labels {
                let list = &per_label_buf[rid];
                uniform_equiv_postings += list.len().min(residual_lambda);
                for (k0, p) in list.iter().enumerate() {
                    let u = adaptive_utility(gammas[rid], p.weight, h_cnt[rid], k0 + 1, adaptive);
                    hist[bin_of(u)] += 1;
                    total_cand += 1;
                }
            }
            for &d in &head_docs {
                in_head[d] = 0;
            }
        }

        let target_budget = adaptive
            .budget
            .unwrap_or_else(|| ((uniform_equiv_postings as f64) * 0.40).round() as usize)
            .min(total_cand);

        let theta: f32 = if target_budget >= total_cand {
            0.0
        } else {
            let mut acc = 0u64;
            let mut cut_bin = NBINS + 1;
            for b in (0..=NBINS + 1).rev() {
                if acc + hist[b] >= target_budget as u64 {
                    cut_bin = b;
                    break;
                }
                acc += hist[b];
            }
            if cut_bin == 0 {
                0.0
            } else {
                (LOG_MIN + (cut_bin as f64) / INV_SPAN).exp() as f32
            }
        };

        // Pass 2: materialize globally optimal adaptive lists (FP32 or Quant5B)
        for t in 0..dim {
            let postings = std::mem::take(&mut full_inv[t]);
            for buf in &mut per_label_buf {
                buf.clear();
            }
            for p in &postings {
                for &rid in &doc_res_labels[p.doc as usize] {
                    if per_label_buf[rid].len() < adaptive.max_cap {
                        per_label_buf[rid].push(*p);
                    }
                }
            }
            let hc = &term_h_cnts[t];
            for rid in 0..num_residual_labels {
                let list = &per_label_buf[rid];
                let mut keep = 0usize;
                while keep < list.len()
                    && adaptive_utility(
                        gammas[rid],
                        list[keep].weight,
                        hc[rid] as usize,
                        keep + 1,
                        adaptive,
                    ) >= theta
                {
                    keep += 1;
                }
                if keep == 0 {
                    adaptive_zero_slots += 1;
                } else {
                    adaptive_max_depth = adaptive_max_depth.max(keep);
                    adaptive_postings_written += keep;
                }
                let kept = &list[..keep];
                if quant5b {
                    let max_w = kept.first().map(|p| p.weight).unwrap_or(0.0);
                    q5b_scales.push(max_w);
                    let inv_scale = if max_w > 0.0 { 255.0 / max_w } else { 0.0 };
                    for p in kept {
                        q5b_ids.push(p.doc);
                        let code = (p.weight * inv_scale).round().clamp(0.0, 255.0) as u8;
                        q5b_codes.push(code);
                    }
                    ptr.push(q5b_ids.len() as u64);
                } else {
                    fp32_data.extend_from_slice(kept);
                    ptr.push(fp32_data.len() as u64);
                }
            }
        }
        let zero_pct = if total_slots > 0 {
            100.0 * (adaptive_zero_slots as f64) / (total_slots as f64)
        } else {
            0.0
        };
        println!(
            "      Adaptive A2 allocation: budget={target_budget}, kept={adaptive_postings_written}, theta={theta:.6}, zero_slots={adaptive_zero_slots}/{total_slots} ({zero_pct:.1}%), max_depth={adaptive_max_depth}"
        );
    } else {
        for t in 0..dim {
            if num_residual_labels == 0 {
                break;
            }
            let head_docs = head_index.get_doc_ids_in_postings(t);
            for &d in &head_docs {
                in_head[d] = 1;
            }

            let mut postings = std::mem::take(&mut full_inv[t]);
            postings.retain(|p| in_head[p.doc as usize] == 0);
            postings.sort_unstable_by(|a, b| {
                b.weight
                    .total_cmp(&a.weight)
                    .then_with(|| a.doc.cmp(&b.doc))
            });

            for buf in &mut per_label_buf {
                buf.clear();
            }
            for p in &postings {
                for &rid in &doc_res_labels[p.doc as usize] {
                    if per_label_buf[rid].len() < residual_lambda {
                        per_label_buf[rid].push(*p);
                    }
                }
            }

            for rid in 0..num_residual_labels {
                let list = &per_label_buf[rid];
                if quant5b {
                    let max_w = list.first().map(|p| p.weight).unwrap_or(0.0);
                    q5b_scales.push(max_w);
                    let inv_scale = if max_w > 0.0 { 255.0 / max_w } else { 0.0 };
                    for p in list {
                        q5b_ids.push(p.doc);
                        let code = (p.weight * inv_scale).round().clamp(0.0, 255.0) as u8;
                        q5b_codes.push(code);
                    }
                    ptr.push(q5b_ids.len() as u64);
                } else {
                    fp32_data.extend_from_slice(list);
                    ptr.push(fp32_data.len() as u64);
                }
            }

            for &d in &head_docs {
                in_head[d] = 0;
            }
        }
    }

    let residual = ResidualIndex {
        ptr,
        values: if quant5b {
            ResidualValues::Quant5B {
                ids: q5b_ids,
                codes: q5b_codes,
                scales: q5b_scales,
            }
        } else {
            ResidualValues::Fp32(fp32_data)
        },
        num_residual_labels,
        dim,
    };
    let residual_bytes = residual.bytes();
    residual.save(&output_dir.join("residual.bin"), num_docs, residual_lambda);
    LabelStore::save(&output_dir.join("labels.bin"), &label_docs);

    let meta = IndexMeta {
        num_docs,
        dim,
        head_lambda,
        residual_lambda,
        min_support_docs,
        max_support_docs,
        quant5b,
        adaptive: adaptive.enabled,
        adaptive_postings: if adaptive.enabled {
            Some(adaptive_postings_written)
        } else {
            None
        },
        adaptive_zero_slot_pct: if adaptive.enabled && total_slots > 0 {
            Some(100.0 * (adaptive_zero_slots as f64) / (total_slots as f64))
        } else {
            None
        },
        adaptive_max_depth: if adaptive.enabled {
            Some(adaptive_max_depth)
        } else {
            None
        },
        num_labels: label_names.len(),
        num_residual_labels,
        head_index_bytes,
        forward_index_bytes,
        rank_gate_bytes,
        residual_bytes,
        labels: label_metas,
    };
    fs::write(
        output_dir.join("meta.json"),
        serde_json::to_string_pretty(&meta).unwrap(),
    )
    .expect("failed to write meta.json");

    println!(
        "      Residual built in {:.2}s (residual = {:.2} MB, total static = {:.2} MB)",
        res_start.elapsed().as_secs_f64(),
        residual_bytes as f64 / 1e6,
        (head_index_bytes + rank_gate_bytes + residual_bytes) as f64 / 1e6
    );
    println!(
        "Done in {:.2}s. Index saved to {:?}",
        total_start.elapsed().as_secs_f64(),
        output_dir
    );
}

#[derive(Clone, Copy, Serialize)]
struct ScoredDoc {
    doc_id: u32,
    score: f64,
}

fn cmp_scored(a: &ScoredDoc, b: &ScoredDoc) -> std::cmp::Ordering {
    b.score
        .total_cmp(&a.score)
        .then_with(|| a.doc_id.cmp(&b.doc_id))
}

fn keep_top_k(v: &mut Vec<ScoredDoc>, k: usize) {
    if v.len() > k {
        v.select_nth_unstable_by(k, cmp_scored);
        v.truncate(k);
    }
    v.sort_unstable_by(cmp_scored);
}

#[inline]
fn exact_score(index: &HeadIndex, doc_id: u32, dense_q: &[f64]) -> f64 {
    let v = index.dataset().get(doc_id as u64);
    let mut s = 0.0f64;
    for (&t, &w) in v.components().iter().zip(v.values()) {
        s += dense_q[t as usize] * f64::from(w);
    }
    s
}

fn intersect_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len().min(b.len()));
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out
}

#[derive(Serialize)]
struct SearchOutput {
    id: usize,
    route: &'static str,
    legal_docs: usize,
    results: Vec<ScoredDoc>,
    prep_us: f64,
    head_us: f64,
    residual_us: f64,
    rerank_us: f64,
    total_us: f64,
}

fn search_cmd(
    index_dir: &Path,
    queries_path: &Path,
    output_path: &Path,
    top_k: usize,
    top_m: usize,
    head_cut: usize,
    head_hf: f32,
    wide_cut: usize,
    wide_hf: f32,
    pull_threshold_override: Option<usize>,
) {
    let meta: IndexMeta = serde_json::from_str(
        &fs::read_to_string(index_dir.join("meta.json")).expect("failed to read meta.json"),
    )
    .expect("invalid meta.json");

    let head_index = HeadIndex::load_index(index_dir.join("head.seismic").to_str().unwrap())
        .expect("failed to load head.seismic");
    let _rank_bytes = init_rank_gate(&head_index);
    filter_gate::set_early(true);
    filter_gate::set_scalar(false);

    let residual = ResidualIndex::load(&index_dir.join("residual.bin"));
    let labels = LabelStore::load(&index_dir.join("labels.bin"), &meta);

    let pull_threshold = pull_threshold_override.unwrap_or(meta.min_support_docs);
    let max_support_docs = meta.max_support_docs;

    let mut mask = vec![0u8; meta.num_docs];
    let mut dense_q = vec![0.0f64; meta.dim];
    let mut partial = vec![0.0f64; meta.num_docs];
    let mut touched: Vec<u32> = Vec::with_capacity(32_768);

    let reader = BufReader::new(File::open(queries_path).expect("failed to open queries file"));
    let mut writer = BufWriter::new(File::create(output_path).expect("failed to create output"));

    let mut count = 0usize;
    let mut route_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut total_ms = 0.0f64;

    for (line_idx, line) in reader.lines().enumerate() {
        let line = line.expect("failed reading query line");
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let qrec: QueryJsonl = serde_json::from_str(trimmed)
            .unwrap_or_else(|e| panic!("invalid query JSON at line {}: {e}", line_idx + 1));

        let overall = Instant::now();
        let t_prep = Instant::now();

        let mut q_pairs: Vec<(TermId, f32)> = qrec
            .indices
            .into_iter()
            .zip(qrec.values)
            .filter(|&(t, v)| v > 0.0 && (t as usize) < meta.dim)
            .map(|(t, v)| (t as TermId, v))
            .collect();
        q_pairs.sort_unstable_by_key(|x| x.0);
        let q_comps: Vec<TermId> = q_pairs.iter().map(|x| x.0).collect();
        let q_vals: Vec<f32> = q_pairs.iter().map(|x| x.1).collect();
        let q_view = SparseVectorView::new(&q_comps, &q_vals);

        let mut results: Vec<ScoredDoc> = Vec::new();
        let mut head_us = 0.0;
        let mut residual_us = 0.0;
        let mut rerank_us = 0.0;
        let route: &'static str;
        let legal_docs_count: usize;

        if qrec.filter.is_empty() {
            // Unfiltered -> fast global head
            route = "head_only";
            legal_docs_count = meta.num_docs;
            filter_gate::clear();
            let prep_us = t_prep.elapsed().as_secs_f64() * 1e6;

            let t_h = Instant::now();
            let cut = if wide_cut == 0 {
                q_comps.len()
            } else {
                wide_cut.min(q_comps.len())
            };
            if cut > 0 {
                results = head_index
                    .search(q_view, top_k, cut, wide_hf, 0, false)
                    .into_iter()
                    .map(|x| ScoredDoc {
                        doc_id: x.vector as u32,
                        score: f64::from(x.distance.distance()),
                    })
                    .collect();
            }
            head_us = t_h.elapsed().as_secs_f64() * 1e6;
            let total_us = overall.elapsed().as_secs_f64() * 1e6;
            total_ms += total_us / 1000.0;
            *route_counts.entry(route).or_default() += 1;
            count += 1;

            let out = SearchOutput {
                id: qrec.id,
                route,
                legal_docs: legal_docs_count,
                results,
                prep_us,
                head_us,
                residual_us,
                rerank_us,
                total_us,
            };
            writeln!(writer, "{}", serde_json::to_string(&out).unwrap()).unwrap();
            continue;
        }

        // Resolve filter labels & compute intersection
        let mut label_ids: Vec<usize> = Vec::with_capacity(qrec.filter.len());
        let mut unknown = false;
        for name in &qrec.filter {
            if let Some(&lid) = labels.name_to_id.get(name) {
                label_ids.push(lid);
            } else {
                unknown = true;
                break;
            }
        }
        label_ids.sort_by_key(|&lid| labels.docs(lid).len());

        let legal_vec: Vec<u32> = if unknown || label_ids.is_empty() {
            Vec::new()
        } else if label_ids.len() == 1 {
            labels.docs(label_ids[0]).to_vec()
        } else {
            let mut cur = labels.docs(label_ids[0]).to_vec();
            for &lid in &label_ids[1..] {
                cur = intersect_sorted(&cur, labels.docs(lid));
                if cur.is_empty() {
                    break;
                }
            }
            cur
        };

        legal_docs_count = legal_vec.len();

        if legal_docs_count == 0 || q_comps.is_empty() {
            route = "empty";
            let prep_us = t_prep.elapsed().as_secs_f64() * 1e6;
            let total_us = overall.elapsed().as_secs_f64() * 1e6;
            total_ms += total_us / 1000.0;
            *route_counts.entry(route).or_default() += 1;
            count += 1;
            let out = SearchOutput {
                id: qrec.id,
                route,
                legal_docs: legal_docs_count,
                results,
                prep_us,
                head_us,
                residual_us,
                rerank_us,
                total_us,
            };
            writeln!(writer, "{}", serde_json::to_string(&out).unwrap()).unwrap();
            continue;
        }

        // Find sparsest parent label with a residual index
        let parent_res_id = label_ids
            .iter()
            .filter_map(|&lid| labels.residual_id[lid])
            .next();

        if legal_docs_count <= pull_threshold {
            // Route 1: Narrow filter -> exact forward-index Pull
            route = "pull";
            for &t in &q_comps {
                dense_q[t as usize] = 0.0;
            }
            for (&t, &w) in q_comps.iter().zip(&q_vals) {
                dense_q[t as usize] = f64::from(w);
            }
            let prep_us = t_prep.elapsed().as_secs_f64() * 1e6;

            let t_rr = Instant::now();
            results.reserve(top_k + 1);
            for &d in &legal_vec {
                let s = exact_score(&head_index, d, &dense_q);
                if s <= 0.0 {
                    continue;
                }
                let item = ScoredDoc {
                    doc_id: d,
                    score: s,
                };
                if results.len() == top_k
                    && cmp_scored(&item, results.last().unwrap()) != std::cmp::Ordering::Less
                {
                    continue;
                }
                results.push(item);
                results.sort_unstable_by(cmp_scored);
                if results.len() > top_k {
                    results.pop();
                }
            }
            for &t in &q_comps {
                dense_q[t as usize] = 0.0;
            }
            rerank_us = t_rr.elapsed().as_secs_f64() * 1e6;
            let total_us = overall.elapsed().as_secs_f64() * 1e6;
            total_ms += total_us / 1000.0;
            *route_counts.entry(route).or_default() += 1;
            count += 1;
            let out = SearchOutput {
                id: qrec.id,
                route,
                legal_docs: legal_docs_count,
                results,
                prep_us,
                head_us,
                residual_us,
                rerank_us,
                total_us,
            };
            writeln!(writer, "{}", serde_json::to_string(&out).unwrap()).unwrap();
            continue;
        }

        if legal_docs_count >= max_support_docs {
            // Route 3: Very wide filter -> fast head only
            route = "head_only";
            for &d in &legal_vec {
                mask[d as usize] = 1;
            }
            filter_gate::set_mode(&mask, filter_gate::Mode::Rank);
            let prep_us = t_prep.elapsed().as_secs_f64() * 1e6;

            let t_h = Instant::now();
            let cut = if wide_cut == 0 {
                q_comps.len()
            } else {
                wide_cut.min(q_comps.len())
            };
            results = head_index
                .search(q_view, top_k, cut, wide_hf, 0, false)
                .into_iter()
                .map(|x| ScoredDoc {
                    doc_id: x.vector as u32,
                    score: f64::from(x.distance.distance()),
                })
                .collect();
            head_us = t_h.elapsed().as_secs_f64() * 1e6;
            for &d in &legal_vec {
                mask[d as usize] = 0;
            }
            let total_us = overall.elapsed().as_secs_f64() * 1e6;
            total_ms += total_us / 1000.0;
            *route_counts.entry(route).or_default() += 1;
            count += 1;
            let out = SearchOutput {
                id: qrec.id,
                route,
                legal_docs: legal_docs_count,
                results,
                prep_us,
                head_us,
                residual_us,
                rerank_us,
                total_us,
            };
            writeln!(writer, "{}", serde_json::to_string(&out).unwrap()).unwrap();
            continue;
        }

        if let Some(res_label_id) = parent_res_id {
            // Route 2: Big label / AND -> strengthened head + strictly deduplicated residual + Top-M rerank
            route = "head_plus_residual";
            for &d in &legal_vec {
                mask[d as usize] = 1;
            }
            for (&t, &w) in q_comps.iter().zip(&q_vals) {
                dense_q[t as usize] = f64::from(w);
            }
            filter_gate::set_mode(&mask, filter_gate::Mode::Rank);
            let prep_us = t_prep.elapsed().as_secs_f64() * 1e6;

            let t_h = Instant::now();
            let cut = if head_cut == 0 {
                q_comps.len()
            } else {
                head_cut.min(q_comps.len())
            };
            results = head_index
                .search(q_view, top_k, cut, head_hf, 0, false)
                .into_iter()
                .map(|x| ScoredDoc {
                    doc_id: x.vector as u32,
                    score: f64::from(x.distance.distance()),
                })
                .collect();
            head_us = t_h.elapsed().as_secs_f64() * 1e6;

            let t_res = Instant::now();
            for (&term, &w) in q_comps.iter().zip(&q_vals) {
                let qw = f64::from(w);
                residual.visit(term as usize, res_label_id, &mask, |doc, rw| {
                    let contrib = qw * rw;
                    if contrib <= 0.0 {
                        return;
                    }
                    let d = doc as usize;
                    if partial[d] == 0.0 {
                        touched.push(doc);
                    }
                    partial[d] += contrib;
                });
            }
            let mut chosen = touched.clone();
            let cmp_partial = |a: &u32, b: &u32| {
                partial[*b as usize]
                    .total_cmp(&partial[*a as usize])
                    .then_with(|| a.cmp(b))
            };
            if chosen.len() > top_m {
                chosen.select_nth_unstable_by(top_m, cmp_partial);
                chosen.truncate(top_m);
            }
            chosen.sort_unstable_by(cmp_partial);
            residual_us = t_res.elapsed().as_secs_f64() * 1e6;

            let t_rr = Instant::now();
            for item in &mut results {
                item.score = exact_score(&head_index, item.doc_id, &dense_q);
            }
            let head_seeds: Vec<u32> = results.iter().map(|x| x.doc_id).collect();
            for d in chosen {
                if !head_seeds.contains(&d) {
                    results.push(ScoredDoc {
                        doc_id: d,
                        score: exact_score(&head_index, d, &dense_q),
                    });
                }
            }
            keep_top_k(&mut results, top_k);

            for &d in &touched {
                partial[d as usize] = 0.0;
            }
            touched.clear();
            for &t in &q_comps {
                dense_q[t as usize] = 0.0;
            }
            for &d in &legal_vec {
                mask[d as usize] = 0;
            }
            rerank_us = t_rr.elapsed().as_secs_f64() * 1e6;

            let total_us = overall.elapsed().as_secs_f64() * 1e6;
            total_ms += total_us / 1000.0;
            *route_counts.entry(route).or_default() += 1;
            count += 1;
            let out = SearchOutput {
                id: qrec.id,
                route,
                legal_docs: legal_docs_count,
                results,
                prep_us,
                head_us,
                residual_us,
                rerank_us,
                total_us,
            };
            writeln!(writer, "{}", serde_json::to_string(&out).unwrap()).unwrap();
        } else {
            // Fallback: exact Pull if no parent label has a residual index
            route = "pull_fallback";
            for (&t, &w) in q_comps.iter().zip(&q_vals) {
                dense_q[t as usize] = f64::from(w);
            }
            let prep_us = t_prep.elapsed().as_secs_f64() * 1e6;
            let t_rr = Instant::now();
            results.reserve(top_k + 1);
            for &d in &legal_vec {
                let s = exact_score(&head_index, d, &dense_q);
                if s <= 0.0 {
                    continue;
                }
                let item = ScoredDoc {
                    doc_id: d,
                    score: s,
                };
                if results.len() == top_k
                    && cmp_scored(&item, results.last().unwrap()) != std::cmp::Ordering::Less
                {
                    continue;
                }
                results.push(item);
                results.sort_unstable_by(cmp_scored);
                if results.len() > top_k {
                    results.pop();
                }
            }
            for &t in &q_comps {
                dense_q[t as usize] = 0.0;
            }
            rerank_us = t_rr.elapsed().as_secs_f64() * 1e6;
            let total_us = overall.elapsed().as_secs_f64() * 1e6;
            total_ms += total_us / 1000.0;
            *route_counts.entry(route).or_default() += 1;
            count += 1;
            let out = SearchOutput {
                id: qrec.id,
                route,
                legal_docs: legal_docs_count,
                results,
                prep_us,
                head_us,
                residual_us,
                rerank_us,
                total_us,
            };
            writeln!(writer, "{}", serde_json::to_string(&out).unwrap()).unwrap();
        }
    }

    writer.flush().unwrap();
    let avg_ms = if count > 0 {
        total_ms / count as f64
    } else {
        0.0
    };
    println!(
        "Searched {count} queries (avg {:.3} ms/query). Route breakdown: {:?}. Output: {:?}",
        avg_ms, route_counts, output_path
    );
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Build {
            docs,
            labels,
            output,
            head_lambda,
            residual_lambda,
            min_support,
            max_support,
            quant5b,
            adaptive,
            adaptive_budget,
            adaptive_alpha,
            adaptive_beta,
            adaptive_p,
            adaptive_tau,
            adaptive_max_cap,
        } => build_cmd(
            &docs,
            &labels,
            &output,
            head_lambda,
            residual_lambda,
            min_support,
            max_support,
            quant5b,
            AdaptiveConfig {
                enabled: adaptive,
                budget: adaptive_budget,
                alpha: adaptive_alpha,
                beta: adaptive_beta,
                p_exp: adaptive_p,
                tau: adaptive_tau,
                max_cap: adaptive_max_cap,
            },
        ),
        Commands::Search {
            index,
            queries,
            output,
            top_k,
            top_m,
            head_cut,
            head_hf,
            wide_cut,
            wide_hf,
            pull_threshold,
        } => search_cmd(
            &index,
            &queries,
            &output,
            top_k,
            top_m,
            head_cut,
            head_hf,
            wide_cut,
            wide_hf,
            pull_threshold,
        ),
    }
}
