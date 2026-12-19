# Label-Stratified Residual Index (LSRI)

A compact, high-recall filtered sparse vector retrieval engine built on top of **Seismic**, using a **Shared Global Head + Strictly Deduplicated Per-Label Residual + 3-Way Query Routing** architecture.

## Method Overview

Attribute filtering on inverted indexes for Learned Sparse Retrieval (LSR, e.g. SPLADE) suffers from **Answer Sinking**: valid Top-$k$ documents are pushed deep down global posting lists past static truncation lines, causing recall drops and block-max pruning degradation.

**LSRI** solves this without inflating the global index or duplicating hot head postings across overlapping labels:

```text
                        Query (with filter labels S)
                                     │
         ┌───────────────────────────┼───────────────────────────┐
         ▼                           ▼                           ▼
  Narrow (|S| ≤ min_sup)     Big Label / Multi-Label AND   Unfiltered / Wide (|S| ≥ max_sup)
  Exact Forward Pull         Head (q20, hf=0.5) +          Global Head Only (q10, hf=0.7)
  (0 residual memory)        Strict-Dedup Residual         (0 residual overhead)
                             + Top-M Exact Rerank
```

- **Shared Global Head**: Keeps a small global Seismic index (e.g., `--head-lambda 3500`) with pre-scoring filtering (`filter_gate`), directly scoring head candidates with the exact forward index to avoid single-pool partial-score truncation loss.
- **Strictly Deduplicated Residual Layer**: Only for intermediate-size labels (`min_support < |L| < max_support`), stores non-head postings **strictly excluding** documents already present in the global head. Supports:
  - **Adaptive Reachability-Aware Allocation (`--adaptive`, recommended)**: Solves a globally optimal concave budget-allocation problem across all `(term, label)` slots using marginal utility $u_{t,L}(k) = (N_{\text{ref}} / S_L)^\beta \cdot w_{t,L,k}^p / (h_{t,L} + k + \tau)^\alpha$, automatically pruning >90% of well-covered slots to depth 0 while allocating deeper lists to starved slots (4× smaller residual at equal or higher recall).
  - **Uniform Allocation** (default): Fixed `--residual-lambda` depth per `(term, label)` slot.
  - **5B Quantization (`--quant5b`)**: `u32 doc_id + u8 weight` + per-list `f32` scale (combinable with `--adaptive`).
- **Multi-Label AND Reuse**: Does not build indexes for label combinations; routes `A AND B` to the sparsest residual-indexed parent label while checking the full intersection mask.

---

## Quick Start

### 1. Build (Rust Nightly)

```bash
cargo build --release --no-default-features --bin lsri
```

> Note: The underlying `seismic` crate uses Rust 2024 edition / nightly features. Use a Rust nightly toolchain (e.g., `rustup toolchain install nightly && cargo +nightly build --release --no-default-features --bin lsri`).

### 2. Run the 1-Minute End-to-End Demo

```bash
python3 examples/run_demo.py
```

This generates a synthetic sparse dataset (3,000 docs, 512 dims, 10 overlapping labels, 50 mixed-filter queries), builds both FP32 and 5B quantized indexes, runs 3-way routed search, and verifies Recall@10 against exact brute-force ground truth.

---

## Using LSRI on Your Own Dataset

### Input Formats

1. **Documents (`--docs`)**:
   - **JSONL (`.jsonl`)**: one document per line, consecutive 0-based `id` (`indices` are term IDs in `0..65535`, `values` are positive floats):
     ```json
     {"id": 0, "indices": [12, 45, 309], "values": [1.42, 0.85, 2.10]}
     ```
   - **Binary CSR (`.csr`)**: compatible with `big-ann-benchmarks` sparse format (`u64 num_docs`, `u64 dim`, `u64 nnz`, `u64 indptr[num_docs+1]`, `u32 indices[nnz]`, `f32 values[nnz]`).
   - *Requirement*: every document must have at least 1 positive entry.

2. **Document Labels (`--labels`)**:
   - **JSONL (`.jsonl`)**:
     ```json
     {"id": 0, "labels": ["news", "tech"]}
     ```
   - **TSV (`.tsv`)**: `doc_id<TAB>label1,label2`

3. **Queries (`--queries`, `.jsonl`)**:
   ```json
   {"id": 0, "indices": [12, 309], "values": [1.1, 0.9], "filter": ["tech", "ai"]}
   ```
   - `"filter": []` → unfiltered (`head_only`)
   - `"filter": ["tech"]` → single-label filter
   - `"filter": ["tech", "ai"]` → multi-label `AND` filter

### Build Index

**Recommended (Adaptive A2 + 5B Quantization)**:
```bash
./target/release/lsri build \
  --docs path/to/docs.jsonl \
  --labels path/to/labels.jsonl \
  --output path/to/index_dir \
  --head-lambda 3500 \
  --adaptive \
  --adaptive-budget 16850000 \
  --min-support 0.10 \
  --max-support 0.50 \
  --quant5b
```

- `--adaptive`: enables reachability-aware global optimal residual allocation (defaults: `--adaptive-alpha 0.7`, `--adaptive-beta 0.5`, `--adaptive-p 1.5`, `--adaptive-tau 10.0`, `--adaptive-max-cap 2000`). If `--adaptive-budget` is omitted, it defaults to 40% of the uniform `--residual-lambda` posting count.
- Omit `--adaptive` for uniform per-slot truncation (`--residual-lambda 250`).
- `--min-support` / `--max-support`: values `<= 1.0` are treated as corpus fractions (e.g., `0.10` = 10% of documents); values `> 1.0` are treated as absolute document counts (e.g., `100000`).
- Omit `--quant5b` to store FP32 (8B/posting) residuals instead of 5B quantized (`u32 + u8`) residuals.

### Search Index

```bash
./target/release/lsri search \
  --index path/to/index_dir \
  --queries path/to/queries.jsonl \
  --output path/to/results.jsonl \
  --top-k 10 \
  --top-m 1000 \
  --head-cut 20 \
  --head-hf 0.5 \
  --wide-cut 10 \
  --wide-hf 0.7
```

Each output line in `results.jsonl` contains `id`, `route` (`pull` | `head_plus_residual` | `head_only` | `pull_fallback` | `empty`), `legal_docs`, `results` (`[{doc_id, score}]`), and microsecond stage timings (`prep_us`, `head_us`, `residual_us`, `rerank_us`, `total_us`).

---

## Repository Structure

```text
.
├── Cargo.toml / Cargo.lock   # Single self-contained Rust crate
├── .cargo/config.toml        # Native CPU SIMD flags
├── src/
│   ├── bin/lsri.rs           # General-purpose LSRI CLI (build & search)
│   ├── filter_gate.rs        # O(1) rank-based pre-scoring filter gate
│   └── ...                   # Core Seismic inverted index library
└── examples/
    └── run_demo.py           # Zero-dependency end-to-end demo & recall check
```

## License

MIT License (see `LICENSE.md`), building on [Seismic](https://github.com/TusKANNy/seismic).
