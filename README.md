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
- **Strictly Deduplicated Residual Layer**: Only for intermediate-to-large atomic labels (`min_support < |L| < max_support`), stores non-head postings **strictly excluding** documents already present in the global head. Supports:
  - **Adaptive Head-Aware Budget Allocation (`--adaptive`, recommended)**: Solves a budget-constrained marginal-utility allocation across all `(term, label)` slots using $u_{t,L}(k) = (N_{\text{ref}} / |L|)^\beta \cdot w_{t,L,k}^p / (h_{t,L} + k + \tau)^\alpha$, where $h_{t,L}$ is the number of label-$L$ documents already retained in the shared global head. Requires **no query logs (zero cold start)**, prunes 12%–71% of structurally non-empty slots to depth 0 depending on label density and budget, and transfers zero-tuning from 1M to 8.84M documents.
  - **Uniform Allocation** (default): Fixed `--residual-lambda` depth per `(term, label)` slot.
  - **5B Quantization (`--quant5b`)**: `u32 doc_id + u8 weight` + per-list `f32` scale (reduces residual list storage by 35%–37% with virtually zero Recall@10 loss; combinable with `--adaptive`).
- **Multi-Label AND Reuse**: Does not build indexes for label combinations; routes `A AND B` to the sparsest residual-indexed parent label while checking the full intersection mask.
- **Optional Residual-Seeded Head Search**: `PlainInvertedIndex::search_seeded` in `src/inverted_index.rs` supports seeding the global head Top-$k$ heap from residual candidates for an optional speed–quality trade-off knob.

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

- `--adaptive`: enables head-aware proxy-utility residual allocation (defaults: `--adaptive-alpha 0.7`, `--adaptive-beta 0.5`, `--adaptive-p 1.5`, `--adaptive-tau 10.0`, `--adaptive-max-cap 2000`). If `--adaptive-budget` is omitted, it defaults to 40% of the uniform `--residual-lambda` posting count.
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

## Key Empirical Results (MS MARCO SPLADE, 1M & 8.84M)

All results below use isolated single-core processes, strict equal-byte budgets across residual baselines, shared rerank cap `M = 500`, and zero-tuning transfer of the 1M-frozen A2 formula (`alpha=0.7, beta=0.5, p=1.5, tau=10`) to 8.84M documents:

### 8.84M Real Hostnames (Top-27 MS MARCO Domains + Unfiltered, 28 Conditions, 256 Sealed Queries)

| Method | Total Space | Extra List Space | Macro Recall@10 | 24 Domains (20K–100K) Recall / Mean Lat | Overall Mean Lat | P95 Lat |
|---|---:|---:|---:|---:|---:|---:|
| `Head-Only` (`fixed3500`, `q20_h05`) | 9.680 GB | 0 MB | 62.92% | 59.34% / 6.59 ms | 7.14 ms | 11.63 ms |
| `No-Res Head + Pull(<=100K)` | 9.680 GB | 0 MB | 97.78% | 100.00% / 21.36 ms | 19.88 ms | 37.94 ms |
| `Larger Global Head` (`fixed15000`, `q40_h03`) | 14.469 GB | +4,789 MB | 91.25% | — | 41.42 ms | 64.06 ms |
| `M0-unif-exact` (equal-byte uniform, `lambda=169`) | 9.971 GB | 297.4 MB | 98.18% | — | 7.76 ms | 11.95 ms |
| `Head + C1-A2` (two-channel, non-deduplicated) | 9.972 GB | 298.5 MB | 98.71% | — | 7.94 ms | 12.11 ms |
| **`M0-A2` (LSRI, FP32, zero-tuning)** | **9.972 GB** | **298.5 MB** | **99.36%** | **99.89% / 7.72 ms (2.77x faster than Pull)** | **8.24 ms** | **12.48 ms** |
| **`M0-A2-Q5B` (LSRI + 5B Quantization)** | **9.866 GB** | **192.2 MB (+2.0%)** | **99.36%** | **99.89% / ~7.9 ms** | **8.44 ms** | **12.69 ms** |

- On **8.84M Synthetic Overlapping Labels + AND (48 conditions, 500K–2M labels)**, `M0-A2` (+1.00 GB FP32 / 635 MB 5B) outperforms strict equal-byte `M0-unif-exact` by **+3.83 pp** and two-channel `Head + C1-A2` by **+7.09 pp**, while dominating `Head fixed7000 (q40_h03)` with **1.13 GB less space** and **2.07× faster mean latency** (2.27× P95).
- On **1M Fresh Hold-Out (`Val-3`, 80 gate conditions)**, `M0-A2` (+140 MB) passes **80/80** conditions at 99% Recall@10 (vs 72/80 for strict equal-byte uniform and 56/80 for two-channel `Head + C1-A2`), and runs **3.74× faster mean / 7.15× faster P95** than `Head + Pull(<=100K)`.

## Scope & Applicability

- **Best fit (W2 mixed workloads)**: Systems that must retain a shared global sparse index for unfiltered queries while also serving filtered queries over medium-to-large hot atomic labels (e.g., 10K–500K docs: top domains, categories, year/month buckets, tenants) and their `AND` combinations.
- **When simpler paths are better**:
  - Very small/fragmented labels (e.g., per-day buckets or long-tail domains with <10K docs): exact forward `Pull` is already sub-millisecond and exact — no residual needed.
  - Pure-label workloads (`W1`) that never serve unfiltered queries: independent per-label champion lists (`C1`) do not need to pay for a shared global head.
  - Ultra-wide filters (>15%–25% of corpus): recall is bounded by the global head and rerank pool cap `M` rather than residual storage.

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
