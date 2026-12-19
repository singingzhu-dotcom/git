#!/usr/bin/env python3
"""
End-to-end runnable demo for Label-Stratified Residual Index (LSRI).

Generates a synthetic sparse vector dataset (3,000 docs, 512 vocab dim, 10 overlapping labels)
and 50 queries covering unfiltered, narrow, big single-label, and multi-label AND filters.
Runs `lsri build` (both FP32 and 5B quantized) and `lsri search`, then verifies Recall@10
against exact brute-force dot-product ground truth.
"""

import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path


def generate_demo_data(work_dir: Path, num_docs: int = 3000, dim: int = 512, num_queries: int = 50):
    rng = random.Random(42)

    # 10 overlapping labels with different supports:
    # narrow_a/b (~5%), mid_0..mid_5 (~18%-38%), wide_all (~70%)
    label_probs = {
        "narrow_a": 0.05,
        "narrow_b": 0.06,
        "mid_0": 0.18,
        "mid_1": 0.22,
        "mid_2": 0.26,
        "mid_3": 0.30,
        "mid_4": 0.34,
        "mid_5": 0.38,
        "wide_a": 0.65,
        "wide_b": 0.72,
    }

    docs = []
    doc_labels = []
    label_to_docs = {k: set() for k in label_probs}

    docs_path = work_dir / "docs.jsonl"
    labels_path = work_dir / "labels.jsonl"

    with docs_path.open("w") as fd, labels_path.open("w") as fl:
        for d in range(num_docs):
            nnz = rng.randint(20, 40)
            indices = sorted(rng.sample(range(dim), nnz))
            values = [round(rng.uniform(0.1, 3.0), 4) for _ in range(nnz)]
            docs.append(dict(zip(indices, values)))
            fd.write(json.dumps({"id": d, "indices": indices, "values": values}) + "\n")

            lbls = [k for k, p in label_probs.items() if rng.random() < p]
            if not lbls:
                lbls = ["wide_b"]
            for k in lbls:
                label_to_docs[k].add(d)
            doc_labels.append(lbls)
            fl.write(json.dumps({"id": d, "labels": lbls}) + "\n")

    filter_pool = [
        [],                         # unfiltered -> head_only
        ["narrow_a"],               # narrow -> pull
        ["mid_0"],                  # big label -> head_plus_residual
        ["mid_2"],                  # big label -> head_plus_residual
        ["mid_3", "mid_5"],         # AND -> head_plus_residual (or pull if intersection <= min_support)
        ["mid_4", "wide_a"],        # AND -> head_plus_residual
        ["wide_b"],                 # wide -> head_only
    ]

    queries = []
    queries_path = work_dir / "queries.jsonl"
    with queries_path.open("w") as fq:
        for q in range(num_queries):
            nnz = rng.randint(8, 16)
            indices = sorted(rng.sample(range(dim), nnz))
            values = [round(rng.uniform(0.2, 2.5), 4) for _ in range(nnz)]
            flt = filter_pool[q % len(filter_pool)]
            queries.append((q, dict(zip(indices, values)), flt))
            fq.write(json.dumps({"id": q, "indices": indices, "values": values, "filter": flt}) + "\n")

    return docs, label_to_docs, queries, docs_path, labels_path, queries_path


def exact_top_k(docs, label_to_docs, q_vec, flt, k=10):
    if not flt:
        candidates = range(len(docs))
    else:
        sets = [label_to_docs[l] for l in flt]
        candidates = sorted(set.intersection(*sets))
    scored = []
    for d in candidates:
        dv = docs[d]
        s = sum(qw * dv[t] for t, qw in q_vec.items() if t in dv)
        if s > 0.0:
            scored.append((s, -d, d))
    scored.sort(reverse=True)
    return [d for _, _, d in scored[:k]]


def evaluate(output_path: Path, docs, label_to_docs, queries, top_k=10):
    recalls = []
    routes = {}
    with output_path.open() as f:
        for line, (_, q_vec, flt) in zip(f, queries):
            rec = json.loads(line)
            route = rec["route"]
            routes[route] = routes.get(route, 0) + 1
            pred = [x["doc_id"] for x in rec["results"]]
            gold = exact_top_k(docs, label_to_docs, q_vec, flt, k=top_k)
            if gold:
                hit = len(set(pred) & set(gold))
                recalls.append(hit / len(gold))
    mean_recall = sum(recalls) / len(recalls) if recalls else 1.0
    return mean_recall, routes


def main():
    repo_root = Path(__file__).resolve().parent.parent
    lsri_bin = repo_root / "target" / "release" / "lsri"
    if len(sys.argv) > 1:
        lsri_bin = Path(sys.argv[1])
    if not lsri_bin.exists():
        print(f"Binary not found at {lsri_bin}. Build it first with:")
        print("  cargo build --release --no-default-features --bin lsri")
        sys.exit(1)

    with tempfile.TemporaryDirectory(prefix="lsri_demo_") as tmp:
        work_dir = Path(tmp)
        print("Generating synthetic demo dataset (3,000 docs, 512 dim, 10 overlapping labels)...")
        docs, label_to_docs, queries, docs_path, labels_path, queries_path = generate_demo_data(work_dir)

        for label, tag, extra_args in [
            ("Uniform FP32 (8B)", "unif_fp32", []),
            ("Uniform Quant5B (u32+u8)", "unif_q5b", ["--quant5b"]),
            ("Adaptive A2 FP32 (40% budget)", "a2_fp32", ["--adaptive"]),
            ("Adaptive A2 + Quant5B (40% budget)", "a2_q5b", ["--adaptive", "--quant5b"]),
        ]:
            idx_dir = work_dir / f"idx_{tag}"
            out_path = work_dir / f"out_{tag}.jsonl"

            print(f"\n=== Running {label} ===")
            subprocess.run(
                [
                    str(lsri_bin),
                    "build",
                    "--docs", str(docs_path),
                    "--labels", str(labels_path),
                    "--output", str(idx_dir),
                    "--head-lambda", "150",
                    "--residual-lambda", "80",
                    "--min-support", "0.10",
                    "--max-support", "0.55",
                    *extra_args,
                ],
                check=True,
            )
            subprocess.run(
                [
                    str(lsri_bin),
                    "search",
                    "--index", str(idx_dir),
                    "--queries", str(queries_path),
                    "--output", str(out_path),
                    "--top-k", "10",
                    "--top-m", "200",
                    "--head-cut", "10",
                    "--head-hf", "0.5",
                ],
                check=True,
            )
            recall, routes = evaluate(out_path, docs, label_to_docs, queries, top_k=10)
            meta = json.loads((idx_dir / "meta.json").read_text())
            extra_info = ""
            if meta.get("adaptive"):
                extra_info = f", zero_slots = {meta['adaptive_zero_slot_pct']:.1f}%, max_depth = {meta['adaptive_max_depth']}"
            print(
                f"Result [{label}]: Recall@10 = {recall*100:.2f}%, "
                f"residual_bytes = {meta['residual_bytes']:,} B{extra_info}, routes = {routes}"
            )
            assert recall >= 0.98, f"Unexpectedly low recall: {recall}"

    print("\nDemo passed successfully!")


if __name__ == "__main__":
    main()
