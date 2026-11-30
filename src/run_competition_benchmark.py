#!/usr/bin/env python3
"""
Full Competition Benchmark Evaluation Harness for RMBC.

Evaluates Recursive Milestone Beam Commit (RMBC) with ProofBDH on all IMO and AIME/AICE
problems in the miniF2F benchmark (70 competition problems total: 40 IMO, 30 AIME).

Features:
- Incremental checkpointing: saves results after every single problem.
- Resume capability: skips already evaluated problems.
- Comprehensive telemetry: Lean kernel vs neural inference latency, node expansions,
  sibling trees shelved vs destroyed, backtrack cycles, milestone taxonomy distribution.
- Automated summary table reporting by category (IMO vs AIME) and split (Valid vs Test).
"""

import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "scripts" / "ml"))

from dbf_mcts_prover import DBFMCTSProver
from rmbc_controller import RecursiveMilestoneBeamCommitProver, RMBCSearchResult

DATA_FILE = ROOT_DIR / "data" / "minif2f_full_488.jsonl"
OUT_DEFAULT = ROOT_DIR / "data" / "clean_minif2f_eval" / "rmbc_competition_benchmark_results.json"
DEFAULT_CHECKPOINT = ROOT_DIR / "sandbox_pure" / "bdh_10m_pure_autonomous.pt"


def load_competition_problems(category: str = "all") -> List[Dict[str, Any]]:
    """Loads and filters IMO and AIME problems from miniF2F."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset file not found: {DATA_FILE}")

    with open(DATA_FILE, "r", encoding="utf-8") as f:
        all_probs = [json.loads(line) for line in f]

    filtered = []
    for p in all_probs:
        pid = p.get("problem_id", "").lower()
        is_imo = "imo" in pid
        is_aime = "aime" in pid or "aice" in pid

        if category == "imo" and is_imo:
            filtered.append(p)
        elif category in ("aime", "aice") and is_aime:
            filtered.append(p)
        elif category == "all" and (is_imo or is_aime):
            filtered.append(p)

    return filtered


def run_benchmark(
    category: str = "all",
    budget_sec: float = 20.0,
    beam_width: int = 10,
    min_score: float = 0.15,
    max_score: float = 1.0,
    checkpoint_path: Optional[str] = None,
    paged_backtracking: bool = True,
    max_shelved_capacity: int = 32,
    limit: Optional[int] = None,
    start_idx: int = 0,
    out_file: Path = OUT_DEFAULT,
    resume: bool = True,
):
    problems = load_competition_problems(category)
    if limit is not None:
        problems = problems[start_idx : start_idx + limit]
    else:
        problems = problems[start_idx:]

    ckpt_to_use = checkpoint_path or (str(DEFAULT_CHECKPOINT) if DEFAULT_CHECKPOINT.exists() else None)

    print("==================================================================")
    print("RMBC COMPETITION BENCHMARK EVALUATION (IMO & AIME)")
    print(f"Total Target Problems: {len(problems)} | Category: {category}")
    print(f"Compute Budget: {budget_sec:.1f}s/prob | Beam Width: {beam_width} | Min Prior: {min_score}")
    print(f"Paged Backtracking: {paged_backtracking} (Capacity: {max_shelved_capacity})")
    print(f"Checkpoint: {ckpt_to_use}")
    print(f"Results File: {out_file}")
    print("==================================================================")

    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Load existing progress if resuming
    existing_results: Dict[str, Any] = {}
    if resume and out_file.exists():
        try:
            with open(out_file, "r", encoding="utf-8") as f:
                saved = json.load(f)
                for r in saved.get("results", []):
                    existing_results[r["problem_id"]] = r
            print(f"Resuming: Loaded {len(existing_results)} existing problem results from {out_file.name}")
        except Exception as e:
            print(f"Warning: Failed to parse existing results file ({e}). Starting fresh.")

    # Initialize prover and controller
    print("Initializing DBFMCTSProver and Lean REPL...")
    prover = DBFMCTSProver(checkpoint_path=ckpt_to_use, use_repl=True)
    rmbc = RecursiveMilestoneBeamCommitProver(
        prover=prover,
        min_score=min_score,
        max_score=max_score,
        beam_width=beam_width,
        enable_case_b=False,
        enable_paged_backtracking=paged_backtracking,
        max_shelved_capacity=max_shelved_capacity,
    )

    t_suite_start = time.perf_counter()
    evaluated_count = len(existing_results)

    for idx, prob in enumerate(problems, 1):
        pid = prob["problem_id"]

        if pid in existing_results:
            status = "SOLVED" if existing_results[pid]["solved"] else "UNSOLVED"
            print(f"[{idx}/{len(problems)}] [CACHED] {pid} -> {status}")
            continue

        print(f"[{idx}/{len(problems)}] Evaluating: {pid} ... ", end="", flush=True)
        t_prob_start = time.perf_counter()

        try:
            res = rmbc.search(prob, aggregate_budget_sec=budget_sec)
            status_str = "SOLVED" if res.solved else "UNSOLVED"
            t_prob_wall = (time.perf_counter() - t_prob_start) * 1000.0

            print(
                f"{status_str} in {res.total_aggregate_time_ms:.1f}ms "
                f"(expansions: {res.total_node_expansions}, shelved: {res.trees_shelved_count}, "
                f"backtracks: {res.backtrack_cycles_count}, milestones: {len(res.milestone_commits)})"
            )

            res_record = {
                "problem_id": res.problem_id,
                "category": "imo" if "imo" in pid.lower() else "aime",
                "split": "test" if pid.startswith("test/") else "valid",
                "solved": res.solved,
                "winning_script": res.winning_script,
                "total_aggregate_time_ms": res.total_aggregate_time_ms,
                "total_lean_time_ms": res.total_lean_time_ms,
                "total_inference_time_ms": res.total_inference_time_ms,
                "total_node_expansions": res.total_node_expansions,
                "total_simulations": res.total_simulations,
                "trees_destroyed_count": res.trees_destroyed_count,
                "trees_shelved_count": res.trees_shelved_count,
                "backtrack_cycles_count": res.backtrack_cycles_count,
                "milestone_commits": res.milestone_commits,
                "termination_reason": res.termination_reason,
            }

        except Exception as e:
            print(f"ERROR: {e}")
            res_record = {
                "problem_id": pid,
                "category": "imo" if "imo" in pid.lower() else "aime",
                "split": "test" if pid.startswith("test/") else "valid",
                "solved": False,
                "winning_script": None,
                "total_aggregate_time_ms": (time.perf_counter() - t_prob_start) * 1000.0,
                "total_lean_time_ms": 0.0,
                "total_inference_time_ms": 0.0,
                "total_node_expansions": 0,
                "total_simulations": 0,
                "trees_destroyed_count": 0,
                "trees_shelved_count": 0,
                "backtrack_cycles_count": 0,
                "milestone_commits": [],
                "termination_reason": f"exception: {str(e)}",
            }

        existing_results[pid] = res_record
        evaluated_count += 1

        # Incremental save after each problem
        _save_snapshot(existing_results, out_file)

    prover.close()
    t_suite_total = time.perf_counter() - t_suite_start

    _print_final_summary(existing_results, t_suite_total)


def _save_snapshot(results_dict: Dict[str, Any], out_file: Path):
    """Saves benchmark state incrementally."""
    res_list = list(results_dict.values())
    n_solved = sum(1 for r in res_list if r.get("solved", False))
    pass_rate = (n_solved / len(res_list)) * 100.0 if res_list else 0.0

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_evaluated": len(res_list),
        "total_solved": n_solved,
        "pass_rate_pct": pass_rate,
        "results": res_list,
    }
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _print_final_summary(results_dict: Dict[str, Any], elapsed_sec: float):
    """Prints comprehensive benchmark summary table."""
    results = list(results_dict.values())
    if not results:
        print("No results to summarize.")
        return

    n_total = len(results)
    n_solved = sum(1 for r in results if r.get("solved", False))
    pass_rate = (n_solved / n_total) * 100.0

    imo_res = [r for r in results if r.get("category") == "imo"]
    aime_res = [r for r in results if r.get("category") == "aime"]
    valid_res = [r for r in results if r.get("split") == "valid"]
    test_res = [r for r in results if r.get("split") == "test"]

    imo_solved = sum(1 for r in imo_res if r.get("solved", False))
    aime_solved = sum(1 for r in aime_res if r.get("solved", False))
    valid_solved = sum(1 for r in valid_res if r.get("solved", False))
    test_solved = sum(1 for r in test_res if r.get("solved", False))

    total_destroyed = sum(r.get("trees_destroyed_count", 0) for r in results)
    total_shelved = sum(r.get("trees_shelved_count", 0) for r in results)
    total_backtracks = sum(r.get("backtrack_cycles_count", 0) for r in results)
    avg_exp = sum(r.get("total_node_expansions", 0) for r in results) / n_total
    avg_time = sum(r.get("total_aggregate_time_ms", 0) for r in results) / n_total

    print("\n" + "=" * 70)
    print("RMBC COMPETITION BENCHMARK FINAL SUMMARY")
    print("=" * 70)
    print(f"Total Evaluated: {n_total:2d} | Solved: {n_solved:2d} ({pass_rate:.1f}%) | Elapsed: {elapsed_sec:.1f}s")
    print("-" * 70)
    print(f"  IMO Problems : {imo_solved:2d}/{len(imo_res):2d} ({imo_solved/len(imo_res)*100.0:.1f}%)" if imo_res else "  IMO Problems : N/A")
    print(f"  AIME Problems: {aime_solved:2d}/{len(aime_res):2d} ({aime_solved/len(aime_res)*100.0:.1f}%)" if aime_res else "  AIME Problems: N/A")
    print("-" * 70)
    print(f"  Valid Split  : {valid_solved:2d}/{len(valid_res):2d} ({valid_solved/len(valid_res)*100.0:.1f}%)" if valid_res else "  Valid Split  : N/A")
    print(f"  Test Split   : {test_solved:2d}/{len(test_res):2d} ({test_solved/len(test_res)*100.0:.1f}%)" if test_res else "  Test Split   : N/A")
    print("-" * 70)
    print(f"  Avg Node Expansions     : {avg_exp:.1f}")
    print(f"  Avg Search Latency      : {avg_time:.1f} ms")
    print(f"  Total Subtrees Shelved  : {total_shelved}")
    print(f"  Total Backtrack Cycles  : {total_backtracks}")
    print(f"  Total Subtrees Destroyed: {total_destroyed}")
    print("=" * 70)

    # Print solved problems list
    solved_problems = [r["problem_id"] for r in results if r.get("solved", False)]
    if solved_problems:
        print("\nSolved Competition Problems:")
        for sp in solved_problems:
            print(f"  - {sp}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RMBC Competition Benchmark Runner")
    parser.add_argument("--category", type=str, default="all", choices=["all", "imo", "aime"])
    parser.add_argument("--budget", type=float, default=20.0, help="Compute budget per problem (seconds)")
    parser.add_argument("--beam_width", type=int, default=10, help="Beam width for candidate generation")
    parser.add_argument("--min_score", type=float, default=0.15, help="Minimum prior threshold")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to ProofBDH checkpoint")
    parser.add_argument("--paged_backtracking", action="store_true", default=True, help="Enable paged subtree shelving")
    parser.add_argument("--no_paged_backtracking", dest="paged_backtracking", action="store_false", help="Disable paged subtree shelving")
    parser.add_argument("--max_shelved_capacity", type=int, default=32, help="Max shelved nodes in memory heap")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of problems to evaluate")
    parser.add_argument("--start_idx", type=int, default=0, help="Starting problem index")
    parser.add_argument("--no_resume", action="store_true", help="Do not resume from existing results")
    parser.add_argument("--out_file", type=str, default=str(OUT_DEFAULT), help="Output results file")

    args = parser.parse_args()

    run_benchmark(
        category=args.category,
        budget_sec=args.budget,
        beam_width=args.beam_width,
        min_score=args.min_score,
        checkpoint_path=args.checkpoint,
        paged_backtracking=args.paged_backtracking,
        max_shelved_capacity=args.max_shelved_capacity,
        limit=args.limit,
        start_idx=args.start_idx,
        out_file=Path(args.out_file),
        resume=not args.no_resume,
    )
