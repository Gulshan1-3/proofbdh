#!/usr/bin/env python3
"""
Auditor-Prioritized Ablation Experiment Suite.

Evaluates 3 experimental configurations on IMO 1960 P2 and held-out problems:
- Config 1: Baseline RMBC with full Lean symbolic automation (linarith, nlinarith)
- Config 2: Symbolic Automation Ablation: linarith and nlinarith strictly disabled from candidate space
- Config 3: Search Topology Ablation: Flat Greedy Commit (no paged shelving) vs Paged Subtree Shelving
"""

import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, List

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "scripts" / "ml"))

from dbf_mcts_prover import DBFMCTSProver
from rmbc_controller import RecursiveMilestoneBeamCommitProver
from lean_repl_client import LeanREPLClient

DATA_FILE = ROOT_DIR / "data" / "minif2f_full_488.jsonl"
CHECKPOINT_PURE = ROOT_DIR / "sandbox_pure" / "bdh_10m_pure_autonomous.pt"
OUT_ABLATION = ROOT_DIR / "sandbox_pure" / "auditor_ablation_results.json"


class AblatedDBFProver(DBFMCTSProver):
    def __init__(self, disable_symbolic_solvers: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.disable_symbolic_solvers = disable_symbolic_solvers

    def generate_candidate_actions(self, goal: str, params: str = "", num_candidates: int = 4, **kwargs) -> List[tuple]:
        raw_cands = super().generate_candidate_actions(goal=goal, params=params, num_candidates=num_candidates, **kwargs)
        if not self.disable_symbolic_solvers:
            return raw_cands

        # Strictly filter out symbolic decision procedures
        filtered = []
        for tac, score in raw_cands:
            base_tac = tac.split()[0] if tac.strip() else ""
            if base_tac in ("linarith", "nlinarith", "omega", "ring", "polyrith"):
                continue
            if "by linarith" in tac or "by nlinarith" in tac:
                continue
            filtered.append((tac, score))
        return filtered


def run_ablation():
    print("=" * 70)
    print("AUDITOR EXPERIMENTAL PROTOCOL: 3-WAY ABLATION STUDY")
    print("=" * 70)

    # Load IMO 1960 P2
    target_problem = None
    with open(DATA_FILE) as f:
        for line in f:
            d = json.loads(line)
            if d.get("problem_id") == "test/imo_1960_p2":
                target_problem = d
                break
    assert target_problem is not None, "Target problem not found"

    configs = [
        {
            "name": "Config 1: Standard Neural + Lean Automation (Baseline)",
            "disable_symbolic": False,
            "paged_backtracking": True,
        },
        {
            "name": "Config 2: Symbolic Automation Ablation (No linarith/nlinarith)",
            "disable_symbolic": True,
            "paged_backtracking": True,
        },
        {
            "name": "Config 3: Search Topology Ablation (No Paged Shelving / Greedy Destructive)",
            "disable_symbolic": False,
            "paged_backtracking": False,
        },
    ]

    results = []

    for cfg in configs:
        print(f"\n>>> Running: {cfg['name']}")
        prover = AblatedDBFProver(
            disable_symbolic_solvers=cfg["disable_symbolic"],
            checkpoint_path=str(CHECKPOINT_PURE),
            use_repl=True,
        )
        rmbc = RecursiveMilestoneBeamCommitProver(
            prover=prover,
            min_score=0.15,
            max_score=1.0,
            beam_width=12,
            enable_case_b=False,
            enable_paged_backtracking=cfg["paged_backtracking"],
        )

        t0 = time.perf_counter()
        res = rmbc.search(target_problem, aggregate_budget_sec=60.0)
        elapsed = (time.perf_counter() - t0) * 1000.0
        prover.close()

        print(f"Result: Solved={res.solved} in {elapsed:.1f}ms")
        print(f"Termination: {res.termination_reason}")
        print(f"Milestones Committed: {len(res.milestone_commits)}")
        print(f"Shelved Trees: {res.trees_shelved_count} | Backtracks: {res.backtrack_cycles_count}")
        print(f"Trees Destroyed: {res.trees_destroyed_count}")

        results.append({
            "config_name": cfg["name"],
            "disable_symbolic": cfg["disable_symbolic"],
            "paged_backtracking": cfg["paged_backtracking"],
            "solved": res.solved,
            "latency_ms": elapsed,
            "termination_reason": res.termination_reason,
            "milestone_count": len(res.milestone_commits),
            "trees_shelved": res.trees_shelved_count,
            "backtrack_cycles": res.backtrack_cycles_count,
            "trees_destroyed": res.trees_destroyed_count,
            "winning_script": res.winning_script,
        })

    print("\n" + "=" * 70)
    print("AUDITOR ABLATION EXPERIMENT SUMMARY TABLE")
    print("=" * 70)
    for r in results:
        status = "SOLVED" if r["solved"] else "FAILED"
        print(f"{r['config_name']}")
        print(f"  -> Outcome: {status} ({r['latency_ms']:.1f}ms) | Reason: {r['termination_reason']}")
        print(f"  -> Milestones: {r['milestone_count']} | Shelved: {r['trees_shelved']} | Backtracks: {r['backtrack_cycles']}")
    print("=" * 70)

    with open(OUT_ABLATION, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[✓] Ablation results saved to {OUT_ABLATION}")


if __name__ == "__main__":
    run_ablation()
