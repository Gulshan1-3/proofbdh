#!/usr/bin/env python3
"""
AIMOAnswerExtractor: Robust mathematical answer extraction from Lean 4 
theorems, proof scripts, and REPL environments for Kaggle AIMO competitions.

Handles three primary formal mathematical archetypes:
1. Equality Target (miniF2F / AIME): theorem ... : target = 65
2. Existential Witness: theorem ... : ∃ (ans : ℕ), ... with `use 42` or `refine ⟨42, ...⟩`
3. Executable Definitions: def ans : ℕ := ... evaluated via REPL `#eval`
4. Kaggle normalization: N ∈ [0, 999] (modulo 1000).
"""

import re
import csv
from pathlib import Path
from typing import Optional, Dict, Any, Union, List


class AIMOAnswerExtractor:
    """
    Extracts verified integer answers from Lean 4 formal artifacts
    and formats them for Kaggle AIMO (integers in [0, 999]).
    """

    def __init__(self, modulo: int = 1000):
        self.modulo = modulo

    def extract_from_theorem_and_proof(
        self,
        raw_code: str,
        winning_script: Optional[str] = None,
        repl_client = None
    ) -> Optional[int]:
        """
        Attempts extraction across all three formal archetypes:
        1. Existential witness tactic in proof script (`use 42`, `⟨42, ...⟩`)
        2. Theorem statement equality RHS/LHS numeral
        3. Lean REPL `#eval` on definitions
        """
        # Archetype 2: Check proof script for existential witness tactics
        if winning_script:
            ans = self._extract_witness_from_script(winning_script)
            if ans is not None:
                return self.normalize(ans)

        # Archetype 1: Check theorem header for equality target (`= 65`)
        ans = self._extract_numeral_from_target(raw_code)
        if ans is not None:
            return self.normalize(ans)

        # Archetype 3: Check for executable definitions (`def ans : ℕ := ...`)
        if repl_client is not None and "def " in raw_code:
            ans = self._extract_via_repl_eval(raw_code, repl_client)
            if ans is not None:
                return self.normalize(ans)

        return None

    def _extract_witness_from_script(self, script: str) -> Optional[int]:
        """Extracts witness passed to `use`, `refine ⟨...⟩`, or `exact ⟨...⟩`."""
        for line in script.splitlines():
            line = line.strip()
            # Pattern: `use 42` or `use (42)`
            m_use = re.search(r'\buse\s+[\(]?([0-9]+)[\)]?', line)
            if m_use:
                return int(m_use.group(1))

            # Pattern: `refine ⟨42, ...⟩` or `exact ⟨42, ...⟩`
            m_bracket = re.search(r'[⟨<]\s*([0-9]+)\s*,', line)
            if m_bracket:
                return int(m_bracket.group(1))

            # Pattern: `exact Exists.intro 42 ...`
            m_intro = re.search(r'\bExists\.intro\s+([0-9]+)\b', line)
            if m_intro:
                return int(m_intro.group(1))
        return None

    def _extract_numeral_from_target(self, raw_code: str) -> Optional[int]:
        """Extracts RHS or LHS integer literal from theorem conclusion."""
        if ":" not in raw_code:
            return None

        # Clean off the proof body
        parts = raw_code.split(":= by")[0].split(":= sorry")[0]
        # Get the return type (after the last unnested colon)
        colon_idx = parts.rfind(":")
        if colon_idx == -1:
            return None
        target = parts[colon_idx + 1:].strip()

        # Check for modular arithmetic congruence: `(expr) % 13 = 0` -> 0
        # Check standard equality: `lhs = rhs`
        if "=" in target:
            lhs, rhs = target.split("=", 1)
            rhs = rhs.strip()
            lhs = lhs.strip()

            # Check if RHS is a pure integer literal
            m_rhs = re.match(r'^([0-9]+)$', rhs)
            if m_rhs:
                return int(m_rhs.group(1))

            # Check if RHS is surrounded by parens: `(65)`
            m_rhs_paren = re.match(r'^\(([0-9]+)\)$', rhs)
            if m_rhs_paren:
                return int(m_rhs_paren.group(1))

            # Check if LHS is a pure integer literal: `65 = expr`
            m_lhs = re.match(r'^([0-9]+)$', lhs)
            if m_lhs:
                return int(m_lhs.group(1))

            # Sub-pattern: `expr = <numeral>` anywhere at end of target
            m_end = re.search(r'=\s*([0-9]+)\s*$', target)
            if m_end:
                return int(m_end.group(1))

        return None

    def _extract_via_repl_eval(self, raw_code: str, repl_client) -> Optional[int]:
        """Evaluates definition via Lean REPL `#eval` command."""
        m_def = re.search(r'\bdef\s+([A-Za-z0-9_]+)', raw_code)
        if not m_def:
            return None
        def_name = m_def.group(1)

        try:
            res = repl_client.step_tactic(0, f"#eval {def_name}")
            if res and "error" not in res:
                for goal in res.get("goals", []):
                    m_val = re.search(r'\b([0-9]+)\b', goal)
                    if m_val:
                        return int(m_val.group(1))
        except Exception:
            pass
        return None

    def normalize(self, val: Union[int, float]) -> int:
        """Clamps and normalizes to Kaggle AIMO requirement [0, 999]."""
        int_val = int(round(val))
        return int_val % self.modulo

    def export_kaggle_submission(
        self,
        predictions: Dict[str, Optional[int]],
        out_csv: Path,
        default_fallback: int = 0
    ):
        """
        Writes Kaggle-compliant `submission.csv`.
        Format:
        id,answer
        001,42
        002,65
        """
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "answer"])
            for prob_id, ans in predictions.items():
                final_ans = ans if ans is not None else default_fallback
                writer.writerow([prob_id, self.normalize(final_ans)])
