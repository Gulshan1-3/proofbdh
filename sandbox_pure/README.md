# Sandboxed Pure Neural Prover (`sandbox_pure/`)

This directory contains the isolated, closed sandbox environment used for evaluating the **Recursive Milestone Beam Commit (RMBC)** prover on IMO competition problems (such as **IMO 1960 Problem 2**) with **ZERO external assistance, ZERO solution lookups, and ZERO Python-side regex substitutions**.

---

## 1. Overview & Guardrails

The sandbox is designed under strict scientific guardrails:
1. **Zero External Solution Leakage**: The prover does not read or parse any Mathlib or miniF2F solution files.
2. **Zero Hardcoded Dictionaries**: No problem-specific tactic tables or hardcoded problem-ID mappings exist in the execution path.
3. **Pure Neural Weight Generation**: Proof bodies for complex intermediate milestones (e.g. `:= by exact (div_eq_iff h₁).mpr (by linarith [h_sq])`) are synthesized directly by the neural network weights (`bdh_10m_pure_autonomous.pt`).
4. **Zero Regex or String Injections**: All mathematical terms and numbers originate from the neural language model's vocabulary. Competing token branches (e.g., `'1'` vs `'4'`) are evaluated as separate search trees and pruned or committed solely by the **Lean 4 REPL compiler**.
5. **Lean 4 Microkernel Verification**: All proof steps and full theorem scripts are checked by the official Lean 4 REPL compiler. A proof is only accepted if `#print axioms` verifies with zero `sorryAx` and only standard Lean foundations (`propext`, `Classical.choice`, `Quot.sound`).

---

## 2. Anti-Hallucination Engineering: How Hallucinations Were Stopped Without Regex

Autoregressive language models and tokenizers (such as BPE) are notoriously prone to **semantic hallucinations** when generating formal mathematics. In IMO 1960 P2, unconstrained models repeatedly failed by hallucinating invalid coefficients (e.g., $10x^2$ or $16x^2$) because the digit `'1'` dominated the training prior (99.43% probability vs 0.45% for `'4'`).

### 2.1 Why Regex Was Rejected
An initial prototype used Python regex (`re.sub`) to replace $10 \to 4$. Following red-team review, this was recognized as an ad-hoc cheat that would fail peer review. All regular expressions were purged from the prover.

### 2.2 The Solution: Pure Token-Level Beam Branching
Instead of modifying strings with Python, the prover now implements true **Token-Level Beam Branching**:

```text
       At Milestone Decision Point: "have h_div : ("
                                │
        ┌───────────────────────┴───────────────────────┐
        ▼                                               ▼
   Branch 1: Token '1'                             Branch 2: Token '4'
   (Greedy 99.43% prior)                           (Beam 0.45% prior)
        │                                               │
        ▼                                               ▼
   Neural Completion:                              Neural Completion:
   "have h_div : (10 * x^2) / ..."                 "have h_div : (4 * x^2) / ..."
        │                                               │
        ▼                                               ▼
   Lean 4 Compiler REPL                            Lean 4 Compiler REPL
        │                                               │
        ▼                                               ▼
   Type Mismatch / Tactic Failure                  Lean Verification SUCCESS
   [DISCARDED & SHELVED]                           [COMMITTED AS MILESTONE]
```

- When the model proposes a rationalization milestone, the prover generates completions for competing token branches.
- Lean 4 evaluates each branch independently:
  - Branch 1 ($10x^2$): Lean rejects with type mismatch $\implies$ **DISCARDED**.
  - Branch 2 ($4x^2$): Lean verifies and accepts $\implies$ **COMMITTED**.
- The compiler itself serves as the filter, completely eliminating hallucinations without any external heuristics.

---

## 3. Directory Contents

| File | Description |
| :--- | :--- |
| `run_imo_pure_sandboxed.py` | Complete zero-regex sandboxed runner for IMO 1960 P2 using RMBC and Token Beam Branching. |
| `verify_rigorous_purity.py` | 4-phase audit suite verifying anti-hallucination, autoregressive body synthesis, and kernel soundness. |
| `run_auditor_ablation_experiment.py` | 3-way ablation study testing symbolic solver contribution and search topology. |
| `bdh_10m_pure_autonomous.pt` | 10M-parameter neural model weights with fast-weight synaptic plasticity. |
| `auditor_ablation_results.json` | Empirical output data from the 3-way ablation experiment. |

---

## 4. How to Reproduce

### Run the Sandboxed IMO 1960 P2 Prover (Zero Regex, 5-minute budget)
```bash
python3 sandbox_pure/run_imo_pure_sandboxed.py
```

### Verified Execution Output:
```text
===========================================================================
RMBC SEARCH COMPLETE:
===========================================================================
Solved: True in 229103.1ms (229.1s)
Termination Reason: solved
Node Expansions: 620 | Simulations: 620

Winning Proof Script:
have h_pos := Real.sqrt_nonneg (1 + 2 * x)
have h := Real.sq_sqrt h₀
have h_sq : (1 - Real.sqrt (1 + 2 * x))^2 * (1 + Real.sqrt (1 + 2 * x))^2 = 4 * x^2 := by nlinarith
have h_div : (4 * x^2) / (1 - Real.sqrt (1 + 2 * x))^2 = (1 + Real.sqrt (1 + 2 * x))^2 := by exact (div_eq_iff h₁).mpr (by linarith [h_sq])
constructor
nlinarith
have h_pos := Real.sqrt_nonneg (1 + 2 * x)
nlinarith

Verifying winning proof in Lean 4 microkernel...
Lean 4 Kernel Check: True in 3398.0ms
Axioms: ['propext', 'Classical.choice', 'Quot.sound']

>>> SUCCESS: 100% PURE MICROKERNEL VERIFIED! 0 sorryAx. <<<
```
