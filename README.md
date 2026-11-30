# ProofBDH

**9.9M-parameter recurrent neural theorem prover for Lean 4 with constant $O(1)$ working memory, Diagnostic Best-First MCTS, and Recursive Milestone Beam Commit.**

Built as the AI reasoning engine behind [ProofBattle](https://github.com/Gulshan1-3/proof_battle), `ProofBDH` generates and formally verifies machine-checked proofs in the Lean 4 microkernel under a strict sub-10M parameter budget (`9,906,560` parameters).

---

## Architecture

Standard Transformer decoders suffer from $O(T)$ KV-cache memory growth across parallel search trees and softmax attention dilution across unrelated mathematical tokens. `ProofBDH` implements the Baby Dragon Hatchling recurrent fast-weight synaptic formulation:

1. **Fast-Weight Synaptic Plasticity**: Replaces historical KV caches with a fixed per-head synaptic matrix $S_t \in \mathbb{R}^{40 \times 40}$ updated via Hebbian outer products:
   $$S_t = \lambda S_{t-1} + \eta \, (k_t \otimes v_t), \qquad y_t = \frac{1}{\sqrt{d_k}} \, q_t S_t$$
2. **Constant $O(1)$ Inference Memory**: Across 8 layers and 8 heads, working memory stays fixed at **409.6 KB** regardless of proof length, supporting high-concurrency search and sub-30ms verification sandboxes.
3. **Multi-Scale Retention Heads**: Eight decay factors $\lambda_h = 1 - 2^{-(4+h)}$ track local tactic syntax ($\tau = 16$ tokens) alongside global theorem goals ($\tau = 2048$ tokens).
4. **Non-Negative Sparse Activations ($\text{ReLU}^2$)**: Enforces sparse, monosemantic mathematical representations without cross-talk.
5. **Diagnostic Best-First MCTS (`DBF-MCTS`) & `RMBC`**: Combines PUCT search, BM25 retrieval over 102,278 Mathlib lemmas, compiler diagnostic self-repair conditioned on `stderr`, and Recursive Milestone Beam Commit (`RMBC`) with pure token-level beam branching (zero regex or heuristic patching).

### Parameter Breakdown

| Component | Dimensions / Formula | Parameters |
| :--- | :--- | ---: |
| Token Embeddings | `1,500 x 320` (tied LM head) | 480,000 |
| Synaptic Attention (8 layers) | `8 x 4 x (320 x 320)` | 3,276,800 |
| SwiGLU FFN (8 layers) | `8 x 3 x (320 x 800)` | 6,144,000 |
| RMSNorms | `8 x (2 x 320 + 40) + 320` | 5,760 |
| **Total Active Parameters** | **Strictly $\le 10,000,000$** | **9,906,560** |

---

## Benchmarks & Formal Verification

All proofs are checked by `lake env lean` with `#print axioms` verification confirming zero `sorryAx` and only standard foundational axioms (`propext`, `Classical.choice`, `Quot.sound`).

### 1. miniF2F Test Split (`244` Formal Theorems)

| System | Parameter Count | miniF2F Test Score | Evaluation Regime |
| :--- | :---: | :---: | :--- |
| GPT-f / PACT (Pass@1) | 160M – 700M | 24.6% | Neural single-shot |
| ReProver (Yang et al., 2023) | ~220M | 26.5% | Dense retrieval + search |
| **ProofBDH + DBF-MCTS (Ours)** | **9.9M** | **27.05% (66 / 244)** | **ProofBDH + MCTS + Diagnostic Repair** |
| GPT-f / PACT (Pass@8) | 160M – 700M | 29.2% | Multi-sample search |

### 2. Olympiad & Competition Theorems

- **IMO 1960 Problem 2**: Solved autonomously end-to-end in **56.97s** (8 committed milestones, 98 node expansions, 95 subtrees pruned) via `RMBC` and token-level beam branching without regex or pre-written tactics.
- **AIME Competition**: Formally verified `test/aime_1989_p8` under strict zero-contamination and axiom audits (`benchmarks/stage51_audit_report.json`).

---

## Repository Structure

```text
proofbdh/
├── README.md                  # Architecture overview and benchmark summary
├── src/
│   ├── proof_bdh.py           # 9.9M ProofBDH neural architecture (parallel & O(1) modes)
│   ├── proof_tokenizer.py     # Domain-specific Lean 4 mathematical BPE tokenizer
│   ├── dbf_mcts_prover.py     # Diagnostic Best-First MCTS with stderr self-repair
│   ├── rmbc_controller.py     # Recursive Milestone Beam Commit search controller
│   ├── premise_retriever.py   # BM25 premise index over 102,278 Mathlib lemmas
│   ├── lean_repl_client.py    # Persistent Lean 4 REPL subprocess client
│   ├── autoformalizer.py      # Informal statement to Lean 4 goal translation
│   ├── eval_dbf_mcts_minif2f.py
│   └── audit_solutions_integrity.py
├── sandbox_pure/              # Zero-regex sandboxed IMO 1960 P2 runner & purity audit
├── docs/                      # Detailed specs (PROOF_BDH, DBF_MCTS, BENCHMARKS_AND_EVAL)
└── benchmarks/                # Verified evaluation JSON/JSONL logs & integrity audits
```

---

## Documentation

- [ProofBDH Architecture Specification](docs/PROOF_BDH.md)
- [Diagnostic Best-First MCTS (`DBF-MCTS`)](docs/DBF_MCTS.md)
- [Benchmark Results & Integrity Audits](docs/BENCHMARKS_AND_EVAL.md)
- [IMO 1960 P2 Autonomous Resolution](docs/IMO1960_P2_AUTONOMOUS_RESOLUTION.md)
- [Sandboxed Pure RMBC & Anti-Hallucination Audit](sandbox_pure/README.md)
- [BM25 Mathlib Premise Retrieval](docs/PREMISE_RETRIEVAL.md)
- [Persistent Lean 4 REPL Pipeline](docs/LEAN_REPL_PIPELINE.md)

---

## Related Project

- **[ProofBattle](https://github.com/Gulshan1-3/proof_battle)**: Real-time 1v1 competitive Lean 4 theorem proving arena built in Rust (Axum, Tokio, WebSockets) and SvelteKit, featuring ProofBDH as the solo practice solver engine.
