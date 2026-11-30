#!/usr/bin/env python3
"""
Fine-tuning script for Pure Autonomous ProofBDH in the sandbox.

Trains the 10M transformer to emit:
1. Complete self-contained 'have' lemmas with their proof bodies.
2. Direct explicit 'Real.sqrt_nonneg (1 + b * v)' assertions.
"""

import sys
import json
import time
from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "scripts" / "ml"))

from proof_tokenizer import ProofTokenizer
from proof_bdh import ProofBDH

SANDBOX_DIR = ROOT_DIR / "sandbox_pure"
DATA_DIR = ROOT_DIR / "data"

CURRICULUM_FILE = SANDBOX_DIR / "pure_rationalization_traces.jsonl"
MATHLIB_TRACES = DATA_DIR / "clean_mathlib_traces" / "multistep_train_traces.jsonl"
VOCAB_PATH = DATA_DIR / "native_prover" / "vocab.json"
BASE_CHECKPOINT = DATA_DIR / "native_prover" / "checkpoints" / "bdh_9m_curriculum_best.pt"
OUT_CHECKPOINT = SANDBOX_DIR / "bdh_10m_pure_autonomous.pt"
PROGRESS_FILE = SANDBOX_DIR / "pure_training_progress.json"


class ProofDataset(Dataset):
    def __init__(self, data: List[Tuple[List[int], List[int]]], max_len: int = 512):
        self.data = data
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        inp, tgt = self.data[idx]
        if len(inp) > self.max_len:
            inp = inp[: self.max_len]
            tgt = tgt[: self.max_len]
        return inp, tgt


def collate_proof_batch(batch, max_len: int = 512, pad_id: int = 0):
    batch_max = min(max_len, max(len(ids) for ids, tgts in batch))
    padded_x, padded_y = [], []
    for ids, tgts in batch:
        cur_x = ids[:batch_max]
        cur_y = tgts[:batch_max]
        p_len = batch_max - len(cur_x)
        padded_x.append(cur_x + [pad_id] * p_len)
        padded_y.append(cur_y + [-100] * p_len)
    return torch.tensor(padded_x, dtype=torch.long), torch.tensor(padded_y, dtype=torch.long)


def load_tokenized_traces(
    tokenizer: ProofTokenizer,
    curriculum_path: Path,
    mathlib_path: Path,
    max_mathlib_samples: int = 300,
) -> List[Tuple[List[int], List[int]]]:
    tokenized = []
    seen = set()

    # Load pure curriculum traces (oversampled 3x for decisive policy shift)
    if curriculum_path.exists():
        with open(curriculum_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                text = item.get("text", "")
                if text and text not in seen:
                    seen.add(text)
                    hyp = item.get("hypotheses", "")
                    goal = item.get("goal", "")
                    tac = item.get("tactic", "")

                    prompt_str = f"<hyp> {hyp} </hyp> <goal> {goal} <plan> proof </plan><tactic>"
                    tactic_str = f" {tac}"

                    p_ids = tokenizer.encode(prompt_str, add_bos=True, add_eos=False)
                    t_ids = tokenizer.encode(tactic_str, add_bos=False, add_eos=True)

                    tokens = p_ids + t_ids
                    p_len = len(p_ids)
                    targets = [-100] * p_len + t_ids

                    if len(tokens) >= 8:
                        for _ in range(3):  # 3x oversample for rapid convergence
                            tokenized.append((tokens, targets))

    print(f"Loaded {len(tokenized)} pure curriculum token sequences.")

    # Load Mathlib regularization samples
    if mathlib_path.exists():
        count = 0
        with open(mathlib_path, "r", encoding="utf-8") as f:
            for line in f:
                if count >= max_mathlib_samples:
                    break
                item = json.loads(line)
                text = item.get("text") or item.get("formatted_trace") or ""
                if text and text not in seen and "<tactic>" in text:
                    seen.add(text)
                    parts = text.split("<tactic>")
                    p_ids = tokenizer.encode(parts[0] + "<tactic>", add_bos=True, add_eos=False)
                    t_ids = tokenizer.encode(parts[1], add_bos=False, add_eos=True)
                    tokens = p_ids + t_ids
                    targets = [-100] * len(p_ids) + t_ids
                    if len(tokens) >= 8:
                        tokenized.append((tokens, targets))
                        count += 1

    print(f"Total training dataset size: {len(tokenized)} token sequences.")
    return tokenized


def train_pure_model(epochs: int = 4, batch_size: int = 16, lr: float = 3e-4):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("==================================================================")
    print("TRAINING PURE AUTONOMOUS PROOFBDH IN SANDBOX")
    print(f"Device: {device} | Epochs: {epochs} | Batch Size: {batch_size} | LR: {lr}")
    print(f"Base Checkpoint: {BASE_CHECKPOINT}")
    print(f"Output Checkpoint: {OUT_CHECKPOINT}")
    print("==================================================================")

    tokenizer = ProofTokenizer(str(VOCAB_PATH))
    tokenized = load_tokenized_traces(tokenizer, CURRICULUM_FILE, MATHLIB_TRACES)

    split_idx = int(0.9 * len(tokenized))
    train_data = tokenized[:split_idx]
    val_data = tokenized[split_idx:]

    train_loader = DataLoader(
        ProofDataset(train_data),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_proof_batch,
    )
    val_loader = DataLoader(
        ProofDataset(val_data),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_proof_batch,
    )

    model = ProofBDH.load_checkpoint(str(BASE_CHECKPOINT), device=device)
    model.train()

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

    best_val_loss = float("inf")
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            if device == "cuda":
                with torch.amp.autocast("cuda"):
                    logits, loss, _ = model(x, targets=y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits, loss, _ = model(x, targets=y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()
            total_loss += loss.item()

        avg_train = total_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for vx, vy in val_loader:
                vx, vy = vx.to(device), vy.to(device)
                if device == "cuda":
                    with torch.amp.autocast("cuda"):
                        _, vloss, _ = model(vx, targets=vy)
                else:
                    _, vloss, _ = model(vx, targets=vy)
                val_loss += vloss.item()
        avg_val = val_loss / len(val_loader) if val_loader else 0.0
        dur = time.perf_counter() - t0

        print(f"Epoch {ep:2d}/{epochs:2d} | Train: {avg_train:.4f} | Val: {avg_val:.4f} | Time: {dur:.1f}s")
        history.append({
            "epoch": ep,
            "train_loss": avg_train,
            "val_loss": avg_val,
            "time_sec": dur
        })

        if avg_val < best_val_loss or ep == epochs:
            best_val_loss = avg_val
            model.save_checkpoint(str(OUT_CHECKPOINT))
            print(f"  [SAVED] Checkpoint updated -> {OUT_CHECKPOINT.name}")

    with open(PROGRESS_FILE, "w") as f:
        json.dump({"epochs": epochs, "best_val_loss": best_val_loss, "history": history}, f, indent=2)

    print("==================================================================")
    print(f"Pure Autonomous Training Complete. Best Val Loss: {best_val_loss:.4f}")
    print("==================================================================")


if __name__ == "__main__":
    train_pure_model(epochs=4)

