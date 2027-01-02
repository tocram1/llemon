"""
Script d'entraînement PyTorch pour LLeMon.
Supporte :
- Étape 1 (pré-entraînement) : --init-from scratch
- Étape 2 (fine-tuning perso) : --init-from resume --resume-ckpt checkpoints/ckpt_best.pt --lr 1e-4
"""

import argparse
from contextlib import nullcontext
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from model import LLeMonTransformer, ModelConfig


def get_batch(data: np.memmap, batch_size: int, seq_len: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + seq_len].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + seq_len].astype(np.int64)) for i in ix])
    if device.startswith("cuda"):
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def get_masked_batch(data, batch_size: int, device: str):
    dx, dy, dw = data
    ix = torch.randint(0, dx.size(0), (min(batch_size, dx.size(0)),))
    return dx[ix].to(device), dy[ix].to(device), dw[ix].to(device)


def weighted_loss(model, x, y, w, reply_only: bool = False) -> torch.Tensor:
    """CE pondérée : 1.0 sur les réponses de LLeMon, user_weight (~0.15) sur la question."""
    logits, _ = model(x, y)
    flat = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-1, reduction="none")
    wf = w.view(-1).float()
    if reply_only:
        wf = (wf >= 0.999).float()
    return (flat * wf).sum() / wf.sum().clamp_min(1e-6)


@torch.no_grad()
def estimate_loss(
    model: LLeMonTransformer,
    train_data,
    val_data,
    eval_iters: int,
    batch_size: int,
    seq_len: int,
    device: str,
    ctx,
    masked_mode: bool = False,
) -> dict[str, float]:
    model.eval()
    out = {}
    for split, data in (("train", train_data), ("val", val_data)):
        if masked_mode:
            dx, dy, dw = data
            n_eval = min(eval_iters, max(1, (dx.size(0) + batch_size - 1) // batch_size))
            losses = []
            # Loss rapportée = réponses de LLeMon uniquement (comparable aux runs précédents)
            if split == "val":
                for start in range(0, dx.size(0), batch_size):
                    sl = slice(start, start + batch_size)
                    with ctx:
                        loss = weighted_loss(model, dx[sl].to(device), dy[sl].to(device), dw[sl].to(device), True)
                    if not torch.isnan(loss):
                        losses.append(loss.item())
            else:
                for _ in range(n_eval):
                    bx, by, bw = get_masked_batch(data, batch_size, device)
                    with ctx:
                        loss = weighted_loss(model, bx, by, bw, True)
                    if not torch.isnan(loss):
                        losses.append(loss.item())
            out[split] = float(np.mean(losses)) if losses else float("inf")
        else:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                x, y = get_batch(data, batch_size, seq_len, device)
                with ctx:
                    _, loss = model(x, y)
                losses[k] = loss.item()
            out[split] = float(losses.mean())
    model.train()
    return out


def get_lr(step: int, max_iters: int, warmup_iters: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_iters:
        return max_lr * (step + 1) / max(1, warmup_iters)
    if step > max_iters:
        return min_lr
    decay_ratio = (step - warmup_iters) / max(1, max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraînement PyTorch LLeMon")
    parser.add_argument("--data-dir", default="data_prepared")
    parser.add_argument("--prefix", default="pretrain", help="Préfixe des .bin (ex: pretrain, pretrain_fr)")
    parser.add_argument("--masked-npz", default=None, help="Chemin vers finetune*_masked.npz (loss masking V2)")
    parser.add_argument("--best-name", default="ckpt_best.pt", help="Nom du meilleur checkpoint sauvegardé")
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--init-from", choices=["scratch", "resume"], default="scratch")
    parser.add_argument("--resume-ckpt", default=None)

    # Hyperparamètres architecture (~2,36M params par défaut)
    parser.add_argument("--dim", type=int, default=192)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--n-layers", type=int, default=5)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--n-kv-heads", type=int, default=2)
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.05)

    # Hyperparamètres optimisation
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-iters", type=int, default=20000)
    parser.add_argument("--warmup-iters", type=int, default=500)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-iters", type=int, default=50)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(42)

    masked_mode = args.masked_npz is not None
    if masked_mode:
        npz = np.load(args.masked_npz)
        train_x = torch.from_numpy(npz["train_x"].astype(np.int64))
        train_y = torch.from_numpy(npz["train_y"].astype(np.int64))
        val_x = torch.from_numpy(npz["val_x"].astype(np.int64))
        val_y = torch.from_numpy(npz["val_y"].astype(np.int64))
        if "train_w" in npz:
            train_w = torch.from_numpy(npz["train_w"].astype(np.float32))
            val_w = torch.from_numpy(npz["val_w"].astype(np.float32))
        else:
            train_w = (train_y != -1).float()
            val_w = (val_y != -1).float()
        train_data = (train_x, train_y, train_w)
        val_data = (val_x, val_y, val_w)
        print(
            f"[Data Masked] train={train_x.size(0):,} dialogues | val={val_x.size(0):,} dialogues "
            f"(seq_len={train_x.size(1)})"
        )
    else:
        train_bin = os.path.join(args.data_dir, f"{args.prefix}_train.bin")
        val_bin = os.path.join(args.data_dir, f"{args.prefix}_val.bin")
        train_data = np.memmap(train_bin, dtype=np.uint16, mode="r")
        val_data = np.memmap(val_bin, dtype=np.uint16, mode="r")
        print(f"[Data] train={len(train_data):,} tokens | val={len(val_data):,} tokens")

    if args.init_from == "resume":
        ckpt_path = args.resume_ckpt or os.path.join(args.out_dir, "ckpt_best.pt")
        ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=False)
        cfg = ModelConfig(**ckpt["config"])
        cfg.dropout = args.dropout
        model = LLeMonTransformer(cfg).to(args.device)
        model.load_state_dict(ckpt["model"])
        print(f"[Train] Reprise depuis {ckpt_path} (best_val_loss={ckpt.get('best_val_loss', '?')})")
    else:
        cfg = ModelConfig(
            dim=args.dim,
            hidden_dim=args.hidden_dim,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            n_kv_heads=args.n_kv_heads,
            vocab_size=args.vocab_size,
            seq_len=args.seq_len,
            shared_weights=True,
            dropout=args.dropout,
        )
        model = LLeMonTransformer(cfg).to(args.device)

    print(f"[Model] Paramètres totaux : {model.count_parameters():,} (~{model.count_parameters()*4/(1024*1024):.2f} Mo FP32)")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    if args.device.startswith("cuda"):
        # Sur Turing (Tesla T4 = sm_75), is_bf16_supported() renvoie True via émulation lente :
        # on n'active bfloat16 que sur Ampere+ (sm_80+), sinon float16 pour exploiter les Tensor Cores T4 !
        cc_major = torch.cuda.get_device_capability()[0]
        use_bf16 = (cc_major >= 8) and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        print(f"[AMP] GPU sm_{cc_major}x -> autocast dtype={dtype}", flush=True)
        ctx = torch.amp.autocast(device_type="cuda", dtype=dtype)
        scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
    else:
        ctx = nullcontext()
        scaler = None

    best_val_loss = float("inf")
    t0 = time.time()

    for step in range(args.max_iters + 1):
        lr = get_lr(step, args.max_iters, args.warmup_iters, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if step % args.eval_interval == 0:
            losses = estimate_loss(
                model, train_data, val_data, args.eval_iters, args.batch_size, cfg.seq_len, args.device, ctx,
                masked_mode=masked_mode,
            )
            dt = time.time() - t0
            print(
                f"step {step:6d}/{args.max_iters} | train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | lr {lr:.2e} | {dt:.1f}s",
                flush=True,
            )
            t0 = time.time()

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                ckpt = {
                    "model": model.state_dict(),
                    "config": cfg.__dict__,
                    "step": step,
                    "best_val_loss": best_val_loss,
                }
                torch.save(ckpt, os.path.join(args.out_dir, args.best_name))

        if step == args.max_iters:
            break

        optimizer.zero_grad(set_to_none=True)
        if masked_mode:
            x, y, w = get_masked_batch(train_data, args.batch_size, args.device)
            with ctx:
                loss = weighted_loss(model, x, y, w)
        else:
            x, y = get_batch(train_data, args.batch_size, cfg.seq_len, args.device)
            with ctx:
                _, loss = model(x, y)

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    torch.save(
        {
            "model": model.state_dict(),
            "config": cfg.__dict__,
            "step": args.max_iters,
            "best_val_loss": best_val_loss,
        },
        os.path.join(args.out_dir, "ckpt_last.pt"),
    )
    print(f"[Train] Terminé ! Meilleure val_loss = {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
