"""
Exporte un checkpoint PyTorch LLeMon (.pt) vers le format binaire FP32
lu par source/llm_engine.c (compatible llama2.c v0).
"""

import argparse
import os
import struct
import torch

from model import LLeMonTransformer, ModelConfig


def write_tensor_fp32(f, t: torch.Tensor) -> None:
    arr = t.detach().cpu().to(torch.float32).contiguous().numpy()
    f.write(arr.tobytes())


def export_fp32(ckpt_path: str, out_path: str) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = LLeMonTransformer(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    signed_vocab = cfg.vocab_size if cfg.shared_weights else -cfg.vocab_size

    with open(out_path, "wb") as f:
        header = struct.pack(
            "<7i",
            cfg.dim,
            cfg.hidden_dim,
            cfg.n_layers,
            cfg.n_heads,
            cfg.n_kv_heads,
            signed_vocab,
            cfg.seq_len,
        )
        f.write(header)

        # Ordre exact attendu par source/llm_engine.c
        write_tensor_fp32(f, model.tok_embeddings.weight)
        for layer in model.layers:
            write_tensor_fp32(f, layer.attention_norm.weight)
        for layer in model.layers:
            write_tensor_fp32(f, layer.attention.wq.weight)
        for layer in model.layers:
            write_tensor_fp32(f, layer.attention.wk.weight)
        for layer in model.layers:
            write_tensor_fp32(f, layer.attention.wv.weight)
        for layer in model.layers:
            write_tensor_fp32(f, layer.attention.wo.weight)
        for layer in model.layers:
            write_tensor_fp32(f, layer.ffn_norm.weight)
        for layer in model.layers:
            write_tensor_fp32(f, layer.feed_forward.w1.weight)
        for layer in model.layers:
            write_tensor_fp32(f, layer.feed_forward.w2.weight)
        for layer in model.layers:
            write_tensor_fp32(f, layer.feed_forward.w3.weight)
        write_tensor_fp32(f, model.norm.weight)
        if not cfg.shared_weights:
            write_tensor_fp32(f, model.output.weight)

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[Export] {out_path} généré ({size_mb:.2f} Mo, FP32, shared={cfg.shared_weights})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export FP32 LLeMon pour C / Nintendo 3DS")
    parser.add_argument("--ckpt", default="checkpoints/ckpt_best.pt")
    parser.add_argument("--out", default="model_fp32.bin")
    args = parser.parse_args()

    export_fp32(args.ckpt, args.out)


if __name__ == "__main__":
    main()
