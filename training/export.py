"""
Export LLeMon vers les formats binaires lus par source/llm_engine.c :
- FP32 (version 0, compatible llama2.c)
- INT8 Q8_0 (version 2, compatible llama2.c runq.c)

Supporte deux sources :
1. Depuis un checkpoint PyTorch (.pt) :
   python3 training/export.py --ckpt checkpoints/ckpt_best.pt --format q8 --out model_q8.bin
2. Directement depuis un fichier FP32 déjà exporté (.bin), 100 % stdlib Python (sans PyTorch ni NumPy) :
   python3 training/export.py --from-fp32 models/model_fp32.bin --out models/model_q8.bin
"""

import argparse
from array import array
import os
import struct


MAGIC_Q8_V2 = 0x616B3432  # "ak42" en little-endian
HEADER_SIZE_V2 = 256


def pick_group_size(dim: int, hidden_dim: int, kv_dim: int, requested: int = 64) -> int:
    gs = requested
    while gs > 4 and (dim % gs != 0 or hidden_dim % gs != 0 or kv_dim % gs != 0):
        gs //= 2
    if dim % gs != 0 or hidden_dim % gs != 0 or kv_dim % gs != 0 or gs % 4 != 0:
        raise ValueError(
            f"Impossible de trouver un group_size multiple de 4 divisant "
            f"dim={dim}, hidden_dim={hidden_dim}, kv_dim={kv_dim}"
        )
    return gs


def quantize_q80_floats(values: array, group_size: int) -> tuple[bytes, bytes, float]:
    """
    Quantification symétrique INT8 par blocs de `group_size` flottants.
    Retourne (int8_bytes, float32_scales_bytes, max_abs_error).
    """
    n = len(values)
    assert n % group_size == 0, f"Taille {n} non divisible par group_size={group_size}"

    q_arr = array("b")
    s_arr = array("f")
    max_err = 0.0

    for off in range(0, n, group_size):
        block = values[off : off + group_size]
        wmax = max(abs(v) for v in block)
        scale = wmax / 127.0
        inv_scale = (127.0 / wmax) if wmax > 0.0 else 0.0
        s_arr.append(scale)

        for v in block:
            q = int(round(v * inv_scale))
            if q > 127:
                q = 127
            elif q < -127:
                q = -127
            q_arr.append(q)
            err = abs(v - q * scale)
            if err > max_err:
                max_err = err

    return q_arr.tobytes(), s_arr.tobytes(), max_err


def write_q8_v2_file(
    out_path: str,
    dim: int,
    hidden_dim: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    vocab_size: int,
    seq_len: int,
    shared_weights: bool,
    group_size: int,
    rms_att: array,
    rms_ffn: array,
    rms_final: array,
    emb: array,
    wq_layers: list[array],
    wk_layers: list[array],
    wv_layers: list[array],
    wo_layers: list[array],
    w1_layers: list[array],
    w2_layers: list[array],
    w3_layers: list[array],
    wcls: array | None,
) -> None:
    max_err_global = 0.0

    with open(out_path, "wb") as f:
        # En-tête fixe de 256 octets (format llama2.c version 2)
        header = struct.pack(
            "<Ii7iBi",
            MAGIC_Q8_V2,
            2,
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            vocab_size,
            seq_len,
            1 if shared_weights else 0,
            group_size,
        )
        f.write(header + b"\x00" * (HEADER_SIZE_V2 - len(header)))

        # 1. Poids RMSNorm conservés en FP32
        f.write(rms_att.tobytes())
        f.write(rms_ffn.tobytes())
        f.write(rms_final.tobytes())

        # 2. Matrices quantifiées Q8_0 (dans l'ordre exact attendu par source/llm_engine.c)
        tensors = (
            [emb]
            + wq_layers
            + wk_layers
            + wv_layers
            + wo_layers
            + w1_layers
            + w2_layers
            + w3_layers
            + ([] if shared_weights else [wcls])
        )
        for t in tensors:
            assert t is not None
            q_bytes, s_bytes, err = quantize_q80_floats(t, group_size)
            f.write(q_bytes)
            f.write(s_bytes)
            if err > max_err_global:
                max_err_global = err

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(
        f"[Export Q8_0] {out_path} généré ({size_mb:.2f} Mo, GS={group_size}, "
        f"shared={shared_weights}, max_err={max_err_global:.6f})"
    )


def convert_fp32_bin_to_q8(fp32_path: str, out_path: str, requested_gs: int = 64) -> None:
    """Quantifie directement un fichier FP32 v0 (.bin) en Q8_0 v2 sans PyTorch."""
    file_size = os.path.getsize(fp32_path)
    with open(fp32_path, "rb") as f:
        header_raw = f.read(28)
        dim, hidden_dim, n_layers, n_heads, n_kv_heads, signed_vocab, seq_len = struct.unpack("<7i", header_raw)
        payload = array("f")
        payload.frombytes(f.read())

    shared_weights = signed_vocab > 0
    vocab_size = abs(signed_vocab)
    head_size = dim // n_heads
    kv_dim = (dim * n_kv_heads) // n_heads
    group_size = pick_group_size(dim, hidden_dim, kv_dim, requested_gs)

    ptr = 0

    def take(count: int) -> array:
        nonlocal ptr
        chunk = payload[ptr : ptr + count]
        ptr += count
        return chunk

    def take_layers(per_layer: int) -> list[array]:
        return [take(per_layer) for _ in range(n_layers)]

    emb = take(vocab_size * dim)
    rms_att = take(n_layers * dim)
    wq_layers = take_layers(dim * dim)
    wk_layers = take_layers(dim * kv_dim)
    wv_layers = take_layers(dim * kv_dim)
    wo_layers = take_layers(dim * dim)
    rms_ffn = take(n_layers * dim)
    w1_layers = take_layers(dim * hidden_dim)
    w2_layers = take_layers(hidden_dim * dim)
    w3_layers = take_layers(dim * hidden_dim)
    rms_final = take(dim)

    wcls = None
    if not shared_weights:
        remaining = len(payload) - ptr
        if remaining >= seq_len * head_size + vocab_size * dim:
            ptr += seq_len * head_size  # Ignore freq_cis legacy
        wcls = take(vocab_size * dim)

    print(
        f"[Source FP32] {fp32_path} ({file_size / (1024*1024):.2f} Mo) : "
        f"d={dim}, h={hidden_dim}, L={n_layers}, H={n_heads}/{n_kv_heads}, V={vocab_size}, S={seq_len}"
    )
    write_q8_v2_file(
        out_path=out_path,
        dim=dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        vocab_size=vocab_size,
        seq_len=seq_len,
        shared_weights=shared_weights,
        group_size=group_size,
        rms_att=rms_att,
        rms_ffn=rms_ffn,
        rms_final=rms_final,
        emb=emb,
        wq_layers=wq_layers,
        wk_layers=wk_layers,
        wv_layers=wv_layers,
        wo_layers=wo_layers,
        w1_layers=w1_layers,
        w2_layers=w2_layers,
        w3_layers=w3_layers,
        wcls=wcls,
    )


def _tensor_to_f32_array(t) -> array:
    import torch

    arr = array("f")
    arr.frombytes(t.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
    return arr


def export_fp32(ckpt_path: str, out_path: str) -> None:
    import torch
    from model import LLeMonTransformer, ModelConfig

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

        tensors = (
            [model.tok_embeddings.weight]
            + [l.attention_norm.weight for l in model.layers]
            + [l.attention.wq.weight for l in model.layers]
            + [l.attention.wk.weight for l in model.layers]
            + [l.attention.wv.weight for l in model.layers]
            + [l.attention.wo.weight for l in model.layers]
            + [l.ffn_norm.weight for l in model.layers]
            + [l.feed_forward.w1.weight for l in model.layers]
            + [l.feed_forward.w2.weight for l in model.layers]
            + [l.feed_forward.w3.weight for l in model.layers]
            + [model.norm.weight]
            + ([] if cfg.shared_weights else [model.output.weight])
        )
        for t in tensors:
            f.write(_tensor_to_f32_array(t).tobytes())

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[Export FP32] {out_path} généré ({size_mb:.2f} Mo, shared={cfg.shared_weights})")


def export_q8_from_ckpt(ckpt_path: str, out_path: str, requested_gs: int = 64) -> None:
    import torch
    from model import LLeMonTransformer, ModelConfig

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = LLeMonTransformer(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    kv_dim = (cfg.dim * cfg.n_kv_heads) // cfg.n_heads
    group_size = pick_group_size(cfg.dim, cfg.hidden_dim, kv_dim, requested_gs)

    rms_att = array("f")
    rms_ffn = array("f")
    for l in model.layers:
        rms_att.extend(_tensor_to_f32_array(l.attention_norm.weight))
        rms_ffn.extend(_tensor_to_f32_array(l.ffn_norm.weight))

    write_q8_v2_file(
        out_path=out_path,
        dim=cfg.dim,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        vocab_size=cfg.vocab_size,
        seq_len=cfg.seq_len,
        shared_weights=cfg.shared_weights,
        group_size=group_size,
        rms_att=rms_att,
        rms_ffn=rms_ffn,
        rms_final=_tensor_to_f32_array(model.norm.weight),
        emb=_tensor_to_f32_array(model.tok_embeddings.weight),
        wq_layers=[_tensor_to_f32_array(l.attention.wq.weight) for l in model.layers],
        wk_layers=[_tensor_to_f32_array(l.attention.wk.weight) for l in model.layers],
        wv_layers=[_tensor_to_f32_array(l.attention.wv.weight) for l in model.layers],
        wo_layers=[_tensor_to_f32_array(l.attention.wo.weight) for l in model.layers],
        w1_layers=[_tensor_to_f32_array(l.feed_forward.w1.weight) for l in model.layers],
        w2_layers=[_tensor_to_f32_array(l.feed_forward.w2.weight) for l in model.layers],
        w3_layers=[_tensor_to_f32_array(l.feed_forward.w3.weight) for l in model.layers],
        wcls=None if cfg.shared_weights else _tensor_to_f32_array(model.output.weight),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export FP32 / INT8 Q8_0 LLeMon pour C / Nintendo 3DS")
    parser.add_argument("--ckpt", default="checkpoints/ckpt_best.pt", help="Checkpoint PyTorch (.pt)")
    parser.add_argument("--from-fp32", default=None, help="Quantifie un model_fp32.bin existant en Q8_0 sans PyTorch")
    parser.add_argument("--format", choices=["fp32", "q8"], default="fp32")
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.from_fp32:
        out_path = args.out or "model_q8.bin"
        convert_fp32_bin_to_q8(args.from_fp32, out_path, args.group_size)
    elif args.format == "q8":
        out_path = args.out or "model_q8.bin"
        export_q8_from_ckpt(args.ckpt, out_path, args.group_size)
    else:
        out_path = args.out or "model_fp32.bin"
        export_fp32(args.ckpt, out_path)


if __name__ == "__main__":
    main()
