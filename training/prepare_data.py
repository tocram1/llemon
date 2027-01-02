"""
Préparation des données et entraînement du tokenizer BPE 2 048 pour LLeMon.

Modes supportés :
1. --mode pretrain :
   Télécharge TinyStories EN + un dataset TinyStories FR depuis Hugging Face,
   normalise le texte pour la console 3DS, entraîne SentencePiece BPE (vocab=2048),
   exporte tok2048.bin (format llama2.c) et génère pretrain_train.bin / pretrain_val.bin.

2. --mode finetune :
   Nettoie et encode un corpus personnel local (messages privés, articles de blog...)
   avec un tokenizer existant (tok2048.model) pour produire finetune_train.bin / finetune_val.bin.
"""

import argparse
import os
import re
import struct
import unicodedata


# Caractères autorisés après normalisation (ASCII imprimable + accents français)
ALLOWED_FR_CHARS = set("àâäæçéèêëîïôöùûüÿÀÂÄÆÇÉÈÊËÎÏÔÖÙÛÜŸ")
CHAT_V2_SPECIAL_TOKENS = ["<|user|>", "<|assistant|>", "<|end|>"]

TYPO_REPLACEMENTS = str.maketrans({
    "’": "'",
    "‘": "'",
    "`": "'",
    "«": '"',
    "»": '"',
    "“": '"',
    "”": '"',
    "–": "-",
    "—": "-",
    "\u00A0": " ",
    "\u202F": " ",
    "\uFE0F": "",
    "\uFE0E": "",
    "\u200D": "",
    "\t": " ",
    "\r": "",
})

EMOJI_TO_ASCII = {
    "😊": ":)", "🙂": ":)", "☺": ":)", "😌": ":)",
    "😄": ":D", "😃": ":D", "😀": ":D", "😁": ":D", "😆": "xD",
    "😂": "xD", "🤣": "xD",
    "😉": ";)", "😜": ";P", "😛": ":P", "😝": "xP",
    "😍": "<3", "🥰": "<3", "😘": ":*", "😗": ":*", "😙": ":*", "😚": ":*",
    "❤": "<3", "💕": "<3", "💖": "<3", "💗": "<3", "💘": "<3",
    "💝": "<3", "💞": "<3", "💓": "<3", "♥": "<3",
    "🧡": "<3", "💛": "<3", "💚": "<3", "💙": "<3", "💜": "<3", "🤍": "<3",
    "😢": ":'(", "😭": ":'(",
    "😞": ":(", "😔": ":(", "🙁": ":(", "☹": ":(", "😕": ":/", "😒": ":/",
    "😮": ":o", "😲": ":o", "😱": ":O",
    "😠": ">:(", "😡": ">:(",
    "😎": "B)", "😇": "O:)", "🤗": ":)", "🤭": ":)", "😅": "^^'",
    "👍": "+1", "👎": "-1", "👌": "ok",
    "🔥": "*", "✨": "*", "⭐": "*", "🌟": "*", "🎉": "!", "🎊": "!",
}

# Supprime les emojis rares non mappés (blocs symboles & pictogrammes) après conversion
_EXTRA_EMOJI_RE = re.compile(r"[\U00010000-\U0010FFFF\u2600-\u27BF]")


def normalize_for_3ds(text: str, strip_unmapped_emojis: bool = True) -> str:
    """Normalise un texte UTF-8 pour maximiser la compatibilité avec l'écran 3DS."""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(TYPO_REPLACEMENTS)
    for emoji, ascii_equiv in EMOJI_TO_ASCII.items():
        if emoji in text:
            text = text.replace(emoji, f" {ascii_equiv} ")
    if strip_unmapped_emojis:
        text = _EXTRA_EMOJI_RE.sub("", text)
    text = text.replace("œ", "oe").replace("Œ", "OE").replace("…", "...")
    text = re.sub(r" +", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_clean_text(text: str, min_len: int = 40) -> bool:
    """Filtre les textes contenant des caractères hors ASCII/accents FR (emojis, HTML, etc.)."""
    if len(text) < min_len:
        return False
    if "<html" in text.lower() or "http://" in text.lower() or "https://" in text.lower():
        return False
    for ch in text:
        code = ord(ch)
        if ch == "\n" or (32 <= code <= 126) or (ch in ALLOWED_FR_CHARS):
            continue
        return False
    return True


def export_sp_to_llama2c_bin(sp_model_path: str, bin_out_path: str) -> None:
    """Exporte un modèle SentencePiece (.model) vers le format binaire de source/tokenizer.c."""
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=sp_model_path)
    vocab_size = sp.get_piece_size()

    pieces: list[bytes] = []
    scores: list[float] = []
    max_token_length = 0

    for i in range(vocab_size):
        piece = sp.id_to_piece(i)
        score = float(sp.get_score(i))
        if i == 0:
            piece = "<unk>"
        elif i == 1:
            piece = "<s>"
        elif i == 2:
            piece = "</s>"
        else:
            piece = piece.replace("▁", " ")

        b = piece.encode("utf-8")
        max_token_length = max(max_token_length, len(b))
        pieces.append(b)
        scores.append(score)

    with open(bin_out_path, "wb") as f:
        f.write(struct.pack("<I", max_token_length))
        for b, s in zip(pieces, scores):
            f.write(struct.pack("<fi", s, len(b)))
            f.write(b)

    print(f"[Tokenizer] Exporté {vocab_size} tokens (max_len={max_token_length}) -> {bin_out_path}")


def extract_text_field(row: dict) -> str:
    for key in ("text", "story", "content", "output", "french", "fr", "en"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def load_hf_stories(dataset_name: str, split: str, max_bytes: int, filter_lang: str | None = None) -> list[str]:
    from datasets import load_dataset

    print(f"[HF] Chargement de {dataset_name} ({split}, cible ~{max_bytes / (1024*1024):.1f} Mo)...")
    ds = load_dataset(dataset_name, split=split, streaming=True)

    stories: list[str] = []
    total_bytes = 0
    kept = 0
    seen = 0

    for row in ds:
        seen += 1
        if filter_lang and "language" in row and row["language"] != filter_lang:
            continue
        raw = extract_text_field(row)
        if not raw:
            continue
        cleaned = normalize_for_3ds(raw)
        if not is_clean_text(cleaned):
            continue

        stories.append(cleaned)
        total_bytes += len(cleaned.encode("utf-8"))
        kept += 1
        if total_bytes >= max_bytes:
            break

    print(f"[HF] {dataset_name}: {kept} textes gardés sur {seen} lus ({total_bytes / (1024*1024):.2f} Mo)")
    return stories


def encode_stories_to_bin(
    stories: list[str],
    sp_model_path: str,
    train_bin_path: str,
    val_bin_path: str,
    val_ratio: float = 0.02,
    seed: int = 42,
    chat_pairs: list[tuple[str, str]] | None = None,
    chat_repeat: int = 1,
) -> None:
    import numpy as np
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=sp_model_path)
    rng = np.random.default_rng(seed)

    indices = np.arange(len(stories))
    rng.shuffle(indices)

    val_count = max(1, int(len(stories) * val_ratio))
    val_idx = set(indices[:val_count].tolist())

    train_tokens: list[int] = []
    val_tokens: list[int] = []

    for i, story in enumerate(stories):
        ids = [sp.bos_id()] + sp.encode(story, out_type=int) + [sp.eos_id()]
        if i in val_idx:
            val_tokens.extend(ids)
        else:
            train_tokens.extend(ids)

    # Dialogues formatés <|user|>q<|end|><|assistant|>a<|end|> mélangés au pré-entraînement :
    # chaque segment est encodé séparément (même préfixe d'espace que tokenizer.c et le fine-tuning)
    n_chat_tok = 0
    if chat_pairs:
        uid, aid, eid = sp.piece_to_id("<|user|>"), sp.piece_to_id("<|assistant|>"), sp.piece_to_id("<|end|>")
        for rep in range(max(1, chat_repeat)):
            for k, (q, a) in enumerate(chat_pairs):
                ids = (
                    [sp.bos_id(), uid] + sp.encode(q, out_type=int) + [eid, aid]
                    + sp.encode(a, out_type=int) + [eid, sp.eos_id()]
                )
                if k % 50 == 0:
                    if rep == 0:
                        val_tokens.extend(ids)
                    continue
                train_tokens.extend(ids)
                n_chat_tok += len(ids)
        print(
            f"[Dataset] +{len(chat_pairs)} dialogues x{chat_repeat} = {n_chat_tok:,} tokens chat "
            f"({100.0 * n_chat_tok / max(1, len(train_tokens)):.1f}% du train)"
        )

    train_arr = np.asarray(train_tokens, dtype=np.uint16)
    val_arr = np.asarray(val_tokens, dtype=np.uint16)
    train_arr.tofile(train_bin_path)
    val_arr.tofile(val_bin_path)

    print(
        f"[Dataset] train={len(train_arr):,} tokens -> {train_bin_path} | "
        f"val={len(val_arr):,} tokens -> {val_bin_path}"
    )


def run_pretrain_prep(args: argparse.Namespace) -> None:
    import sentencepiece as spm

    os.makedirs(args.out_dir, exist_ok=True)
    target_bytes = args.target_mb * 1024 * 1024

    all_stories: list[str] = []
    if args.lang == "fr":
        fr_stories = load_hf_stories(args.fr_dataset, "train", target_bytes, filter_lang=args.fr_lang_col)
        all_stories.extend(fr_stories)
        got_bytes = sum(len(s.encode("utf-8")) for s in all_stories)
        if got_bytes < int(target_bytes * 0.85) and args.fr_dataset_extra:
            rem_bytes = target_bytes - got_bytes
            print(f"[HF] Complément FR depuis {args.fr_dataset_extra} (~{rem_bytes / (1024*1024):.1f} Mo)...")
            try:
                extra_fr = load_hf_stories(args.fr_dataset_extra, "train", rem_bytes)
                all_stories.extend(extra_fr)
            except Exception as exc:
                print(f"[HF] Avertissement complément FR ignoré ({exc})")
    elif args.lang == "en":
        all_stories = load_hf_stories(args.en_dataset, "train", target_bytes)
    else:
        half_bytes = target_bytes // 2
        en_stories = load_hf_stories(args.en_dataset, "train", half_bytes)
        fr_stories = load_hf_stories(args.fr_dataset, "train", half_bytes, filter_lang=args.fr_lang_col)
        all_stories = en_stories + fr_stories

    if not all_stories:
        raise RuntimeError("Aucune histoire valide récupérée !")

    # Optionnel : inclure un échantillon du corpus perso uniquement pour le calcul du vocabulaire BPE
    spm_corpus_path = os.path.join(args.out_dir, f"spm_corpus{args.tok_suffix}.txt")
    with open(spm_corpus_path, "w", encoding="utf-8") as f:
        step = max(1, len(all_stories) // 50000)
        for s in all_stories[::step][:50000]:
            f.write(s + "\n")
        if args.extra_vocab_text and os.path.exists(args.extra_vocab_text):
            with open(args.extra_vocab_text, "r", encoding="utf-8") as ef:
                for line in ef:
                    cleaned = normalize_for_3ds(line)
                    if cleaned and is_clean_text(cleaned, min_len=5):
                        f.write(cleaned + "\n")

    sp_prefix = os.path.join(args.out_dir, f"tok{args.vocab_size}{args.tok_suffix}")
    spm_kwargs = dict(
        input=spm_corpus_path,
        model_prefix=sp_prefix,
        vocab_size=args.vocab_size,
        model_type="bpe",
        byte_fallback=True,
        split_digits=True,
        character_coverage=1.0,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=-1,
        normalization_rule_name="identity",
    )
    if args.chat_v2:
        spm_kwargs["user_defined_symbols"] = CHAT_V2_SPECIAL_TOKENS

    spm.SentencePieceTrainer.train(**spm_kwargs)

    sp_model_path = sp_prefix + ".model"
    tok_bin_path = sp_prefix + ".bin"
    export_sp_to_llama2c_bin(sp_model_path, tok_bin_path)

    chat_pairs: list[tuple[str, str]] = []
    if args.chat_v2 and args.lang == "fr" and args.chat_dataset:
        chat_pairs = load_oasst_fr_pairs(args.chat_dataset)
        if len(chat_pairs) < 200:
            raise RuntimeError(f"Trop peu de dialogues FR pour activer <|user|>/<|assistant|> ({len(chat_pairs)})")

    pretrain_prefix = f"pretrain{args.tok_suffix}"
    encode_stories_to_bin(
        all_stories,
        sp_model_path,
        os.path.join(args.out_dir, f"{pretrain_prefix}_train.bin"),
        os.path.join(args.out_dir, f"{pretrain_prefix}_val.bin"),
        val_ratio=args.val_ratio,
        chat_pairs=chat_pairs,
        chat_repeat=args.chat_repeat,
    )


def _trim_sentences(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    parts = re.split(r"(?<=[.!?])\s+", text)
    out = ""
    for p in parts:
        if len(out) + len(p) + 1 > max_chars:
            break
        out = f"{out} {p}".strip()
    return out


def load_oasst_fr_pairs(dataset_name: str) -> list[tuple[str, str]]:
    """Paires (question humaine -> réponse) en français depuis OpenAssistant (oasst1/oasst2)."""
    from datasets import load_dataset

    msgs: dict[str, dict] = {}
    for split in ("train", "validation"):
        try:
            ds = load_dataset(dataset_name, split=split, streaming=True)
        except Exception as exc:
            print(f"[Chat] split {split} indisponible ({exc})")
            continue
        for row in ds:
            if row.get("lang") != "fr":
                continue
            msgs[row["message_id"]] = {"role": row["role"], "text": row["text"], "parent": row.get("parent_id")}

    pairs: list[tuple[str, str]] = []
    for m in msgs.values():
        if m["role"] != "assistant" or m["parent"] not in msgs:
            continue
        parent = msgs[m["parent"]]
        if parent["role"] != "prompter":
            continue
        q = normalize_for_3ds(parent["text"]).replace("\n", " ")
        a = _trim_sentences(normalize_for_3ds(m["text"]).replace("\n", " "), 380)
        if not (3 <= len(q) <= 260) or len(a) < 8:
            continue
        if not is_clean_text(q, min_len=3) or not is_clean_text(a, min_len=8):
            continue
        pairs.append((q, a))
    print(f"[Chat] {dataset_name} : {len(msgs)} messages FR -> {len(pairs)} paires question/réponse")
    return pairs


def _parse_chat_turns(block: str) -> list[tuple[str, str]]:
    turns: list[tuple[str, str]] = []
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = re.match(r"^(User|LLeMon):\s*(.+)$", line)
        if not m:
            return []
        turns.append((m.group(1), m.group(2).strip()))
    if len(turns) < 2 or turns[0][0] != "User" or turns[-1][0] != "LLeMon":
        return []
    return turns


def encode_masked_dialogues_to_npz(
    blocks: list[str],
    sp_model_path: str,
    npz_out_path: str,
    seq_len: int = 256,
    val_ratio: float = 0.05,
    seed: int = 42,
    user_weight: float = 0.0,
) -> None:
    """
    Encode chaque dialogue en séquence isolée paddée à `seq_len` (zéro cross-talk entre dialogues !)
    avec masquage strict de la loss (`y = -1` partout sauf sur les tokens de réponse de LLeMon + `<|end|>`).
    Aligné token-pour-token avec `tokenizer_encode` en C (`<|user|>msg<|end|><|assistant|>`).
    """
    import numpy as np
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=sp_model_path)
    user_id = sp.piece_to_id("<|user|>")
    asst_id = sp.piece_to_id("<|assistant|>")
    end_id = sp.piece_to_id("<|end|>")
    unk_id = sp.unk_id()
    use_v2_tags = (user_id != unk_id and asst_id != unk_id and end_id != unk_id)
    if not use_v2_tags:
        raise RuntimeError(
            f"Le tokenizer {sp_model_path} ne contient pas <|user|>/<|assistant|>/<|end|>. "
            "Ré-entraîne le tokenizer avec --chat-v2."
        )

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ws: list[np.ndarray] = []
    skipped_long = 0
    skipped_parse = 0

    for blk in blocks:
        turns = _parse_chat_turns(blk)
        if not turns:
            skipped_parse += 1
            continue

        full_ids: list[int] = [sp.bos_id()]
        pred_mask: list[float] = [0.0]

        for role, msg in turns:
            msg_ids = sp.encode(msg, out_type=int)
            if not msg_ids:
                full_ids = []
                break
            if role == "User":
                full_ids.extend([user_id] + msg_ids + [end_id])
                pred_mask.extend([user_weight] * (len(msg_ids) + 2))
            else:
                full_ids.append(asst_id)
                pred_mask.append(user_weight)
                full_ids.extend(msg_ids + [end_id])
                pred_mask.extend([1.0] * (len(msg_ids) + 1))

        if len(full_ids) < 4:
            skipped_parse += 1
            continue
        if len(full_ids) > seq_len + 1:
            skipped_long += 1
            continue

        x_arr = np.zeros(seq_len, dtype=np.uint16)
        y_arr = np.full(seq_len, -1, dtype=np.int16)
        w_arr = np.zeros(seq_len, dtype=np.float16)

        n_x = min(seq_len, len(full_ids) - 1)
        x_arr[:n_x] = np.asarray(full_ids[:n_x], dtype=np.uint16)
        for j in range(n_x):
            if pred_mask[j + 1] > 0.0:
                y_arr[j] = full_ids[j + 1]
                w_arr[j] = pred_mask[j + 1]

        if np.any(w_arr >= 0.999):
            xs.append(x_arr)
            ys.append(y_arr)
            ws.append(w_arr)

    if not xs:
        raise RuntimeError("Aucun dialogue valide encodé pour le fine-tuning masqué !")

    rng = np.random.default_rng(seed)
    order = np.arange(len(xs))
    rng.shuffle(order)

    val_count = max(1, int(len(xs) * val_ratio))
    val_idx = order[:val_count]
    train_idx = order[val_count:]

    all_x = np.stack(xs, axis=0)
    all_y = np.stack(ys, axis=0)
    all_w = np.stack(ws, axis=0)

    train_x, train_y, train_w = all_x[train_idx], all_y[train_idx], all_w[train_idx]
    val_x, val_y, val_w = all_x[val_idx], all_y[val_idx], all_w[val_idx]
    active_toks = int(np.sum(train_w >= 0.999))

    np.savez_compressed(
        npz_out_path,
        train_x=train_x,
        train_y=train_y,
        train_w=train_w,
        val_x=val_x,
        val_y=val_y,
        val_w=val_w,
    )
    print(
        f"[Masked FT] train={len(train_x)} dialogues ({active_toks:,} tokens réponse supervisés) | "
        f"val={len(val_x)} dialogues | ignorés (longs={skipped_long}, format={skipped_parse}) -> {npz_out_path}"
    )


def run_finetune_prep(args: argparse.Namespace) -> None:
    if not args.input or not args.tokenizer:
        raise ValueError("--input et --tokenizer (.model) sont requis en mode finetune")

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.input, "r", encoding="utf-8") as f:
        raw = f.read()

    # Découpe sur double saut de ligne ou balises <s>...</s>
    blocks = [b.strip() for b in re.split(r"</s>|\n\s*\n", raw) if b.strip()]
    cleaned_blocks: list[str] = []
    for b in blocks:
        b = b.replace("<s>", "").strip()
        c = normalize_for_3ds(b)
        if is_clean_text(c, min_len=10):
            cleaned_blocks.append(c)

    if not cleaned_blocks:
        raise RuntimeError("Aucun bloc valide trouvé dans le fichier d'entrée !")

    print(f"[Finetune] {len(cleaned_blocks)} blocs valides extraits de {args.input}")
    ft_prefix = f"finetune{args.tok_suffix}"
    if args.chat_v2:
        encode_masked_dialogues_to_npz(
            cleaned_blocks,
            args.tokenizer,
            os.path.join(args.out_dir, f"{ft_prefix}_masked.npz"),
            seq_len=args.seq_len,
            val_ratio=max(0.05, args.val_ratio),
            user_weight=args.user_loss_weight,
        )
    else:
        encode_stories_to_bin(
            cleaned_blocks,
            args.tokenizer,
            os.path.join(args.out_dir, f"{ft_prefix}_train.bin"),
            os.path.join(args.out_dir, f"{ft_prefix}_val.bin"),
            val_ratio=max(0.05, args.val_ratio),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Préparation du corpus et tokenizer LLeMon")
    parser.add_argument("--mode", choices=["pretrain", "finetune"], required=True)
    parser.add_argument("--lang", choices=["bilingual", "fr", "en"], default="bilingual")
    parser.add_argument("--tok-suffix", default=None, help="Suffixe de fichiers (ex: _fr, _en). Auto selon --lang.")
    parser.add_argument("--chat-v2", action="store_true", help="Ajoute <|user|>, <|assistant|>, <|end|> et prépare le FT masqué")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--chat-dataset", default="OpenAssistant/oasst2", help="Dialogues FR mélangés au pré-entraînement ('' = off)")
    parser.add_argument("--chat-repeat", type=int, default=5)
    parser.add_argument("--user-loss-weight", type=float, default=0.15, help="Poids de loss sur la question en fine-tuning")
    parser.add_argument("--out-dir", default="data_prepared")
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--target-mb", type=int, default=60, help="Taille cible totale du corpus en Mo (pretrain)")
    parser.add_argument("--en-dataset", default="roneneldan/TinyStories")
    parser.add_argument("--fr-dataset", default="MaxLSB/LeCarnet")
    parser.add_argument("--fr-dataset-extra", default="btecsec/tinystories-fr")
    parser.add_argument("--fr-lang-col", default=None)
    parser.add_argument("--extra-vocab-text", default=None, help="Texte perso optionnel pour enrichir le BPE")
    parser.add_argument("--input", default=None, help="Fichier texte perso pour le mode finetune")
    parser.add_argument("--tokenizer", default=None, help="Chemin vers tok2048*.model pour le mode finetune")
    parser.add_argument("--val-ratio", type=float, default=0.02)
    args = parser.parse_args()

    if args.tok_suffix is None:
        args.tok_suffix = f"_{args.lang}" if args.lang in ("fr", "en") else ""
    if args.lang in ("fr", "en"):
        args.chat_v2 = True

    if args.mode == "pretrain":
        run_pretrain_prep(args)
    else:
        run_finetune_prep(args)


if __name__ == "__main__":
    main()
