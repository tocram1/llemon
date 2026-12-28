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
    for key in ("text", "story", "content", "french", "fr", "en"):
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
    half_bytes = (args.target_mb * 1024 * 1024) // 2

    en_stories = load_hf_stories(args.en_dataset, "train", half_bytes)
    fr_stories = load_hf_stories(args.fr_dataset, "train", half_bytes, filter_lang=args.fr_lang_col)

    all_stories = en_stories + fr_stories
    if not all_stories:
        raise RuntimeError("Aucune histoire valide récupérée !")

    # Optionnel : inclure un échantillon du corpus perso uniquement pour le calcul du vocabulaire BPE
    spm_corpus_path = os.path.join(args.out_dir, "spm_corpus.txt")
    with open(spm_corpus_path, "w", encoding="utf-8") as f:
        for s in all_stories[:40000]:
            f.write(s + "\n")
        if args.extra_vocab_text and os.path.exists(args.extra_vocab_text):
            with open(args.extra_vocab_text, "r", encoding="utf-8") as ef:
                for line in ef:
                    cleaned = normalize_for_3ds(line)
                    if cleaned and is_clean_text(cleaned, min_len=5):
                        f.write(cleaned + "\n")

    sp_prefix = os.path.join(args.out_dir, f"tok{args.vocab_size}")
    spm.SentencePieceTrainer.train(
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

    sp_model_path = sp_prefix + ".model"
    tok_bin_path = sp_prefix + ".bin"
    export_sp_to_llama2c_bin(sp_model_path, tok_bin_path)

    encode_stories_to_bin(
        all_stories,
        sp_model_path,
        os.path.join(args.out_dir, "pretrain_train.bin"),
        os.path.join(args.out_dir, "pretrain_val.bin"),
        val_ratio=args.val_ratio,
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
        if is_clean_text(c, min_len=15):
            cleaned_blocks.append(c)

    if not cleaned_blocks:
        raise RuntimeError("Aucun bloc valide trouvé dans le fichier d'entrée !")

    print(f"[Finetune] {len(cleaned_blocks)} blocs valides extraits de {args.input}")
    encode_stories_to_bin(
        cleaned_blocks,
        args.tokenizer,
        os.path.join(args.out_dir, "finetune_train.bin"),
        os.path.join(args.out_dir, "finetune_val.bin"),
        val_ratio=max(0.05, args.val_ratio),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Préparation du corpus et tokenizer LLeMon")
    parser.add_argument("--mode", choices=["pretrain", "finetune"], required=True)
    parser.add_argument("--out-dir", default="data_prepared")
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--target-mb", type=int, default=60, help="Taille cible totale EN+FR en Mo (pretrain)")
    parser.add_argument("--en-dataset", default="roneneldan/TinyStories")
    parser.add_argument("--fr-dataset", default="btecsec/tinystories-fr")
    parser.add_argument("--fr-lang-col", default=None)
    parser.add_argument("--extra-vocab-text", default=None, help="Texte perso optionnel pour enrichir le BPE")
    parser.add_argument("--input", default=None, help="Fichier texte perso pour le mode finetune")
    parser.add_argument("--tokenizer", default=None, help="Chemin vers tok2048.model pour le mode finetune")
    parser.add_argument("--val-ratio", type=float, default=0.02)
    args = parser.parse_args()

    if args.mode == "pretrain":
        run_pretrain_prep(args)
    else:
        run_finetune_prep(args)


if __name__ == "__main__":
    main()
