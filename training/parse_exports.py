"""
Parseur local d'exports de messagerie (SMS/MMS Android XML, Messenger E2EE JSON,
Meta Messenger/Instagram JSON classique, Discord JSON) vers des blocs de dialogue
normalisés pour LLeMon (Nintendo 3DS).

100 % bibliothèque standard Python — aucune donnée ne quitte la machine.
"""

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
import os
import re
import xml.etree.ElementTree as ET

from prepare_data import is_clean_text, normalize_for_3ds


@dataclass
class RawMessage:
    timestamp_ms: int
    role: str  # "User" ou "LLeMon"
    text: str
    source: str


# Regex de filtrage confidentialité (numéros, emails, URLs, adresses postales, IBAN/codes)
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE_RE = re.compile(r"(?:(?:\+|00)33|0)\s*[1-9](?:[\s.-]*\d{2}){4}\b")
_ADDRESS_RE = re.compile(
    r"\b\d{1,4}\s*(?:bis|ter)?\s+(?:rue|avenue|av\.|boulevard|bd|impasse|all[ée]e|chemin|place|route)\b",
    re.IGNORECASE,
)
_POSTCODE_RE = re.compile(r"\b(?:76|27|75|13|69|59|62|33|31|44|34|06|67|35|54|14|50|61|80)\d{3}\b")
_IBAN_OR_LONG_DIGITS_RE = re.compile(r"\b(?:FR\d{2}[\s\w]{15,30}|\d{6,})\b", re.IGNORECASE)

# Noms de famille & vocatifs à anonymiser dans le corps des messages
_FAMILY_NAMES_RE = re.compile(r"\b(?:Barray|Cramez|Desgardin)\b", re.IGNORECASE)
_THEO_VOCATIVE_RE = re.compile(r"\bTh[eé]o\b", re.IGNORECASE)
_SERENA_MENTION_RE = re.compile(r"\bS[eé]r[eé]na\b", re.IGNORECASE)

# Réactions automatiques / messages système & notifications opérateur à ignorer
_SYSTEM_MSG_PATTERNS = (
    "a réagi avec",
    "a aimé un message",
    "liked a message",
    "reacted ",
    "appel vocal",
    "appel vidéo",
    "appel audio",
    "appel manqué",
    "missed call",
    "essayé de vous appeler",
    "essaye de vous appeler",
    "sans laisser de message",
    "messagerie vocale",
    "nouveau message vocal",
    "nouveaux messages vocaux",
    "votre correspondant",
    "info conso",
    "a démarré un appel",
    "vous a appelé",
    "a envoyé une pièce jointe",
    "a partagé une publication",
    "a partagé un reel",
)


def maybe_fix_meta_mojibake(s: str) -> str:
    """Corrige le mojibake UTF-8-en-Latin1 des exports Meta classiques si détecté."""
    if "Ã©" in s or "Ã¨" in s or "Ã " in s or "Ã§" in s or "â€™" in s or "ðŸ" in s:
        try:
            return s.encode("latin1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return s
    return s


def scrub_message_text(raw: str) -> str | None:
    """
    Nettoie un message individuel. Retourne None si le message contient une info
    sensible (adresse, téléphone, email, code) ou devient vide après nettoyage.
    """
    if not raw or not raw.strip():
        return None

    low = raw.lower().strip()
    for pat in _SYSTEM_MSG_PATTERNS:
        if pat in low:
            return None

    # Exclusion stricte des messages contenant des coordonnées privées
    if (
        _EMAIL_RE.search(raw)
        or _PHONE_RE.search(raw)
        or _ADDRESS_RE.search(raw)
        or _POSTCODE_RE.search(raw)
        or _IBAN_OR_LONG_DIGITS_RE.search(raw)
    ):
        return None

    # Suppression des URLs
    text = _URL_RE.sub("", raw).strip()
    if not text:
        return None

    # Anonymisation des noms propres
    text = _FAMILY_NAMES_RE.sub("", text)
    text = _SERENA_MENTION_RE.sub("LLeMon", text)
    # Supprime les "Théo" en apostrophe ("Coucou Théo !" -> "Coucou !") ou remplace
    text = re.sub(r"[,\s]+\bTh[eé]o\b(?=\s*[!?.]|$)", "", text, flags=re.IGNORECASE)
    text = _THEO_VOCATIVE_RE.sub("toi", text)

    text = normalize_for_3ds(text, strip_unmapped_emojis=True)
    if not text:
        return None

    # Vérifie que tous les caractères restants passent sur la console 3DS
    if not is_clean_text(text, min_len=1):
        return None

    return text


def classify_sender(
    sender_name: str,
    user_keywords: tuple[str, ...],
    llemon_keywords: tuple[str, ...],
) -> str | None:
    norm = maybe_fix_meta_mojibake(sender_name).lower()
    for kw in llemon_keywords:
        if kw in norm:
            return "LLeMon"
    for kw in user_keywords:
        if kw in norm:
            return "User"
    return None


def parse_sms_xml(xml_path: str) -> list[RawMessage]:
    """Parse un fichier XML 'SMS Backup & Restore' (<sms> ET <mms>)."""
    out: list[RawMessage] = []
    tree = ET.parse(xml_path)
    root = tree.getroot()
    if root.tag != "smses":
        return out

    for child in root:
        if child.tag == "sms":
            sms_type = child.attrib.get("type")
            if sms_type not in ("1", "2"):
                continue
            role = "LLeMon" if sms_type == "1" else "User"
            ts = int(child.attrib.get("date", "0"))
            ts_ms = ts * 1000 if 0 < ts < 100_000_000_000 else ts
            body = child.attrib.get("body", "")
            cleaned = scrub_message_text(body)
            if cleaned:
                out.append(RawMessage(ts_ms, role, cleaned, f"sms:{os.path.basename(xml_path)}"))

        elif child.tag == "mms":
            msg_box = child.attrib.get("msg_box")
            if msg_box not in ("1", "2"):
                continue
            role = "LLeMon" if msg_box == "1" else "User"
            ts = int(child.attrib.get("date", "0"))
            ts_ms = ts * 1000 if 0 < ts < 100_000_000_000 else ts

            texts: list[str] = []
            for parts in child.findall("parts"):
                for part in parts.findall("part"):
                    if part.attrib.get("ct") == "text/plain":
                        t = part.attrib.get("text", "")
                        if t and t != "null":
                            texts.append(t)
            if texts:
                cleaned = scrub_message_text("\n".join(texts))
                if cleaned:
                    out.append(RawMessage(ts_ms, role, cleaned, f"mms:{os.path.basename(xml_path)}"))

    out.sort(key=lambda m: m.timestamp_ms)
    return out


def parse_json_export(
    json_path: str,
    user_keywords: tuple[str, ...],
    llemon_keywords: tuple[str, ...],
) -> list[RawMessage]:
    """
    Parse un fichier JSON Messenger E2EE, Meta classique (Messenger/Instagram),
    ou DiscordChatExporter. Ignore automatiquement les conversations de groupe
    ou les discussions où LLeMon n'est pas participante.
    """
    out: list[RawMessage] = []
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return out

    if not isinstance(data, dict) or "messages" not in data:
        return out

    # Vérification des participants si la liste est présente (évite les groupes)
    participants = data.get("participants")
    if isinstance(participants, list):
        if len(participants) != 2:
            return out
        p_names: list[str] = []
        for p in participants:
            if isinstance(p, str):
                p_names.append(maybe_fix_meta_mojibake(p))
            elif isinstance(p, dict) and isinstance(p.get("name"), str):
                p_names.append(maybe_fix_meta_mojibake(p["name"]))
        if p_names:
            roles_present = {classify_sender(n, user_keywords, llemon_keywords) for n in p_names}
            if roles_present != {"User", "LLeMon"}:
                return out

    msgs = data.get("messages", [])
    if not isinstance(msgs, list):
        return out

    src_tag = f"json:{os.path.basename(json_path)}"
    roles_seen: set[str] = set()

    for m in msgs:
        if not isinstance(m, dict):
            continue
        if m.get("isUnsent") or m.get("is_unsent"):
            continue
        mtype = m.get("type")
        if isinstance(mtype, str) and mtype.lower() in ("placeholder", "link", "call", "system"):
            continue

        # Extraction de l'auteur (Messenger E2EE / Meta classique / Discord)
        sender = m.get("senderName") or m.get("sender_name")
        if not sender and isinstance(m.get("author"), dict):
            sender = m["author"].get("nickname") or m["author"].get("name")
        if not isinstance(sender, str):
            continue

        role = classify_sender(sender, user_keywords, llemon_keywords)
        if not role:
            continue

        raw_text = m.get("text") if isinstance(m.get("text"), str) else m.get("content")
        if not isinstance(raw_text, str):
            continue
        raw_text = maybe_fix_meta_mojibake(raw_text)

        # Timestamp
        ts_val = m.get("timestamp") or m.get("timestamp_ms")
        ts_ms = 0
        if isinstance(ts_val, (int, float)):
            ts_ms = int(ts_val * 1000) if ts_val < 100_000_000_000 else int(ts_val)
        elif isinstance(ts_val, str):
            try:
                dt = datetime.fromisoformat(ts_val.replace("Z", "+00:00"))
                ts_ms = int(dt.timestamp() * 1000)
            except ValueError:
                ts_ms = 0

        cleaned = scrub_message_text(raw_text)
        if cleaned:
            roles_seen.add(role)
            out.append(RawMessage(ts_ms, role, cleaned, src_tag))

    if roles_seen != {"User", "LLeMon"}:
        return []

    out.sort(key=lambda m: m.timestamp_ms)
    return out


def merge_and_window_conversations(
    messages: list[RawMessage],
    session_gap_min: int = 45,
    merge_gap_min: int = 5,
    max_block_chars: int = 680,
    min_turns: int = 2,
    max_turns: int = 8,
) -> list[str]:
    """
    1. Découpe le flux en sessions (trou > session_gap_min).
    2. Fusionne les messages consécutifs du même locuteur proches dans le temps.
    3. Découpe chaque session en fenêtres User -> ... -> LLeMon calibrées pour seq_len=256.
    """
    if not messages:
        return []

    session_gap_ms = session_gap_min * 60 * 1000
    merge_gap_ms = merge_gap_min * 60 * 1000

    sessions: list[list[tuple[str, str]]] = []
    cur_session: list[tuple[str, str, int]] = []

    for msg in messages:
        # Remplace les retours à la ligne internes d'un message par un espace pour garder 1 ligne / tour
        one_line = re.sub(r"\s*\n+\s*", " ", msg.text).strip()
        if not one_line:
            continue

        if not cur_session:
            cur_session.append((msg.role, one_line, msg.timestamp_ms))
            continue

        prev_role, prev_text, prev_ts = cur_session[-1]
        dt = msg.timestamp_ms - prev_ts if (msg.timestamp_ms and prev_ts) else 0

        if dt > session_gap_ms:
            sessions.append([(r, t) for r, t, _ in cur_session])
            cur_session = [(msg.role, one_line, msg.timestamp_ms)]
        elif msg.role == prev_role and dt <= merge_gap_ms and len(prev_text) + len(one_line) < 280:
            sep = " " if prev_text[-1] in ".!?…" else ". "
            cur_session[-1] = (prev_role, f"{prev_text}{sep}{one_line}", msg.timestamp_ms)
        elif msg.role == prev_role:
            # Même locuteur mais message trop long ou espacé : on remplace ou garde fusionné jusqu'à 360 chars
            if len(prev_text) + len(one_line) < 360:
                sep = " " if prev_text[-1] in ".!?…" else ". "
                cur_session[-1] = (prev_role, f"{prev_text}{sep}{one_line}", msg.timestamp_ms)
            else:
                sessions.append([(r, t) for r, t, _ in cur_session])
                cur_session = [(msg.role, one_line, msg.timestamp_ms)]
        else:
            cur_session.append((msg.role, one_line, msg.timestamp_ms))

    if cur_session:
        sessions.append([(r, t) for r, t, _ in cur_session])

    blocks: list[str] = []
    for sess in sessions:
        # Aligne le début de la session sur un tour "User"
        idx = 0
        while idx < len(sess) and sess[idx][0] != "User":
            idx += 1

        while idx + 1 < len(sess):
            if sess[idx][0] != "User":
                idx += 1
                continue

            win_lines: list[str] = []
            char_count = 0
            j = idx
            last_valid_end = -1

            while j < len(sess) and (j - idx) < max_turns:
                role, txt = sess[j]
                line = f"{role}: {txt}"
                if char_count + len(line) + 1 > max_block_chars and last_valid_end != -1:
                    break
                win_lines.append(line)
                char_count += len(line) + 1
                if role == "LLeMon" and len(win_lines) >= min_turns:
                    last_valid_end = len(win_lines)
                j += 1

            if last_valid_end >= min_turns:
                kept = win_lines[:last_valid_end]
                block_body = "\n".join(kept)
                if len(block_body) >= 35:
                    blocks.append(block_body)
                idx += last_valid_end
            else:
                idx += 2

    return blocks


def is_trivial_logistics(block: str) -> bool:
    """Écarte d'emblée les micros-échanges purement logistiques ('ok', 'j'arrive', 'oui')."""
    lines = block.strip().splitlines()
    payload = " ".join(l.split(": ", 1)[1] for l in lines if ": " in l).strip()
    if len(payload) < 28:
        return True
    words = re.findall(r"[a-zA-Zà-ÿÀ-Ÿ']+", payload.lower())
    if len(words) < 6:
        return True
    boring = {"ok", "oui", "ouais", "non", "mdr", "lol", "j'arrive", "arrive", "bisous", "bonne", "nuit", "merci", "super", "cool", "d'acc", "dacc"}
    non_boring = [w for w in words if w not in boring and len(w) > 2]
    return len(non_boring) < 3


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse les exports SMS/Messenger/Instagram/Discord pour LLeMon")
    parser.add_argument("--input-dir", default="training/training_data")
    parser.add_argument("--out", default="training/training_data/dialogues_real.txt")
    parser.add_argument("--user-names", default="théo,theo,tocram,anchorwave")
    parser.add_argument("--llemon-names", default="séréna,serena")
    parser.add_argument("--max-block-chars", type=int, default=680)
    args = parser.parse_args()

    user_kw = tuple(s.strip().lower() for s in args.user_names.split(",") if s.strip())
    llemon_kw = tuple(s.strip().lower() for s in args.llemon_names.split(",") if s.strip())

    all_blocks: list[str] = []
    total_msgs = 0

    for root, dirs, files in os.walk(args.input_dir):
        # Ignore l'ancien export Facebook non-E2EE s'il traîne encore
        dirs[:] = [d for d in sorted(dirs) if not d.startswith("facebook-")]
        for fn in sorted(files):
            fp = os.path.join(root, fn)
            msgs: list[RawMessage] = []
            if fn.lower().endswith(".xml"):
                msgs = parse_sms_xml(fp)
            elif fn.lower().endswith(".json") and fn != "export_report.json":
                msgs = parse_json_export(fp, user_kw, llemon_kw)

            if msgs:
                total_msgs += len(msgs)
                blocks = merge_and_window_conversations(msgs, max_block_chars=args.max_block_chars)
                filtered = [b for b in blocks if not is_trivial_logistics(b)]
                print(
                    f"[Parse] {os.path.relpath(fp, args.input_dir):42s} : "
                    f"{len(msgs):6d} msgs propres -> {len(blocks):4d} fenêtres -> {len(filtered):4d} retenues"
                )
                all_blocks.extend(filtered)

    # Déduplication exacte tout en préservant l'ordre
    seen: set[str] = set()
    unique_blocks: list[str] = []
    for b in all_blocks:
        if b not in seen:
            seen.add(b)
            unique_blocks.append(b)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for b in unique_blocks:
            f.write(f"<s>\n{b}\n</s>\n\n")

    print(
        f"\n[Terminé] {total_msgs:,} messages nettoyés -> {len(unique_blocks):,} dialogues "
        f"écrits dans {args.out}"
    )


if __name__ == "__main__":
    main()
