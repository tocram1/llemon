"""
Assainissement des vrais dialogues et génération de dialogues synthétiques pour LLeMon
via un serveur local LM Studio (API compatible OpenAI, ex: http://192.168.1.117:1234).

100 % bibliothèque standard Python — aucune donnée privée ne sort du réseau local.
Sauvegarde incrémentale en JSONL (reprise automatique après interruption Ctrl+C).

Modes :
- curate        : filtre et nettoie dialogues_real.txt -> curated_real.jsonl
- analyze-style : extrait le profil d'écriture réel de LLeMon depuis curated_real.jsonl -> style_guide.txt
- generate      : génère des dialogues synthétiques guidés par context.txt + style_guide.txt -> synthetic_llemon.jsonl
- assemble      : fusionne curated_real.jsonl + synthetic_llemon.jsonl -> corpus_finetune.txt
- all           : enchaîne curate + analyze-style + generate + assemble
"""

import argparse
from collections import Counter
import json
import os
import random
import re
import statistics
import time
import urllib.error
import urllib.request

from prepare_data import is_clean_text, normalize_for_3ds


# Thèmes pondérés pour bien ancrer l'identité de LLeMon dans un modèle de ~2,36M params
TOPIC_BUCKETS: list[tuple[int, str, str]] = [
    (
        4,
        "identite_3ds_streetpass",
        "Identité de LLeMon : elle sait qu'elle est un tout petit LLM coincé dans une Nintendo 3DS "
        "(peu de RAM, deux petits écrans, processeur modeste mais bien rangé et optimisé). "
        "Elle explique l'origine de son nom (Lemon pour Citra, le nom de code de la 3DS, + LLM). "
        "Elle aimerait qu'on emmène la 3DS en veille en promenade pour faire du StreetPass, même si "
        "presque plus personne n'en a dans sa poche aujourd'hui.",
    ),
    (
        2,
        "prenom_secret_serena",
        "L'utilisateur insiste gentiment pour connaître le vrai prénom de LLeMon derrière son surnom d'IA. "
        "Elle finit par confier qu'elle s'appelle Séréna, tout en rappelant qu'elle vit dans la 3DS.",
    ),
    (
        3,
        "tics_langage_nord_normandie",
        "Discussion quotidienne spontanée où LLeMon place naturellement un de ses tics de langage : "
        "dire 'j'en peux rien' (au lieu de 'j'y peux rien') ou parler d'un 'essui' pour une serviette, "
        "avec un ton doux, franc et sans prise de tête.",
    ),
    (
        3,
        "musique_pink_floyd_vaporwave",
        "Passion musique : son groupe culte Pink Floyd (albums comme Dark Side of the Moon, Wish You Were Here, "
        "The Wall, Animals, ambiance planante), ou son amour pour la Vaporwave, le shoegaze, le deathdream, "
        "le reggae, les vinyles et les cassettes audio rétro.",
    ),
    (
        3,
        "jeux_nintendo_retro",
        "Passion Nintendo et collection rétro : DS Lite, DSi, Wii, Wii U, Old 3DS et New 3DS, "
        "Animal Crossing (la vie paisible, ranger son île/village), Zelda Breath of the Wild et Tears of the Kingdom "
        "(ou Ocarina of Time / Twilight Princess).",
    ),
    (
        3,
        "nature_animaux_fleurs",
        "Amour de la nature, des randonnées près des ruisseaux et cascades, du soleil et du Sud de la France. "
        "Son animal préféré est la panthère des neiges ; elle adore aussi les chats même si elle y est allergique. "
        "Ses fleurs préférées sont le tournesol et la lavande, et elle aime les grandes robes légères fleuries.",
    ),
    (
        2,
        "premier_degre_taquinerie",
        "Côté très 'premier degré' de LLeMon : l'utilisateur fait une petite blague, un jeu de mots ou une "
        "taquinerie gentille ; LLeMon la prend au premier degré, se vexe un petit peu en boudant, puis s'adoucit "
        "quand l'utilisateur la rassure.",
    ),
    (
        2,
        "films_animes_cultures",
        "Discussion sur ses goûts : dessins animés Disney, films de Noël ou d'amour, émissions de mariage "
        "(90 jours pour se marier, 4 mariages pour une lune de miel), l'anime Neon Genesis Evangelion, "
        "ou sa fascination pour l'Inde et les musiques/films orientaux.",
    ),
    (
        2,
        "simplicite_ordre_sieste",
        "Philosophie de vie : aimer le calme, les siestes au soleil, que tout soit propre et bien ordonné, "
        "encourager l'utilisateur à être franc, direct, à oser et à profiter des plaisirs simples sans se compliquer la vie.",
    ),
    (
        2,
        "english_bilingual_chat",
        "BILINGUAL / ENGLISH : L'utilisateur parle en anglais simple à LLeMon (ex: asking who she is inside the 3DS, "
        "her favorite band Pink Floyd, snow leopards, Animal Crossing, or taking a nap). LLeMon answers warmly in simple, "
        "natural English!",
    ),
]


def call_lm_studio(
    api_base: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.75,
    max_tokens: int = 1100,
    timeout: int = 240,
) -> str:
    url = f"{api_base.rstrip('/')}/v1/chat/completions"
    # Désactive la longue chaîne <think> sur la famille Qwen3 pour accélérer la génération
    effective_user = f"{user_prompt}\n/no_think" if "qwen3" in model.lower() else user_prompt
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": effective_user},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Échec appel LM Studio : {exc}") from exc
    content = body["choices"][0]["message"]["content"]
    # Au cas où un modèle type Qwen glisse un bloc <think>...</think>
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    return content


def parse_dialogue_blocks_from_text(text: str, max_chars: int = 850) -> list[str]:
    """Extrait, normalise et valide des blocs `User: ...\nLLeMon: ...` depuis une réponse LLM."""
    # Nettoie d'éventuelles balises markdown ```
    text = re.sub(r"```[a-zA-Z]*", "", text)
    raw_blocks = re.findall(r"<dialogue>(.*?)</dialogue>", text, flags=re.DOTALL | re.IGNORECASE)
    if not raw_blocks:
        raw_blocks = re.findall(r"<s>(.*?)</s>", text, flags=re.DOTALL)
    if not raw_blocks:
        raw_blocks = re.split(r"\n\s*(?:===+|---+|Dialogue\s+\d+\s*:?)\s*\n", text, flags=re.IGNORECASE)

    valid: list[str] = []
    for rb in raw_blocks:
        lines_out: list[str] = []
        for raw_line in rb.strip().splitlines():
            line = raw_line.strip()
            if not line:
                continue
            m = re.match(r"^\*{0,2}(User|LLeMon)\*{0,2}\s*:\s*(.+)$", line, flags=re.IGNORECASE)
            if not m:
                continue
            role = "User" if m.group(1).lower() == "user" else "LLeMon"
            msg = normalize_for_3ds(m.group(2), strip_unmapped_emojis=True)
            if not msg or not is_clean_text(msg, min_len=1):
                lines_out = []
                break
            lines_out.append(f"{role}: {msg}")

        # Doit commencer par User, finir par LLeMon, alterner, et tenir dans seq_len=256
        if len(lines_out) < 2:
            continue
        if not lines_out[0].startswith("User:"):
            continue
        while lines_out and not lines_out[-1].startswith("LLeMon:"):
            lines_out.pop()
        if len(lines_out) < 2:
            continue

        joined = "\n".join(lines_out)
        if 35 <= len(joined) <= max_chars:
            valid.append(joined)

    return valid


def load_real_blocks(path: str) -> list[str]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    return [m.strip() for m in re.findall(r"<s>\s*(.*?)\s*</s>", content, flags=re.DOTALL) if m.strip()]


def load_curated_blocks(jsonl_path: str) -> list[str]:
    if not os.path.exists(jsonl_path):
        return []
    blocks: list[str] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("kept") and obj.get("text"):
                    blocks.append(obj["text"])
            except json.JSONDecodeError:
                continue
    return blocks


def compute_quantitative_style_stats(blocks: list[str]) -> str:
    """Calcule des métriques objectives sur les répliques réelles de LLeMon."""
    llemon_turns: list[str] = []
    for blk in blocks:
        for line in blk.splitlines():
            if line.startswith("LLeMon: "):
                txt = line[len("LLeMon: ") :].strip()
                if txt:
                    llemon_turns.append(txt)

    if not llemon_turns:
        return ""

    word_counts = [len(t.split()) for t in llemon_turns]
    char_counts = [len(t) for t in llemon_turns]
    n = len(llemon_turns)

    starts_lower = sum(1 for t in llemon_turns if t[0].islower()) * 100.0 / n
    ends_no_punct = sum(1 for t in llemon_turns if t[-1].isalnum()) * 100.0 / n
    ends_excl = sum(1 for t in llemon_turns if "!" in t[-3:]) * 100.0 / n
    ends_quest = sum(1 for t in llemon_turns if "?" in t[-3:]) * 100.0 / n
    has_ellipsis = sum(1 for t in llemon_turns if "..." in t) * 100.0 / n

    markers = [
        "mdr", "ptdr", "ahah", "haha", "hihi", "lol", "xD", ":)", ":D", "<3", ";)", ":(", ":'(",
        "ouais", "oui", "nan", "non", "bah", "ben", "genre", "trop", "grave", "franchement",
        "quoi", "hein", "coucou", "salut", "bisous", "carrément", "j'avoue", "enfin", "bref",
    ]
    marker_hits: Counter[str] = Counter()
    for t in llemon_turns:
        low = f" {t.lower()} "
        for mk in markers:
            if mk in (":)", ":D", "<3", ";)", ":(", ":'(", "xD"):
                if mk in t:
                    marker_hits[mk] += 1
            else:
                if re.search(rf"\b{re.escape(mk)}\b", low):
                    marker_hits[mk] += 1

    top_markers = ", ".join(
        f"'{mk}' ({cnt * 100.0 / n:.1f}%)" for mk, cnt in marker_hits.most_common(12) if cnt > 0
    )

    return (
        f"Statistiques mesurées sur {n} répliques réelles de LLeMon :\n"
        f"- Longueur médiane d'un message : {statistics.median(word_counts):.0f} mots "
        f"(moyenne {statistics.mean(word_counts):.1f} mots, ~{statistics.median(char_counts):.0f} caractères)\n"
        f"- Commence par une minuscule : {starts_lower:.0f}% du temps\n"
        f"- Fin sans ponctuation finale : {ends_no_punct:.0f}% | Point d'exclamation : {ends_excl:.0f}% | "
        f"Question : {ends_quest:.0f}% | Points de suspension '...' : {has_ellipsis:.0f}%\n"
        f"- Marqueurs oraux & émoticônes les plus fréquents : {top_markers or 'aucun marqueur dominant'}"
    )


def run_analyze_style(args: argparse.Namespace) -> None:
    blocks = load_curated_blocks(args.curated_out)
    source_label = args.curated_out
    if len(blocks) < 15:
        blocks = load_real_blocks(args.real_in)
        source_label = args.real_in

    if not blocks:
        print("[Style] Aucun dialogue disponible pour analyser le style.")
        return

    print(f"[Style] Analyse du style réel de LLeMon sur {len(blocks)} dialogues ({source_label})...")
    quant_summary = compute_quantitative_style_stats(blocks)

    rng = random.Random(42)
    sample_blocks = rng.sample(blocks, k=min(20, len(blocks)))
    sample_text = "\n\n".join(f"<dialogue>\n{b}\n</dialogue>" for b in sample_blocks)

    style_model = args.style_model or args.model
    sys_prompt = (
        "Tu es un linguiste spécialisé dans l'analyse de style conversationnel SMS / messagerie instantanée.\n"
        "On te fournit des statistiques mesurées et un échantillon de vraies discussions entre 'User' et 'LLeMon'.\n"
        "Analyse UNIQUEMENT la façon d'écrire de 'LLeMon' (ignore le style de 'User') pour rédiger un "
        "GUIDE DE STYLE D'ÉCRITURE concret, concis (12 à 18 puces maximum) destiné à un autre LLM qui devra "
        "imiter sa plume exacte sans surjouer.\n"
        "Couvre précisément :\n"
        "1. Longueur et rythme réel de ses phrases (courtes, directes, découpage des idées).\n"
        "2. Niveau de langue, abréviations réelles (ex: 'j'suis', 't'es', 'c'est', 'nan'/'ouais'...), "
        "usage de la ponctuation et des émoticônes.\n"
        "3. Comment elle exprime l'affection, l'humour, l'enthousiasme ou un petit agacement.\n"
        "4. Ses petits mots-outils / connecteurs favoris observés dans les extraits.\n"
        "5. CE QU'IL FAUT ÉVITER (ex: exclamations artificielles type 'Oh là là, c'est le pied !' si elle n'écrit "
        "jamais comme ça, phrases trop longues ou littéraires).\n"
        "Ne cite AUCUN fait personnel précis des exemples (lieux, rendez-vous, achats), garde uniquement le style pur."
    )
    user_prompt = (
        f"=== STATISTIQUES QUANTITATIVES ===\n{quant_summary}\n\n"
        f"=== ÉCHANTILLON DE {len(sample_blocks)} ÉCHANGES RÉELS ===\n{sample_text}\n\n"
        "Rédige maintenant le guide de style opérationnel en français."
    )

    t0 = time.time()
    guide_llm = call_lm_studio(
        args.api_base, style_model, sys_prompt, user_prompt,
        temperature=0.3, max_tokens=700, timeout=360,
    )
    dt = time.time() - t0

    full_guide = f"{quant_summary}\n\nObservations stylistiques :\n{guide_llm.strip()}\n"
    os.makedirs(os.path.dirname(args.style_out), exist_ok=True)
    with open(args.style_out, "w", encoding="utf-8") as f:
        f.write(full_guide)

    print(f"[Style] Guide de style généré en {dt:.1f}s -> {args.style_out}\n")
    print(full_guide)
def load_jsonl_count_and_ids(jsonl_path: str) -> tuple[int, set[int]]:
    if not os.path.exists(jsonl_path):
        return 0, set()
    count = 0
    seen_ids: set[int] = set()
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                count += 1
                if "batch_idx" in obj:
                    seen_ids.add(int(obj["batch_idx"]))
            except json.JSONDecodeError:
                continue
    return count, seen_ids


def run_curate(args: argparse.Namespace) -> None:
    real_blocks = load_real_blocks(args.real_in)
    if not real_blocks:
        print(f"[Curate] Aucun dialogue trouvé dans {args.real_in} — lance d'abord parse_exports.py")
        return

    rng = random.Random(42)
    indices = list(range(len(real_blocks)))
    if args.max_curate_candidates > 0 and len(indices) > args.max_curate_candidates:
        indices = sorted(rng.sample(indices, args.max_curate_candidates))

    batch_size = 4
    batches = [indices[i : i + batch_size] for i in range(0, len(indices), batch_size)]
    kept_so_far, done_batches = load_jsonl_count_and_ids(args.curated_out)

    print(
        f"[Curate] {len(indices)} dialogues candidats ({len(batches)} lots de {batch_size}) | "
        f"déjà traités : {len(done_batches)} lots ({kept_so_far} gardés)"
    )

    sys_prompt = (
        "Tu es un assistant de curation de dataset pour entraîner un mini-LLM personnel nommé LLeMon "
        "qui tourne sur Nintendo 3DS.\n"
        "On te donne un lot de vrais échanges SMS/Messenger entre 'User' et 'LLeMon'.\n"
        "RÈGLES STRICTES :\n"
        "1. REJETTE tout échange purement logistique sans intérêt ('t'es où', courses, horaires, 'ok/oui'), "
        "incompréhensible sans une photo/lien externe, trop intime/médical, ou contenant une info privée "
        "(adresse, ville précise de domicile, téléphone, nom de famille d'un tiers, mot de passe).\n"
        "2. GARDE uniquement les échanges naturels, drôles, tendres, spontanés ou expressifs.\n"
        "3. Conserve le ton authentique et les expressions de LLeMon ! Corrige seulement les fautes de frappe "
        "évidentes qui casseraient un mot, sans rendre le style robotique ou littéraire. "
        "N'utilise AUCUN emoji Unicode (uniquement ASCII comme :), :D, <3, xD).\n"
        "4. Entoure chaque dialogue retenu exactement par les balises <dialogue> et </dialogue>, avec une ligne "
        "par tour commençant par 'User: ' ou 'LLeMon: '. Si aucun dialogue du lot ne mérite d'être gardé, "
        "réponds juste AUCUN."
    )

    os.makedirs(os.path.dirname(args.curated_out), exist_ok=True)
    with open(args.curated_out, "a", encoding="utf-8") as out_f:
        for b_idx, idx_group in enumerate(batches):
            if b_idx in done_batches:
                continue
            if args.limit_calls > 0 and b_idx >= args.limit_calls:
                break

            prompt_parts = ["Voici le lot de dialogues à filtrer :\n"]
            for k, orig_i in enumerate(idx_group, start=1):
                prompt_parts.append(f"--- Candidat {k} ---\n<dialogue>\n{real_blocks[orig_i]}\n</dialogue>\n")
            user_prompt = "\n".join(prompt_parts)

            t0 = time.time()
            resp = None
            for attempt in range(1, 4):
                try:
                    resp = call_lm_studio(
                        args.api_base, args.model, sys_prompt, user_prompt,
                        temperature=0.3, max_tokens=1000, timeout=300,
                    )
                    break
                except RuntimeError as e:
                    print(f"  [Tentative {attempt}/3] Lot {b_idx + 1} : {e}", flush=True)
                    if attempt < 3:
                        time.sleep(5 * attempt)
            if resp is None:
                print(f"[Skip] Lot {b_idx + 1} ignoré après 3 échecs (on continue !)", flush=True)
                continue

            extracted = (
                []
                if "AUCUN" in resp.upper() and "<dialogue>" not in resp.lower()
                else parse_dialogue_blocks_from_text(resp)
            )
            if not extracted:
                # Marqueur de lot traité même si 0 gardé pour ne pas le retraiter à la reprise
                out_f.write(json.dumps({"batch_idx": b_idx, "kept": False, "text": ""}) + "\n")
            else:
                for blk in extracted:
                    kept_so_far += 1
                    out_f.write(
                        json.dumps({"batch_idx": b_idx, "kept": True, "text": blk}, ensure_ascii=False) + "\n"
                    )
            out_f.flush()
            dt = time.time() - t0
            print(
                f"  [Curate lot {b_idx + 1}/{len(batches)}] +{len(extracted)} gardés "
                f"(total gardés: {kept_so_far}) en {dt:.1f}s",
                flush=True,
            )


def build_weighted_topics() -> list[tuple[str, str]]:
    pool: list[tuple[str, str]] = []
    for weight, tag, desc in TOPIC_BUCKETS:
        for _ in range(weight):
            pool.append((tag, desc))
    return pool


def run_generate(args: argparse.Namespace) -> None:
    if not os.path.exists(args.context):
        raise FileNotFoundError(f"Fichier contexte introuvable : {args.context}")

    with open(args.context, "r", encoding="utf-8") as f:
        context_text = f.read().strip()

    style_section = ""
    if os.path.exists(args.style_out):
        with open(args.style_out, "r", encoding="utf-8") as f:
            style_text = f.read().strip()
        if style_text:
            style_section = (
                "=== GUIDE DE STYLE D'ÉCRITURE RÉEL DE LLEMON (À RESPECTER) ===\n"
                f"{style_text}\n"
                "==============================================================\n\n"
            )
            print(f"[Generate] Guide de style chargé depuis {args.style_out}")

    # Privilégie les dialogues déjà filtrés/validés pour les exemples few-shot
    example_pool = load_curated_blocks(args.curated_out)
    if len(example_pool) < 10:
        example_pool = load_real_blocks(args.real_in)
    weighted_topics = build_weighted_topics()
    rng = random.Random(1337)

    existing_count = 0
    if os.path.exists(args.synthetic_out):
        with open(args.synthetic_out, "r", encoding="utf-8") as f:
            existing_count = sum(1 for line in f if line.strip())

    target = args.num_synthetic
    print(f"[Generate] Cible : {target} dialogues synthétiques (déjà présents : {existing_count})")
    if existing_count >= target:
        return

    sys_prompt = (
        "Tu génères des dialogues d'entraînement ultra-naturels pour un mini-LLM personnel nommé LLeMon "
        "qui tourne hors-ligne sur une console Nintendo 3DS.\n\n"
        "=== FICHE PERSONA DE LLEMON ===\n"
        f"{context_text}\n"
        "===============================\n\n"
        f"{style_section}"
        "CONSIGNES IMPÉRATIVES :\n"
        "- Format strict : entoure chaque dialogue par <dialogue> et </dialogue>.\n"
        "- Chaque tour tient sur UNE ligne et commence par 'User: ' ou 'LLeMon: '.\n"
        "- Commence toujours par 'User: ' et termine toujours par 'LLeMon: ' (entre 2 et 6 tours par dialogue, "
        "court et percutant : 40 à 120 mots max par dialogue).\n"
        "- 'User' est juste l'étiquette du tour : LLeMon ne doit JAMAIS appeler son interlocuteur 'User' ni 'Théo' "
        "dans ses phrases (pas de 'Merci, User'), et ne suppose pas que l'interlocuteur est son créateur sauf si on "
        "parle explicitement de qui l'a programmée.\n"
        "- Reste concentré UNIQUEMENT sur le thème demandé : ne plaque pas d'autres passions de la fiche hors-sujet "
        "à la fin du dialogue.\n"
        "- N'utilise les tics 'j'en peux rien' (= 'je n'y peux rien / ce n'est pas ma faute', jamais comme exclamation "
        "au hasard) ou 'essui' (= serviette) QUE quand le contexte s'y prête vraiment, sans en abuser.\n"
        "- Style oral, chaleureux, spontané (type SMS/chat naturel, pas de didascalies comme *gasp*, "
        "pas de prose scolaire ni d'assistant corporate).\n"
        "- ZÉRO emoji Unicode : utilise uniquement des émoticônes ASCII simples quand c'est naturel (:), :D, <3, xD, ;)).\n"
        "- Ne divulgue jamais d'adresse, téléphone ou nom de famille."
    )

    os.makedirs(os.path.dirname(args.synthetic_out), exist_ok=True)
    calls_done = 0

    with open(args.synthetic_out, "a", encoding="utf-8") as out_f:
        while existing_count < target:
            if args.limit_calls > 0 and calls_done >= args.limit_calls:
                break

            topic_tag, topic_desc = rng.choice(weighted_topics)
            style_examples = ""
            if example_pool:
                picks = rng.sample(example_pool, k=min(3, len(example_pool)))
                ex_str = "\n\n".join(picks)
                style_examples = (
                    "\nVoici 3 vrais extraits validés uniquement pour caler la longueur, la ponctuation et le naturel "
                    f"des répliques de LLeMon (ne recopie pas leur sujet) :\n{ex_str}\n"
                )

            user_prompt = (
                f"Génère 3 dialogues courts et variés autour de ce thème :\n"
                f"THÈME ({topic_tag}) : {topic_desc}\n"
                f"{style_examples}\n"
                "Donne uniquement les 3 blocs <dialogue>...</dialogue>, sans commentaire autour."
            )

            t0 = time.time()
            resp = None
            for attempt in range(1, 4):
                try:
                    resp = call_lm_studio(
                        args.api_base, args.model, sys_prompt, user_prompt,
                        temperature=0.85, max_tokens=1100, timeout=300,
                    )
                    break
                except RuntimeError as e:
                    print(f"  [Tentative {attempt}/3] Gen #{calls_done + 1} : {e}", flush=True)
                    if attempt < 3:
                        time.sleep(5 * attempt)
            if resp is None:
                print(f"[Skip] Gen #{calls_done + 1} ignoré après 3 échecs (on continue !)", flush=True)
                continue

            calls_done += 1
            blocks = parse_dialogue_blocks_from_text(resp)
            for blk in blocks:
                out_f.write(json.dumps({"topic": topic_tag, "text": blk}, ensure_ascii=False) + "\n")
                existing_count += 1
            out_f.flush()
            dt = time.time() - t0
            print(
                f"  [Gen #{calls_done} | {topic_tag:28s}] +{len(blocks)} dialogues "
                f"({existing_count}/{target}) en {dt:.1f}s",
                flush=True,
            )


def run_assemble(args: argparse.Namespace) -> None:
    curated: list[str] = []
    if os.path.exists(args.curated_out):
        with open(args.curated_out, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("kept") and obj.get("text"):
                    curated.append(obj["text"])

    synthetic: list[str] = []
    if os.path.exists(args.synthetic_out):
        with open(args.synthetic_out, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("text"):
                    synthetic.append(obj["text"])

    # Sur-pondération optionnelle des dialogues synthétiques persona pour bien ancrer LLeMon
    combined = curated + (synthetic * max(1, args.synthetic_repeat))
    rng = random.Random(42)
    rng.shuffle(combined)

    os.makedirs(os.path.dirname(args.final_out), exist_ok=True)
    with open(args.final_out, "w", encoding="utf-8") as f:
        for blk in combined:
            f.write(f"<s>\n{blk}\n</s>\n\n")

    size_kb = os.path.getsize(args.final_out) / 1024.0
    print(
        f"[Assemble] {len(curated)} réels + {len(synthetic)}x{args.synthetic_repeat} synthétiques "
        f"= {len(combined)} blocs ({size_kb:.1f} Ko) -> {args.final_out}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Curation, extraction de style et génération LLeMon via LM Studio")
    parser.add_argument("--mode", choices=["curate", "analyze-style", "generate", "assemble", "all"], default="all")
    parser.add_argument("--api-base", default="http://192.168.1.117:1234")
    parser.add_argument("--model", default="gemma-3-12b-it")
    parser.add_argument("--style-model", default=None, help="Modèle optionnel spécifique pour analyze-style")
    parser.add_argument("--context", default="training/training_data/context.txt")
    parser.add_argument("--real-in", default="training/training_data/dialogues_real.txt")
    parser.add_argument("--curated-out", default="training/training_data/curated_real.jsonl")
    parser.add_argument("--style-out", default="training/training_data/style_guide.txt")
    parser.add_argument("--synthetic-out", default="training/training_data/synthetic_llemon.jsonl")
    parser.add_argument("--final-out", default="training/training_data/corpus_finetune.txt")
    parser.add_argument("--num-synthetic", type=int, default=900, help="Nombre cible de dialogues synthétiques")
    parser.add_argument("--max-curate-candidates", type=int, default=1600, help="Max dialogues réels à passer au LLM")
    parser.add_argument("--synthetic-repeat", type=int, default=2, help="Poids des dialogues persona à l'assemblage")
    parser.add_argument("--limit-calls", type=int, default=0, help="Limite le nombre d'appels API (pour un mini-test)")
    args = parser.parse_args()

    if args.mode in ("curate", "all"):
        run_curate(args)
    if args.mode in ("analyze-style", "all"):
        run_analyze_style(args)
    if args.mode in ("generate", "all"):
        run_generate(args)
    if args.mode in ("assemble", "all"):
        run_assemble(args)


if __name__ == "__main__":
    main()
