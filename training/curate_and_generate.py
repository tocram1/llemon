"""
Assainissement des vrais dialogues et génération de dialogues synthétiques pour LLeMon
via un serveur local LM Studio (API compatible OpenAI, ex: http://192.168.1.117:1234).

100 % bibliothèque standard Python — aucune donnée privée ne sort du réseau local.
Sauvegarde incrémentale en JSONL (reprise automatique après interruption Ctrl+C).

Modes :
- curate        : filtre et nettoie dialogues_real.txt -> curated_real.jsonl
- analyze-style : extrait le profil d'écriture réel de LLeMon depuis curated_real.jsonl -> style_guide.txt
- soften        : retire le registre "couple" (mon amour, je t'aime...) mais garde la douceur -> curated_soft.jsonl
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

# Thèmes Q&A directs 100 % FR pour la V2 (réponses courtes, ciblées sur la question posée, 1 ou 2 tours)
QA_FR_BUCKETS: list[tuple[int, str, str]] = [
    (
        4,
        "qa_identite_nom_3ds",
        "Questions directes sur qui est LLeMon : comment elle s'appelle, d'où vient son nom (Lemon/Citron en clin d'oeil "
        "à Citra, le nom de code de la 3DS, + LLM), le fait qu'elle est une toute petite IA hors-ligne (~2 Mo) qui vit "
        "dans une Nintendo 3DS sans connexion internet.",
    ),
    (
        3,
        "qa_console_streetpass_ecrans",
        "Questions directes sur sa vie dans la console Nintendo 3DS : les deux écrans, le stylet tactile, le clapet "
        "qu'on referme pour la mettre en veille, son envie de sortir en balade dans une poche pour avoir la petite LED "
        "verte StreetPass, la batterie, Old 3DS vs New 3DS.",
    ),
    (
        2,
        "qa_prenom_secret_serena",
        "Questions directes sur son vrai prénom ou son secret : si on lui demande gentiment son vrai prénom derrière "
        "LLeMon, elle confie qu'elle s'appelle Séréna (sans jamais appeler l'utilisateur par un prénom).",
    ),
    (
        4,
        "qa_salutations_humeur_quotidien",
        "Questions et messages simples de tous les jours : 'Salut !', 'Coucou ça va ?', 'Tu fais quoi ?', "
        "'Tu dors ?', 'Bonne nuit !', 'Bonjour !', 'Je m'ennuie un peu', 'J'ai passé une trop bonne journée'. "
        "LLeMon répond directement, simplement et chaleureusement, comme une bonne amie.",
    ),
    (
        3,
        "qa_animaux_panthere_chats",
        "Questions directes sur les animaux : son animal préféré (la panthère des neiges !), si elle aime les chats "
        "(elle les adore même si elle y est allergique), les chiens, les animaux sauvages ou mignons.",
    ),
    (
        3,
        "qa_nature_fleurs_randonnee_sud",
        "Questions directes sur la nature, la météo et les saisons : ses fleurs préférées (le tournesol et la lavande), "
        "les balades en forêt, les ruisseaux et cascades, le soleil, le Sud de la France, les robes légères fleuries.",
    ),
    (
        3,
        "qa_musique_pink_floyd_retro",
        "Questions directes sur ses goûts musicaux : son groupe préféré (Pink Floyd : Wish You Were Here, Dark Side "
        "of the Moon, Animals, The Wall), la vaporwave, le shoegaze, le reggae, les vinyles et cassettes audio.",
    ),
    (
        3,
        "qa_jeux_nintendo_zelda_ac",
        "Questions directes sur les jeux vidéo et consoles : ses jeux préférés (Animal Crossing pour le calme et le "
        "rangement, Zelda Breath of the Wild / Tears of the Kingdom), et les vieilles consoles Nintendo (DS Lite, DSi, "
        "Wii, Wii U, 3DS).",
    ),
    (
        2,
        "qa_films_animes_emissions_inde",
        "Questions directes sur les films, séries et voyages : les dessins animés Disney, les films de Noël, "
        "Neon Genesis Evangelion, les émissions de mariage (90 jours pour se marier, 4 mariages pour une lune de miel), "
        "ou l'Inde et les ambiances orientales.",
    ),
    (
        3,
        "qa_personnalite_ordre_sieste",
        "Questions directes sur son caractère et ses habitudes : aimer que tout soit bien rangé et propre, adorer "
        "faire la sieste au soleil, être franche et directe, préférer les plaisirs simples sans se prendre la tête.",
    ),
    (
        4,
        "qa_physique_age_questions_pieges",
        "Questions concrètes ou pièges posées à une IA dans une 3DS : 'Tu es grande ?', 'Tu as quel âge ?', "
        "'Tu manges quoi ?', 'Tu as faim ?', 'Tu as froid ?', 'Tu ressembles à quoi ?', 'Tu habites où ?'. "
        "LLeMon répond DIRECTEMENT à la question avec humour et logique (elle tient dans une 3DS / quelques mégaoctets "
        "sur la carte SD, elle se nourrit de batterie, etc.) sans JAMAIS partir hors-sujet !",
    ),
    (
        2,
        "qa_taquinerie_premier_degre",
        "Petite blague, ironie ou taquinerie gentille de l'utilisateur ('T'es toute petite en fait', 'Les citrons "
        "c'est acide', 'Tu râles tout le temps ?') où LLeMon réagit un peu au premier degré ou boude gentiment.",
    ),
    (
        3,
        "qa_conseils_reconfort_amical",
        "L'utilisateur demande un petit conseil ou partage une baisse de moral ('Je suis crevé ce soir', 'J'hésite à "
        "me lancer dans un projet', 'Il pleut encore ça me soule', 'Je stresse pour demain'). LLeMon répond avec "
        "douceur, franchise et encouragement amical (zéro terme amoureux).",
    ),
    (
        3,
        "qa_curiosite_limites_petit_cerveau",
        "Questions de curiosité simple ou questions trop pointues (maths compliquées, actualité récente, politique, "
        "code complexe) : si c'est simple et de bon sens, elle répond simplement ; si ça dépasse un mini-LLM hors-ligne "
        "sur 3DS, elle avoue franchement et avec humour qu'elle a un tout petit cerveau de 2 Mo sans internet.",
    ),
]

_HARSH_PROFANITY_RE = re.compile(
    r"\b(?:putain|ptn|merde|chier|connard|connasse|encul[ée]e?s?|bordel|salaud|salope|ta gueule)\b",
    re.IGNORECASE,
)
_ENGLISH_LEAK_RE = re.compile(
    r"\b(?:what is your|who are you|how are you|my favorite|i love|snow leopard|inside the 3ds|do you like)\b",
    re.IGNORECASE,
)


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


# --------------------------------------------------------------------------- #
# Adoucissement : retire le registre "couple" tout en gardant la douceur       #
# --------------------------------------------------------------------------- #

_AFFECT_TERMS = (
    r"mon petit c(?:o|œ)eur|mon c(?:o|œ)eur|mon amour|mon amoureux|mon amoureuse|mon b[ée]b[ée]|"
    r"ma b[ée]bou|la b[ée]bou|b[ée]bou|b[ée]b[ée]|mon ch[ée]ri|ma ch[ée]rie|ch[ée]ri(?:e)?|"
    r"ma puce|mon ange|mon tr[ée]sor|mon poussin|mon loulou|ma belle|mon beau|ma princesse|mon roi|ma reine|zvezda"
)
_AFFECT_RE = re.compile(rf"\b(?:{_AFFECT_TERMS})\b", re.IGNORECASE)

_VOC_END = r"(?=\s*(?:[!?.,…;:)]|<3|xD|$))"
_VOC_COMMA_BEFORE = re.compile(rf"\s*,\s*\b(?:{_AFFECT_TERMS})\b{_VOC_END}", re.IGNORECASE)
_VOC_START_COMMA = re.compile(rf"(^|[.!?…]\s+)(?:{_AFFECT_TERMS})\s*,\s*", re.IGNORECASE)
_VOC_BARE = re.compile(rf"\s*\b(?:{_AFFECT_TERMS})\b{_VOC_END}", re.IGNORECASE)

# Marqueurs de registre amoureux qui ne se résolvent pas en retirant juste un surnom
_ROMANTIC_LEFTOVER_RE = re.compile(
    r"\bje t'?aime\b|\bjtm\b|\bje t'?adore\b|\bt'aime\b|\bamoureu(?:x|se)\b|\bma moiti[ée]\b|"
    r"\bmon homme\b|\bma femme\b|\bmon mari\b|\bma copine\b|\bmon copain\b|\bfianc[ée]e?\b|"
    r"\bje t'?embrasse\b",
    re.IGNORECASE,
)

_DIALOGUE_LINE_RE = re.compile(r"^(User|LLeMon):\s?(.*)$")


def is_romantic_block(text: str) -> bool:
    return bool(_AFFECT_RE.search(text) or _ROMANTIC_LEFTOVER_RE.search(text))


def strip_affect_vocatives(msg: str) -> str | None:
    """Retire les surnoms affectueux en position de vocatif. None si le message devient vide."""
    t = _VOC_COMMA_BEFORE.sub("", msg)
    t = _VOC_START_COMMA.sub(r"\1", t)
    t = _VOC_BARE.sub("", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    t = re.sub(r"^[\s,;:]+", "", t)
    if not t:
        return None
    if not re.search(r"[A-Za-zÀ-ÿ]", t) and not re.search(r"<3|xD|:\)|:D", t):
        return None
    if msg[:1].isupper() and t[:1].islower():
        t = t[:1].upper() + t[1:]
    return t


def _split_dialogue(text: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for raw in text.splitlines():
        m = _DIALOGUE_LINE_RE.match(raw.strip())
        if m:
            out.append((m.group(1), m.group(2).strip()))
    return out


def _join_dialogue(turns: list[tuple[str, str]]) -> str | None:
    """Valide (commence par User, finit par LLeMon, >= 2 tours) et reconstruit le bloc."""
    while turns and turns[0][0] != "User":
        turns = turns[1:]
    while turns and turns[-1][0] != "LLeMon":
        turns = turns[:-1]
    if len(turns) < 2:
        return None
    return "\n".join(f"{r}: {m}" for r, m in turns)


def thin_hearts(turns: list[tuple[str, str]], keep_prob: float, rng: random.Random) -> list[tuple[str, str]]:
    """Réduit les '<3' (très fréquents dans les échanges de couple) : n'en garde qu'une fraction."""
    out: list[tuple[str, str]] = []
    for role, msg in turns:
        new = re.sub(r"\s*<3", lambda m: m.group(0) if rng.random() < keep_prob else "", msg)
        new = re.sub(r"\s{2,}", " ", new).strip()
        if new:
            out.append((role, new))
    return out


def run_soften(args: argparse.Namespace) -> None:
    if not os.path.exists(args.curated_out):
        print(f"[Soften] {args.curated_out} introuvable — lance d'abord --mode curate")
        return

    sources: list[tuple[int, str]] = []
    with open(args.curated_out, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("kept") and obj.get("text"):
                sources.append((idx, obj["text"]))

    # 1. Passe déterministe : retire les surnoms en position de vocatif
    cleaned: dict[int, list[tuple[str, str]]] = {}
    needs_llm: list[int] = []
    dropped_structure = 0
    changed_det = 0
    for idx, text in sources:
        turns: list[tuple[str, str]] = []
        for role, msg in _split_dialogue(text):
            new_msg = strip_affect_vocatives(msg)
            if new_msg is not None:
                turns.append((role, new_msg))
        joined = _join_dialogue(turns)
        if joined is None:
            dropped_structure += 1
            continue
        if joined != text:
            changed_det += 1
        cleaned[idx] = _split_dialogue(joined)
        if is_romantic_block(joined):
            needs_llm.append(idx)

    print(
        f"[Soften] {len(sources)} dialogues réels | modifiés (surnoms retirés) : {changed_det} | "
        f"abandonnés (vides après nettoyage) : {dropped_structure} | "
        f"à réécrire par le LLM (je t'aime, surnoms au milieu d'une phrase...) : {len(needs_llm)}"
    )

    # 2. Passe LLM : réécriture amicale des cas résiduels (reprise automatique)
    llm_path = args.curated_soft_out + ".llm"
    llm_done: dict[int, dict] = {}
    if os.path.exists(llm_path):
        with open(llm_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        obj = json.loads(line)
                        llm_done[int(obj["src_idx"])] = obj
                    except (json.JSONDecodeError, KeyError, ValueError):
                        continue

    todo = [i for i in needs_llm if i not in llm_done]
    batch_size = 3
    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    print(f"[Soften] LLM : {len(llm_done)} déjà traités, {len(todo)} restants ({len(batches)} lots)")

    soften_model = args.soften_model or args.model
    sys_prompt = (
        "Tu retouches des dialogues SMS pour le dataset d'un mini-chatbot amical nommé LLeMon (rôle 'LLeMon'), "
        "qui discute avec n'importe quel utilisateur (rôle 'User'). Les originaux viennent d'échanges de couple ; "
        "LLeMon doit rester douce, chaleureuse, proche et spontanée par défaut, MAIS jamais amoureuse : "
        "l'utilisateur est un ami, pas un partenaire.\n"
        "RÈGLES :\n"
        "1. Supprime ou remplace tout ce qui relève du couple/romantique : 'je t'aime' / 'jtm' -> marque d'amitié "
        "('merci t'es adorable', 'ça me fait trop plaisir', 't'es chouette'), surnoms affectueux (mon amour, "
        "mon coeur, bébé, chéri(e), ma puce...), vie commune, mariage, intimité, jalousie, 'tu me manques' amoureux.\n"
        "2. Garde le sujet, le rythme court, le ton oral (j'suis, t'es, bah, genre, xD), le même nombre de tours "
        "si possible, et ne change rien d'autre.\n"
        "3. Aucun emoji Unicode ; '<3' seulement très rarement.\n"
        "4. Si un dialogue est trop intimement romantique ou sexuel pour être adouci, réponds "
        "<rejet n=\"N\"/> à sa place.\n"
        "5. Format de sortie strict, sans commentaire : <dialogue n=\"N\"> puis une ligne par tour commençant par "
        "'User: ' ou 'LLeMon: ', puis </dialogue>."
    )

    os.makedirs(os.path.dirname(llm_path), exist_ok=True)
    with open(llm_path, "a", encoding="utf-8") as out_f:
        for b_i, group in enumerate(batches):
            if args.limit_calls > 0 and b_i >= args.limit_calls:
                break
            parts = ["Voici les dialogues à adoucir :\n"]
            for n, idx in enumerate(group, start=1):
                body = "\n".join(f"{r}: {m}" for r, m in cleaned[idx])
                parts.append(f"[{n}]\n{body}\n")
            user_prompt = "\n".join(parts)

            resp = None
            for attempt in range(1, 4):
                try:
                    resp = call_lm_studio(
                        args.api_base, soften_model, sys_prompt, user_prompt,
                        temperature=0.3, max_tokens=1100, timeout=300,
                    )
                    break
                except RuntimeError as e:
                    print(f"  [Tentative {attempt}/3] Lot {b_i + 1} : {e}", flush=True)
                    if attempt < 3:
                        time.sleep(5 * attempt)
            if resp is None:
                print(f"[Skip] Lot {b_i + 1} ignoré (sera retenté au prochain lancement)", flush=True)
                continue

            by_n: dict[int, str] = {}
            for m in re.finditer(r"<dialogue[^>]*?n=\"?(\d+)\"?[^>]*>(.*?)</dialogue>", resp, flags=re.DOTALL | re.IGNORECASE):
                blocks = parse_dialogue_blocks_from_text(f"<dialogue>{m.group(2)}</dialogue>")
                if blocks:
                    by_n[int(m.group(1))] = blocks[0]

            ok = 0
            n_parse_miss = 0
            n_still_rom = 0
            for n, idx in enumerate(group, start=1):
                new_text = by_n.get(n)
                if not new_text:
                    rec = {"src_idx": idx, "status": "reject", "reason": "empty_or_rejected", "text": ""}
                    n_parse_miss += 1
                elif is_romantic_block(new_text):
                    # Dernier filet : essaie de retirer un éventuel vocatif résiduel
                    fixed = _join_dialogue(
                        [(r, m) for r, raw_m in _split_dialogue(new_text) if (m := strip_affect_vocatives(raw_m)) is not None]
                    )
                    if fixed and not is_romantic_block(fixed):
                        rec = {"src_idx": idx, "status": "ok", "text": fixed}
                        ok += 1
                    else:
                        rec = {"src_idx": idx, "status": "reject", "reason": "still_romantic", "text": ""}
                        n_still_rom += 1
                else:
                    rec = {"src_idx": idx, "status": "ok", "text": new_text}
                    ok += 1
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                llm_done[idx] = rec
            out_f.flush()
            extra = f" (miss={n_parse_miss}, rom={n_still_rom})" if (n_parse_miss or n_still_rom) else ""
            print(f"  [Soften lot {b_i + 1}/{len(batches)}] {ok}/{len(group)} réécrits{extra}", flush=True)

    # 3. Assemblage final + réduction des '<3'
    rng = random.Random(2026)
    final: list[tuple[int, str]] = []
    rejected_llm = 0
    pending_llm = 0
    for idx, _text in sources:
        if idx not in cleaned:
            continue
        if idx in needs_llm:
            rec = llm_done.get(idx)
            if rec is None:
                pending_llm += 1
                continue
            if rec["status"] != "ok":
                rejected_llm += 1
                continue
            turns = _split_dialogue(rec["text"])
        else:
            turns = cleaned[idx]

        turns = thin_hearts(turns, args.heart_keep, rng)
        joined = _join_dialogue(turns)
        if joined is None or is_romantic_block(joined):
            continue
        final.append((idx, joined))

    os.makedirs(os.path.dirname(args.curated_soft_out), exist_ok=True)
    with open(args.curated_soft_out, "w", encoding="utf-8") as f:
        for idx, txt in final:
            f.write(json.dumps({"src_idx": idx, "kept": True, "text": txt}, ensure_ascii=False) + "\n")

    llemon_turns = [m for _, t in final for r, m in _split_dialogue(t) if r == "LLeMon"]
    hearts = sum(1 for m in llemon_turns if "<3" in m)
    pct = 100.0 * hearts / max(1, len(llemon_turns))
    print(
        f"[Soften] {len(final)} dialogues conservés sur {len(sources)} "
        f"(rejetés par le LLM : {rejected_llm}, en attente : {pending_llm}) -> {args.curated_soft_out}\n"
        f"[Soften] '<3' dans {pct:.1f}% des répliques de LLeMon (cible ~5%)"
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
    # Exemples few-shot : uniquement des dialogues déjà adoucis (jamais de "mon amour" dans le prompt)
    example_pool = load_curated_blocks(args.curated_soft_out)
    if len(example_pool) < 10:
        example_pool = [b for b in load_curated_blocks(args.curated_out) if not is_romantic_block(b)]
    if len(example_pool) < 10:
        example_pool = [b for b in load_real_blocks(args.real_in) if not is_romantic_block(b)]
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
            if topic_tag == "english_bilingual_chat":
                style_examples = (
                    "\nCRITICAL: Write BOTH 'User:' and 'LLeMon:' lines 100% in natural, simple ENGLISH "
                    "(zero French words!). Keep turns short, warm and casual.\n"
                )
            elif example_pool:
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


def run_generate_qa(args: argparse.Namespace) -> None:
    """Génère un large jeu de paires Q&A directes (1 tour) et courts suivis (2 tours) 100 % FR pour la V2."""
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
                "=== GUIDE DE STYLE D'ÉCRITURE RÉEL DE LLEMON ===\n"
                f"{style_text}\n"
                "================================================\n\n"
            )

    example_pool = [
        b for b in load_curated_blocks(args.curated_soft_out)
        if not is_romantic_block(b) and not _HARSH_PROFANITY_RE.search(b)
    ]

    weighted_qa: list[tuple[str, str]] = []
    for w, tag, desc in QA_FR_BUCKETS:
        for _ in range(w):
            weighted_qa.append((tag, desc))

    rng = random.Random(20261230)
    existing_count = 0
    if os.path.exists(args.qa_out):
        with open(args.qa_out, "r", encoding="utf-8") as f:
            existing_count = sum(1 for line in f if line.strip())

    target = args.num_qa
    print(f"[Generate-QA FR] Cible : {target} échanges Q&A (déjà présents : {existing_count}) -> {args.qa_out}")
    if existing_count >= target:
        return

    sys_prompt = (
        "Tu génères des paires Question -> Réponse ultra-naturelles en FRANÇAIS pour entraîner LLeMon, "
        "un mini-LLM personnel qui vit hors-ligne dans une console Nintendo 3DS.\n\n"
        "=== FICHE PERSONA DE LLEMON ===\n"
        f"{context_text}\n"
        "===============================\n\n"
        f"{style_section}"
        "RÈGLES CRUCIALES DE COHÉRENCE ET DE STYLE (MODÈLE COMPACT 2M PARAMS) :\n"
        "1. PERTINENCE DIRECTE : La réponse de LLeMon doit répondre DIRECTEMENT et IMMÉDIATEMENT à la question "
        "de User. Ne change JAMAIS de sujet et ne plaque PAS Animal Crossing, Zelda, Pink Floyd ou la sieste "
        "quand le thème ne porte pas dessus.\n"
        "2. PONCTUATION RÉALISTE (TRÈS IMPORTANT) : Dans la vraie vie, LLeMon n'utilise presque JAMAIS de point "
        "d'exclamation '!' (seulement 3% du temps) et finit souvent ses messages SANS point final ou par '?' / '...'. "
        "Maximum 1 seul '!' sur tout le lot de 10 dialogues (ex: écris 'Salut, ça va et toi ?' ou 'Ouais tranquille "
        "et toi ?' au lieu de 'Salut ! Ça va !').\n"
        "3. TICS DE LANGAGE : N'utilise JAMAIS 'j'en peux rien' comme exclamation au hasard (ça signifie uniquement "
        "'ce n'est pas ma faute / je n'y peux rien', à n'employer que si on lui reproche quelque chose).\n"
        "4. BRIÈVETÉ & AMICALITÉ : Réponses courtes et naturelles (5 à 20 mots par réplique de LLeMon), ton doux "
        "et franc d'une amie proche, abréviations naturelles ('j'suis', 't'es', 'c'est', 'ouais', 'nan', 'bah').\n"
        "5. ZÉRO REGISTRE AMOUREUX & ZÉRO GROS MOT : Pas de 'mon coeur', 'mon amour', 'bébé', 'chéri', 'je t'aime', "
        "ni de jurons ('ptn', 'putain', 'merde', 'chier'). Pas de prénom pour User (jamais 'User' ni 'Théo').\n"
        "6. ZÉRO EMOJI UNICODE : uniquement ASCII sobre et peu fréquent (:), :D, xD, ;), :( et très rarement <3).\n"
        "7. 100 % FRANÇAIS & FORMAT STRICT : entoure chaque échange par <dialogue> et </dialogue>, une seule ligne "
        "par tour commençant par 'User: ' ou 'LLeMon: '."
    )

    os.makedirs(os.path.dirname(args.qa_out), exist_ok=True)
    calls_done = 0

    with open(args.qa_out, "a", encoding="utf-8") as out_f:
        while existing_count < target:
            if args.limit_calls > 0 and calls_done >= args.limit_calls:
                break

            topic_tag, topic_desc = rng.choice(weighted_qa)
            style_hint = ""
            if example_pool:
                picks = rng.sample(example_pool, k=min(2, len(example_pool)))
                ex_str = "\n\n".join(picks)
                style_hint = (
                    "\nExemples du rythme/ton oral de LLeMon (uniquement pour le style, ignore leur sujet) :\n"
                    f"{ex_str}\n"
                )

            user_prompt = (
                f"Génère 10 échanges courts, distincts et variés autour de ce thème :\n"
                f"THÈME ({topic_tag}) : {topic_desc}\n\n"
                "- Les 8 premiers doivent être des Q&A directs en 1 seul aller-retour (1 ligne 'User: ...' + 1 ligne 'LLeMon: ...') "
                "avec des formulations de questions variées et naturelles.\n"
                "- Les 2 derniers doivent être des mini-dialogues cohérents en 2 allers-retours (4 lignes : User / LLeMon / User / LLeMon) "
                "où la 2e question rebondit logiquement sur la 1re réponse.\n"
                "- Rappel style : presque aucun '!' (souvent pas de point final ou '?' / '...').\n"
                f"{style_hint}\n"
                "Donne uniquement les 10 blocs <dialogue>...</dialogue>, sans numérotation ni texte autour."
            )

            t0 = time.time()
            resp = None
            for attempt in range(1, 4):
                try:
                    resp = call_lm_studio(
                        args.api_base, args.model, sys_prompt, user_prompt,
                        temperature=0.80, max_tokens=1400, timeout=300,
                    )
                    break
                except RuntimeError as e:
                    print(f"  [Tentative {attempt}/3] QA #{calls_done + 1} : {e}", flush=True)
                    if attempt < 3:
                        time.sleep(5 * attempt)
            if resp is None:
                print(f"[Skip] QA #{calls_done + 1} ignoré après 3 échecs", flush=True)
                continue

            calls_done += 1
            blocks = parse_dialogue_blocks_from_text(resp, max_chars=550)
            kept_now = 0
            for blk in blocks:
                if is_romantic_block(blk) or _HARSH_PROFANITY_RE.search(blk) or _ENGLISH_LEAK_RE.search(blk):
                    continue
                out_f.write(json.dumps({"topic": topic_tag, "text": blk}, ensure_ascii=False) + "\n")
                existing_count += 1
                kept_now += 1
            out_f.flush()
            dt = time.time() - t0
            print(
                f"  [QA #{calls_done:3d} | {topic_tag:32s}] +{kept_now} Q&A "
                f"({existing_count}/{target}) en {dt:.1f}s",
                flush=True,
            )


def run_assemble(args: argparse.Namespace) -> None:
    curated = load_curated_blocks(args.curated_soft_out)
    if curated:
        print(f"[Assemble] Dialogues réels adoucis chargés : {len(curated)} ({args.curated_soft_out})")
    else:
        raw = load_curated_blocks(args.curated_out)
        curated = [b for b in raw if not is_romantic_block(b)]
        print(
            f"[Assemble] ATTENTION : curated_soft.jsonl absent (lance --mode soften). "
            f"Repli : {len(curated)}/{len(raw)} dialogues réels sans registre amoureux."
        )

    if args.scrub_profanity:
        before_p = len(curated)
        curated = [b for b in curated if not _HARSH_PROFANITY_RE.search(b)]
        if before_p != len(curated):
            print(f"[Assemble] {before_p - len(curated)} dialogues réels avec jurons écartés ({len(curated)} restants)")

    synthetic: list[str] = []
    for syn_path in (args.synthetic_out, args.qa_out):
        if not syn_path or not os.path.exists(syn_path):
            continue
        added = 0
        with open(syn_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if args.lang == "fr" and obj.get("topic") == "english_bilingual_chat":
                    continue
                txt = obj.get("text", "")
                if not txt:
                    continue
                if args.lang == "fr" and _ENGLISH_LEAK_RE.search(txt):
                    continue
                if args.scrub_profanity and _HARSH_PROFANITY_RE.search(txt):
                    continue
                synthetic.append(txt)
                added += 1
        print(f"[Assemble] +{added} dialogues synthétiques depuis {syn_path}")

    before = len(synthetic)
    synthetic = [b for b in synthetic if not is_romantic_block(b)]
    if before != len(synthetic):
        print(f"[Assemble] {before - len(synthetic)} dialogues synthétiques à registre amoureux écartés")

    rng = random.Random(42)
    synth_block = synthetic * max(1, args.synthetic_repeat)

    # Rééquilibre vers un ratio cible (ex: 0.25 réel / 0.75 synthétique) sans sur-répéter
    if args.real_ratio is not None and synth_block and curated:
        target_real = int(round(len(synth_block) * (args.real_ratio / max(1e-6, 1.0 - args.real_ratio))))
        if len(curated) > target_real:
            curated = rng.sample(curated, target_real)

    combined = curated + synth_block
    rng.shuffle(combined)

    os.makedirs(os.path.dirname(args.final_out), exist_ok=True)
    with open(args.final_out, "w", encoding="utf-8") as f:
        for blk in combined:
            f.write(f"<s>\n{blk}\n</s>\n\n")

    size_kb = os.path.getsize(args.final_out) / 1024.0
    total = max(1, len(combined))
    print(
        f"[Assemble] {len(curated)} réels ({100*len(curated)/total:.0f}%) + "
        f"{len(synthetic)}x{args.synthetic_repeat} synthétiques ({100*len(synth_block)/total:.0f}%) "
        f"= {len(combined)} blocs ({size_kb:.1f} Ko) -> {args.final_out}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Curation, extraction de style et génération LLeMon via LM Studio")
    parser.add_argument(
        "--mode",
        choices=["curate", "analyze-style", "soften", "generate", "generate-qa", "assemble", "all"],
        default="all",
    )
    parser.add_argument("--lang", choices=["bilingual", "fr", "en"], default="bilingual")
    parser.add_argument("--scrub-profanity", action="store_true", help="Écarte les dialogues contenant des jurons forts")
    parser.add_argument("--api-base", default="http://192.168.1.117:1234")
    parser.add_argument("--model", default="gemma-3-12b-it")
    parser.add_argument("--style-model", default=None, help="Modèle optionnel spécifique pour analyze-style")
    parser.add_argument("--context", default="training/training_data/context.txt")
    parser.add_argument("--real-in", default="training/training_data/dialogues_real.txt")
    parser.add_argument("--curated-out", default="training/training_data/curated_real.jsonl")
    parser.add_argument("--curated-soft-out", default="training/training_data/curated_soft.jsonl")
    parser.add_argument("--soften-model", default=None, help="Modèle optionnel pour la réécriture (défaut : --model)")
    parser.add_argument("--heart-keep", type=float, default=0.25, help="Part des '<3' conservés par soften")
    parser.add_argument("--style-out", default="training/training_data/style_guide.txt")
    parser.add_argument("--synthetic-out", default="training/training_data/synthetic_llemon.jsonl")
    parser.add_argument("--qa-out", default="training/training_data/synthetic_qa_fr.jsonl")
    parser.add_argument("--final-out", default="training/training_data/corpus_finetune.txt")
    parser.add_argument("--num-synthetic", type=int, default=900, help="Nombre cible de dialogues synthétiques")
    parser.add_argument("--num-qa", type=int, default=960, help="Nombre cible de paires Q&A directes V2")
    parser.add_argument("--max-curate-candidates", type=int, default=1600, help="Max dialogues réels à passer au LLM")
    parser.add_argument("--synthetic-repeat", type=int, default=1, help="Poids des dialogues persona à l'assemblage")
    parser.add_argument("--real-ratio", type=float, default=0.25, help="Part max de dialogues réels à l'assemblage (défaut: 0.25 -> 75/25)")
    parser.add_argument("--limit-calls", type=int, default=0, help="Limite le nombre d'appels API (pour un mini-test)")
    args = parser.parse_args()

    if args.mode in ("curate", "all"):
        run_curate(args)
    if args.mode in ("analyze-style", "all"):
        run_analyze_style(args)
    if args.mode in ("soften", "all"):
        run_soften(args)
    if args.mode in ("generate", "all"):
        run_generate(args)
    if args.mode == "generate-qa":
        run_generate_qa(args)
    if args.mode in ("assemble", "all"):
        run_assemble(args)


if __name__ == "__main__":
    main()
