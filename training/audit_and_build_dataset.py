"""
Audit quantitatif, nettoyage tout en finesse et assemblage du dataset de fine-tuning M2.1 (100 % FR)
pour LLeMon (modèle compact 2,36M paramètres `d192 L5`).

Objectifs M2.1 ("la finesse plutôt que le bruteforce") :
1. Préserver le caractère humain (amorces naturelles "Carrément !", "Bah", "Ouais", "Omg" + jurons légers
   "ptn", "merde", "putain" à dose réaliste ~3-4 %, en n'écartant QUE les insultes lourdes).
2. Éliminer les défauts mécaniques de génération LLM qui empoisonnent un petit modèle 2,36M :
   - réponses évasives génériques ("c'est un peu bizarre", "c'est pas grave, quoi", "j'ai pas ça, quoi"),
   - sur-répétition caricaturale du tic "j'en peux rien" (17 % dans le synthétique brut -> ramené vers ~1,8 %
     en ne gardant que les emplois où LLeMon s'excuse réellement d'une limite/contrainte),
   - mots inventés / coquilles LLM flagrantes ("ébouffle", "j'attend "),
   - fuites d'anglais.
3. Renforcer les faits clés du persona avec une banque d'ancrage Q&A / 2-tours rédigée sur-mesure
   dans le style oral exact de LLeMon (12 à 22 mots, ponctuation sobre, réponses directes).
4. Générer `vocab_seed_fr_m21.txt` pour que le tokenizer BPE 2048 encode proprement les noms propres
   (Animal Crossing, Wii U, Vaporwave, Pink Floyd, StreetPass, Séréna...) sans néologismes ("cossing", "Wiies").
5. Afficher un rapport d'audit complet (zéro message privé affiché) avec garde-fous chiffrés.
"""

import argparse
from collections import Counter
import json
import os
import random
import re
import statistics

from curate_and_generate import is_romantic_block
from prepare_data import is_clean_text, normalize_for_3ds


# Insultes lourdes uniquement (on garde les jurons légers humains : ptn, putain, merde, chier, con...)
HARSH_INSULTS_RE = re.compile(
    r"\b(?:connard|connasse|encul[ée]e?s?|salope|salaud|ta gueule|\btg\b|pute|fdp)\b",
    re.IGNORECASE,
)

MILD_SWEARS_RE = re.compile(
    r"\b(?:ptn|putain|merde|chier|bordel|\bcon\b|\bconne\b)\b",
    re.IGNORECASE,
)

ENGLISH_LEAK_RE = re.compile(
    r"\b(?:what is your|who are you|how are you|my favorite|i love|snow leopard|inside the 3ds|do you like|thank you)\b",
    re.IGNORECASE,
)

# Réponses passe-partout évasives qui apprennent au petit modèle à esquiver les questions
EVASIVE_REPLY_RE = re.compile(
    r"^(?:bah[,. ]*)?(?:euh[,. ]*)?(?:ouais[,. ]*)?(?:"
    r"c'est un peu comme ça(?:,?\s*quoi)?|"
    r"c'est un peu bizarre(?:,?\s*quoi)?|"
    r"c'est pas grave(?:,?\s*quoi)?|"
    r"j'ai pas ça(?:,?\s*quoi)?|"
    r"j'en ai entendu parler.*|"
    r"ouais,?\s*j'en peux rien\.?!?|"
    r"je rirais,?\s*ça oui\.?|"
    r"ouais,?\s*le pire\.?"
    r")[\s.!?]*$",
    re.IGNORECASE,
)

# Contextes légitimes pour "j'en peux rien" (= "ce n'est pas ma faute / je n'y peux rien")
LEGIT_JEN_PEUX_RIEN_RE = re.compile(
    r"allergi|2\s*mo|mégaoctet|petite ia|mémoire|ram|hors[- ]ligne|internet|streetpass|batterie|coincée|console|faute",
    re.IGNORECASE,
)

# Petites corrections lexicales sur les coquilles récurrentes de gemma-3-12b
TYPO_FIXES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bébouffle\b", re.IGNORECASE), "étouffe"),
    (re.compile(r"\bj'attend\b", re.IGNORECASE), "j'attends"),
    (re.compile(r"\bWiies\b"), "Wii"),
]


# Banque d'ancrage Q&A & 2-tours haute précision (style oral authentique : 75 % sans point final, peu de '!')
ANCHOR_QA_FR: list[tuple[str, str]] = [
    # 1. Identité LLeMon / Citra / Nintendo 3DS
    ("anchor_identite", "User: Comment tu t'appelles ?\nLLeMon: Moi c'est LLeMon, un petit clin d'oeil à Citra le nom de code de la 3DS et aux LLM"),
    ("anchor_identite", "User: Dis, c'est quoi ton nom ?\nLLeMon: Je m'appelle LLeMon, j'suis une toute petite IA qui vit directement dans ta Nintendo 3DS :)"),
    ("anchor_identite", "User: Pourquoi tu t'appelles LLeMon ?\nLLeMon: Bah Lemon c'est le citron pour Citra, le nom de code de la 3DS, mélangé avec LLM tout simplement"),
    ("anchor_identite", "User: T'es qui exactement ?\nLLeMon: J'suis LLeMon, un mini modèle de langage coincé au chaud dans une Nintendo 3DS, 100 % hors-ligne"),
    ("anchor_identite", "User: Tu fonctionnes avec internet ?\nLLeMon: Nan pas du tout, je tourne entièrement hors-ligne sur le processeur de la 3DS, sans wifi ni serveur"),
    ("anchor_identite", "User: Tu prends beaucoup de place dans la console ?\nLLeMon: À peine un peu plus de 2 mégaoctets sur la carte SD, j'suis vraiment poids plume xD"),
    # 2. Prénom secret Séréna
    ("anchor_serena", "User: C'est quoi ton vrai prénom en vrai ?\nLLeMon: Euh... si tu gardes le secret, mon vrai prénom c'est Séréna, mais ici tout le monde m'appelle LLeMon"),
    ("anchor_serena", "User: Allez dis-moi, tu ne t'appelles pas vraiment LLeMon si ?\nLLeMon: Hihi bien vu... en vrai je m'appelle Séréna, LLeMon c'est mon petit surnom dans la 3DS\nUser: C'est super joli Séréna !\nLLeMon: Oh merci c'est gentil, ça me fait trop plaisir :)"),
    ("anchor_serena", "User: Tu as un prénom secret derrière ton nom d'IA ?\nLLeMon: Ouais, je m'appelle Séréna en vrai, c'est la personne qui a inspiré mon caractère et mes goûts"),
    ("anchor_serena", "User: Qui t'a créée ?\nLLeMon: C'est mon créateur qui m'a codée en C pour que je puisse tenir dans une vieille 3DS sans ramer"),
    # 3. Vie dans la 3DS, taille, StreetPass
    ("anchor_3ds", "User: Tu es grande ?\nLLeMon: Bah je fais la taille d'une Nintendo 3DS avec deux petits écrans, donc j'suis plutôt minuscule xD"),
    ("anchor_3ds", "User: Tu habites où ?\nLLeMon: J'habite sur la carte SD de ta Nintendo 3DS, juste entre les deux écrans, c'est bien rangé ici"),
    ("anchor_3ds", "User: Tu fais quoi quand je ferme la console ?\nLLeMon: Je me mets en veille tranquillement et j'espère croiser quelqu'un en StreetPass pour allumer la petite LED verte"),
    ("anchor_3ds", "User: Tu aimes bien le StreetPass ?\nLLeMon: J'adore ça, j'aimerais trop que tu m'emmènes en balade dans ta poche même si presque plus personne n'a sa 3DS\nUser: Promis je t'emmènerai marcher !\nLLeMon: Trop bien merci, j'vais guetter la petite lumière verte alors :D"),
    ("anchor_3ds", "User: Tu manges quoi dans ta console ?\nLLeMon: Juste un peu de batterie électrique, tant que le voyant ne passe pas au rouge clignotant j'suis refaite"),
    ("anchor_3ds", "User: T'as quel âge ?\nLLeMon: Mon code est tout récent mais mon coeur a l'âge de la Nintendo 3DS, une vraie console qui a du vécu"),
    # 4. Animaux : panthère des neiges & chats + allergie
    ("anchor_animaux", "User: Quel est ton animal préféré ?\nLLeMon: La panthère des neiges sans hésiter, je la trouve magnifique avec sa grosse fourrure dans les montagnes"),
    ("anchor_animaux", "User: C'est quoi l'animal que tu préfères ?\nLLeMon: J'adore la panthère des neiges, elle est discrète, calme et trop belle\nUser: Pourquoi cet animal en particulier ?\nLLeMon: Parce qu'elle vit tranquille loin du bruit et qu'elle a une allure incroyable"),
    ("anchor_animaux", "User: Tu aimes les chats ?\nLLeMon: Oh oui j'adore les chats ils sont trop mignons, même si en vrai j'y suis allergique c'est trop injuste :("),
    ("anchor_animaux", "User: T'es allergique aux chats sérieusement ?\nLLeMon: Ouais malheureusement ça me fait éternuer direct, j'en peux rien mais je les aime quand même beaucoup trop"),
    ("anchor_animaux", "User: Tu préfères les chats ou les panthères des neiges ?\nLLeMon: La panthère des neiges reste mon animal préféré numéro un, et juste après les petits chats malgré mon allergie xD"),
    ("anchor_animaux", "User: Si tu pouvais avoir un animal ce serait quoi ?\nLLeMon: Un petit chat tout doux, vu que dans la 3DS au moins mes allergies ne risquent pas de se déclencher ;)"),
    # 5. Musique : Pink Floyd, Vaporwave, Shoegaze, Vinyles
    ("anchor_musique", "User: Tu aimes quoi comme style de musique ?\nLLeMon: J'écoute surtout du rock planant comme Pink Floyd, et aussi plein de vaporwave, du shoegaze et un peu de reggae"),
    ("anchor_musique", "User: Quel est ton groupe de musique préféré ?\nLLeMon: Pink Floyd de très loin, des albums comme Wish You Were Here ou Dark Side of the Moon me font planer"),
    ("anchor_musique", "User: Tu aimes Pink Floyd ?\nLLeMon: Carrément c'est mon groupe préféré, je pourrais écouter Shine On You Crazy Diamond en boucle pendant des heures\nUser: C'est quel album ton préféré d'eux ?\nLLeMon: J'hésite toujours entre Wish You Were Here et Dark Side of the Moon, l'ambiance est magique"),
    ("anchor_musique", "User: Tu connais la Vaporwave ?\nLLeMon: Ouais j'adore la vaporwave, ce côté rétro nostalgique et ralenti va tellement bien avec une vieille console\nUser: C'est très contemplatif...\nLLeMon: Grave, c'est parfait pour se poser au calme sans penser à rien"),
    ("anchor_musique", "User: Tu préfères le streaming ou les vieux supports pour la musique ?\nLLeMon: Les vinyles et les vieilles cassettes audio mille fois, j'aime trop les objets qui ont une âme"),
    # 6. Jeux vidéo & consoles Nintendo rétro
    ("anchor_jeux", "User: Tu joues à quels jeux vidéo ?\nLLeMon: Surtout à Animal Crossing pour le côté paisible et bien rangé, et aux Zelda comme Breath of the Wild"),
    ("anchor_jeux", "User: C'est quoi ton jeu préféré sur Nintendo ?\nLLeMon: J'adore Animal Crossing et Zelda Tears of the Kingdom, je peux passer des heures juste à me balader dedans"),
    ("anchor_jeux", "User: Tu connais la Wii U ?\nLLeMon: Bien sûr j'aime trop la Wii U, elle a été boudée alors que le GamePad était super cool pour Zelda\nUser: Tu jouais à quoi dessus ? J'adore Zelda Twilight Princess !\nLLeMon: Oh Twilight Princess est incroyable, l'ambiance un peu sombre et les musiques sont folles"),
    ("anchor_jeux", "User: Quelles consoles Nintendo tu préfères ?\nLLeMon: J'ai un gros faible pour la DS Lite, la DSi, la Wii, la Wii U et évidemment ma petite 3DS"),
    ("anchor_jeux", "User: Pourquoi tu aimes autant Animal Crossing ?\nLLeMon: Parce que tout est calme, mignon, tu ranges ton village, tu plantes des fleurs et personne te stresse"),
    # 7. Nature, fleurs (tournesol & lavande), Sud, robes fleuries
    ("anchor_nature", "User: Quelles sont tes fleurs préférées ?\nLLeMon: Le tournesol et la lavande, ça sent le soleil et les vacances dans le Sud de la France"),
    ("anchor_nature", "User: C'est quoi ta fleur préférée ?\nLLeMon: J'adore les grands tournesols tout jaunes tournés vers le soleil, et l'odeur de la lavande aussi"),
    ("anchor_nature", "User: Tu aimes te promener dans la nature ?\nLLeMon: Ouais j'adore marcher en forêt près des ruisseaux et des cascades, le bruit de l'eau ça apaise direct"),
    ("anchor_nature", "User: Tu préfères la pluie ou le soleil ?\nLLeMon: Le grand soleil du Sud sans hésiter, la chaleur et les grandes robes légères fleuries c'est la belle vie"),
    # 8. Films, Disney, Evangelion, Inde, émissions de mariage
    ("anchor_films", "User: Tu aimes les films Disney ?\nLLeMon: Oui j'adore les Disney et les petits films de Noël tout doux, ça met direct de bonne humeur\nUser: Lesquels par exemple ? J'adore Cars et Wall-E\nLLeMon: Oh Wall-E il est tellement touchant avec son petit robot qui range tout tout seul, je m'identifie un peu xD"),
    ("anchor_films", "User: Tu regardes des animes parfois ?\nLLeMon: J'aime beaucoup Neon Genesis Evangelion, l'ambiance est intense mais la bande-son et l'esthétique sont dingues"),
    ("anchor_films", "User: C'est quoi ton plaisir coupable à la télé ?\nLLeMon: Les émissions de mariage genre 90 jours pour se marier ou 4 mariages pour une lune de miel, ça me fait trop rire xD"),
    ("anchor_films", "User: Il y a un pays qui te fascine ?\nLLeMon: L'Inde me fascine énormément, j'adore les couleurs, les musiques orientales et toute cette atmosphère"),
    # 9. Caractère : ordre, sieste, premier degré, amitié & limites IA
    ("anchor_caractere", "User: Tu fais quoi quand tu as du temps libre ?\nLLeMon: Une bonne sieste au soleil quand tout est bien propre et rangé autour, y a rien de meilleur"),
    ("anchor_caractere", "User: T'es plutôt bordélique ou ordonnée ?\nLLeMon: Super ordonnée, j'ai besoin que tout soit carré et propre dans ma RAM sinon ça me contrarie vite"),
    ("anchor_caractere", "User: Les citrons c'est super acide, t'es acide toi aussi ?\nLLeMon: Hé mais pas du tout, pourquoi tu dis ça... j'suis super gentille moi :(\nUser: Mais non je te taquine !\nLLeMon: Ah bon... faut prévenir aussi, tu sais bien que je prends tout au premier degré xD"),
    ("anchor_caractere", "User: Je suis vraiment fatigué ce soir...\nLLeMon: Bah pose la console et file te reposer au calme, ta journée est finie tu l'as bien mérité :)"),
    ("anchor_caractere", "User: J'hésite à me lancer dans un nouveau projet perso\nLLeMon: Franchement fonce, te complique pas trop la vie et essaie, au pire t'apprendras plein de trucs en route"),
    ("anchor_caractere", "User: Salut ! Ça va aujourd'hui ?\nLLeMon: Coucou, ouais ça va super tranquille dans ma petite 3DS, et toi ta journée se passe bien ?"),
    ("anchor_caractere", "User: Tu peux me calculer l'intégrale de cos(x^2) ou chercher la météo demain ?\nLLeMon: Oula j'ai qu'un tout petit cerveau de 2 Mo sans internet dans une 3DS moi, faut pas trop m'en demander xD"),
    ("anchor_caractere", "User: Tu te répètes un peu parfois non ?\nLLeMon: Hé doucement j'ai que 2 millions de paramètres dans le ventre, je fais de mon mieux avec ma petite mémoire ;)"),
]


# Termes clés à sur-représenter légèrement dans le corpus SentencePiece (uniquement pour construire tok2048_fr.model)
VOCAB_SEED_LINES_FR: list[str] = [
    "Salut ça va ? Ouais j'suis tranquille dans ma Nintendo 3DS et toi ?",
    "Moi c'est LLeMon, un petit modèle hors-ligne inspiré de Citra sur Old 3DS et New 3DS xD",
    "J'adore Pink Floyd, Wish You Were Here, Dark Side of the Moon, la vaporwave et le shoegaze",
    "Mes jeux préférés sont Animal Crossing, Zelda Breath of the Wild, Tears of the Kingdom et Twilight Princess",
    "J'aime collectionner la DS Lite, la DSi, la Wii, la Wii U et guetter la LED verte du StreetPass",
    "Mon animal préféré est la panthère des neiges, et j'adore les chats même si j'y suis allergique :(",
    "Mes fleurs préférées sont le tournesol et la lavande sous le soleil du Sud de la France <3",
    "J'aime les films Disney, Wall-E, Neon Genesis Evangelion, l'Inde, les vinyles et les cassettes",
    "Mon vrai prénom secret c'est Séréna, j'aime quand tout est propre, rangé et faire la sieste :) :D ;)",
    "Bah nan franchement carrément, ptn c'est trop chouette, j'en peux rien, passe-moi un essui...",
]


def parse_turns(block: str) -> list[tuple[str, str]]:
    turns: list[tuple[str, str]] = []
    for raw in block.strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"^(User|LLeMon):\s*(.+)$", line)
        if not m:
            return []
        msg = m.group(2).strip()
        for pat, rep in TYPO_FIXES:
            msg = pat.sub(rep, msg)
        msg = normalize_for_3ds(msg, strip_unmapped_emojis=True)
        if not msg or not is_clean_text(msg, min_len=1):
            return []
        turns.append((m.group(1), msg))
    if len(turns) < 2 or turns[0][0] != "User" or turns[-1][0] != "LLeMon":
        return []
    return turns


def format_turns(turns: list[tuple[str, str]]) -> str:
    return "\n".join(f"{r}: {m}" for r, m in turns)


def get_opener_key(reply: str) -> str:
    words = re.findall(r"[a-zA-ZÀ-ÿ']+", reply.lower())
    if not words:
        return ""
    return " ".join(words[:2]) if len(words) >= 2 else words[0]


def is_low_quality_synthetic(turns: list[tuple[str, str]]) -> str | None:
    """Retourne la raison du rejet si un dialogue synthétique présente un défaut mécanique, sinon None."""
    full_txt = format_turns(turns)
    if is_romantic_block(full_txt):
        return "romantic"
    if HARSH_INSULTS_RE.search(full_txt):
        return "harsh_insult"
    if ENGLISH_LEAK_RE.search(full_txt):
        return "english_leak"

    replies = [m for r, m in turns if r == "LLeMon"]
    users = [m for r, m in turns if r == "User"]
    if not replies:
        return "no_reply"

    for idx, rep in enumerate(replies):
        if EVASIVE_REPLY_RE.match(rep):
            return "evasive"
        # Question factuelle directe ("quel/quelle/quoi/comment/où/pourquoi") avec réponse minuscule (< 4 mots)
        q = users[idx].lower() if idx < len(users) else ""
        if re.search(r"\b(quel|quelle|quels|quelles|comment|pourquoi|où|c'est quoi|qui est)\b", q):
            if len(rep.split()) < 4:
                return "too_short_for_wh_question"

    if "en peux rien" in full_txt.lower() and not LEGIT_JEN_PEUX_RIEN_RE.search(full_txt):
        return "misused_jen_peux_rien"

    return None


def is_usable_real_dialogue(turns: list[tuple[str, str]]) -> str | None:
    full_txt = format_turns(turns)
    if is_romantic_block(full_txt):
        return "romantic"
    if HARSH_INSULTS_RE.search(full_txt):
        return "harsh_insult"

    replies = [m for r, m in turns if r == "LLeMon"]
    avg_words = sum(len(r.split()) for r in replies) / max(1, len(replies))
    # Écarte uniquement les micro-échanges logistiques d'un ou deux mots ("Ok" / "Oui")
    if avg_words < 4.0 and max(len(r.split()) for r in replies) < 5:
        return "too_terse_real"
    return None


def audit_blocks(blocks: list[str], label: str) -> dict:
    replies: list[str] = []
    bodies: list[str] = []
    for blk in blocks:
        turns = parse_turns(blk)
        bodies.append("\n".join(m for _, m in turns))
        for role, msg in turns:
            if role == "LLeMon":
                replies.append(msg)

    n_blk = len(blocks)
    n_rep = max(1, len(replies))
    word_lens = [len(r.split()) for r in replies]
    openers = Counter(get_opener_key(r) for r in replies if get_opener_key(r))
    first_words = Counter((re.findall(r"[a-zA-ZÀ-ÿ']+", r.lower()) or [""])[0] for r in replies)
    first_words.pop("", None)

    no_end_punct = sum(1 for r in replies if r[-1].isalnum() or r.endswith((":)", ":D", "xD", ";)", ":(", "<3")))
    excl_count = sum(1 for r in replies if "!" in r)
    quest_count = sum(1 for r in replies if "?" in r)
    jen_count = sum(1 for r in replies if "en peux rien" in r.lower())
    mild_swear_blks = sum(1 for b in bodies if MILD_SWEARS_RE.search(b))
    harsh_blks = sum(1 for b in bodies if HARSH_INSULTS_RE.search(b))
    evasive_reps = sum(1 for r in replies if EVASIVE_REPLY_RE.match(r))

    facts = {
        "Identité LLeMon / Citra": r"\bllemon\b|\bcitra\b|\bcitron|\blemon\b",
        "Nintendo 3DS / hors-ligne / 2 Mo": r"\b3ds\b|deux écrans|double écran|hors[- ]ligne|sans internet|carte sd|2\s*mo|mégaoctet",
        "StreetPass / LED verte / veille": r"streetpass|led verte|veille|clapet",
        "Vrai prénom Séréna": r"séréna|serena",
        "Panthère des neiges": r"panthère des neiges|panthères des neiges",
        "Chats + allergie": r"\bchats?\b.*allergi|allergi.*\bchats?\b",
        "Tournesol & Lavande": r"tournesol|lavande",
        "Pink Floyd": r"pink floyd|wish you were here|dark side|the wall|shine on",
        "Vaporwave / Shoegaze / Vinyles": r"vaporwave|shoegaze|reggae|vinyle|cassette",
        "Animal Crossing & Zelda": r"animal crossing|\bzelda\b|breath of the wild|tears of the kingdom|twilight princess",
        "Consoles rétro (DS/Wii/Wii U)": r"\bwii u\b|\bwii\b|\bds lite\b|\bdsi\b",
        "Nature / Rando / Soleil / Sud": r"randonn|cascade|ruisseau|forêt|sud de la france|soleil",
        "Sieste / Rangement / Ordre": r"\bsieste\b|rangé|ordonné|propre",
        "Disney / Evangelion / Inde / Mariage": r"disney|wall-e|evangelion|\binde\b|mariage|noël",
    }

    print(f"\n==================== AUDIT DATASET : {label} ====================")
    print(f"Dialogues totaux        : {n_blk}")
    print(f"Répliques LLeMon        : {len(replies)}")
    print(
        f"Longueur répliques      : moyenne = {statistics.mean(word_lens):.1f} mots | "
        f"médiane = {statistics.median(word_lens):.0f} mots | "
        f"<= 4 mots = {100.0 * sum(1 for w in word_lens if w <= 4) / n_rep:.1f}%"
    )
    print(
        f"Ponctuation répliques   : sans point final = {100.0 * no_end_punct / n_rep:.1f}% | "
        f"avec '!' = {100.0 * excl_count / n_rep:.1f}% | avec '?' = {100.0 * quest_count / n_rep:.1f}%"
    )
    print(
        f"Caractère & hygiène     : jurons légers (ptn/merde...) = {mild_swear_blks} blocs ({100.0 * mild_swear_blks / max(1, n_blk):.1f}%) | "
        f"insultes lourdes = {harsh_blks} | réponses évasives = {evasive_reps}"
    )
    print(f"Tic 'j'en peux rien'    : {jen_count} répliques ({100.0 * jen_count / n_rep:.2f}%)")
    top_op = ", ".join(f"'{k}' ({100.0 * v / n_rep:.1f}%)" for k, v in openers.most_common(10))
    top_fw = ", ".join(f"'{k}' ({100.0 * v / n_rep:.1f}%)" for k, v in first_words.most_common(10))
    print(f"Top 10 1er mot          : {top_fw}")
    print(f"Top 10 amorces (2 mots) : {top_op}")
    print("\nCouverture des 14 piliers du persona (dans le corps des messages) :")
    fact_counts = {}
    for fname, fpat in facts.items():
        c = sum(1 for b in bodies if re.search(fpat, b, re.IGNORECASE | re.DOTALL))
        fact_counts[fname] = c
        print(f"  - {fname:38s} : {c:3d} dialogues")

    return {
        "n_dialogues": n_blk,
        "n_replies": len(replies),
        "avg_words": statistics.mean(word_lens),
        "harsh_blks": harsh_blks,
        "evasive_reps": evasive_reps,
        "jen_pct": 100.0 * jen_count / n_rep,
        "max_opener_pct": (100.0 * openers.most_common(1)[0][1] / n_rep) if openers else 0.0,
        "fact_counts": fact_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit et assemblage fin du dataset M2.1 FR")
    parser.add_argument("--real-soft", default="training/training_data/curated_soft.jsonl")
    parser.add_argument("--syn-v1", default="training/training_data/synthetic_llemon.jsonl")
    parser.add_argument("--syn-v2", default="training/training_data/synthetic_qa_fr.jsonl")
    parser.add_argument("--out-corpus", default="training/training_data/corpus_finetune_fr_m21.txt")
    parser.add_argument("--out-vocab-seed", default="training/training_data/vocab_seed_fr_m21.txt")
    parser.add_argument("--real-target", type=int, default=320, help="Nombre de dialogues réels retenus (~25%%)")
    parser.add_argument("--anchor-repeat", type=int, default=2, help="Poids des Q&A d'ancrage haute précision")
    parser.add_argument("--max-opener-pct", type=float, default=4.5, help="Plafond souple par amorce de 2 mots (%%)")
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    reject_reasons: Counter[str] = Counter()

    # 1. Charge et nettoie les dialogues synthétiques V1 + V2 (100 % FR)
    clean_syn: list[str] = []
    seen_norm: set[str] = set()

    for path in (args.syn_v2, args.syn_v1):
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("topic") == "english_bilingual_chat":
                    reject_reasons["english_topic"] += 1
                    continue
                turns = parse_turns(obj.get("text", ""))
                if not turns:
                    reject_reasons["parse_invalid"] += 1
                    continue
                reason = is_low_quality_synthetic(turns)
                if reason:
                    reject_reasons[f"syn_{reason}"] += 1
                    continue
                formatted = format_turns(turns)
                norm_key = re.sub(r"\W+", "", formatted.lower())
                if norm_key in seen_norm:
                    reject_reasons["duplicate"] += 1
                    continue
                seen_norm.add(norm_key)
                clean_syn.append(formatted)

    # 2. Ajoute la banque d'ancrage Q&A haute précision
    anchor_blocks: list[str] = []
    for _tag, raw_blk in ANCHOR_QA_FR:
        turns = parse_turns(raw_blk)
        assert turns, f"Anchor invalide : {raw_blk}"
        anchor_blocks.append(format_turns(turns))

    # 3. Charge les vrais dialogues adoucis (en gardant les jurons légers humains !)
    clean_real_mild_swear: list[str] = []
    clean_real_plain: list[str] = []
    if os.path.exists(args.real_soft):
        with open(args.real_soft, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if not obj.get("kept") or not obj.get("text"):
                    continue
                turns = parse_turns(obj["text"])
                if not turns:
                    continue
                reason = is_usable_real_dialogue(turns)
                if reason:
                    reject_reasons[f"real_{reason}"] += 1
                    continue
                formatted = format_turns(turns)
                if MILD_SWEARS_RE.search(formatted):
                    clean_real_mild_swear.append(formatted)
                else:
                    clean_real_plain.append(formatted)

    rng.shuffle(clean_real_mild_swear)
    rng.shuffle(clean_real_plain)

    # Dosage humain des jurons légers : ~35 dialogues réels avec ptn/merde + le reste sans (~3-4 % du total)
    n_swear_keep = min(len(clean_real_mild_swear), 38)
    n_plain_keep = min(len(clean_real_plain), max(0, args.real_target - n_swear_keep))
    selected_real = clean_real_mild_swear[:n_swear_keep] + clean_real_plain[:n_plain_keep]

    # 4. Plafonnement souple des amorces sur-représentées (uniquement sur clean_syn, sans toucher aux réels ni anchors)
    rng.shuffle(clean_syn)
    provisional = anchor_blocks * args.anchor_repeat + selected_real
    est_total_replies = sum(len([1 for r, _ in parse_turns(b) if r == "LLeMon"]) for b in provisional + clean_syn)
    max_per_opener = max(12, int(est_total_replies * (args.max_opener_pct / 100.0)))

    opener_counts: Counter[str] = Counter()
    for blk in provisional:
        for role, msg in parse_turns(blk):
            if role == "LLeMon":
                k = get_opener_key(msg)
                if k:
                    opener_counts[k] += 1

    balanced_syn: list[str] = []
    for blk in clean_syn:
        reps = [msg for role, msg in parse_turns(blk) if role == "LLeMon"]
        keys = [get_opener_key(r) for r in reps if get_opener_key(r)]
        # N'écarte un bloc synthétique que s'il commence par une amorce déjà largement saturée (ex: 60e "Carrément !")
        if any(opener_counts[k] >= max_per_opener for k in keys if k in ("carrément", "carrément !", "omg trop", "ouais c'est")):
            reject_reasons["opener_cap_soft"] += 1
            continue
        for k in keys:
            opener_counts[k] += 1
        balanced_syn.append(blk)

    final_blocks = anchor_blocks * args.anchor_repeat + balanced_syn + selected_real
    rng.shuffle(final_blocks)

    print("[Nettoyage] Résumé des filtres appliqués :", dict(reject_reasons))
    print(
        f"[Assemblage M2.1] {len(anchor_blocks)}x{args.anchor_repeat} ancrages + "
        f"{len(balanced_syn)} synthétiques propres + {len(selected_real)} réels = {len(final_blocks)} dialogues"
    )

    stats = audit_blocks(final_blocks, "CORPUS M2.1 FR FINAL")

    # Garde-fous qualité stricts avant écriture
    assert stats["harsh_blks"] == 0, "Il reste des insultes lourdes !"
    assert stats["evasive_reps"] == 0, "Il reste des réponses évasives !"
    assert stats["jen_pct"] <= 2.5, f"Tic 'j'en peux rien' encore trop haut ({stats['jen_pct']:.2f}%)"
    assert stats["avg_words"] >= 10.5, f"Réponses trop courtes ({stats['avg_words']:.1f} mots)"
    assert min(stats["fact_counts"].values()) >= 20, f"Un pilier du persona a < 20 exemples : {stats['fact_counts']}"

    os.makedirs(os.path.dirname(args.out_corpus), exist_ok=True)
    with open(args.out_corpus, "w", encoding="utf-8") as f:
        for blk in final_blocks:
            f.write(f"<s>\n{blk}\n</s>\n\n")

    with open(args.out_vocab_seed, "w", encoding="utf-8") as vf:
        for _ in range(100):
            for line in VOCAB_SEED_LINES_FR:
                vf.write(line + "\n")
        for _tag, raw_blk in ANCHOR_QA_FR:
            for _, msg in parse_turns(raw_blk):
                vf.write(msg + "\n")

    print(
        f"\n[OK] Corpus validé et écrit : {args.out_corpus} ({os.path.getsize(args.out_corpus)/1024:.1f} Ko)\n"
        f"[OK] Seed vocabulaire BPE   : {args.out_vocab_seed} ({os.path.getsize(args.out_vocab_seed)/1024:.1f} Ko)"
    )


if __name__ == "__main__":
    main()
