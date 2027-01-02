---
description: Contexte projet, philosophie d'ingénierie, conventions de travail, outils et invariants techniques pour LLeMon (mini-LLM en C11 sur Nintendo 3DS).
---

# GEMINI.md — Guide de travail & Mémoire projet LLeMon 🍋

Ce fichier consigne notre manière de travailler, la philosophie technique de **LLeMon** et l'outillage du projet afin de pouvoir reprendre le développement proprement depuis n'importe quelle conversation ou machine (Linux comme Windows).

---

## 1. Vision & Philosophie du projet

**LLeMon** (contraction de *Lemon* en clin d'œil à *Citra*, le nom de code de la 3DS, et *LLM*) est un **mini-Transformer de type Llama en C11 pur**, conçu pour tourner **100 % hors-ligne sur Nintendo 3DS** (`.3dsx` via Homebrew Launcher et `.cia` installable via FBI) :
- **Cible prioritaire : Old 3DS / 2DS** (`ARM11 MPCore` `ARMv6K` + `VFPv2`, 268 MHz, 64 Mo RAM retail), avec un **binaire unique** capable d'exploiter la **New 3DS** (804 MHz, 2 Mo L2, Core 2).
- **Architecture de référence actuelle :** `dim=192, hidden_dim=512, n_layers=5, n_heads=6, n_kv_heads=2 (GQA), vocab_size=2048, seq_len=256, shared_weights=True` (**2 361 408 paramètres** → **2,40 Mo** en `INT8 Q8_0` `GS=64`, ~0,68 Mo de KV-cache, **~17,6 à 18,8 tok/s** sur vraie Old 3DS).

### Notre credo : *« La finesse plutôt que le bruteforce »*
1. **Optimiser le petit modèle avant de grossir :** On cherche d'abord à tirer un résultat exceptionnel d'une architecture ultra-compacte (`2,36M` params) par la propreté des données, l'alignement mathématique du pipeline et la qualité de l'entraînement, plutôt que de masquer les défauts d'un dataset en doublant aveuglément les paramètres. Le *scale-up* (ex. `d256 L6` ~4,9M) ne vient qu'après, sur une recette déjà saine.
2. **Zéro entraînement GPU à l'aveugle :** Avant de lancer un run Colab, on audite quantitativement le corpus (longueur moyenne/médiane des répliques, diversité des amorces, absence de réponses évasives passe-partout, plafonnement strict des tics de langage < 1 %, couverture équilibrée des faits du persona).
3. **Mesurer systématiquement :** Chaque nouveau modèle est comparé aux précédents via un benchmark local reproductible (`./build_pc/llemon_pc` à graines fixes) et une inspection des poids/normes avant validation sur émulateur (**Azahar**) puis **vraie Old 3DS**.

---

## 2. Notre manière de collaborer

- **Langue & Style :** Toujours répondre en **français**, avec un ton direct, concis, honnête sur les limites observées et appuyé sur des mesures concrètes. Toujours formater les références de fichiers en liens cliquables `[nom](file:///chemin/absolu)`.
- **Confidentialité & Hygiène Git (règle d'or) :**
  - **Ne jamais afficher** dans le chat le contenu brut des exports de messages privés situés dans `training/training_data/` (`sms-*.xml`, `messenger/`, `dialogues_real.txt`, `curated_*.jsonl`).
  - **Ne jamais indexer ni commiter** de données personnelles, modèles binaires, checkpoints ou packages (`training/training_data/*`, `models/`, `3ds_dumps/`, `release/`, `past_releases/`).
  - Toujours lancer `git status -s --ignored=matching` avant un commit. Attendre la validation de l'utilisateur pour `git commit` / `git tag` (l'utilisateur gère lui-même ses `git push`).
- **Préservation des versions & Hardlinks :**
  - On conserve les versions marquantes (ex. V1 bilingue `models/model_v1_q8.bin`, tag Git `v0.5.0-bilingual-v1`) pour pouvoir les comparer à chaud sur la console avec `[SELECT]`.
  - Attention : le dossier local `release/` utilise des **hardlinks** vers `3ds-llm.3dsx`, `3ds-llm.cia` et les modèles dans `models/`. Éviter de supprimer/recréer inutilement ces fichiers cibles pour ne pas casser les hardlinks (la réécriture en place par `make cia` les met à jour automatiquement).

---

## 3. Outils, Machines & Mémoire externe

### A. Coffre Obsidian (serveur MCP `Obsidian`) — *À lire et maintenir à jour !*
La documentation vivante et l'historique détaillé du projet se trouvent dans le coffre Obsidian sous :
`Perso/Projets/Informatique/LLM sur 3DS/`

- **`Brief du projet LLM sur 3DS.md`** : cahier des charges d'origine et découpage en briques (0 à 6).
- **`Points ouverts - LLM sur 3DS.md`** : état d'avancement global, setup Windows et feuille de route V2.
- **`Journal des modèles et entraînements - LLeMon.md`** : **lecture indispensable avant tout travail ML** — consigne chaque modèle produit (`M0`, `M1a`, `M1b/V1`, `M2.0`), ses hyperparamètres, ses scores de benchmark et l'analyse détaillée des succès/échecs.
- **`Debug CIA - Crash swkbd et hang Old 3DS.md`** : historique complet du debug ExHeader / RSF / `makerom` et compromis actuels.
- **`Setup Windows - LLM sur 3DS.md`** : notes spécifiques à la compilation sous Windows (devkitPro / MSYS2).

> **Règle Obsidian :** Penser à mettre ces notes à jour après chaque étape importante ou découverte technique (en utilisant toujours le jeton `ifMatch` avec `vault_patch` pour ne pas écraser une modification manuelle de l'utilisateur).

### B. Serveur LLM local (`LM Studio` sur le PC `WHITEPOWER`)
- **API OpenAI locale :** `http://192.168.1.117:1234` (utilisée par `training/curate_and_generate.py`, 100 % bibliothèque standard Python pour qu'aucune donnée privée ne quitte le réseau local).
- **Choix des modèles :**
  - `gemma-3-12b-it` : privilégié pour la génération synthétique et la réécriture stylistique en français (beaucoup plus naturel).
  - `qwen3-30b-a3b` : rapide pour le tri extractif (`curate`), ajouter `/no_think` (déjà géré par le script).
- **Piège connu LM Studio / `llama.cpp` :** Ne jamais demander `</s>` comme balise de fin dans un prompt (traité comme token EOS qui coupe la génération au 1er bloc) ; toujours utiliser `<dialogue>...</dialogue>`.

### C. Google Colab GPU (skill `colab-operator` — `/home/tocram/.local/bin/colab`)
- Toujours relire la skill `colab-operator` avant d'utiliser le CLI `colab`.
- **Bonnes pratiques & pièges Colab T4 :**
  1. Toujours nommer la session (`colab new -s <nom> --gpu T4`) et passer `--timeout 1800` avec un *heartbeat* stdout toutes les ~12 s pour éviter les déconnexions websocket silencieuses.
  2. **Piège PyTorch sur Tesla T4 (`sm_75`) :** `torch.cuda.is_bf16_supported()` renvoie `True` via émulation logicielle très lente. Toujours vérifier `torch.cuda.get_device_capability()[0] >= 8` pour n'activer `bfloat16` que sur Ampere+, et utiliser **`torch.float16` + `GradScaler`** sur T4 (gain ×3 à ×8 via les Tensor Cores matériels).
  3. Supprimer tout fichier de fine-tuning de `/content` dès la fin du run et **couper immédiatement la VM (`colab stop -s <nom>`)** sitôt les artefacts téléchargés dans `models/`.

### D. Commandes de build locales
```bash
# Runner PC Linux (validation rapide, benchmark et parité C/Python)
make pc
./build_pc/llemon_pc models/model_fr_q8.bin -z models/tok2048_fr.bin -c -t 0.5 -i "Salut !"

# Binaires Nintendo 3DS (.3dsx + .smdh + .cia installable FBI)
make        # produit 3ds-llm.3dsx
make cia    # produit 3ds-llm.cia (utilise packaging/icon.png, banner.png, audio.wav optionnel)
```
*(Note environnement sandbox Linux : l'accès à `/opt/devkitpro`, `.git/index.lock`, `~/.config/colab-cli` et au LAN `192.168.1.117` nécessite `BypassSandbox: true` si le mode sandboxé standard échoue.)*

---

## 4. Architecture & Invariants Techniques à respecter

```text
├── Makefile                    # Build dual : cible PC (`make pc`) et cibles 3DS (`make`, `make cia`)
├── packaging/                  # Assets 3DS : icon.png (48x48), banner.png (256x128), llemon.rsf
├── source/
│   ├── main.c                  # UI double écran, détection Old/New 3DS, swkbd, KV multi-tours, switch [SELECT]
│   ├── console_utf8.h/.c       # Transcodeur streaming UTF-8 -> CP437 pour la police bitmap 8x8 libctru
│   ├── llm_engine.h/.c         # Moteur Llama C11 (FP32 v0 + INT8 Q8_0 v2 "ak42", SIMD ARMv6K, threads LightEvent)
│   └── tokenizer.h/.c          # Tokenizer BPE SentencePiece (supporte ChatV1 texte et ChatV2 <|user|>/<|assistant|>/<|end|>)
├── tools/
│   └── run_pc.c                # CLI PC partageant exactement les mêmes sources C que la 3DS
└── training/
    ├── model.py                # Architecture PyTorch alignée bit-pour-bit avec source/llm_engine.c
    ├── prepare_data.py         # Corpus HF (TinyStories / MaxLSB/LeCarnet), BPE SentencePiece, export .bin/.npz masqué
    ├── curate_and_generate.py  # Pipeline local LM Studio (curate, analyze-style, soften, generate, generate-qa, assemble)
    ├── parse_exports.py        # Parsing & anonymisation locale d'exports SMS/MMS XML et Messenger JSON
    ├── train.py                # Entraînement PyTorch AMP (pré-entraînement flux .bin & fine-tuning isolé loss-masked .npz)
    └── export.py               # Export FP32 (v0) et quantification symétrique INT8 Q8_0 (v2, GS=64)
```

### Invariants matériels & logiciels critiques
1. **Écrans & Texte 3DS (`console_utf8.c`, `main.c`) :**
   - `GFX_TOP` = 50×30 caractères (streaming), `GFX_BOTTOM` = **40×30 caractères** (dashboard : garder chaque ligne ≤ 39 colonnes visibles et ≤ 25 lignes totales pour empêcher tout défilement).
   - Les glyphes CP437 `0xAE`/`0xAF` de `default_font_bin` s'affichent mal sur 3DS → `«` et `»` sont volontairement convertis en `"`. Les emojis courants sont normalisés en ASCII (`:)`, `:D`, `xD`, `<3`) côté dataset.
2. **SIMD ARMv6K & Multithreading (`llm_engine.c`) :**
   - Produit matriciel `Q8_0` vectorisé sur ARM11 via `sxtb16` + `smlad` (déroulé ×2).
   - Sur **Old 3DS**, le Cœur 1 (*Syscore* partagé à 30 % avec l'OS) ralentit légèrement les petits matmuls `192×192` à cause des préemptions : le moteur démarre donc en **Mono par défaut sur Old 3DS** et en **Multi sur New 3DS** (Cœur 2 dédié à 100 %), tout en laissant la bascule manuelle sur `[Gauche/Droite]`.
3. **Packaging `.cia` (`Makefile`) :**
   - Toujours conserver **`-desc SDApp:5`** dans l'appel `makerom` sur `master` : c'est ce qui garantit le boot sur Old 3DS retail et le fonctionnement de l'applet clavier `swkbd` sur Azahar et console réelle.
   - Les expérimentations `SystemMode: 80MB` (Old 3DS) et flags natifs New 3DS (`124MB` / `804MHz` / `Core2` sans Luma3DS) se feront à part sur une branche `dev`.
4. **Alignement Tokenizer & Leçon des tokens spéciaux (`tokenizer.c`, `prepare_data.py`) :**
   - En **ChatV1**, le prompt finit par `"LLeMon:"` **sans espace final** (en SentencePiece, l'espace `▁` est attaché au premier mot généré).
   - En **ChatV2** (`<|user|>`, `<|assistant|>`, `<|end|>`), `tokenizer.c` découpe explicitement sur ces balises et encode chaque segment texte avec le même préfixe d'espace factice que `sp.encode(msg)`.
   - **Invariant ML fondamental :** Avec `shared_weights=True`, ne **jamais** introduire des tokens spéciaux uniquement au moment d'un court fine-tuning loss-masked : absents du pré-entraînement, leurs vecteurs sont repoussés par le `softmax` dans la zone « morte » (`norme L2 ~1.69` comme `<unk>` contre `~1.01` pour les tokens actifs), ce qui empêche les têtes d'attention de lire la question. Toujours vérifier que les normes L2 de `<|user|>`, `<|assistant|>` et `<|end|>` convergent vers `~1.0`.
5. **Sélecteur de modèles (`[SELECT]`) & Contexte multi-tours :**
   - `[SELECT]` scanne `/3ds/llemon/*.bin` (hors `tok*.bin`) et associe automatiquement `tok<V>_fr.bin` aux modèles `*_fr*.bin`, `tok<V>_en.bin` aux `*_en*.bin`, et `tok<V>.bin` par défaut.
   - La fenêtre `rep_tokens[64]` de `repetition_penalty` (`1.15`, `top_p = 0.85`) persiste dans `AppState` à travers les tours d'un même fil multi-tours et se vide avec `[X]`.

---

*Rédigé et signé avec soin par **Gemini (Antigravity)** aux côtés d'**Anchorwave** — pour que chaque octet de nos 2,40 Mo sur ARM11 compte vraiment. 🍋*
