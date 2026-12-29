# LLeMon 🍋

Un **mini-LLM bilingue Français / Anglais** en C pur, conçu pour tourner directement sur **Nintendo 3DS** (Old 3DS & New 3DS) sans serveur externe.

> *Projet en cours de développement (WIP).*

## Objectif

Faire tourner un Transformer de type **Llama minimaliste** (RMSNorm, RoPE, SwiGLU, GQA, inspiré de [`llama2.c`](https://github.com/karpathy/llama2.c)) en local sur le hardware de la console :

- **Binaire unique Old 3DS / New 3DS** (`ARMv6K` + `VFPv2`)
- Détection automatique de la **New 3DS** (`APT_CheckNew3DS` + `osSetSpeedupEnable(true)` pour les 804 MHz et les 2 Mo de cache L2)
- Interface minimaliste : console texte en haut (avec transcodage UTF-8 → CP437 pour les accents français) et clavier tactile natif (`swkbd`) en bas
- Exécution **FP32** pour la validation, puis quantification **INT8 (`Q8_0`)** et multithreading pour la performance

## État d'avancement

- [x] **Brique 0 — Toolchain :** Configuration `devkitARM` / `libctru` et build `.3dsx`
- [x] **Brique 1 — UI minimale 3DS :** Détection hardware, affichage console avec accents FR, saisie via `swkbd`
- [x] **Brique 2 — Moteur d'inférence C (PC) :** Tokenizer BPE + moteur Llama FP32 validé sur Linux (`stories260K.bin`)
- [x] **Brique 3 — Entraînement FR/EN :** Corpus bilingue, tokenizer BPE 2 048 et entraînement PyTorch (~2,36M params)
- [x] **Brique 4 — Portage 3DS (V1 FP32) :** Chargement SD (`sdmc:/`) et streaming temps réel (**6,8 tok/s** sur Old 3DS)
- [x] **Brique 5 — Optimisation INT8 & Multithread :** Quantification `Q8_0` (2,40 Mo), SIMD ARMv6K (`SXTB16`/`SMLAD`) et pool de threads (**15,24 tok/s** sur Old 3DS)
- [x] **Brique 6 — Packaging `.cia` :** Package `3ds-llm.cia` via `makerom`/`bannertool` (`SystemMode: 96MB` / `SystemModeExt: 178MB` / `Core2`)

## Compilation & test

### Version PC (Linux / `gcc`)

```bash
make pc
./build_pc/llemon_pc models/model_q8.bin -z models/tok2048.bin -i "Il était une fois" -t 0.7 -p 0.9
```

### Version Nintendo 3DS (`devkitARM` + `3ds-dev`)

```bash
make
# Build du package .cia installable via FBI (nécessite makerom + bannertool) :
make cia
# Envoi en Wi-Fi vers Homebrew Launcher (NetLoader) :
make run
```

## Structure du dépôt

```text
├── Makefile            # Règles PC (gcc) et 3DS (devkitARM)
├── source/
│   ├── main.c          # Entrée 3DS, détection hardware, boucle UI (swkbd + console)
│   ├── console_utf8.*  # Transcodage UTF-8 -> CP437 pour les accents français
│   ├── llm_engine.*    # Moteur d'inférence Llama FP32 en C11 pur
│   └── tokenizer.*     # Tokenizer BPE compatible llama2.c
├── tools/
│   └── run_pc.c        # Runner CLI pour valider le moteur sur PC
├── training/           # Scripts d'entraînement PyTorch (à venir)
└── packaging/          # Configuration .cia (à venir)
```

## Auteur

Anchorwave
