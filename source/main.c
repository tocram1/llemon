#include <3ds.h>
#include <ctype.h>
#include <dirent.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "console_utf8.h"
#include "llm_engine.h"
#include "tokenizer.h"

/* 256 caractères max en UTF-8 (~768 octets) */
#define PROMPT_MAX_CHARS 256
#define PROMPT_BUF_SIZE  768
#define PATH_BUF_SIZE    256
#define MAX_SD_MODELS    16

/* Dossiers scannés sur la carte SD pour trouver tous les modèles disponibles */
static const char *const kModelDirs[] = {
    "sdmc:/3ds/llemon",
    "sdmc:/3ds/mini_llm",
};

static const float kTempPresets[] = { 0.0f, 0.5f, 0.8f, 1.0f };
static const int   kStepPresets[] = { 64, 128, 160, 256 };

typedef struct {
    bool is_new3ds;
    u32  syscore_limit_pct;
    u32  app_ram_total_bytes;
    u32  app_ram_free_bytes;
    u32  linear_free_bytes;
    u32  mem_layout_id;
} HardwareInfo;

typedef struct {
    PrintConsole top_console;
    PrintConsole bottom_console;
    HardwareInfo hw;
    LlmModel     model;
    Tokenizer    tokenizer;
    bool         model_loaded;
    char         model_name[64];
    char         model_dir[PATH_BUF_SIZE];
    char         sd_models[MAX_SD_MODELS][PATH_BUF_SIZE];
    int          sd_model_count;
    int          sd_model_idx;
    int          temp_idx;
    int          steps_idx;
    bool         mt_enabled;
    bool         chat_mode;
    int          ctx_pos;
    int          rep_tokens[LLM_REP_WINDOW];
    int          rep_count;
    int          rep_head;
    double       last_tok_s;
    int          last_gen_tokens;
} AppState;

static void detect_and_configure_hardware(HardwareInfo *hw)
{
    memset(hw, 0, sizeof(*hw));

    if (R_FAILED(APT_CheckNew3DS(&hw->is_new3ds))) {
        hw->is_new3ds = false;
    }

    if (hw->is_new3ds) {
        /* Débloque les 804 MHz + le cache L2 de 2 Mo sur New 3DS / New 2DS XL */
        osSetSpeedupEnable(true);
    }

    APT_SetAppCpuTimeLimit(30);
    if (R_FAILED(APT_GetAppCpuTimeLimit(&hw->syscore_limit_pct))) {
        hw->syscore_limit_pct = 0;
    }

    hw->app_ram_total_bytes = osGetMemRegionSize(MEMREGION_APPLICATION);
    u32 app_ram_used        = osGetMemRegionUsed(MEMREGION_APPLICATION);
    hw->app_ram_free_bytes  = (app_ram_used <= hw->app_ram_total_bytes)
                                  ? (hw->app_ram_total_bytes - app_ram_used)
                                  : 0;
    hw->linear_free_bytes   = linearSpaceFree();
    hw->mem_layout_id       = osGetApplicationMemType();
}

static bool file_exists(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        return false;
    }
    fclose(f);
    return true;
}

static void extract_dir_and_name(const char *full_path, char *dir_out, size_t dir_sz, char *name_out, size_t name_sz)
{
    const char *slash = strrchr(full_path, '/');
    if (slash) {
        size_t dlen = (size_t)(slash - full_path);
        if (dlen >= dir_sz) {
            dlen = dir_sz - 1;
        }
        memcpy(dir_out, full_path, dlen);
        dir_out[dlen] = '\0';
        snprintf(name_out, name_sz, "%s", slash + 1);
    } else {
        snprintf(dir_out, dir_sz, ".");
        snprintf(name_out, name_sz, "%s", full_path);
    }
}

static void reset_conversation(AppState *app)
{
    app->ctx_pos   = 0;
    app->rep_count = 0;
    app->rep_head  = 0;
    if (app->model_loaded) {
        llm_reset_cache(&app->model);
    }
}

static void unload_model(AppState *app)
{
    app->ctx_pos   = 0;
    app->rep_count = 0;
    app->rep_head  = 0;
    if (app->model_loaded) {
        tokenizer_free(&app->tokenizer);
        llm_free(&app->model);
        app->model_loaded = false;
        app->model_name[0] = '\0';
    }
}

static bool is_model_bin_filename(const char *name)
{
    if (!name || name[0] == '.') {
        return false;
    }
    size_t len = strlen(name);
    if (len <= 4 || strcasecmp(name + len - 4, ".bin") != 0) {
        return false;
    }
    /* Ignore les fichiers de tokenizer (tok2048.bin, tok2048_fr.bin, tokenizer.bin...) */
    if (strncasecmp(name, "tok", 3) == 0) {
        return false;
    }
    return true;
}

static int model_sort_rank(const char *full_path)
{
    const char *base = strrchr(full_path, '/');
    base = base ? (base + 1) : full_path;

    if (strcasecmp(base, "model_fr_q8.bin") == 0 || strcasecmp(base, "model_v2_fr_q8.bin") == 0) return 0;
    if (strcasecmp(base, "model_en_q8.bin") == 0 || strcasecmp(base, "model_v2_en_q8.bin") == 0) return 1;
    if (strcasecmp(base, "model_q8.bin") == 0) return 2;
    if (strcasecmp(base, "model_v1_q8.bin") == 0) return 3;
    if (strstr(base, "_q8.bin") != NULL) return 4;
    if (strncasecmp(base, "model", 5) == 0) return 5;
    return 6;
}

static int compare_model_paths(const void *a, const void *b)
{
    const char *pa = (const char *)a;
    const char *pb = (const char *)b;
    int ra = model_sort_rank(pa);
    int rb = model_sort_rank(pb);
    if (ra != rb) {
        return ra - rb;
    }
    return strcasecmp(pa, pb);
}

static int scan_sd_models(AppState *app)
{
    app->sd_model_count = 0;
    size_t n_dirs = sizeof(kModelDirs) / sizeof(kModelDirs[0]);

    for (size_t d = 0; d < n_dirs && app->sd_model_count < MAX_SD_MODELS; d++) {
        DIR *dir = opendir(kModelDirs[d]);
        if (!dir) {
            continue;
        }
        struct dirent *ent;
        while ((ent = readdir(dir)) != NULL && app->sd_model_count < MAX_SD_MODELS) {
            if (!is_model_bin_filename(ent->d_name)) {
                continue;
            }
            snprintf(
                app->sd_models[app->sd_model_count],
                PATH_BUF_SIZE,
                "%s/%s",
                kModelDirs[d],
                ent->d_name
            );
            app->sd_model_count++;
        }
        closedir(dir);
    }

    if (app->sd_model_count > 1) {
        qsort(app->sd_models, (size_t)app->sd_model_count, PATH_BUF_SIZE, compare_model_paths);
    }
    return app->sd_model_count;
}

static void resolve_tokenizer_path(
    const char *model_dir,
    const char *model_name,
    int32_t vocab_size,
    char *out_path,
    size_t out_sz
)
{
    /* Associe automatiquement tok<V>_fr.bin / tok<V>_en.bin / tok<V>_v1.bin au modèle correspondant */
    const char *variant_suffix = NULL;
    if (strstr(model_name, "_fr") != NULL || strstr(model_name, "_FR") != NULL) {
        variant_suffix = "_fr";
    } else if (strstr(model_name, "_en") != NULL || strstr(model_name, "_EN") != NULL) {
        variant_suffix = "_en";
    } else if (strstr(model_name, "_v1") != NULL || strstr(model_name, "_V1") != NULL) {
        variant_suffix = "_v1";
    }

    if (variant_suffix) {
        snprintf(out_path, out_sz, "%s/tok%" PRId32 "%s.bin", model_dir, vocab_size, variant_suffix);
        if (file_exists(out_path)) {
            return;
        }
    }

    snprintf(out_path, out_sz, "%s/tok%" PRId32 ".bin", model_dir, vocab_size);
    if (file_exists(out_path)) {
        return;
    }

    snprintf(out_path, out_sz, "%s/tokenizer.bin", model_dir);
}

static bool load_model_from_sd(AppState *app, bool cycle_next)
{
    char prev_path[PATH_BUF_SIZE + 68];
    prev_path[0] = '\0';
    if (app->model_loaded && app->model_name[0] != '\0') {
        snprintf(prev_path, sizeof(prev_path), "%s/%s", app->model_dir, app->model_name);
    }

    unload_model(app);
    scan_sd_models(app);

    consoleSelect(&app->top_console);

    if (app->sd_model_count <= 0) {
        console_printf_utf8(
            CONSOLE_RED "[SD] Aucun modèle trouvé.\n" CONSOLE_RESET
            "Placez sur votre carte SD dans /3ds/llemon/ :\n"
            "  model_fr_q8.bin + tok2048_fr.bin (V2 FR)\n"
            "  ou model_v1_q8.bin + tok2048.bin (V1)\n"
            "Puis appuyez sur [SELECT] pour charger.\n\n"
        );
        return false;
    }

    int target_idx = 0;
    if (prev_path[0] != '\0') {
        for (int i = 0; i < app->sd_model_count; i++) {
            if (strcmp(app->sd_models[i], prev_path) == 0) {
                target_idx = cycle_next ? ((i + 1) % app->sd_model_count) : i;
                break;
            }
        }
    } else if (cycle_next) {
        target_idx = (app->sd_model_idx + 1) % app->sd_model_count;
    }
    app->sd_model_idx = target_idx;

    const char *found_model = app->sd_models[target_idx];
    extract_dir_and_name(found_model, app->model_dir, sizeof(app->model_dir), app->model_name, sizeof(app->model_name));
    console_printf_utf8(
        CONSOLE_CYAN "[SD] Chargement (%d/%d) : %s...\n" CONSOLE_RESET,
        target_idx + 1, app->sd_model_count, app->model_name
    );
    gfxFlushBuffers();
    gfxSwapBuffers();

    TickCounter load_tc;
    osTickCounterStart(&load_tc);

    if (llm_load(&app->model, found_model) != 0) {
        console_printf_utf8(CONSOLE_RED "[Erreur] Échec de llm_load(%s)\n" CONSOLE_RESET, found_model);
        return false;
    }

    char tok_path[PATH_BUF_SIZE + 32];
    resolve_tokenizer_path(app->model_dir, app->model_name, app->model.config.vocab_size, tok_path, sizeof(tok_path));

    if (tokenizer_load(&app->tokenizer, tok_path, app->model.config.vocab_size) != 0) {
        console_printf_utf8(
            CONSOLE_RED "[Erreur] Tokenizer introuvable ou invalide :\n  %s\n" CONSOLE_RESET,
            tok_path
        );
        llm_free(&app->model);
        return false;
    }

    osTickCounterUpdate(&load_tc);
    double load_s = osTickCounterRead(&load_tc) / 1000.0;

    const char *tok_base = strrchr(tok_path, '/');
    tok_base = tok_base ? (tok_base + 1) : tok_path;
    bool is_v2_chat = tokenizer_has_chat_tokens(&app->tokenizer);

    app->model_loaded = true;
    console_printf_utf8(
        CONSOLE_GREEN "[OK] Prêt en %.2f s !" CONSOLE_RESET " (%s, chat %s)\n\n",
        load_s, tok_base, is_v2_chat ? "V2 <|tags|>" : "V1 texte"
    );
    return true;
}

static void draw_bottom_dashboard(AppState *app)
{
    consoleSelect(&app->bottom_console);
    consoleClear();
    console_utf8_reset();

    console_printf_utf8(CONSOLE_CYAN "=== LLeMon v0.6 (Q8_0 + MT) ===========" CONSOLE_RESET "\n");
    if (app->hw.is_new3ds) {
        console_printf_utf8(CONSOLE_GREEN "New 3DS (804 MHz + 2 Mo L2)" CONSOLE_RESET "\n");
    } else {
        console_printf_utf8(CONSOLE_YELLOW "Old 3DS / 2DS (268 MHz)" CONSOLE_RESET "\n");
    }

    console_printf_utf8(
        "RAM: %.1f Mo lin | Sys: %lu%% | M%lu\n",
        (double)linearSpaceFree() / (1024.0 * 1024.0),
        (unsigned long)app->hw.syscore_limit_pct,
        (unsigned long)app->hw.mem_layout_id
    );
    console_printf_utf8("---------------------------------------\n");

    if (app->model_loaded) {
        const LlmConfig *c = &app->model.config;
        bool is_v2 = tokenizer_has_chat_tokens(&app->tokenizer);
        if (app->sd_model_count > 1) {
            console_printf_utf8(
                "Modèle : " CONSOLE_GREEN "%-20.20s" CONSOLE_RESET " (%d/%d)\n",
                app->model_name, app->sd_model_idx + 1, app->sd_model_count
            );
        } else {
            console_printf_utf8("Modèle : " CONSOLE_GREEN "%s" CONSOLE_RESET "\n", app->model_name);
        }
        if (app->model.is_quantized) {
            console_printf_utf8(
                "Format : " CONSOLE_GREEN "Q8_0 (GS=%" PRId32 ")" CONSOLE_RESET " [ARMv6|%s]\n",
                app->model.group_size,
                is_v2 ? "ChatV2" : "ChatV1"
            );
        } else {
            console_printf_utf8("Format : " CONSOLE_YELLOW "FP32" CONSOLE_RESET " [%s]\n", is_v2 ? "ChatV2" : "ChatV1");
        }
        console_printf_utf8(
            "Arch   : d%" PRId32 " L%" PRId32 " H%" PRId32 "/%" PRId32 " V%" PRId32 " S%" PRId32 "\n",
            c->dim, c->n_layers, c->n_heads, c->n_kv_heads, c->vocab_size, c->seq_len
        );
        console_printf_utf8(
            "Poids  : %.2f Mo | KV: %.2f Mo\n",
            (double)app->model.weights_bytes / (1024.0 * 1024.0),
            (double)app->model.state_bytes / (1024.0 * 1024.0)
        );
    } else {
        console_printf_utf8("Modèle : " CONSOLE_RED "Non chargé" CONSOLE_RESET "\n");
    }

    console_printf_utf8("---------------------------------------\n");
    console_printf_utf8(
        "Mode   : " CONSOLE_GREEN "%-14s" CONSOLE_RESET "   [B menu]\n",
        app->chat_mode ? "Chat LLeMon" : "Complétion"
    );
    if (app->model_loaded && app->chat_mode) {
        console_printf_utf8(
            "Ctx    : " CONSOLE_CYAN "%3d/%-3" PRId32 " tok" CONSOLE_RESET "  [X nouv. fil]\n",
            app->ctx_pos, app->model.config.seq_len
        );
    }
    float temp = kTempPresets[app->temp_idx];
    int steps  = kStepPresets[app->steps_idx];
    if (temp <= 0.0f) {
        console_printf_utf8("Temp   : " CONSOLE_YELLOW "0.0 (Greedy)" CONSOLE_RESET "  [Haut/Bas]\n");
    } else {
        console_printf_utf8("Temp   : " CONSOLE_YELLOW "%.1f (P.85 R1.15)" CONSOLE_RESET " [H/B]\n", temp);
    }
    console_printf_utf8("MaxTok : " CONSOLE_YELLOW "%-3d" CONSOLE_RESET "           [L / R]\n", steps);
    console_printf_utf8(
        "Threads: " CONSOLE_YELLOW "%d/%d (%s)" CONSOLE_RESET "   [Gauche/Droite]\n",
        llm_threads_get_count(),
        llm_threads_get_max_count(),
        app->mt_enabled ? "Multi" : "Mono "
    );

    if (app->last_gen_tokens > 0) {
        console_printf_utf8(
            "Dernier: " CONSOLE_CYAN "%.2f tok/s" CONSOLE_RESET " (%d tok)\n",
            app->last_tok_s, app->last_gen_tokens
        );
    }

    console_printf_utf8("---------------------------------------\n");
    console_printf_utf8("[A] Parler à LLeMon / Prompt\n");
    console_printf_utf8("[Y] Générer libre  [B] Mode/Stop\n");
    if (app->sd_model_count > 1) {
        console_printf_utf8("[X] Nouv. fil/Eff. [SEL] Modèle suiv.\n");
    } else {
        console_printf_utf8("[X] Nouv. fil/Eff. [SEL] Recharger SD\n");
    }
    console_printf_utf8("[START] Quitter\n");

    consoleSelect(&app->top_console);
}

static void draw_top_banner(AppState *app)
{
    consoleSelect(&app->top_console);
    consoleClear();
    console_utf8_reset();
    console_printf_utf8(CONSOLE_CYAN "=== LLeMon — Mini-LLM sur Nintendo 3DS ===" CONSOLE_RESET "\n\n");
}

static void safe_print_piece(const char *piece)
{
    if (!piece || piece[0] == '\0') {
        return;
    }

    /* Filtre les octets de contrôle (notamment ESC 0x1B) pour protéger PrintConsole */
    char clean[128];
    size_t out = 0;
    for (size_t i = 0; piece[i] != '\0' && out + 1 < sizeof(clean); i++) {
        unsigned char b = (unsigned char)piece[i];
        if (b >= 0x20 || b == '\n' || b == '\t') {
            if (b != 0x7F) {
                clean[out++] = (char)b;
            }
        }
    }
    clean[out] = '\0';
    if (out > 0) {
        console_write_utf8(clean, out);
    }
}

static bool prompt_user_swkbd(char *out_buf, size_t out_buf_size)
{
    static SwkbdState swkbd;
    static SwkbdStatusData swkbd_status;
    static bool status_loaded = false;

    swkbdInit(&swkbd, SWKBD_TYPE_NORMAL, 2, PROMPT_MAX_CHARS);
    swkbdSetValidation(&swkbd, SWKBD_NOTEMPTY_NOTBLANK, 0, 0);
    swkbdSetFeatures(&swkbd, SWKBD_PREDICTIVE_INPUT | SWKBD_DEFAULT_QWERTY | SWKBD_DARKEN_TOP_SCREEN);
    swkbdSetHintText(&swkbd, "Entrez un prompt (FR / EN)...");
    swkbdSetButton(&swkbd, SWKBD_BUTTON_LEFT, "Annuler", false);
    swkbdSetButton(&swkbd, SWKBD_BUTTON_RIGHT, "Envoyer", true);
    swkbdSetStatusData(&swkbd, &swkbd_status, status_loaded, true);
    status_loaded = true;

    SwkbdButton button = swkbdInputText(&swkbd, out_buf, out_buf_size);
    return (button == SWKBD_BUTTON_RIGHT);
}

static void run_generation(AppState *app, const char *prompt)
{
    if (!app->model_loaded) {
        consoleSelect(&app->top_console);
        console_printf_utf8(CONSOLE_RED "[Erreur] Aucun modèle chargé.\n" CONSOLE_RESET);
        return;
    }

    const LlmConfig *c = &app->model.config;
    int max_steps = kStepPresets[app->steps_idx];
    if (max_steps > c->seq_len) {
        max_steps = c->seq_len;
    }

    float temperature = kTempPresets[app->temp_idx];
    uint64_t seed = svcGetSystemTick() ^ (osGetTime() << 16);

    LlmSampler sampler;
    if (llm_sampler_init(&sampler, c->vocab_size, temperature, 0.85f, seed) != 0) {
        consoleSelect(&app->top_console);
        console_printf_utf8(CONSOLE_RED "[Erreur] Mémoire insuffisante (sampler).\n" CONSOLE_RESET);
        return;
    }
    llm_sampler_set_rep_penalty(&sampler, 1.15f);

    bool is_chat_turn  = (app->chat_mode && prompt[0] != '\0');
    bool use_v2_tokens = tokenizer_has_chat_tokens(&app->tokenizer);
    bool is_followup   = (is_chat_turn && app->ctx_pos > 0);
    bool auto_reset    = false;
    char formatted_prompt[PROMPT_BUF_SIZE + 64];
    const char *effective_prompt = prompt;

    if (is_chat_turn) {
        if (use_v2_tokens) {
            snprintf(
                formatted_prompt, sizeof(formatted_prompt),
                is_followup ? "<|end|><|user|>%s<|end|><|assistant|>" : "<|user|>%s<|end|><|assistant|>",
                prompt
            );
        } else {
            snprintf(
                formatted_prompt, sizeof(formatted_prompt),
                is_followup ? "\nUser: %s\nLLeMon:" : "User: %s\nLLeMon:",
                prompt
            );
        }
        effective_prompt = formatted_prompt;
    }

    int max_prompt_tokens = (int)strlen(effective_prompt) + 8;
    int *prompt_tokens = (int *)malloc((size_t)max_prompt_tokens * sizeof(int));
    if (!prompt_tokens) {
        llm_sampler_free(&sampler);
        consoleSelect(&app->top_console);
        console_printf_utf8(CONSOLE_RED "[Erreur] Mémoire insuffisante (prompt).\n" CONSOLE_RESET);
        return;
    }

    int num_prompt_tokens = 0;
    if (tokenizer_encode(&app->tokenizer, effective_prompt, !is_followup, false, prompt_tokens, max_prompt_tokens, &num_prompt_tokens) != 0 ||
        num_prompt_tokens < 1) {
        free(prompt_tokens);
        llm_sampler_free(&sampler);
        consoleSelect(&app->top_console);
        console_printf_utf8(CONSOLE_RED "[Erreur] Échec de la tokenisation.\n" CONSOLE_RESET);
        return;
    }

    /* Si le contexte multi-tours n'a plus la place pour ce tour + une réponse complète (~48 tok),
       on repart sur un fil neuf avant de générer pour éviter de couper la phrase en plein milieu */
    int min_reply_headroom = (max_steps < 48) ? max_steps : 48;
    if (is_followup && (app->ctx_pos + num_prompt_tokens + min_reply_headroom >= c->seq_len)) {
        reset_conversation(app);
        is_followup = false;
        auto_reset  = true;
        snprintf(
            formatted_prompt, sizeof(formatted_prompt),
            use_v2_tokens ? "<|user|>%s<|end|><|assistant|>" : "User: %s\nLLeMon:",
            prompt
        );
        if (tokenizer_encode(&app->tokenizer, formatted_prompt, true, false, prompt_tokens, max_prompt_tokens, &num_prompt_tokens) != 0 ||
            num_prompt_tokens < 1) {
            free(prompt_tokens);
            llm_sampler_free(&sampler);
            consoleSelect(&app->top_console);
            console_printf_utf8(CONSOLE_RED "[Erreur] Échec de la tokenisation.\n" CONSOLE_RESET);
            return;
        }
    }

    if (!is_followup) {
        reset_conversation(app);
    } else if (app->rep_count > 0) {
        /* Conserve la fenêtre de pénalité de répétition d'un tour à l'autre dans le même fil */
        memcpy(sampler.recent_tokens, app->rep_tokens, sizeof(app->rep_tokens));
        sampler.recent_count = app->rep_count;
        sampler.recent_head  = app->rep_head;
    }

    int start_pos   = app->ctx_pos;
    int prompt_end  = start_pos + num_prompt_tokens;
    int turn_limit  = start_pos + num_prompt_tokens + max_steps;
    if (turn_limit > c->seq_len) {
        turn_limit = c->seq_len;
    }

    consoleSelect(&app->top_console);
    console_utf8_reset();
    if (auto_reset) {
        console_printf_utf8(CONSOLE_MAGENTA "[Mémoire pleine -> nouveau fil]\n" CONSOLE_RESET);
    }
    if (is_chat_turn) {
        console_printf_utf8(CONSOLE_CYAN "Vous : " CONSOLE_RESET "%s\n", prompt);
        console_printf_utf8(CONSOLE_YELLOW "LLeMon : " CONSOLE_RESET);
    } else if (prompt[0] != '\0') {
        console_printf_utf8(CONSOLE_GREEN "> " CONSOLE_RESET);
    } else {
        console_printf_utf8(CONSOLE_MAGENTA "[Libre] " CONSOLE_RESET);
    }
    gfxFlushBuffers();
    gfxSwapBuffers();

    TickCounter total_tc;
    osTickCounterStart(&total_tc);

    int token = prompt_tokens[0];
    int pos   = start_pos;
    int filled_pos = start_pos;
    bool stopped_by_user = false;
    bool first_reply_piece = true;

    while (pos < turn_limit) {
        if (!aptMainLoop()) {
            stopped_by_user = true;
            break;
        }

        hidScanInput();
        if (hidKeysDown() & KEY_B) {
            stopped_by_user = true;
            break;
        }

        float *logits = llm_forward(&app->model, token, pos);
        if (!logits) {
            break;
        }
        filled_pos = pos + 1;

        int next;
        int prompt_idx = pos - start_pos;
        if (prompt_idx < num_prompt_tokens - 1) {
            next = prompt_tokens[prompt_idx + 1];
        } else {
            next = llm_sample(&sampler, logits);
            llm_sampler_record_token(&sampler, next);
        }
        pos++;

        if (pos >= prompt_end && (next == 1 || next == 2)) {
            break;
        }
        if (is_chat_turn && pos >= prompt_end && tokenizer_is_special_chat_token(&app->tokenizer, next)) {
            break;
        }

        const char *piece = tokenizer_decode(&app->tokenizer, token, next);
        if (is_chat_turn) {
            if (pos >= prompt_end) {
                const char *nl = strchr(piece, '\n');
                if (nl) {
                    char head[128];
                    size_t hlen = (size_t)(nl - piece);
                    if (hlen > 0 && hlen < sizeof(head)) {
                        memcpy(head, piece, hlen);
                        head[hlen] = '\0';
                        const char *p = (first_reply_piece && head[0] == ' ') ? (head + 1) : head;
                        safe_print_piece(p);
                        gfxFlushBuffers();
                        gfxSwapBuffers();
                    }
                    break;
                }
                if (first_reply_piece) {
                    if (piece[0] == ' ') {
                        piece++;
                    }
                    first_reply_piece = false;
                }
                safe_print_piece(piece);
                gfxFlushBuffers();
                gfxSwapBuffers();
            }
        } else {
            safe_print_piece(piece);
            gfxFlushBuffers();
            gfxSwapBuffers();
        }

        token = next;
    }

    int gen_tokens = pos - start_pos;
    if (is_chat_turn && !stopped_by_user && filled_pos < c->seq_len) {
        app->ctx_pos   = filled_pos;
        memcpy(app->rep_tokens, sampler.recent_tokens, sizeof(app->rep_tokens));
        app->rep_count = sampler.recent_count;
        app->rep_head  = sampler.recent_head;
    } else {
        app->ctx_pos   = 0;
        app->rep_count = 0;
        app->rep_head  = 0;
    }

    osTickCounterUpdate(&total_tc);
    double elapsed_s = osTickCounterRead(&total_tc) / 1000.0;
    double tok_s = (elapsed_s > 0.0 && gen_tokens > 0) ? ((double)gen_tokens / elapsed_s) : 0.0;

    app->last_gen_tokens = gen_tokens;
    app->last_tok_s      = tok_s;

    console_printf_utf8(
        "\n" CONSOLE_CYAN "[%d tok | ctx %d/%" PRId32 " | %.2f tok/s | %.2f s%s]" CONSOLE_RESET "\n\n",
        gen_tokens, app->ctx_pos, c->seq_len, tok_s, elapsed_s,
        stopped_by_user ? " | stop" : ""
    );

    free(prompt_tokens);
    llm_sampler_free(&sampler);

    draw_bottom_dashboard(app);
}

int main(void)
{
    gfxInitDefault();

    AppState app;
    memset(&app, 0, sizeof(app));
    app.temp_idx   = 1; /* 0.5 par défaut : idéal pour des réponses chat cohérentes à 2,36M params */
    app.steps_idx  = 2; /* 160 tokens par défaut */
    app.mt_enabled = true;
    app.chat_mode  = true;

    consoleInit(GFX_TOP, &app.top_console);
    consoleInit(GFX_BOTTOM, &app.bottom_console);

    detect_and_configure_hardware(&app.hw);
    llm_threads_init(app.hw.is_new3ds);
    app.mt_enabled = (llm_threads_get_count() > 1);
    draw_top_banner(&app);
    draw_bottom_dashboard(&app);

    load_model_from_sd(&app, false);
    draw_bottom_dashboard(&app);

    char prompt_buf[PROMPT_BUF_SIZE];
    memset(prompt_buf, 0, sizeof(prompt_buf));

    const int num_temps = (int)(sizeof(kTempPresets) / sizeof(kTempPresets[0]));
    const int num_steps = (int)(sizeof(kStepPresets) / sizeof(kStepPresets[0]));

    while (aptMainLoop()) {
        hidScanInput();
        u32 kDown = hidKeysDown();

        if (kDown & KEY_START) {
            break;
        }

        if (kDown & KEY_UP) {
            app.temp_idx = (app.temp_idx + 1) % num_temps;
            draw_bottom_dashboard(&app);
        } else if (kDown & KEY_DOWN) {
            app.temp_idx = (app.temp_idx - 1 + num_temps) % num_temps;
            draw_bottom_dashboard(&app);
        }

        if (kDown & (KEY_LEFT | KEY_RIGHT)) {
            app.mt_enabled = !app.mt_enabled;
            llm_threads_set_enabled(app.mt_enabled);
            draw_bottom_dashboard(&app);
        }

        if (kDown & KEY_R) {
            app.steps_idx = (app.steps_idx + 1) % num_steps;
            draw_bottom_dashboard(&app);
        } else if (kDown & KEY_L) {
            app.steps_idx = (app.steps_idx - 1 + num_steps) % num_steps;
            draw_bottom_dashboard(&app);
        }

        if (kDown & KEY_B) {
            app.chat_mode = !app.chat_mode;
            reset_conversation(&app);
            draw_bottom_dashboard(&app);
        }

        if (kDown & KEY_X) {
            reset_conversation(&app);
            draw_top_banner(&app);
            draw_bottom_dashboard(&app);
        }

        if (kDown & KEY_SELECT) {
            load_model_from_sd(&app, true);
            draw_bottom_dashboard(&app);
        }

        if (kDown & KEY_Y) {
            run_generation(&app, "");
        }

        if (kDown & KEY_A) {
            if (prompt_user_swkbd(prompt_buf, sizeof(prompt_buf))) {
                draw_bottom_dashboard(&app);
                run_generation(&app, prompt_buf);
            } else {
                draw_bottom_dashboard(&app);
            }
        }

        gfxFlushBuffers();
        gfxSwapBuffers();
        gspWaitForVBlank();
    }

    unload_model(&app);
    llm_threads_shutdown();

    if (app.hw.is_new3ds) {
        osSetSpeedupEnable(false);
    }

    gfxExit();
    return 0;
}
