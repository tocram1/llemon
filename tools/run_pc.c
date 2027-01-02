#define _POSIX_C_SOURCE 199309L

#include <ctype.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "console_utf8.h"
#include "llm_engine.h"
#include "tokenizer.h"

static double now_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void safe_print_piece(const char *piece)
{
    if (!piece || piece[0] == '\0') {
        return;
    }
    /* Évite d'imprimer des octets de contrôle bruts (hors \n, \r, \t) */
    if (piece[1] == '\0') {
        unsigned char b = (unsigned char)piece[0];
        if (!(isprint(b) || isspace(b))) {
            return;
        }
    }
    console_print_utf8(piece);
    fflush(stdout);
}

static void print_usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s <model.bin> -z <tokenizer.bin> [options]\n"
        "Options:\n"
        "  -z <path>    Fichier tokenizer binaire (obligatoire)\n"
        "  -i <prompt>  Texte de prompt initial (défaut: vide)\n"
        "  -n <steps>   Nombre max de tokens à générer (défaut: seq_len)\n"
        "  -t <float>   Température (0.0 = greedy, défaut: 0.7)\n"
        "  -p <float>   Top-P nucleus sampling (défaut: 0.85)\n"
        "  -r <float>   Pénalité de répétition (défaut: 1.15, 1.0 = off)\n"
        "  -s <int>     Graine aléatoire (défaut: horloge)\n"
        "  -c           Mode chat LLeMon (formate 'User: <prompt>\\nLLeMon:' et s'arrête en fin de réplique)\n",
        prog
    );
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    const char *checkpoint_path = argv[1];
    const char *tokenizer_path  = NULL;
    const char *prompt          = "";
    int         steps           = 0;
    float       temperature     = 0.7f;
    float       topp            = 0.85f;
    float       rep_penalty     = 1.15f;
    uint64_t    seed            = (uint64_t)time(NULL);
    bool        chat_mode       = false;

    for (int i = 2; i < argc; ) {
        if (argv[i][0] != '-' || strlen(argv[i]) != 2) {
            print_usage(argv[0]);
            return 1;
        }
        if (argv[i][1] == 'c') {
            chat_mode = true;
            i += 1;
            continue;
        }
        if (i + 1 >= argc) {
            print_usage(argv[0]);
            return 1;
        }
        switch (argv[i][1]) {
            case 'z': tokenizer_path = argv[i + 1]; break;
            case 'i': prompt         = argv[i + 1]; break;
            case 'n': steps          = atoi(argv[i + 1]); break;
            case 't': temperature    = (float)atof(argv[i + 1]); break;
            case 'p': topp           = (float)atof(argv[i + 1]); break;
            case 'r': rep_penalty    = (float)atof(argv[i + 1]); break;
            case 's': seed           = (uint64_t)strtoull(argv[i + 1], NULL, 10); break;
            default:
                print_usage(argv[0]);
                return 1;
        }
        i += 2;
    }

    if (!tokenizer_path) {
        fprintf(stderr, "Erreur: précisez le tokenizer avec -z <tokenizer.bin>\n");
        return 1;
    }

    LlmModel model;
    if (llm_load(&model, checkpoint_path) != 0) {
        fprintf(stderr, "Erreur: impossible de charger le modèle '%s'\n", checkpoint_path);
        return 1;
    }

    const LlmConfig *c = &model.config;
    fprintf(stderr,
        "[LLeMon PC] Modèle chargé (%s, gs=%d) : dim=%d, hidden=%d, layers=%d, heads=%d (kv=%d), vocab=%d, seq=%d, shared=%s\n"
        "[LLeMon PC] Mémoire : poids=%.2f Mo, état+KV=%.2f Mo\n",
        model.is_quantized ? "Q8_0" : "FP32", model.group_size,
        c->dim, c->hidden_dim, c->n_layers, c->n_heads, c->n_kv_heads, c->vocab_size, c->seq_len,
        model.shared_weights ? "oui" : "non",
        (double)model.weights_bytes / (1024.0 * 1024.0),
        (double)model.state_bytes / (1024.0 * 1024.0)
    );

    Tokenizer tokenizer;
    if (tokenizer_load(&tokenizer, tokenizer_path, c->vocab_size) != 0) {
        fprintf(stderr, "Erreur: impossible de charger le tokenizer '%s'\n", tokenizer_path);
        llm_free(&model);
        return 1;
    }

    LlmSampler sampler;
    if (llm_sampler_init(&sampler, c->vocab_size, temperature, topp, seed) != 0) {
        fprintf(stderr, "Erreur: allocation sampler impossible\n");
        tokenizer_free(&tokenizer);
        llm_free(&model);
        return 1;
    }
    llm_sampler_set_rep_penalty(&sampler, rep_penalty);

    if (steps <= 0 || steps > c->seq_len) {
        steps = c->seq_len;
    }

    bool use_v2_tokens = tokenizer_has_chat_tokens(&tokenizer);
    char *formatted_prompt = NULL;
    const char *effective_prompt = prompt;
    if (chat_mode && prompt[0] != '\0') {
        size_t need = strlen(prompt) + 48;
        formatted_prompt = (char *)malloc(need);
        if (!formatted_prompt) {
            llm_sampler_free(&sampler);
            tokenizer_free(&tokenizer);
            llm_free(&model);
            return 1;
        }
        snprintf(
            formatted_prompt, need,
            use_v2_tokens ? "<|user|>%s<|end|><|assistant|>" : "User: %s\nLLeMon:",
            prompt
        );
        effective_prompt = formatted_prompt;
    }

    int max_prompt_tokens = (int)strlen(effective_prompt) + 4;
    int *prompt_tokens = (int *)malloc((size_t)max_prompt_tokens * sizeof(int));
    if (!prompt_tokens) {
        fprintf(stderr, "Erreur: allocation prompt_tokens impossible\n");
        free(formatted_prompt);
        llm_sampler_free(&sampler);
        tokenizer_free(&tokenizer);
        llm_free(&model);
        return 1;
    }

    int num_prompt_tokens = 0;
    if (tokenizer_encode(&tokenizer, effective_prompt, true, false, prompt_tokens, max_prompt_tokens, &num_prompt_tokens) != 0 ||
        num_prompt_tokens < 1) {
        fprintf(stderr, "Erreur: échec de l'encodage du prompt\n");
        free(formatted_prompt);
        free(prompt_tokens);
        llm_sampler_free(&sampler);
        tokenizer_free(&tokenizer);
        llm_free(&model);
        return 1;
    }
    free(formatted_prompt);

    if (chat_mode && prompt[0] != '\0') {
        console_printf_utf8("Vous   : %s\nLLeMon : ", prompt);
        fflush(stdout);
    }

    double t_start = 0.0;
    int token = prompt_tokens[0];
    int pos   = 0;
    bool first_reply_piece = true;

    while (pos < steps) {
        float *logits = llm_forward(&model, token, pos);
        if (!logits) {
            break;
        }

        int next;
        if (pos < num_prompt_tokens - 1) {
            next = prompt_tokens[pos + 1];
        } else {
            next = llm_sample(&sampler, logits);
            llm_sampler_record_token(&sampler, next);
        }
        pos++;

        /* Arrêt sur BOS/EOS ou token spécial de fin de tour V2 (<|end|>) après le prompt */
        if (pos >= num_prompt_tokens && (next == 1 || next == 2)) {
            break;
        }
        if (chat_mode && pos >= num_prompt_tokens && tokenizer_is_special_chat_token(&tokenizer, next)) {
            break;
        }

        const char *piece = tokenizer_decode(&tokenizer, token, next);
        if (chat_mode && prompt[0] != '\0') {
            if (pos >= num_prompt_tokens) {
                /* En mode chat, un saut de ligne marque la fin du tour de LLeMon */
                const char *nl = strchr(piece, '\n');
                if (nl) {
                    char head[128];
                    size_t hlen = (size_t)(nl - piece);
                    if (hlen > 0 && hlen < sizeof(head)) {
                        memcpy(head, piece, hlen);
                        head[hlen] = '\0';
                        const char *p = (first_reply_piece && head[0] == ' ') ? (head + 1) : head;
                        safe_print_piece(p);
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
            }
        } else {
            safe_print_piece(piece);
        }
        token = next;

        if (t_start == 0.0) {
            t_start = now_seconds();
        }
    }
    putchar('\n');

    if (pos > 1 && t_start > 0.0) {
        double elapsed = now_seconds() - t_start;
        double tok_s   = (elapsed > 0.0) ? ((double)(pos - 1) / elapsed) : 0.0;
        fprintf(stderr, "[LLeMon PC] %d tokens générés (%.1f tok/s)\n", pos, tok_s);
    }

    free(prompt_tokens);
    llm_sampler_free(&sampler);
    tokenizer_free(&tokenizer);
    llm_free(&model);
    return 0;
}
