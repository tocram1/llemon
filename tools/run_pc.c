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
        "  -t <float>   Température (0.0 = greedy, défaut: 0.8)\n"
        "  -p <float>   Top-P nucleus sampling (défaut: 0.9)\n"
        "  -s <int>     Graine aléatoire (défaut: horloge)\n",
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
    float       temperature     = 0.8f;
    float       topp            = 0.9f;
    uint64_t    seed            = (uint64_t)time(NULL);

    for (int i = 2; i < argc; i += 2) {
        if (i + 1 >= argc || argv[i][0] != '-' || strlen(argv[i]) != 2) {
            print_usage(argv[0]);
            return 1;
        }
        switch (argv[i][1]) {
            case 'z': tokenizer_path = argv[i + 1]; break;
            case 'i': prompt         = argv[i + 1]; break;
            case 'n': steps          = atoi(argv[i + 1]); break;
            case 't': temperature    = (float)atof(argv[i + 1]); break;
            case 'p': topp           = (float)atof(argv[i + 1]); break;
            case 's': seed           = (uint64_t)strtoull(argv[i + 1], NULL, 10); break;
            default:
                print_usage(argv[0]);
                return 1;
        }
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

    if (steps <= 0 || steps > c->seq_len) {
        steps = c->seq_len;
    }

    int max_prompt_tokens = (int)strlen(prompt) + 4;
    int *prompt_tokens = (int *)malloc((size_t)max_prompt_tokens * sizeof(int));
    if (!prompt_tokens) {
        fprintf(stderr, "Erreur: allocation prompt_tokens impossible\n");
        llm_sampler_free(&sampler);
        tokenizer_free(&tokenizer);
        llm_free(&model);
        return 1;
    }

    int num_prompt_tokens = 0;
    if (tokenizer_encode(&tokenizer, prompt, true, false, prompt_tokens, max_prompt_tokens, &num_prompt_tokens) != 0 ||
        num_prompt_tokens < 1) {
        fprintf(stderr, "Erreur: échec de l'encodage du prompt\n");
        free(prompt_tokens);
        llm_sampler_free(&sampler);
        tokenizer_free(&tokenizer);
        llm_free(&model);
        return 1;
    }

    double t_start = 0.0;
    int token = prompt_tokens[0];
    int pos   = 0;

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
        }
        pos++;

        /* Arrêt sur BOS/EOS après le prompt */
        if (pos >= num_prompt_tokens && (next == 1 || next == 2)) {
            break;
        }

        const char *piece = tokenizer_decode(&tokenizer, token, next);
        safe_print_piece(piece);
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
