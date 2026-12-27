#include "tokenizer.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int compare_token_index(const void *a, const void *b)
{
    const TokenIndex *ta = (const TokenIndex *)a;
    const TokenIndex *tb = (const TokenIndex *)b;
    return strcmp(ta->str, tb->str);
}

static int str_lookup(const char *str, const TokenIndex *sorted_vocab, int vocab_size)
{
    TokenIndex key;
    key.str = str;
    key.id  = 0;

    const TokenIndex *res = (const TokenIndex *)bsearch(
        &key, sorted_vocab, (size_t)vocab_size, sizeof(TokenIndex), compare_token_index
    );
    return res ? res->id : -1;
}

int tokenizer_load(Tokenizer *t, const char *path, int vocab_size)
{
    if (!t || !path || vocab_size <= 0) {
        return -1;
    }

    memset(t, 0, sizeof(*t));
    t->vocab_size = vocab_size;

    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2]     = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }

    FILE *file = fopen(path, "rb");
    if (!file) {
        return -1;
    }

    uint32_t max_len = 0;
    if (fread(&max_len, sizeof(uint32_t), 1, file) != 1 || max_len == 0 || max_len > 65536) {
        fclose(file);
        return -1;
    }
    t->max_token_length = max_len;

    t->vocab        = (char **)calloc((size_t)vocab_size, sizeof(char *));
    t->vocab_scores = (float *)calloc((size_t)vocab_size, sizeof(float));
    t->sorted_vocab = (TokenIndex *)calloc((size_t)vocab_size, sizeof(TokenIndex));
    if (!t->vocab || !t->vocab_scores || !t->sorted_vocab) {
        fclose(file);
        tokenizer_free(t);
        return -1;
    }

    for (int i = 0; i < vocab_size; i++) {
        int32_t len = 0;
        if (fread(&t->vocab_scores[i], sizeof(float), 1, file) != 1 ||
            fread(&len, sizeof(int32_t), 1, file) != 1 ||
            len < 0 || (uint32_t)len > 65536) {
            fclose(file);
            tokenizer_free(t);
            return -1;
        }

        t->vocab[i] = (char *)malloc((size_t)len + 1);
        if (!t->vocab[i]) {
            fclose(file);
            tokenizer_free(t);
            return -1;
        }

        if (len > 0 && fread(t->vocab[i], 1, (size_t)len, file) != (size_t)len) {
            fclose(file);
            tokenizer_free(t);
            return -1;
        }
        t->vocab[i][len] = '\0';

        t->sorted_vocab[i].str = t->vocab[i];
        t->sorted_vocab[i].id  = i;
    }

    fclose(file);

    qsort(t->sorted_vocab, (size_t)vocab_size, sizeof(TokenIndex), compare_token_index);
    return 0;
}

void tokenizer_free(Tokenizer *t)
{
    if (!t) {
        return;
    }

    if (t->vocab) {
        for (int i = 0; i < t->vocab_size; i++) {
            free(t->vocab[i]);
        }
        free(t->vocab);
    }
    free(t->vocab_scores);
    free(t->sorted_vocab);
    memset(t, 0, sizeof(*t));
}

const char *tokenizer_decode(const Tokenizer *t, int prev_token, int token)
{
    if (!t || !t->vocab || token < 0 || token >= t->vocab_size) {
        return "";
    }

    const char *piece = t->vocab[token];

    /* Convention SentencePiece : supprime l'espace préfixé juste après BOS (id 1) */
    if (prev_token == 1 && piece[0] == ' ') {
        piece++;
    }

    /* Tokens de repli octet brut du format SentencePiece : "<0x0A>", etc. */
    unsigned char byte_val = 0;
    if (piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' &&
        sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        return (const char *)&t->byte_pieces[byte_val * 2];
    }

    return piece;
}

int tokenizer_encode(
    const Tokenizer *t,
    const char *text,
    bool bos,
    bool eos,
    int *tokens,
    int max_tokens,
    int *n_tokens
)
{
    if (!t || !t->sorted_vocab || !text || !tokens || !n_tokens || max_tokens <= 0) {
        return -1;
    }

    /* Buffer temporaire pour concaténer deux tokens lors des fusions BPE */
    size_t buf_cap = (size_t)t->max_token_length * 2 + 4;
    char *str_buffer = (char *)malloc(buf_cap);
    if (!str_buffer) {
        return -1;
    }

    int count = 0;

    if (bos) {
        if (count >= max_tokens) {
            free(str_buffer);
            return -1;
        }
        tokens[count++] = 1;
    }

    /* Préfixe espace factice (convention SentencePiece utilisée par llama2.c) */
    if (text[0] != '\0') {
        int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
        if (dummy_prefix != -1) {
            if (count >= max_tokens) {
                free(str_buffer);
                return -1;
            }
            tokens[count++] = dummy_prefix;
        }
    }

    /* Découpage initial par codepoint UTF-8 */
    size_t str_len = 0;
    for (const char *c = text; *c != '\0'; c++) {
        if (((unsigned char)*c & 0xC0) != 0x80) {
            str_len = 0;
        }

        if (str_len + 1 >= buf_cap) {
            free(str_buffer);
            return -1;
        }
        str_buffer[str_len++] = *c;
        str_buffer[str_len]   = '\0';

        /* Si l'octet suivant est une continuation UTF-8, on accumule le codepoint complet */
        if (((unsigned char)*(c + 1) & 0xC0) == 0x80 && str_len < 4) {
            continue;
        }

        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
        if (id != -1) {
            if (count >= max_tokens) {
                free(str_buffer);
                return -1;
            }
            tokens[count++] = id;
        } else {
            /* Repli octet par octet (byte_fallback) */
            for (size_t i = 0; i < str_len; i++) {
                unsigned char b = (unsigned char)str_buffer[i];
                char hex_tok[8];
                snprintf(hex_tok, sizeof(hex_tok), "<0x%02X>", b);
                int byte_id = str_lookup(hex_tok, t->sorted_vocab, t->vocab_size);
                if (byte_id == -1 && (int)b + 3 < t->vocab_size) {
                    byte_id = (int)b + 3;
                }
                if (byte_id != -1) {
                    if (count >= max_tokens) {
                        free(str_buffer);
                        return -1;
                    }
                    tokens[count++] = byte_id;
                }
            }
        }
        str_len = 0;
    }

    /* Boucle de fusion BPE gloutonne selon le meilleur score */
    while (count >= 2) {
        float best_score = -1e10f;
        int   best_id    = -1;
        int   best_idx   = -1;

        for (int i = 0; i < count - 1; i++) {
            const char *s1 = t->vocab[tokens[i]];
            const char *s2 = t->vocab[tokens[i + 1]];
            size_t l1 = strlen(s1);
            size_t l2 = strlen(s2);
            if (l1 + l2 + 1 > buf_cap) {
                continue;
            }
            memcpy(str_buffer, s1, l1);
            memcpy(str_buffer + l1, s2, l2 + 1);

            int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                best_score = t->vocab_scores[id];
                best_id    = id;
                best_idx   = i;
            }
        }

        if (best_idx == -1) {
            break;
        }

        tokens[best_idx] = best_id;
        for (int i = best_idx + 1; i < count - 1; i++) {
            tokens[i] = tokens[i + 1];
        }
        count--;
    }

    if (eos) {
        if (count >= max_tokens) {
            free(str_buffer);
            return -1;
        }
        tokens[count++] = 2;
    }

    free(str_buffer);
    *n_tokens = count;
    return 0;
}
