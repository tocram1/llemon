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

    /* Détection automatique des tokens spéciaux de chat V2 (-1 si absents sur V1) */
    t->user_id      = str_lookup("<|user|>", t->sorted_vocab, vocab_size);
    t->assistant_id = str_lookup("<|assistant|>", t->sorted_vocab, vocab_size);
    t->end_id       = str_lookup("<|end|>", t->sorted_vocab, vocab_size);
    return 0;
}

bool tokenizer_has_chat_tokens(const Tokenizer *t)
{
    return t && t->user_id >= 0 && t->assistant_id >= 0 && t->end_id >= 0;
}

bool tokenizer_is_special_chat_token(const Tokenizer *t, int token)
{
    if (!t || token < 0) {
        return false;
    }
    return (token == t->user_id || token == t->assistant_id || token == t->end_id);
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

    /* Convention SentencePiece : supprime l'espace préfixé juste après BOS (id 1) ou un tag de rôle V2 */
    if ((prev_token == 1 || prev_token == t->user_id || prev_token == t->assistant_id) && piece[0] == ' ') {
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

/* Encode un segment de texte brut (sans balise spéciale <|...|>) via fusion BPE SentencePiece. */
static int encode_plain_segment(
    const Tokenizer *t,
    const char *seg,
    size_t seg_len,
    char *str_buffer,
    size_t buf_cap,
    int *tokens,
    int max_tokens,
    int *out_count
)
{
    int count = 0;
    if (seg_len == 0) {
        *out_count = 0;
        return 0;
    }

    /* Préfixe espace factice (convention SentencePiece utilisée par llama2.c) */
    int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
    if (dummy_prefix != -1) {
        if (count >= max_tokens) {
            return -1;
        }
        tokens[count++] = dummy_prefix;
    }

    /* Découpage initial par codepoint UTF-8 sur [seg, seg + seg_len) */
    size_t str_len = 0;
    for (size_t pos = 0; pos < seg_len; pos++) {
        char ch = seg[pos];
        if (((unsigned char)ch & 0xC0) != 0x80) {
            str_len = 0;
        }

        if (str_len + 1 >= buf_cap) {
            return -1;
        }
        str_buffer[str_len++] = ch;
        str_buffer[str_len]   = '\0';

        /* Si l'octet suivant dans le segment est une continuation UTF-8, on accumule le codepoint */
        if (pos + 1 < seg_len && ((unsigned char)seg[pos + 1] & 0xC0) == 0x80 && str_len < 4) {
            continue;
        }

        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
        if (id != -1) {
            if (count >= max_tokens) {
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

    *out_count = count;
    return 0;
}

static bool match_special_tag(const Tokenizer *t, const char *p, int *out_id, size_t *out_len)
{
    if (p[0] != '<' || p[1] != '|') {
        return false;
    }
    if (t->user_id >= 0 && strncmp(p, "<|user|>", 8) == 0) {
        *out_id  = t->user_id;
        *out_len = 8;
        return true;
    }
    if (t->assistant_id >= 0 && strncmp(p, "<|assistant|>", 13) == 0) {
        *out_id  = t->assistant_id;
        *out_len = 13;
        return true;
    }
    if (t->end_id >= 0 && strncmp(p, "<|end|>", 7) == 0) {
        *out_id  = t->end_id;
        *out_len = 7;
        return true;
    }
    return false;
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

    bool has_special = tokenizer_has_chat_tokens(t);
    const char *seg_start = text;
    const char *cur = text;

    while (*cur != '\0') {
        int special_id = -1;
        size_t special_len = 0;
        if (has_special && match_special_tag(t, cur, &special_id, &special_len)) {
            if (cur > seg_start) {
                int seg_count = 0;
                if (encode_plain_segment(
                        t, seg_start, (size_t)(cur - seg_start),
                        str_buffer, buf_cap,
                        tokens + count, max_tokens - count, &seg_count
                    ) != 0) {
                    free(str_buffer);
                    return -1;
                }
                count += seg_count;
            }
            if (count >= max_tokens) {
                free(str_buffer);
                return -1;
            }
            tokens[count++] = special_id;
            cur += special_len;
            seg_start = cur;
        } else {
            cur++;
        }
    }

    if (cur > seg_start) {
        int seg_count = 0;
        if (encode_plain_segment(
                t, seg_start, (size_t)(cur - seg_start),
                str_buffer, buf_cap,
                tokens + count, max_tokens - count, &seg_count
            ) != 0) {
            free(str_buffer);
            return -1;
        }
        count += seg_count;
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
