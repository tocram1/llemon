#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <stdbool.h>
#include <stddef.h>

typedef struct {
    const char *str;
    int         id;
} TokenIndex;

typedef struct {
    char      **vocab;
    float      *vocab_scores;
    TokenIndex *sorted_vocab;
    int         vocab_size;
    unsigned int max_token_length;
    unsigned char byte_pieces[512]; /* 256 octets stockés sous forme de chaînes de 1 octet + '\0' */
} Tokenizer;

/**
 * Charge un fichier tokenizer au format binaire llama2.c (ex: tok512.bin, tokenizer.bin).
 * Retourne 0 en cas de succès, -1 en cas d'erreur.
 */
int tokenizer_load(Tokenizer *t, const char *path, int vocab_size);

/**
 * Libère toute la mémoire associée au tokenizer.
 */
void tokenizer_free(Tokenizer *t);

/**
 * Décode un token ID en chaîne UTF-8 (pointeur interne au tokenizer, ne pas libérer).
 * prev_token permet de gérer la suppression de l'espace initial après BOS (token 1).
 */
const char *tokenizer_decode(const Tokenizer *t, int prev_token, int token);

/**
 * Encode une chaîne UTF-8 en tableau d'identifiants de tokens via BPE.
 *
 * @param t           Tokenizer chargé.
 * @param text        Texte UTF-8 en entrée (non NULL).
 * @param bos         Si true, préfixe avec le token BOS (id 1).
 * @param eos         Si true, suffixe avec le token EOS (id 2).
 * @param tokens      Tableau de sortie alloué par l'appelant.
 * @param max_tokens  Capacité maximale du tableau tokens.
 * @param n_tokens    Nombre de tokens produits en sortie.
 * @return 0 en cas de succès, -1 en cas d'erreur (buffer trop petit ou alloc).
 */
int tokenizer_encode(
    const Tokenizer *t,
    const char *text,
    bool bos,
    bool eos,
    int *tokens,
    int max_tokens,
    int *n_tokens
);

#endif /* TOKENIZER_H */
