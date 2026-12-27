#ifndef LLM_ENGINE_H
#define LLM_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/**
 * En-tête binaire compatible llama2.c v0 (7 x int32 = 28 octets).
 */
typedef struct {
    int32_t dim;        /* Dimension cachée du Transformer */
    int32_t hidden_dim; /* Dimension intermédiaire du FFN SwiGLU */
    int32_t n_layers;   /* Nombre de blocs Transformer */
    int32_t n_heads;    /* Nombre de têtes d'attention (Query) */
    int32_t n_kv_heads; /* Nombre de têtes Key/Value (GQA si < n_heads) */
    int32_t vocab_size; /* Taille du vocabulaire (toujours > 0 après chargement) */
    int32_t seq_len;    /* Longueur maximale de contexte */
} LlmConfig;

/**
 * Pointeurs vers les tenseurs FP32 dans le buffer unique des poids.
 */
typedef struct {
    float *token_embedding_table; /* [vocab_size, dim] */
    float *rms_att_weight;        /* [n_layers, dim] */
    float *rms_ffn_weight;        /* [n_layers, dim] */
    float *wq;                    /* [n_layers, dim, n_heads * head_size] */
    float *wk;                    /* [n_layers, kv_dim, dim] */
    float *wv;                    /* [n_layers, kv_dim, dim] */
    float *wo;                    /* [n_layers, dim, n_heads * head_size] */
    float *w1;                    /* [n_layers, hidden_dim, dim] */
    float *w2;                    /* [n_layers, dim, hidden_dim] */
    float *w3;                    /* [n_layers, hidden_dim, dim] */
    float *rms_final_weight;      /* [dim] */
    float *wcls;                  /* [vocab_size, dim] (ou partagé avec embedding) */
} LlmWeights;

/**
 * Buffers d'activations et KV-cache alloués une seule fois au chargement.
 */
typedef struct {
    float *x;           /* [dim] activation courante */
    float *xb;          /* [dim] buffer résiduel */
    float *xb2;         /* [dim] buffer supplémentaire */
    float *hb;          /* [hidden_dim] branche gate FFN */
    float *hb2;         /* [hidden_dim] branche up FFN */
    float *q;           /* [dim] query */
    float *k;           /* [kv_dim] pointeur direct dans key_cache */
    float *v;           /* [kv_dim] pointeur direct dans value_cache */
    float *att;         /* [n_heads, seq_len] scores d'attention */
    float *logits;      /* [vocab_size] logits de sortie */
    float *key_cache;   /* [n_layers, seq_len, kv_dim] */
    float *value_cache; /* [n_layers, seq_len, kv_dim] */
    float *rope_cos;    /* [seq_len, head_size / 2] table RoPE précalculée */
    float *rope_sin;    /* [seq_len, head_size / 2] table RoPE précalculée */
} LlmRunState;

/**
 * Instance complète d'un modèle Llama FP32.
 */
typedef struct {
    LlmConfig   config;
    LlmWeights  weights;
    LlmRunState state;
    float      *weights_data;   /* Bloc contigu chargé via fread (compatible 3DS) */
    size_t      weights_bytes;  /* Taille du buffer de poids en octets */
    size_t      state_bytes;    /* Taille totale des buffers d'exécution + KV-cache */
    bool        shared_weights; /* true si weight tying actif */
} LlmModel;

/**
 * Élément utilisé pour le tri Top-P (nucleus sampling).
 */
typedef struct {
    float prob;
    int   index;
} LlmProbIndex;

/**
 * Échantillonneur (greedy si temperature == 0, sinon température + top-p).
 */
typedef struct {
    int           vocab_size;
    LlmProbIndex *probindex;
    float         temperature;
    float         topp;
    uint64_t      rng_state;
} LlmSampler;

/**
 * Charge un modèle FP32 au format binaire llama2.c v0 depuis un fichier.
 * Retourne 0 en cas de succès, -1 en cas d'erreur.
 */
int llm_load(LlmModel *model, const char *checkpoint_path);

/**
 * Libère toute la mémoire allouée par llm_load().
 */
void llm_free(LlmModel *model);

/**
 * Réinitialise le KV-cache avant une nouvelle génération.
 */
void llm_reset_cache(LlmModel *model);

/**
 * Exécute une passe avant pour un token à la position pos (0 <= pos < seq_len).
 * Retourne un pointeur vers le tableau logits[vocab_size], ou NULL si pos invalide.
 */
float *llm_forward(LlmModel *model, int token, int pos);

/**
 * Initialise le sampler (alloue le tampon de tri pour Top-P).
 * Retourne 0 en cas de succès, -1 en cas d'erreur.
 */
int llm_sampler_init(
    LlmSampler *sampler,
    int vocab_size,
    float temperature,
    float topp,
    uint64_t seed
);

/**
 * Libère la mémoire interne du sampler.
 */
void llm_sampler_free(LlmSampler *sampler);

/**
 * Tire le prochain token à partir des logits (modifie logits en place si temp > 0).
 */
int llm_sample(LlmSampler *sampler, float *logits);

#endif /* LLM_ENGINE_H */
