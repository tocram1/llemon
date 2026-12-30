#ifndef LLM_ENGINE_H
#define LLM_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define LLM_Q8_MAGIC    0x616B3432u /* "ak42" (format llama2.c version 2) */
#define LLM_REP_WINDOW  64          /* Fenêtre de pénalité de répétition (en tokens) */

/**
 * En-tête binaire commun (7 x int32 = 28 octets).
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
 * Tenseur quantifié symétrique INT8 par blocs (Q8_0 : int8 + 1 float scale par groupe).
 */
typedef struct {
    int8_t *q; /* Valeurs quantifiées dans [-127, 127] */
    float  *s; /* Facteurs d'échelle par bloc de group_size */
} QuantizedTensor;

/**
 * Pointeurs vers les tenseurs (FP32 ou Q8_0 selon model->is_quantized).
 */
typedef struct {
    /* RMSNorm toujours en FP32 (poids minuscules et sensibles) */
    float *rms_att_weight;        /* [n_layers, dim] */
    float *rms_ffn_weight;        /* [n_layers, dim] */
    float *rms_final_weight;      /* [dim] */

    /* Poids FP32 (utilisés si !is_quantized) */
    float *token_embedding_table; /* [vocab_size, dim] */
    float *wq;                    /* [n_layers, dim, dim] */
    float *wk;                    /* [n_layers, kv_dim, dim] */
    float *wv;                    /* [n_layers, kv_dim, dim] */
    float *wo;                    /* [n_layers, dim, dim] */
    float *w1;                    /* [n_layers, hidden_dim, dim] */
    float *w2;                    /* [n_layers, dim, hidden_dim] */
    float *w3;                    /* [n_layers, hidden_dim, dim] */
    float *wcls;                  /* [vocab_size, dim] */

    /* Poids Q8_0 (utilisés si is_quantized) */
    QuantizedTensor  q_tokens;    /* [vocab_size, dim] */
    QuantizedTensor *q_wq;        /* [n_layers] de [dim * dim] */
    QuantizedTensor *q_wk;        /* [n_layers] de [kv_dim * dim] */
    QuantizedTensor *q_wv;        /* [n_layers] de [kv_dim * dim] */
    QuantizedTensor *q_wo;        /* [n_layers] de [dim * dim] */
    QuantizedTensor *q_w1;        /* [n_layers] de [hidden_dim * dim] */
    QuantizedTensor *q_w2;        /* [n_layers] de [dim * hidden_dim] */
    QuantizedTensor *q_w3;        /* [n_layers] de [hidden_dim * dim] */
    QuantizedTensor  q_wcls;      /* [vocab_size, dim] (ou alias q_tokens) */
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

    /* Tampons de quantification à la volée des activations (mode Q8_0) */
    QuantizedTensor xq; /* [dim] */
    QuantizedTensor hq; /* [hidden_dim] */
} LlmRunState;

/**
 * Instance complète d'un modèle Llama (FP32 ou Q8_0 détecté automatiquement).
 */
typedef struct {
    LlmConfig   config;
    LlmWeights  weights;
    LlmRunState state;
    uint8_t    *raw_data;       /* Bloc contigu chargé via fread (compatible 3DS) */
    size_t      weights_bytes;  /* Taille du buffer de poids en octets */
    size_t      state_bytes;    /* Taille totale des buffers d'exécution + KV-cache */
    bool        shared_weights; /* true si weight tying actif */
    bool        is_quantized;   /* true si format Q8_0 (v2), false si FP32 (v0) */
    int32_t     group_size;     /* Taille des blocs Q8_0 (ex: 64), 0 en FP32 */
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
    float         rep_penalty;
    int           recent_tokens[LLM_REP_WINDOW];
    int           recent_count;
    int           recent_head;
    uint64_t      rng_state;
} LlmSampler;

/**
 * Initialise le pool de threads persistant (sur 3DS : Cœur 0 + Cœur 1, + Cœur 2 sur New 3DS).
 * Retourne le nombre total de threads actifs (1, 2 ou 3). Sans effet sur PC (retourne 1).
 */
int llm_threads_init(bool is_new3ds);

/**
 * Termine proprement le pool de threads avant la sortie de l'application.
 */
void llm_threads_shutdown(void);

/**
 * Active ou désactive l'utilisation des workers secondaires (utile pour benchmarker 1T vs Multi).
 */
void llm_threads_set_enabled(bool enabled);

/**
 * Retourne le nombre de threads actuellement utilisés (1 si désactivé, sinon max).
 */
int llm_threads_get_count(void);

/**
 * Retourne le nombre total de threads disponibles dans le pool (1, 2 ou 3).
 */
int llm_threads_get_max_count(void);

/**
 * Charge un modèle FP32 (v0) ou INT8 Q8_0 (v2) en détectant le format automatiquement.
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
 * Configure la pénalité de répétition (1.0 = désactivée, recommandé : 1.1 à 1.2).
 */
void llm_sampler_set_rep_penalty(LlmSampler *sampler, float penalty);

/**
 * Enregistre un token récent dans la fenêtre de pénalité de répétition.
 */
void llm_sampler_record_token(LlmSampler *sampler, int token);

/**
 * Tire le prochain token à partir des logits (modifie logits en place).
 */
int llm_sample(LlmSampler *sampler, float *logits);

#endif /* LLM_ENGINE_H */
