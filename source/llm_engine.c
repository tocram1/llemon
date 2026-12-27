#include "llm_engine.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* -------------------------------------------------------------------------- */
/* Primitives mathématiques C pur (FP32)                                      */
/* -------------------------------------------------------------------------- */

static void rmsnorm(float *o, const float *x, const float *restrict weight, int size)
{
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= (float)size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);

    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

static void softmax(float *x, int size)
{
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }

    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }

    float inv_sum = 1.0f / sum;
    for (int i = 0; i < size; i++) {
        x[i] *= inv_sum;
    }
}

/**
 * Produit matrice-vecteur : xout[d] = W[d, n] * x[n].
 * C'est le cœur chaud (~90% du temps d'exécution) qui sera quantifié en Q8_0
 * et parallélisé à la Brique 5.
 */
static void matmul(float *restrict xout, const float *restrict x, const float *restrict w, int n, int d)
{
    for (int i = 0; i < d; i++) {
        float val = 0.0f;
        const float *restrict row = w + (size_t)i * (size_t)n;
        for (int j = 0; j < n; j++) {
            val += row[j] * x[j];
        }
        xout[i] = val;
    }
}

/* -------------------------------------------------------------------------- */
/* Allocation et chargement du modèle                                         */
/* -------------------------------------------------------------------------- */

static int precompute_rope_tables(LlmRunState *s, const LlmConfig *p)
{
    int head_size = p->dim / p->n_heads;
    int half_head = head_size / 2;
    size_t table_count = (size_t)p->seq_len * (size_t)half_head;

    s->rope_cos = (float *)malloc(table_count * sizeof(float));
    s->rope_sin = (float *)malloc(table_count * sizeof(float));
    if (!s->rope_cos || !s->rope_sin) {
        return -1;
    }

    for (int pos = 0; pos < p->seq_len; pos++) {
        for (int pair = 0; pair < half_head; pair++) {
            int head_dim = pair * 2;
            float freq   = 1.0f / powf(10000.0f, (float)head_dim / (float)head_size);
            float angle  = (float)pos * freq;
            size_t idx   = (size_t)pos * (size_t)half_head + (size_t)pair;
            s->rope_cos[idx] = cosf(angle);
            s->rope_sin[idx] = sinf(angle);
        }
    }

    return 0;
}

static int malloc_run_state(LlmRunState *s, const LlmConfig *p, size_t *out_bytes)
{
    int head_size = p->dim / p->n_heads;
    int kv_dim    = (p->dim * p->n_kv_heads) / p->n_heads;
    int half_head = head_size / 2;

    size_t dim        = (size_t)p->dim;
    size_t hidden_dim = (size_t)p->hidden_dim;
    size_t att_sz     = (size_t)p->n_heads * (size_t)p->seq_len;
    size_t vocab      = (size_t)p->vocab_size;
    size_t kv_sz      = (size_t)p->n_layers * (size_t)p->seq_len * (size_t)kv_dim;
    size_t rope_sz    = (size_t)p->seq_len * (size_t)half_head;

    s->x           = (float *)calloc(dim, sizeof(float));
    s->xb          = (float *)calloc(dim, sizeof(float));
    s->xb2         = (float *)calloc(dim, sizeof(float));
    s->hb          = (float *)calloc(hidden_dim, sizeof(float));
    s->hb2         = (float *)calloc(hidden_dim, sizeof(float));
    s->q           = (float *)calloc(dim, sizeof(float));
    s->att         = (float *)calloc(att_sz, sizeof(float));
    s->logits      = (float *)calloc(vocab, sizeof(float));
    s->key_cache   = (float *)calloc(kv_sz, sizeof(float));
    s->value_cache = (float *)calloc(kv_sz, sizeof(float));

    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 ||
        !s->q || !s->att || !s->logits || !s->key_cache || !s->value_cache) {
        return -1;
    }

    if (precompute_rope_tables(s, p) != 0) {
        return -1;
    }

    if (out_bytes) {
        size_t total_floats = 4 * dim + 2 * hidden_dim + att_sz + vocab + 2 * kv_sz + 2 * rope_sz;
        *out_bytes = total_floats * sizeof(float);
    }

    return 0;
}

static bool validate_config(const LlmConfig *p)
{
    if (p->dim <= 0 || p->hidden_dim <= 0 || p->n_layers <= 0 ||
        p->n_heads <= 0 || p->n_kv_heads <= 0 || p->vocab_size <= 0 || p->seq_len <= 0) {
        return false;
    }
    if (p->dim % p->n_heads != 0) {
        return false;
    }
    if (p->n_heads % p->n_kv_heads != 0) {
        return false;
    }
    if ((p->dim / p->n_heads) % 2 != 0) {
        return false;
    }
    return true;
}

int llm_load(LlmModel *model, const char *checkpoint_path)
{
    if (!model || !checkpoint_path) {
        return -1;
    }

    memset(model, 0, sizeof(*model));

    FILE *file = fopen(checkpoint_path, "rb");
    if (!file) {
        return -1;
    }

    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        return -1;
    }
    long file_size = ftell(file);
    if (file_size <= (long)sizeof(LlmConfig)) {
        fclose(file);
        return -1;
    }
    rewind(file);

    if (fread(&model->config, sizeof(LlmConfig), 1, file) != 1) {
        fclose(file);
        return -1;
    }

    /* Convention llama2.c : vocab_size > 0 => weight tying, < 0 => wcls séparé */
    model->shared_weights = (model->config.vocab_size > 0);
    if (model->config.vocab_size < 0) {
        model->config.vocab_size = -model->config.vocab_size;
    }

    if (!validate_config(&model->config)) {
        fclose(file);
        return -1;
    }

    const LlmConfig *p = &model->config;
    size_t dim        = (size_t)p->dim;
    size_t hidden_dim = (size_t)p->hidden_dim;
    size_t n_layers   = (size_t)p->n_layers;
    size_t head_size  = (size_t)(p->dim / p->n_heads);
    size_t kv_dim     = (size_t)((p->dim * p->n_kv_heads) / p->n_heads);
    size_t vocab_size = (size_t)p->vocab_size;
    size_t seq_len    = (size_t)p->seq_len;

    /* Calcul du nombre de flottants attendus dans le fichier */
    size_t n_core =
        vocab_size * dim +                    /* token_embedding_table */
        n_layers * dim +                      /* rms_att_weight */
        n_layers * dim * dim +                /* wq */
        n_layers * dim * kv_dim +             /* wk */
        n_layers * dim * kv_dim +             /* wv */
        n_layers * dim * dim +                /* wo */
        n_layers * dim +                      /* rms_ffn_weight */
        n_layers * dim * hidden_dim +         /* w1 */
        n_layers * hidden_dim * dim +         /* w2 */
        n_layers * dim * hidden_dim +         /* w3 */
        dim;                                  /* rms_final_weight */

    size_t n_rope_legacy = seq_len * head_size; /* freq_cis_real + freq_cis_imag */
    size_t n_wcls        = model->shared_weights ? 0 : (vocab_size * dim);

    size_t payload_bytes = (size_t)file_size - sizeof(LlmConfig);
    if (payload_bytes % sizeof(float) != 0) {
        fclose(file);
        return -1;
    }
    size_t payload_floats = payload_bytes / sizeof(float);

    if (payload_floats < n_core + n_wcls) {
        fclose(file);
        return -1;
    }

    bool has_legacy_rope = (!model->shared_weights && payload_floats >= n_core + n_rope_legacy + n_wcls);

    model->weights_data = (float *)malloc(payload_bytes);
    if (!model->weights_data) {
        fclose(file);
        return -1;
    }
    model->weights_bytes = payload_bytes;

    if (fread(model->weights_data, 1, payload_bytes, file) != payload_bytes) {
        fclose(file);
        llm_free(model);
        return -1;
    }
    fclose(file);

    /* Mapping séquentiel des tenseurs dans le buffer unique */
    LlmWeights *w = &model->weights;
    float *ptr = model->weights_data;

    w->token_embedding_table = ptr; ptr += vocab_size * dim;
    w->rms_att_weight        = ptr; ptr += n_layers * dim;
    w->wq                    = ptr; ptr += n_layers * dim * dim;
    w->wk                    = ptr; ptr += n_layers * dim * kv_dim;
    w->wv                    = ptr; ptr += n_layers * dim * kv_dim;
    w->wo                    = ptr; ptr += n_layers * dim * dim;
    w->rms_ffn_weight        = ptr; ptr += n_layers * dim;
    w->w1                    = ptr; ptr += n_layers * dim * hidden_dim;
    w->w2                    = ptr; ptr += n_layers * hidden_dim * dim;
    w->w3                    = ptr; ptr += n_layers * dim * hidden_dim;
    w->rms_final_weight      = ptr; ptr += dim;

    if (has_legacy_rope) {
        ptr += n_rope_legacy;
    }
    w->wcls = model->shared_weights ? w->token_embedding_table : ptr;

    if (malloc_run_state(&model->state, p, &model->state_bytes) != 0) {
        llm_free(model);
        return -1;
    }

    return 0;
}

void llm_free(LlmModel *model)
{
    if (!model) {
        return;
    }

    free(model->weights_data);
    free(model->state.x);
    free(model->state.xb);
    free(model->state.xb2);
    free(model->state.hb);
    free(model->state.hb2);
    free(model->state.q);
    free(model->state.att);
    free(model->state.logits);
    free(model->state.key_cache);
    free(model->state.value_cache);
    free(model->state.rope_cos);
    free(model->state.rope_sin);

    memset(model, 0, sizeof(*model));
}

void llm_reset_cache(LlmModel *model)
{
    if (!model || !model->state.key_cache || !model->state.value_cache) {
        return;
    }
    const LlmConfig *p = &model->config;
    size_t kv_dim = (size_t)((p->dim * p->n_kv_heads) / p->n_heads);
    size_t kv_bytes = (size_t)p->n_layers * (size_t)p->seq_len * kv_dim * sizeof(float);
    memset(model->state.key_cache, 0, kv_bytes);
    memset(model->state.value_cache, 0, kv_bytes);
}

/* -------------------------------------------------------------------------- */
/* Passe avant du Transformer (architecture Llama : RMSNorm + RoPE + SwiGLU)  */
/* -------------------------------------------------------------------------- */

float *llm_forward(LlmModel *model, int token, int pos)
{
    const LlmConfig  *p = &model->config;
    const LlmWeights *w = &model->weights;
    LlmRunState      *s = &model->state;

    if (!model || token < 0 || token >= p->vocab_size || pos < 0 || pos >= p->seq_len) {
        return NULL;
    }

    int dim        = p->dim;
    int hidden_dim = p->hidden_dim;
    int head_size  = dim / p->n_heads;
    int half_head  = head_size / 2;
    int kv_dim     = (dim * p->n_kv_heads) / p->n_heads;
    int kv_mul     = p->n_heads / p->n_kv_heads;
    float inv_sqrt_head = 1.0f / sqrtf((float)head_size);

    /* 1. Copie de l'embedding du token courant dans x */
    const float *content_row = w->token_embedding_table + (size_t)token * (size_t)dim;
    memcpy(s->x, content_row, (size_t)dim * sizeof(float));

    const float *cos_row = s->rope_cos + (size_t)pos * (size_t)half_head;
    const float *sin_row = s->rope_sin + (size_t)pos * (size_t)half_head;

    /* 2. Passage dans chaque couche Transformer */
    for (int l = 0; l < p->n_layers; l++) {
        /* 2a. RMSNorm pré-attention */
        rmsnorm(s->xb, s->x, w->rms_att_weight + (size_t)l * (size_t)dim, dim);

        /* 2b. Projections Q, K, V (K et V directement écrits dans le KV-cache) */
        size_t loff = (size_t)l * (size_t)p->seq_len * (size_t)kv_dim;
        s->k = s->key_cache   + loff + (size_t)pos * (size_t)kv_dim;
        s->v = s->value_cache + loff + (size_t)pos * (size_t)kv_dim;

        matmul(s->q, s->xb, w->wq + (size_t)l * (size_t)dim * (size_t)dim,    dim, dim);
        matmul(s->k, s->xb, w->wk + (size_t)l * (size_t)dim * (size_t)kv_dim, dim, kv_dim);
        matmul(s->v, s->xb, w->wv + (size_t)l * (size_t)dim * (size_t)kv_dim, dim, kv_dim);

        /* 2c. RoPE (Rotary Positional Embeddings) sur Q et K */
        for (int i = 0; i < dim; i += 2) {
            int pair  = (i % head_size) >> 1;
            float fcr = cos_row[pair];
            float fci = sin_row[pair];

            float q0 = s->q[i];
            float q1 = s->q[i + 1];
            s->q[i]     = q0 * fcr - q1 * fci;
            s->q[i + 1] = q0 * fci + q1 * fcr;

            if (i < kv_dim) {
                float k0 = s->k[i];
                float k1 = s->k[i + 1];
                s->k[i]     = k0 * fcr - k1 * fci;
                s->k[i + 1] = k0 * fci + k1 * fcr;
            }
        }

        /* 2d. Multi-Head / Grouped-Query Attention */
        for (int h = 0; h < p->n_heads; h++) {
            const float *q = s->q + (size_t)h * (size_t)head_size;
            float *att     = s->att + (size_t)h * (size_t)p->seq_len;
            int kv_head    = h / kv_mul;

            for (int t = 0; t <= pos; t++) {
                const float *k = s->key_cache + loff + (size_t)t * (size_t)kv_dim + (size_t)kv_head * (size_t)head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) {
                    score += q[i] * k[i];
                }
                att[t] = score * inv_sqrt_head;
            }

            softmax(att, pos + 1);

            float *xb = s->xb + (size_t)h * (size_t)head_size;
            memset(xb, 0, (size_t)head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                const float *v = s->value_cache + loff + (size_t)t * (size_t)kv_dim + (size_t)kv_head * (size_t)head_size;
                float a = att[t];
                for (int i = 0; i < head_size; i++) {
                    xb[i] += a * v[i];
                }
            }
        }

        /* 2e. Projection de sortie d'attention + connexion résiduelle */
        matmul(s->xb2, s->xb, w->wo + (size_t)l * (size_t)dim * (size_t)dim, dim, dim);
        for (int i = 0; i < dim; i++) {
            s->x[i] += s->xb2[i];
        }

        /* 2f. RMSNorm pré-FFN */
        rmsnorm(s->xb, s->x, w->rms_ffn_weight + (size_t)l * (size_t)dim, dim);

        /* 2g. FFN SwiGLU : w2(silu(w1(xb)) * w3(xb)) */
        matmul(s->hb,  s->xb, w->w1 + (size_t)l * (size_t)dim * (size_t)hidden_dim, dim, hidden_dim);
        matmul(s->hb2, s->xb, w->w3 + (size_t)l * (size_t)dim * (size_t)hidden_dim, dim, hidden_dim);

        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            val *= 1.0f / (1.0f + expf(-val)); /* SiLU(x) = x * sigmoid(x) */
            s->hb[i] = val * s->hb2[i];
        }

        matmul(s->xb, s->hb, w->w2 + (size_t)l * (size_t)hidden_dim * (size_t)dim, hidden_dim, dim);
        for (int i = 0; i < dim; i++) {
            s->x[i] += s->xb[i];
        }
    }

    /* 3. RMSNorm finale + projection vers le vocabulaire */
    rmsnorm(s->x, s->x, w->rms_final_weight, dim);
    matmul(s->logits, s->x, w->wcls, dim, p->vocab_size);

    return s->logits;
}

/* -------------------------------------------------------------------------- */
/* Échantillonnage (Greedy, Température, Top-P / Nucleus)                     */
/* -------------------------------------------------------------------------- */

static unsigned int random_u32(uint64_t *state)
{
    /* xorshift64* */
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (unsigned int)((*state * 0x2545F4914F6CDD1DULL) >> 32);
}

static float random_f32(uint64_t *state)
{
    return (float)(random_u32(state) >> 8) / 16777216.0f;
}

static int sample_argmax(const float *probabilities, int n)
{
    int max_i = 0;
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++) {
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}

static int sample_mult(const float *probabilities, int n, float coin)
{
    float cdf = 0.0f;
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (coin < cdf) {
            return i;
        }
    }
    return n - 1;
}

static int compare_prob_desc(const void *a, const void *b)
{
    const LlmProbIndex *pa = (const LlmProbIndex *)a;
    const LlmProbIndex *pb = (const LlmProbIndex *)b;
    if (pa->prob > pb->prob) return -1;
    if (pa->prob < pb->prob) return 1;
    return 0;
}

static int sample_topp(const float *probabilities, int n, float topp, LlmProbIndex *probindex, float coin)
{
    int n0 = 0;
    const float cutoff = (1.0f - topp) / (float)(n - 1);
    for (int i = 0; i < n; i++) {
        if (probabilities[i] >= cutoff) {
            probindex[n0].index = i;
            probindex[n0].prob  = probabilities[i];
            n0++;
        }
    }
    qsort(probindex, (size_t)n0, sizeof(LlmProbIndex), compare_prob_desc);

    float cumulative_prob = 0.0f;
    int last_idx = n0 - 1;
    for (int i = 0; i < n0; i++) {
        cumulative_prob += probindex[i].prob;
        if (cumulative_prob > topp) {
            last_idx = i;
            break;
        }
    }

    float r = coin * cumulative_prob;
    float cdf = 0.0f;
    for (int i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf) {
            return probindex[i].index;
        }
    }
    return probindex[last_idx].index;
}

int llm_sampler_init(
    LlmSampler *sampler,
    int vocab_size,
    float temperature,
    float topp,
    uint64_t seed
)
{
    if (!sampler || vocab_size <= 0) {
        return -1;
    }

    memset(sampler, 0, sizeof(*sampler));
    sampler->vocab_size  = vocab_size;
    sampler->temperature = temperature;
    sampler->topp        = topp;
    sampler->rng_state   = (seed != 0) ? seed : 1337ULL;
    sampler->probindex   = (LlmProbIndex *)malloc((size_t)vocab_size * sizeof(LlmProbIndex));

    if (!sampler->probindex) {
        return -1;
    }
    return 0;
}

void llm_sampler_free(LlmSampler *sampler)
{
    if (!sampler) {
        return;
    }
    free(sampler->probindex);
    memset(sampler, 0, sizeof(*sampler));
}

int llm_sample(LlmSampler *sampler, float *logits)
{
    if (sampler->temperature <= 0.0f) {
        return sample_argmax(logits, sampler->vocab_size);
    }

    float inv_temp = 1.0f / sampler->temperature;
    for (int q = 0; q < sampler->vocab_size; q++) {
        logits[q] *= inv_temp;
    }
    softmax(logits, sampler->vocab_size);

    float coin = random_f32(&sampler->rng_state);
    if (sampler->topp <= 0.0f || sampler->topp >= 1.0f) {
        return sample_mult(logits, sampler->vocab_size, coin);
    }
    return sample_topp(logits, sampler->vocab_size, sampler->topp, sampler->probindex, coin);
}
