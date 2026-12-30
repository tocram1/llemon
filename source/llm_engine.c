#include "llm_engine.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __3DS__
#include <3ds.h>
#endif

/* -------------------------------------------------------------------------- */
/* Primitives mathématiques C pur (FP32 + Q8_0 + SIMD ARMv6K)                 */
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
 * Quantifie à la volée un vecteur d'activations FP32 en INT8 symétrique par blocs (Q8_0).
 */
static void quantize_q8(QuantizedTensor *qx, const float *restrict x, int n, int gs)
{
    int num_groups = n / gs;
    const float q_max = 127.0f;

    for (int group = 0; group < num_groups; group++) {
        const float *xg = x + (size_t)group * (size_t)gs;
        int8_t *qg      = qx->q + (size_t)group * (size_t)gs;

        float wmax = 0.0f;
        for (int i = 0; i < gs; i++) {
            float val = fabsf(xg[i]);
            if (val > wmax) {
                wmax = val;
            }
        }

        float scale = wmax / q_max;
        qx->s[group] = scale;

        if (wmax > 0.0f) {
            float inv_scale = q_max / wmax;
            for (int i = 0; i < gs; i++) {
                float scaled = xg[i] * inv_scale;
                /* Arrondi inline sans appel libm roundf() (économise ~6400 appels/token sur ARM11) */
                int q = (int)(scaled + (scaled >= 0.0f ? 0.5f : -0.5f));
                if (q > 127) q = 127;
                else if (q < -127) q = -127;
                qg[i] = (int8_t)q;
            }
        } else {
            memset(qg, 0, (size_t)gs);
        }
    }
}

/**
 * Déquantifie une seule ligne (ex: embedding d'un token) de Q8_0 vers FP32.
 */
static void dequantize_row_q8(float *restrict out, const QuantizedTensor *qt, int row, int dim, int gs)
{
    size_t elem_off  = (size_t)row * (size_t)dim;
    size_t scale_off = elem_off / (size_t)gs;
    int num_groups   = dim / gs;

    for (int g = 0; g < num_groups; g++) {
        float scale = qt->s[scale_off + (size_t)g];
        const int8_t *qg = qt->q + elem_off + (size_t)g * (size_t)gs;
        float *og        = out + (size_t)g * (size_t)gs;
        for (int i = 0; i < gs; i++) {
            og[i] = (float)qg[i] * scale;
        }
    }
}

/**
 * Produit scalaire INT8 x INT8 -> INT32.
 * Sur Nintendo 3DS (ARM11 / ARMv6K), exploite le SIMD entier 32-bit matériel :
 * SXTB16 (extraction de 2 int8 signés -> 2 int16) + SMLAD (double MAC en 1 cycle).
 */
static inline int32_t dot_i8(const int8_t *restrict a, const int8_t *restrict b, int count)
{
    int32_t acc = 0;

#if defined(__ARM_ARCH) && (__ARM_ARCH == 6) && defined(__ARM_FEATURE_SIMD32)
    int j = 0;
    /* Déroulage x2 (8 poids par itération) pour masquer la latence mémoire sur ARM11 */
    for (; j <= count - 8; j += 8) {
        uint32_t wa0, wb0, wa1, wb1;
        memcpy(&wa0, a + j,     4);
        memcpy(&wb0, b + j,     4);
        memcpy(&wa1, a + j + 4, 4);
        memcpy(&wb1, b + j + 4, 4);
        uint32_t t0, t1;
        __asm__ (
            "sxtb16 %[t0], %[wa0]\n\t"
            "sxtb16 %[t1], %[wb0]\n\t"
            "smlad  %[acc], %[t0], %[t1], %[acc]\n\t"
            "sxtb16 %[t0], %[wa0], ror #8\n\t"
            "sxtb16 %[t1], %[wb0], ror #8\n\t"
            "smlad  %[acc], %[t0], %[t1], %[acc]\n\t"
            "sxtb16 %[t0], %[wa1]\n\t"
            "sxtb16 %[t1], %[wb1]\n\t"
            "smlad  %[acc], %[t0], %[t1], %[acc]\n\t"
            "sxtb16 %[t0], %[wa1], ror #8\n\t"
            "sxtb16 %[t1], %[wb1], ror #8\n\t"
            "smlad  %[acc], %[t0], %[t1], %[acc]\n\t"
            : [acc] "+r" (acc),
              [t0]  "=&r" (t0),
              [t1]  "=&r" (t1)
            : [wa0] "r" (wa0),
              [wb0] "r" (wb0),
              [wa1] "r" (wa1),
              [wb1] "r" (wb1)
        );
    }
    for (; j <= count - 4; j += 4) {
        uint32_t wa, wb;
        memcpy(&wa, a + j, 4);
        memcpy(&wb, b + j, 4);
        uint32_t t0, t1;
        __asm__ (
            "sxtb16 %[t0], %[wa]\n\t"
            "sxtb16 %[t1], %[wb]\n\t"
            "smlad  %[acc], %[t0], %[t1], %[acc]\n\t"
            "sxtb16 %[t0], %[wa], ror #8\n\t"
            "sxtb16 %[t1], %[wb], ror #8\n\t"
            "smlad  %[acc], %[t0], %[t1], %[acc]\n\t"
            : [acc] "+r" (acc),
              [t0]  "=&r" (t0),
              [t1]  "=&r" (t1)
            : [wa]  "r" (wa),
              [wb]  "r" (wb)
        );
    }
    for (; j < count; j++) {
        acc += (int32_t)a[j] * (int32_t)b[j];
    }
#else
    for (int j = 0; j < count; j++) {
        acc += (int32_t)a[j] * (int32_t)b[j];
    }
#endif

    return acc;
}

static void matmul_fp32_range(
    float *restrict xout,
    const float *restrict x,
    const float *restrict w,
    int n,
    int start_row,
    int end_row
)
{
    for (int i = start_row; i < end_row; i++) {
        float val = 0.0f;
        const float *restrict row = w + (size_t)i * (size_t)n;
        for (int j = 0; j < n; j++) {
            val += row[j] * x[j];
        }
        xout[i] = val;
    }
}

static void matmul_q8_range(
    float *restrict xout,
    const QuantizedTensor *qx,
    const QuantizedTensor *qw,
    int n,
    int gs,
    int start_row,
    int end_row
)
{
    int n_groups = n / gs;
    const int8_t *restrict xq = qx->q;
    const float  *restrict xs = qx->s;

    for (int i = start_row; i < end_row; i++) {
        float val = 0.0f;
        size_t row_off   = (size_t)i * (size_t)n;
        const int8_t *wq = qw->q + row_off;
        const float  *ws = qw->s + (row_off / (size_t)gs);

        for (int g = 0; g < n_groups; g++) {
            int32_t ival = dot_i8(wq + (size_t)g * (size_t)gs, xq + (size_t)g * (size_t)gs, gs);
            val += (float)ival * ws[g] * xs[g];
        }
        xout[i] = val;
    }
}

/* -------------------------------------------------------------------------- */
/* Pool de threads persistant 3DS avec work-stealing atomique                 */
/* -------------------------------------------------------------------------- */

typedef struct {
    bool                   is_q8;
    float                 *xout;
    const float           *x_f32;
    const float           *w_f32;
    const QuantizedTensor *qx;
    const QuantizedTensor *qw;
    int                    group_size;
    int                    n;
    int                    d;
} MatmulJob;

static inline void execute_job_range(const MatmulJob *job, int start_row, int end_row)
{
    if (job->is_q8) {
        matmul_q8_range(job->xout, job->qx, job->qw, job->n, job->group_size, start_row, end_row);
    } else {
        matmul_fp32_range(job->xout, job->x_f32, job->w_f32, job->n, start_row, end_row);
    }
}

#ifdef __3DS__

#define MAX_3DS_WORKERS    2
#define WORKER_STACK_BYTES (16 * 1024)
#define WORKER_ROW_CHUNK   16

typedef struct {
    Thread     handle;
    LightEvent start_event;
    int        core_id;
} WorkerSlot;

typedef struct {
    WorkerSlot    workers[MAX_3DS_WORKERS];
    int           num_workers;
    bool          initialized;
    bool          enabled;
    volatile bool stop_flag;
    LightEvent    done_event;
    int           next_row;
    int           remaining_workers;
    MatmulJob     job;
} ThreadPool3DS;

static ThreadPool3DS g_pool = {0};

static void pool_run_chunks(void)
{
    const MatmulJob *job = &g_pool.job;
    int d = job->d;

    for (;;) {
        int start = __atomic_fetch_add(&g_pool.next_row, WORKER_ROW_CHUNK, __ATOMIC_RELAXED);
        if (start >= d) {
            break;
        }
        int end = start + WORKER_ROW_CHUNK;
        if (end > d) {
            end = d;
        }
        execute_job_range(job, start, end);
    }
}

static void worker_thread_main(void *arg)
{
    WorkerSlot *slot = (WorkerSlot *)arg;

    for (;;) {
        LightEvent_Wait(&slot->start_event);
        if (g_pool.stop_flag) {
            break;
        }

        pool_run_chunks();

        if (__atomic_sub_fetch(&g_pool.remaining_workers, 1, __ATOMIC_ACQ_REL) == 0) {
            LightEvent_Signal(&g_pool.done_event);
        }
    }
}

static bool try_spawn_worker(int core_id, int prio)
{
    if (g_pool.num_workers >= MAX_3DS_WORKERS) {
        return false;
    }

    WorkerSlot *slot = &g_pool.workers[g_pool.num_workers];
    slot->core_id = core_id;
    LightEvent_Init(&slot->start_event, RESET_ONESHOT);

    Thread t = threadCreate(worker_thread_main, slot, WORKER_STACK_BYTES, prio, core_id, false);
    if (!t) {
        return false;
    }

    slot->handle = t;
    g_pool.num_workers++;
    return true;
}

int llm_threads_init(bool is_new3ds)
{
    if (g_pool.initialized) {
        return 1 + g_pool.num_workers;
    }

    memset(&g_pool, 0, sizeof(g_pool));
    LightEvent_Init(&g_pool.done_event, RESET_ONESHOT);
    g_pool.stop_flag   = false;
    g_pool.enabled     = true;
    g_pool.initialized = true;

    s32 main_prio = 0x30;
    svcGetThreadPriority(&main_prio, CUR_THREAD_HANDLE);
    int syscore_prio = (main_prio < 0x3F) ? (int)(main_prio + 1) : 0x3F;

    /*
     * Sur New 3DS : on privilégie le Cœur 2 (100 % dédié app, jamais préempté par l'OS).
     * On évite d'ajouter le Cœur 1 (Syscore 30 %) en même temps car sa préemption OS
     * bloquerait les Cœurs 0 et 2 en attente sur de courts matmul Q8_0.
     * Sur Old 3DS : seul le Cœur 1 est dispo ; on le crée pour le toggle benchmark mais
     * on démarre en Mono par défaut (15+ tok/s sans attente de tranche Syscore).
     */
    bool has_core2 = false;
    if (is_new3ds) {
        has_core2 = try_spawn_worker(2, (int)main_prio);
    }
    if (!has_core2) {
        try_spawn_worker(1, syscore_prio);
    }
    g_pool.enabled = has_core2;

    return 1 + g_pool.num_workers;
}

void llm_threads_shutdown(void)
{
    if (!g_pool.initialized) {
        return;
    }

    g_pool.stop_flag = true;
    __dmb();

    for (int w = 0; w < g_pool.num_workers; w++) {
        LightEvent_Signal(&g_pool.workers[w].start_event);
    }
    for (int w = 0; w < g_pool.num_workers; w++) {
        if (g_pool.workers[w].handle) {
            threadJoin(g_pool.workers[w].handle, U64_MAX);
            threadFree(g_pool.workers[w].handle);
            g_pool.workers[w].handle = NULL;
        }
    }

    g_pool.num_workers = 0;
    g_pool.initialized = false;
}

void llm_threads_set_enabled(bool enabled)
{
    g_pool.enabled = enabled;
}

int llm_threads_get_count(void)
{
    if (!g_pool.initialized || !g_pool.enabled) {
        return 1;
    }
    return 1 + g_pool.num_workers;
}

int llm_threads_get_max_count(void)
{
    if (!g_pool.initialized) {
        return 1;
    }
    return 1 + g_pool.num_workers;
}

static void matmul_dispatch(const MatmulJob *job)
{
    /* Ne réveille les workers que sur les matrices assez grosses pour amortir la synchro */
    if (!g_pool.initialized || !g_pool.enabled || g_pool.num_workers == 0 ||
        job->d < 128 || (size_t)job->n * (size_t)job->d < 32768) {
        execute_job_range(job, 0, job->d);
        return;
    }

    g_pool.job = *job;
    __atomic_store_n(&g_pool.next_row, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_pool.remaining_workers, g_pool.num_workers, __ATOMIC_RELEASE);

    for (int w = 0; w < g_pool.num_workers; w++) {
        LightEvent_Signal(&g_pool.workers[w].start_event);
    }

    /* Le Cœur 0 participe directement au work-stealing */
    pool_run_chunks();

    /* Attend que tous les workers aient terminé leur dernier bloc */
    LightEvent_Wait(&g_pool.done_event);
}

#else /* PC / Linux : exécution mono-thread directe */

int llm_threads_init(bool is_new3ds)
{
    (void)is_new3ds;
    return 1;
}

void llm_threads_shutdown(void) {}

void llm_threads_set_enabled(bool enabled)
{
    (void)enabled;
}

int llm_threads_get_count(void)
{
    return 1;
}

int llm_threads_get_max_count(void)
{
    return 1;
}

static void matmul_dispatch(const MatmulJob *job)
{
    execute_job_range(job, 0, job->d);
}

#endif /* __3DS__ */

static void matmul_fp32(float *xout, const float *x, const float *w, int n, int d)
{
    MatmulJob job;
    memset(&job, 0, sizeof(job));
    job.is_q8 = false;
    job.xout  = xout;
    job.x_f32 = x;
    job.w_f32 = w;
    job.n     = n;
    job.d     = d;
    matmul_dispatch(&job);
}

static void matmul_q8(float *xout, const QuantizedTensor *qx, const QuantizedTensor *qw, int n, int d, int gs)
{
    MatmulJob job;
    memset(&job, 0, sizeof(job));
    job.is_q8      = true;
    job.xout       = xout;
    job.qx         = qx;
    job.qw         = qw;
    job.group_size = gs;
    job.n          = n;
    job.d          = d;
    matmul_dispatch(&job);
}

/* -------------------------------------------------------------------------- */
/* Allocation et chargement du modèle (FP32 v0 et Q8_0 v2)                    */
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

static int malloc_run_state(LlmRunState *s, const LlmConfig *p, bool is_quantized, int gs, size_t *out_bytes)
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

    size_t extra_q_bytes = 0;
    if (is_quantized) {
        size_t dim_g = dim / (size_t)gs;
        size_t hid_g = hidden_dim / (size_t)gs;
        s->xq.q = (int8_t *)calloc(dim, sizeof(int8_t));
        s->xq.s = (float *)calloc(dim_g, sizeof(float));
        s->hq.q = (int8_t *)calloc(hidden_dim, sizeof(int8_t));
        s->hq.s = (float *)calloc(hid_g, sizeof(float));
        if (!s->xq.q || !s->xq.s || !s->hq.q || !s->hq.s) {
            return -1;
        }
        extra_q_bytes = dim + hidden_dim + (dim_g + hid_g) * sizeof(float);
    }

    if (precompute_rope_tables(s, p) != 0) {
        return -1;
    }

    if (out_bytes) {
        size_t total_floats = 4 * dim + 2 * hidden_dim + att_sz + vocab + 2 * kv_sz + 2 * rope_sz;
        *out_bytes = total_floats * sizeof(float) + extra_q_bytes;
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

static QuantizedTensor *map_quantized_array(uint8_t **ptr, size_t n_tensors, size_t size_each, size_t gs)
{
    QuantizedTensor *arr = (QuantizedTensor *)calloc(n_tensors, sizeof(QuantizedTensor));
    if (!arr) {
        return NULL;
    }

    size_t scale_bytes = (size_each / gs) * sizeof(float);
    for (size_t i = 0; i < n_tensors; i++) {
        arr[i].q = (int8_t *)(*ptr);
        *ptr += size_each;
        arr[i].s = (float *)(*ptr);
        *ptr += scale_bytes;
    }
    return arr;
}

static int load_q8_v2(LlmModel *model, FILE *file, long file_size)
{
    if (file_size <= 256) {
        return -1;
    }

    int32_t version = 0;
    uint8_t shared_flag = 0;
    int32_t gs = 0;

    if (fread(&version, sizeof(int32_t), 1, file) != 1 || version != 2) {
        return -1;
    }
    if (fread(&model->config, sizeof(LlmConfig), 1, file) != 1) {
        return -1;
    }
    if (fread(&shared_flag, sizeof(uint8_t), 1, file) != 1 ||
        fread(&gs, sizeof(int32_t), 1, file) != 1) {
        return -1;
    }

    model->shared_weights = (shared_flag != 0);
    model->is_quantized   = true;
    model->group_size     = gs;

    if (!validate_config(&model->config)) {
        return -1;
    }

    const LlmConfig *p = &model->config;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    if (gs < 4 || (gs % 4) != 0 ||
        (p->dim % gs) != 0 || (p->hidden_dim % gs) != 0 || (kv_dim % gs) != 0) {
        return -1;
    }

    size_t dim        = (size_t)p->dim;
    size_t hidden_dim = (size_t)p->hidden_dim;
    size_t n_layers   = (size_t)p->n_layers;
    size_t kv_dim_sz  = (size_t)kv_dim;
    size_t vocab_size = (size_t)p->vocab_size;
    size_t gs_sz      = (size_t)gs;

    /* Vérification exacte de la taille attendue du payload */
    size_t rms_bytes = (2 * n_layers * dim + dim) * sizeof(float);
    size_t q_elems =
        vocab_size * dim +
        n_layers * dim * dim +
        n_layers * dim * kv_dim_sz +
        n_layers * dim * kv_dim_sz +
        n_layers * dim * dim +
        n_layers * dim * hidden_dim +
        n_layers * hidden_dim * dim +
        n_layers * dim * hidden_dim +
        (model->shared_weights ? 0 : (vocab_size * dim));
    size_t expected_payload = rms_bytes + q_elems + (q_elems / gs_sz) * sizeof(float);
    size_t actual_payload   = (size_t)file_size - 256;

    if (actual_payload < expected_payload) {
        return -1;
    }

    if (fseek(file, 256, SEEK_SET) != 0) {
        return -1;
    }

    model->raw_data = (uint8_t *)malloc(actual_payload);
    if (!model->raw_data) {
        return -1;
    }
    model->weights_bytes = actual_payload;

    if (fread(model->raw_data, 1, actual_payload, file) != actual_payload) {
        return -1;
    }

    LlmWeights *w = &model->weights;
    uint8_t *ptr = model->raw_data;

    /* 1. Poids RMSNorm en FP32 */
    w->rms_att_weight   = (float *)ptr; ptr += n_layers * dim * sizeof(float);
    w->rms_ffn_weight   = (float *)ptr; ptr += n_layers * dim * sizeof(float);
    w->rms_final_weight = (float *)ptr; ptr += dim * sizeof(float);

    /* 2. Tenseurs quantifiés Q8_0 */
    w->q_tokens.q = (int8_t *)ptr; ptr += vocab_size * dim;
    w->q_tokens.s = (float *)ptr;  ptr += (vocab_size * dim / gs_sz) * sizeof(float);

    w->q_wq = map_quantized_array(&ptr, n_layers, dim * dim, gs_sz);
    w->q_wk = map_quantized_array(&ptr, n_layers, dim * kv_dim_sz, gs_sz);
    w->q_wv = map_quantized_array(&ptr, n_layers, dim * kv_dim_sz, gs_sz);
    w->q_wo = map_quantized_array(&ptr, n_layers, dim * dim, gs_sz);
    w->q_w1 = map_quantized_array(&ptr, n_layers, dim * hidden_dim, gs_sz);
    w->q_w2 = map_quantized_array(&ptr, n_layers, hidden_dim * dim, gs_sz);
    w->q_w3 = map_quantized_array(&ptr, n_layers, dim * hidden_dim, gs_sz);

    if (!w->q_wq || !w->q_wk || !w->q_wv || !w->q_wo || !w->q_w1 || !w->q_w2 || !w->q_w3) {
        return -1;
    }

    if (model->shared_weights) {
        w->q_wcls = w->q_tokens;
    } else {
        w->q_wcls.q = (int8_t *)ptr; ptr += vocab_size * dim;
        w->q_wcls.s = (float *)ptr;  ptr += (vocab_size * dim / gs_sz) * sizeof(float);
    }

    return malloc_run_state(&model->state, p, true, gs, &model->state_bytes);
}

static int load_fp32_v0(LlmModel *model, FILE *file, long file_size)
{
    if (file_size <= (long)sizeof(LlmConfig)) {
        return -1;
    }
    rewind(file);

    if (fread(&model->config, sizeof(LlmConfig), 1, file) != 1) {
        return -1;
    }

    model->shared_weights = (model->config.vocab_size > 0);
    if (model->config.vocab_size < 0) {
        model->config.vocab_size = -model->config.vocab_size;
    }
    model->is_quantized = false;
    model->group_size   = 0;

    if (!validate_config(&model->config)) {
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

    size_t n_core =
        vocab_size * dim +
        n_layers * dim +
        n_layers * dim * dim +
        n_layers * dim * kv_dim +
        n_layers * dim * kv_dim +
        n_layers * dim * dim +
        n_layers * dim +
        n_layers * dim * hidden_dim +
        n_layers * hidden_dim * dim +
        n_layers * dim * hidden_dim +
        dim;

    size_t n_rope_legacy = seq_len * head_size;
    size_t n_wcls        = model->shared_weights ? 0 : (vocab_size * dim);

    size_t payload_bytes = (size_t)file_size - sizeof(LlmConfig);
    if (payload_bytes % sizeof(float) != 0) {
        return -1;
    }
    size_t payload_floats = payload_bytes / sizeof(float);
    if (payload_floats < n_core + n_wcls) {
        return -1;
    }

    bool has_legacy_rope = (!model->shared_weights && payload_floats >= n_core + n_rope_legacy + n_wcls);

    model->raw_data = (uint8_t *)malloc(payload_bytes);
    if (!model->raw_data) {
        return -1;
    }
    model->weights_bytes = payload_bytes;

    if (fread(model->raw_data, 1, payload_bytes, file) != payload_bytes) {
        return -1;
    }

    LlmWeights *w = &model->weights;
    float *ptr = (float *)model->raw_data;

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

    return malloc_run_state(&model->state, p, false, 0, &model->state_bytes);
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
    if (file_size <= 4) {
        fclose(file);
        return -1;
    }
    rewind(file);

    uint32_t magic = 0;
    if (fread(&magic, sizeof(uint32_t), 1, file) != 1) {
        fclose(file);
        return -1;
    }

    int rc = (magic == LLM_Q8_MAGIC)
                 ? load_q8_v2(model, file, file_size)
                 : load_fp32_v0(model, file, file_size);

    fclose(file);
    if (rc != 0) {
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

    free(model->raw_data);
    free(model->weights.q_wq);
    free(model->weights.q_wk);
    free(model->weights.q_wv);
    free(model->weights.q_wo);
    free(model->weights.q_w1);
    free(model->weights.q_w2);
    free(model->weights.q_w3);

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
    free(model->state.xq.q);
    free(model->state.xq.s);
    free(model->state.hq.q);
    free(model->state.hq.s);

    memset(model, 0, sizeof(*model));
}

void llm_reset_cache(LlmModel *model)
{
    if (!model || !model->state.key_cache || !model->state.value_cache) {
        return;
    }
    const LlmConfig *p = &model->config;
    size_t kv_dim   = (size_t)((p->dim * p->n_kv_heads) / p->n_heads);
    size_t kv_bytes = (size_t)p->n_layers * (size_t)p->seq_len * kv_dim * sizeof(float);
    memset(model->state.key_cache, 0, kv_bytes);
    memset(model->state.value_cache, 0, kv_bytes);
}

/* -------------------------------------------------------------------------- */
/* Passe avant du Transformer (FP32 et Q8_0 unifiés)                          */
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
    int gs         = model->group_size;
    bool q8        = model->is_quantized;
    float inv_sqrt_head = 1.0f / sqrtf((float)head_size);

    /* 1. Embedding du token courant dans x */
    if (q8) {
        dequantize_row_q8(s->x, &w->q_tokens, token, dim, gs);
    } else {
        const float *content_row = w->token_embedding_table + (size_t)token * (size_t)dim;
        memcpy(s->x, content_row, (size_t)dim * sizeof(float));
    }

    const float *cos_row = s->rope_cos + (size_t)pos * (size_t)half_head;
    const float *sin_row = s->rope_sin + (size_t)pos * (size_t)half_head;

    /* 2. Passage dans chaque couche Transformer */
    for (int l = 0; l < p->n_layers; l++) {
        /* 2a. RMSNorm pré-attention */
        rmsnorm(s->xb, s->x, w->rms_att_weight + (size_t)l * (size_t)dim, dim);

        /* 2b. Projections Q, K, V */
        size_t loff = (size_t)l * (size_t)p->seq_len * (size_t)kv_dim;
        s->k = s->key_cache   + loff + (size_t)pos * (size_t)kv_dim;
        s->v = s->value_cache + loff + (size_t)pos * (size_t)kv_dim;

        if (q8) {
            quantize_q8(&s->xq, s->xb, dim, gs);
            matmul_q8(s->q, &s->xq, &w->q_wq[l], dim, dim, gs);
            matmul_q8(s->k, &s->xq, &w->q_wk[l], dim, kv_dim, gs);
            matmul_q8(s->v, &s->xq, &w->q_wv[l], dim, kv_dim, gs);
        } else {
            matmul_fp32(s->q, s->xb, w->wq + (size_t)l * (size_t)dim * (size_t)dim,    dim, dim);
            matmul_fp32(s->k, s->xb, w->wk + (size_t)l * (size_t)dim * (size_t)kv_dim, dim, kv_dim);
            matmul_fp32(s->v, s->xb, w->wv + (size_t)l * (size_t)dim * (size_t)kv_dim, dim, kv_dim);
        }

        /* 2c. RoPE sur Q et K */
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
        if (q8) {
            quantize_q8(&s->xq, s->xb, dim, gs);
            matmul_q8(s->xb2, &s->xq, &w->q_wo[l], dim, dim, gs);
        } else {
            matmul_fp32(s->xb2, s->xb, w->wo + (size_t)l * (size_t)dim * (size_t)dim, dim, dim);
        }
        for (int i = 0; i < dim; i++) {
            s->x[i] += s->xb2[i];
        }

        /* 2f. RMSNorm pré-FFN */
        rmsnorm(s->xb, s->x, w->rms_ffn_weight + (size_t)l * (size_t)dim, dim);

        /* 2g. FFN SwiGLU : w2(silu(w1(xb)) * w3(xb)) */
        if (q8) {
            quantize_q8(&s->xq, s->xb, dim, gs);
            matmul_q8(s->hb,  &s->xq, &w->q_w1[l], dim, hidden_dim, gs);
            matmul_q8(s->hb2, &s->xq, &w->q_w3[l], dim, hidden_dim, gs);
        } else {
            matmul_fp32(s->hb,  s->xb, w->w1 + (size_t)l * (size_t)dim * (size_t)hidden_dim, dim, hidden_dim);
            matmul_fp32(s->hb2, s->xb, w->w3 + (size_t)l * (size_t)dim * (size_t)hidden_dim, dim, hidden_dim);
        }

        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            val *= 1.0f / (1.0f + expf(-val));
            s->hb[i] = val * s->hb2[i];
        }

        if (q8) {
            quantize_q8(&s->hq, s->hb, hidden_dim, gs);
            matmul_q8(s->xb, &s->hq, &w->q_w2[l], hidden_dim, dim, gs);
        } else {
            matmul_fp32(s->xb, s->hb, w->w2 + (size_t)l * (size_t)hidden_dim * (size_t)dim, hidden_dim, dim);
        }
        for (int i = 0; i < dim; i++) {
            s->x[i] += s->xb[i];
        }
    }

    /* 3. RMSNorm finale + projection vers le vocabulaire */
    rmsnorm(s->x, s->x, w->rms_final_weight, dim);
    if (q8) {
        quantize_q8(&s->xq, s->x, dim, gs);
        matmul_q8(s->logits, &s->xq, &w->q_wcls, dim, p->vocab_size, gs);
    } else {
        matmul_fp32(s->logits, s->x, w->wcls, dim, p->vocab_size);
    }

    return s->logits;
}

/* -------------------------------------------------------------------------- */
/* Échantillonnage (Greedy, Température, Top-P / Nucleus)                     */
/* -------------------------------------------------------------------------- */

static unsigned int random_u32(uint64_t *state)
{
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
    sampler->rep_penalty = 1.0f;
    sampler->rng_state   = (seed != 0) ? seed : 1337ULL;
    sampler->probindex   = (LlmProbIndex *)malloc((size_t)vocab_size * sizeof(LlmProbIndex));

    if (!sampler->probindex) {
        return -1;
    }
    return 0;
}

void llm_sampler_set_rep_penalty(LlmSampler *sampler, float penalty)
{
    if (!sampler) {
        return;
    }
    sampler->rep_penalty = (penalty >= 1.0f) ? penalty : 1.0f;
}

void llm_sampler_record_token(LlmSampler *sampler, int token)
{
    if (!sampler || token < 0 || token >= sampler->vocab_size) {
        return;
    }
    sampler->recent_tokens[sampler->recent_head] = token;
    sampler->recent_head = (sampler->recent_head + 1) % LLM_REP_WINDOW;
    if (sampler->recent_count < LLM_REP_WINDOW) {
        sampler->recent_count++;
    }
}

static void apply_rep_penalty(const LlmSampler *sampler, float *logits)
{
    if (sampler->rep_penalty <= 1.0f || sampler->recent_count <= 0) {
        return;
    }
    float p = sampler->rep_penalty;
    float inv_p = 1.0f / p;

    for (int i = 0; i < sampler->recent_count; i++) {
        int tok = sampler->recent_tokens[i];
        /* Ignore tokens spéciaux (<unk>, BOS, EOS) */
        if (tok <= 2 || tok >= sampler->vocab_size) {
            continue;
        }
        /* Ne pénalise chaque token unique qu'une seule fois dans la fenêtre */
        bool already_seen = false;
        for (int j = 0; j < i; j++) {
            if (sampler->recent_tokens[j] == tok) {
                already_seen = true;
                break;
            }
        }
        if (already_seen) {
            continue;
        }
        if (logits[tok] > 0.0f) {
            logits[tok] *= inv_p;
        } else {
            logits[tok] *= p;
        }
    }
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
    apply_rep_penalty(sampler, logits);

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
