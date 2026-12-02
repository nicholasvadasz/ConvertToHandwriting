#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

enum { WIDTH = 208, HEADS = 4, HEAD = WIDTH / HEADS, LAYERS = 8, HIDDEN_MAX = 1024, LIMIT = 256 };

typedef struct {
    const int8_t *data;
    const float *scale;
    const int32_t *sum;
    int rows, cols;
} Matrix;

typedef struct {
    Matrix q, kv, output, cross_q, cross_output, fc, fc_output;
    const float *q_norm, *k_norm, *cross_norm;
    float residual, input;
} Layer;

typedef struct {
    const float *key, *value;
    int length;
} Context;

static float sum8(__m256 value) {
    __m128 total = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    total = _mm_hadd_ps(total, total);
    total = _mm_hadd_ps(total, total);
    return _mm_cvtss_f32(total);
}

static float dot(const float *x, const float *y, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i), acc);
    float total = sum8(acc);
    for (; i < n; ++i) total += x[i] * y[i];
    return total;
}

static void project_float(const Matrix *matrix, const float *x, float *out) {
    for (int row = 0; row < matrix->rows; ++row) {
        const int8_t *weight = matrix->data + row * matrix->cols;
        __m256 a = _mm256_setzero_ps(), b = _mm256_setzero_ps();
        int col = 0;
        for (; col + 16 <= matrix->cols; col += 16) {
            const __m128i bytes = _mm_loadu_si128((const __m128i *)(weight + col));
            const __m256 lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
            const __m256 hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bytes, 8)));
            a = _mm256_fmadd_ps(lo, _mm256_loadu_ps(x + col), a);
            b = _mm256_fmadd_ps(hi, _mm256_loadu_ps(x + col + 8), b);
        }
        float total = sum8(_mm256_add_ps(a, b));
        for (; col < matrix->cols; ++col) total += weight[col] * x[col];
        out[row] = total * matrix->scale[row];
    }
}

#ifdef PENGPT_VNNI
static void project_integer(const Matrix *matrix, const float *x, float *out) {
    float max = 0;
    for (int i = 0; i < matrix->cols; ++i) max = fmaxf(max, fabsf(x[i]));
    const float scale = max / 127;
    if (!scale) {
        memset(out, 0, matrix->rows * sizeof(*out));
        return;
    }
    const float inverse = 1 / scale;
    uint8_t quantized[HIDDEN_MAX];
    for (int i = 0; i < matrix->cols; ++i) quantized[i] = (uint8_t)(128 + lrintf(x[i] * inverse));
    for (int row = 0; row < matrix->rows; ++row) {
        const int8_t *weight = matrix->data + row * matrix->cols;
        __m256i acc = _mm256_setzero_si256();
        int col = 0;
        for (; col + 32 <= matrix->cols; col += 32) {
            const __m256i a = _mm256_loadu_si256((const __m256i *)(quantized + col));
            const __m256i b = _mm256_loadu_si256((const __m256i *)(weight + col));
            acc = _mm256_dpbusd_epi32(acc, a, b);
        }
        int32_t lanes[8];
        _mm256_storeu_si256((__m256i *)lanes, acc);
        int32_t total = -128 * matrix->sum[row];
        for (int i = 0; i < 8; ++i) total += lanes[i];
        for (; col < matrix->cols; ++col) total += quantized[col] * weight[col];
        out[row] = total * (scale * matrix->scale[row]);
    }
}
#define project project_integer
#else
#define project project_float
#endif

static void normalize(float *out, const float *x, int size) {
    const float scale = 1 / sqrtf(dot(x, x, size) / size + 0x1p-23f);
    for (int i = 0; i < size; ++i) out[i] = x[i] * scale;
}

static void heads(float *q, const float *weights, const float *cos, const float *sin) {
    for (int h = 0; h < HEADS; ++h) {
        const int offset = h * HEAD;
        float *part = q + offset;
        normalize(part, part, HEAD);
        for (int d = 0; d < HEAD; ++d) part[d] *= weights[d];
        if (cos) {
            for (int d = 0; d < HEAD / 2; ++d) {
                const float a = part[d], b = part[d + HEAD / 2];
                part[d] = a * cos[d] + b * sin[d];
                part[d + HEAD / 2] = b * cos[d] - a * sin[d];
            }
        }
    }
}

static void attend(float *out, const float *q, const float *keys, const float *values, int length, int stride) {
    for (int h = 0; h < HEADS; ++h) {
        const float *k = keys + h * stride * HEAD, *v = values + h * stride * HEAD;
        float scores[LIMIT], maximum = -INFINITY, total = 0;
        for (int t = 0; t < length; ++t) {
            scores[t] = dot(q + h * HEAD, k + t * HEAD, HEAD) * (1 / sqrtf(HEAD));
            maximum = fmaxf(maximum, scores[t]);
        }
        for (int t = 0; t < length; ++t) total += scores[t] = expf(scores[t] - maximum);
        float *dest = out + h * HEAD;
        memset(dest, 0, HEAD * sizeof(*dest));
        for (int t = 0; t < length; ++t) {
            const float weight = scores[t] / total;
            for (int d = 0; d < HEAD; ++d) dest[d] += weight * v[t * HEAD + d];
        }
    }
}

EXPORT void pengpt_step(const Layer *layers, const Context *cross, const float *x0,
                        const float *cos, const float *sin, float *keys, float *values,
                        int capacity, int position, float *x) {
    float rms[WIDTH], kv[2 * WIDTH], q[WIDTH], a[WIDTH], output[WIDTH], hidden[HIDDEN_MAX];
    memcpy(x, x0, sizeof(rms));
    for (int i = 0; i < LAYERS; ++i) {
        const Layer *layer = layers + i;
        for (int d = 0; d < WIDTH; ++d) x[d] = layer->residual * x[d] + layer->input * x0[d];
        normalize(rms, x, WIDTH);
        project(&layer->kv, rms, kv);
        project(&layer->q, rms, q);
        heads(q, layer->q_norm, cos, sin);
        heads(kv, layer->k_norm, cos, sin);
        float *k = keys + i * WIDTH * capacity, *v = values + i * WIDTH * capacity;
        for (int h = 0; h < HEADS; ++h) {
            const int offset = (h * capacity + position) * HEAD;
            memcpy(k + offset, kv + h * HEAD, HEAD * sizeof(*k));
            memcpy(v + offset, kv + WIDTH + h * HEAD, HEAD * sizeof(*v));
        }
        attend(a, q, k, v, position + 1, capacity);
        project(&layer->output, a, output);
        for (int d = 0; d < WIDTH; ++d) x[d] += output[d];
        normalize(rms, x, WIDTH);
        project(&layer->cross_q, rms, q);
        heads(q, layer->cross_norm, NULL, NULL);
        attend(a, q, cross[i].key, cross[i].value, cross[i].length, cross[i].length);
        project(&layer->cross_output, a, output);
        for (int d = 0; d < WIDTH; ++d) x[d] += output[d];
        normalize(rms, x, WIDTH);
        project(&layer->fc, rms, hidden);
        for (int d = 0; d < layer->fc.rows; ++d) {
            const float positive = fmaxf(hidden[d], 0);
            hidden[d] = positive * positive;
        }
        project(&layer->fc_output, hidden, output);
        for (int d = 0; d < WIDTH; ++d) x[d] += output[d];
    }
}
