// Convert to Handwriting — Apache-2.0.
// InkSight Small CPU decoder, for the BF16 photo pass only. Python owns
// the tensors, validates dimensions, and keeps the same KV slots when rows finish.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

enum { D=768, H=12, HD=64, L=12, FF=2048, MAX_BATCH=20, MAX_T=1024, FF_STRIDE=FF+32 };
typedef uint16_t bf;

typedef struct {
    const bf *self_norm, *qkv, *self_out;
    const bf *cross_norm, *query, *cross_out;
    const bf *mlp_norm, *wi, *wo;
    const bf *key, *value;
    const float *bias;
} Layer;

static inline __m512 load16(const bf *p) {
    return _mm512_cvtpbh_ps((__m256bh)_mm256_loadu_si256((const __m256i *)p));
}

static inline void store16(bf *p, __m512 v) {
    _mm256_storeu_si256((__m256i *)p, (__m256i)_mm512_cvtneps_pbh(v));
}

static inline __m512 rounded(__m512 v) {
    return _mm512_cvtpbh_ps(_mm512_cvtneps_pbh(v));
}

// Each 64-byte weight block contains 16 output columns and two successive
// input features. Reuse it across the entire active batch before moving on.
static inline __attribute__((always_inline))
void tile(const bf *x, const bf *w, bf *y, int k, int n, int rows, int lanes, int add) {
    // Rows of 2048 BF16 activations would start exactly 4 KiB apart.
    // An extra cache line keeps those rows from fighting for the same L1 set.
    const int stride = k==FF ? FF_STRIDE : k;
    __m512 acc[MAX_BATCH];
    for (int j=0;j<lanes;j++) acc[j]=_mm512_setzero_ps();
    for (int i=0; i<k; i+=2) {
        if (i+32<k) _mm_prefetch((const char *)(w+(i+32)*16), _MM_HINT_T0);
        __m512bh a = (__m512bh)_mm512_loadu_si512(w + i*16);
        #pragma clang loop unroll(full)
        for (int j=0;j<lanes;j++) {
            uint32_t pair;
            memcpy(&pair, x + j*stride + i, 4);
            acc[j] = _mm512_dpbf16_ps(acc[j], (__m512bh)_mm512_set1_epi32(pair), a);
        }
    }
    for (int j=0;j<rows;j++) {
        bf *dst=y + j*n;
        store16(dst, add ? _mm512_add_ps(load16(dst), rounded(acc[j])) : acc[j]);
    }
}

// All members of the OpenMP team enter each phase in the same order.
// Padding for the row tiles is provided by the fixed-size work buffers.
static void linear(const bf *x,const bf *w,bf *y,int k,int n,int b,int add) {
    #pragma omp for schedule(static)
    for (int col=0;col<n;col+=16) {
        const bf *block=w+col*k;
        if (b>16) tile(x,block,y+col,k,n,b,20,add);
        else if (b>12) tile(x,block,y+col,k,n,b,16,add);
        else if (b>8) tile(x,block,y+col,k,n,b,12,add);
        else if (b>4) tile(x,block,y+col,k,n,b,8,add);
        else tile(x,block,y+col,k,n,b,4,add);
    }
}

static void norm(const bf *x, const bf *scale, bf *y, int b) {
    #pragma omp for schedule(static)
    for (int j=0;j<b;j++) {
        const bf *p=x+j*D;
        __m512 sum=_mm512_setzero_ps();
        for (int i=0;i<D;i+=32) {
            __m512bh v=(__m512bh)_mm512_loadu_si512(p+i);
            sum=_mm512_dpbf16_ps(sum,v,v);
        }
        __m512 inv=_mm512_set1_ps(1.0f / sqrtf(_mm512_reduce_add_ps(sum)/D+1e-6f));
        for (int i=0;i<D;i+=16)
            store16(y+j*D+i, rounded(load16(p+i)*inv)*load16(scale+i));
    }
}

// Softmax and tanh only need exp for nonpositive arguments. Reduce to
// [-log(2)/2, log(2)/2] before evaluating the degree-six Taylor polynomial.
static inline __m512 neg_exp(__m512 x) {
    x=_mm512_max_ps(x,_mm512_set1_ps(-86.0f));
    __m512 n=_mm512_roundscale_ps(x*_mm512_set1_ps(1.44269504089f),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    __m512 r=_mm512_fnmadd_ps(n,_mm512_set1_ps(0.69314718056f),x);
    __m512 p=_mm512_set1_ps(1.0f/720);
    p=p*r+_mm512_set1_ps(1.0f/120);
    p=p*r+_mm512_set1_ps(1.0f/24);
    p=p*r+_mm512_set1_ps(1.0f/6);
    p=p*r+_mm512_set1_ps(0.5f);
    p=p*r+_mm512_set1_ps(1.0f);
    return _mm512_scalef_ps(p*r+_mm512_set1_ps(1.0f),n);
}

static void gated_gelu(const bf *uv, bf *out,int b) {
    #pragma omp for schedule(static)
    for (int i=0;i<b*FF;i+=16) {
        const bf *p=uv+(i/FF)*FF+i;
        __m512 u=load16(p);
        __m512 z=u*_mm512_set1_ps(1.5957691216f)*(_mm512_set1_ps(1.0f)+_mm512_set1_ps(0.044715f)*u*u);
        __m512 a=neg_exp(_mm512_setzero_ps()-_mm512_abs_ps(z));
        __m512 one=_mm512_set1_ps(1.0f);
        __m512 factor=_mm512_mask_blend_ps(_mm512_cmp_ps_mask(z,_mm512_setzero_ps(),_CMP_LT_OQ),one,a);
        store16(out+i+(i/FF)*(FF_STRIDE-FF),rounded(u*factor/(one+a))*load16(p+FF));
    }
}

static inline void attention(const bf *q,const bf *k,const bf *v,const float *bias,int n,bf *out) {
    float scores[MAX_T];
    __m512bh q0=(__m512bh)_mm512_loadu_si512(q);
    __m512bh q1=(__m512bh)_mm512_loadu_si512(q+32);
    float peak=-INFINITY;
    for (int t=0;t<n;t++) {
        const bf *a=k+t*HD;
        __m512 s=_mm512_dpbf16_ps(_mm512_setzero_ps(),q0,(__m512bh)_mm512_loadu_si512(a));
        s=_mm512_dpbf16_ps(s,q1,(__m512bh)_mm512_loadu_si512(a+32));
        scores[t]=_mm512_reduce_add_ps(s)+(bias ? bias[t] : 0);
        peak=scores[t]>peak ? scores[t] : peak;
    }
    for (int i=n;i%16;i++) scores[i]=-INFINITY;
    __m512 sum=_mm512_setzero_ps();
    for (int i=0;i<n;i+=16) {
        __m512 z=neg_exp(_mm512_loadu_ps(scores+i)-_mm512_set1_ps(peak));
        _mm512_storeu_ps(scores+i,z);
        sum+=z;
    }
    __m512 inv=_mm512_set1_ps(1.0f/_mm512_reduce_add_ps(sum));
    __m512 acc[4]={0};
    for (int t=0;t<n;t++) {
        __m512 prob=_mm512_set1_ps(scores[t]);
        for (int c=0;c<4;c++) acc[c]=_mm512_fmadd_ps(prob,load16(v+t*HD+16*c),acc[c]);
    }
    for (int c=0;c<4;c++) store16(out+16*c,acc[c]*inv);
}

__declspec(dllexport)
int inksight_step(const Layer *layers, bf *x, bf *scratch, bf *keys, bf *values, const int64_t *rows,
                  int batch,int slots,int n,int limit,int context) {
    if (slots>MAX_BATCH || batch<1 || batch>slots || n<1 || n>limit || limit>MAX_T ||
        context<1 || context>MAX_T) return 0;
    for (int i=0;i<batch;i++) if (rows[i]<0 || rows[i]>=slots) return 0;
    bf *h=scratch, *tmp=h+MAX_BATCH*FF;
    _Alignas(64) bf activations[MAX_BATCH*FF_STRIDE]={0};
    #pragma omp parallel
    {
        for (int l=0;l<L;l++) {
            const Layer *p=layers+l;
            norm(x,p->self_norm,h,batch);
            linear(h,p->qkv,tmp,D,3*D,batch,0);
            #pragma omp for schedule(static)
            for (int i=0;i<batch*H;i++) {
                int row=i/H, head=i%H;
                int offset=((l*slots+rows[row])*H+head)*limit*HD;
                bf *k=keys+offset, *v=values+offset;
                const bf *q=tmp+3*D*row+head*HD;
                memcpy(k+(n-1)*HD,q+D,sizeof(bf)*HD);
                memcpy(v+(n-1)*HD,q+2*D,sizeof(bf)*HD);
                attention(q,k,v,p->bias+(head+1)*MAX_T-n,n,h+i*HD);
            }
            linear(h,p->self_out,x,D,D,batch,1);
            norm(x,p->cross_norm,h,batch);
            linear(h,p->query,tmp,D,D,batch,0);
            #pragma omp for schedule(static)
            for (int i=0;i<batch*H;i++) {
                int offset=(rows[i/H]*H+i%H)*context*HD;
                attention(tmp+i*HD,p->key+offset,p->value+offset,NULL,context,h+i*HD);
            }
            linear(h,p->cross_out,x,D,D,batch,1);
            norm(x,p->mlp_norm,h,batch);
            linear(h,p->wi,tmp,D,2*FF,batch,0);
            gated_gelu(tmp,activations,batch);
            linear(activations,p->wo,x,FF,D,batch,1);
        }
    }
    return 1;
}
