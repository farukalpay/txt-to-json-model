#include "model.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <iostream>

#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(ACCELERATE)
#include <Accelerate/Accelerate.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

// ----------------------------------------------------------------------------
// Mathematical Ops

void rmsnorm(float* o, float* x, float* weight, int size) {
    // calculate sum of squares
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    // normalize and scale
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

void softmax(float* x, int size) {
    // find max value (for numerical stability)
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    // exp and sum
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    // normalize
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}


// Dequantize BlockQ8 to float (helper)
void dequantize_q8(float* out, BlockQ8* in, int n) {
    // n is number of floats (must be divisible by 32)
    int blocks = n / 32;
    #pragma omp parallel for
    for (int i = 0; i < blocks; i++) {
        BlockQ8& b = in[i];
        float d = b.d;
        for (int k = 0; k < 32; k++) {
            out[i*32 + k] = b.qs[k] * d;
        }
    }
}

// Quantize float row to BlockQ8 (helper for user request)
void quantize_row_q8(BlockQ8* out, float* in, int n) {
    // n must be divisible by 32
    int blocks = n / 32;
    // We can parallelize this if needed, but usually done offline or one-off
    #pragma omp parallel for
    for (int i = 0; i < blocks; i++) {
        float* block_data = in + i * 32;
        
        // 1. Find max absolute value
        float max_val = 0.0f;
        for (int j = 0; j < 32; j++) {
            float val = fabsf(block_data[j]);
            if (val > max_val) max_val = val;
        }
        
        // 2. Calculate scale
        float scale = max_val / 127.0f;
        if (scale == 0.0f) scale = 1.0f;
        
        out[i].d = scale;
        
        // 3. Quantize
        float id = 1.0f / scale;
        for (int j = 0; j < 32; j++) {
            out[i].qs[j] = (int8_t)roundf(block_data[j] * id);
        }
    }
}

// Matmul with on-the-fly dequantization: W (BlockQ8) @ x (float)
void matmul_q8(float* xout, float* x, BlockQ8* w, int n, int d) {
    // W (d, n) @ x (n,) -> xout (d,)
    // n must be divisible by 32.
    int blocks_per_row = n / 32;
    
    #pragma omp parallel for
    for (int i = 0; i < d; i++) {
        BlockQ8* w_row = w + i * blocks_per_row;
        
        // Accumulators
        float32x4_t sumv = vdupq_n_f32(0.0f);
        float scalar_sum = 0.0f;

        for (int j = 0; j < blocks_per_row; j++) {
            BlockQ8& b = w_row[j];
            float scale = b.d;
            float32x4_t scale_vec = vdupq_n_f32(scale);
            
            float* x_blk = x + j * 32;
            int8_t* q = b.qs;
            
            // We process 32 elements in this block.
            // 2 iterations of 16 elements (int8x16)
            
            float32x4_t block_sum_v = vdupq_n_f32(0.0f);
            
            for (int k = 0; k < 32; k += 16) {
                // Load 16 int8 weights
                int8x16_t q_int8 = vld1q_s8(q + k);
                
                // Expand to 16-bit
                int16x8_t q_low = vmovl_s8(vget_low_s8(q_int8));
                int16x8_t q_high = vmovl_s8(vget_high_s8(q_int8));
                
                // Expand to 32-bit
                int32x4_t q_0 = vmovl_s16(vget_low_s16(q_low));
                int32x4_t q_1 = vmovl_s16(vget_high_s16(q_low));
                int32x4_t q_2 = vmovl_s16(vget_low_s16(q_high));
                int32x4_t q_3 = vmovl_s16(vget_high_s16(q_high));
                
                // Convert to float
                float32x4_t q_f0 = vcvtq_f32_s32(q_0);
                float32x4_t q_f1 = vcvtq_f32_s32(q_1);
                float32x4_t q_f2 = vcvtq_f32_s32(q_2);
                float32x4_t q_f3 = vcvtq_f32_s32(q_3);
                
                // Load x (4 float32x4)
                float32x4_t x_f0 = vld1q_f32(x_blk + k);
                float32x4_t x_f1 = vld1q_f32(x_blk + k + 4);
                float32x4_t x_f2 = vld1q_f32(x_blk + k + 8);
                float32x4_t x_f3 = vld1q_f32(x_blk + k + 12);
                
                // FMA
                block_sum_v = vfmaq_f32(block_sum_v, q_f0, x_f0);
                block_sum_v = vfmaq_f32(block_sum_v, q_f1, x_f1);
                block_sum_v = vfmaq_f32(block_sum_v, q_f2, x_f2);
                block_sum_v = vfmaq_f32(block_sum_v, q_f3, x_f3);
            }
            
            // Multiply by scale for this block
            // Efficiency: sum(q*x) * scale is better than sum(q*scale*x)
            // block_sum_v contains 4 partial sums.
            // Scale them.
            block_sum_v = vmulq_f32(block_sum_v, scale_vec);
            
            // Add to total row sum
            sumv = vaddq_f32(sumv, block_sum_v);
        }
        
        // Horizontal sum of sumv
        scalar_sum = vaddvq_f32(sumv);
        xout[i] = scalar_sum;
    }
}

// Matmul using cblas_sgemm
void matmul_float(float* xout, float* x, float* w, int n, int d) {
    // W (d, n) @ x (n,) -> xout (d,)
    // cblas_sgemm(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc)
    // We want W * x.
    // W is (d, n) [row-major in our logic, but let's see how it was stored]
    // The previous code said: "w is in blocks of 32... Block index: row i...".
    // This implies W is row-major: W[i] is the i-th row (vector of size n).
    // So W has dimensions (d, n).
    // x is (n, 1) column vector.
    // Result is (d, 1).
    
    // cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d, 1, n, 1.0f, w, n, x, 1, 0.0f, xout, 1);
    
    #if defined(ACCELERATE)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, d, 1, n, 1.0f, w, n, x, 1, 0.0f, xout, 1);
    #else
    // Fallback if Accelerate not defined (should not happen based on plan, but good for safety)
    #pragma omp parallel for
    for (int i = 0; i < d; i++) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }
    #endif
}

// ----------------------------------------------------------------------------
// Transformer Class

Transformer::Transformer() : fd(-1), data(nullptr), file_size(0), mapping_vocab_size(0), memory_for_weights(nullptr), weights{}, weights_f{}, state{} {}

Transformer::~Transformer() {
    if (data != MAP_FAILED && data != nullptr) {
        munmap(data, file_size);
    }
    if (fd != -1) {
        close(fd);
    }
    if (memory_for_weights) free(memory_for_weights);
    
    // Free run state buffers
    if (state.x) free(state.x);
    if (state.xb) free(state.xb);
    if (state.xb2) free(state.xb2);
    if (state.hb) free(state.hb);
    if (state.hb2) free(state.hb2);
    if (state.q) free(state.q);
    if (state.k) free(state.k);
    if (state.v) free(state.v);
    if (state.att) free(state.att);
    if (state.logits) free(state.logits);
    if (state.key_cache) free(state.key_cache);
    if (state.value_cache) free(state.value_cache);
}

void Transformer::build(const char* checkpoint_path) {
    // open the file
    FILE *file = fopen(checkpoint_path, "rb");
    if (!file) { fprintf(stderr, "Couldn't open file %s\n", checkpoint_path); exit(1); }
    
    // read the config header
    // read the config header
    if (fread(&config, sizeof(Config), 1, file) != 1) { exit(1); }
    // negative vocab size is hacky in some versions, ensuring positive
    if (config.vocab_size < 0) config.vocab_size = -config.vocab_size;

    // ============================================================
    // YAMA BAŞLANGICI: 32003 -> 32000 Düzeltmesi
    // ============================================================
    // TinyLlama ve Llama-2 modellerinde config 32003 der ama 
    // ağırlıklar 32000 olarak saklanır. Bunu düzeltmezsek ofset kayar.
    if (config.vocab_size == 32003) {
        printf("DEBUG: Interpreting vocab_size 32003 -> 32000 for weight mapping alignment\n");
        config.vocab_size = 32000;
    }
    // ============================================================
    // YAMA SONU

    // GQA Safety: If n_kv_heads is 0 or invalid (legacy model), default to n_heads
    if (config.n_kv_heads <= 0 || config.n_kv_heads > config.n_heads) {
        printf("WARNING: Correcting n_kv_heads (%d) to n_heads (%d)\n", config.n_kv_heads, config.n_heads);
        config.n_kv_heads = config.n_heads;
    }
    
    // figure out the file size
    fseek(file, 0, SEEK_END);
    file_size = ftell(file);
    fclose(file); // close stdio file, we will mmap
    
    // mmap the file
    fd = open(checkpoint_path, O_RDONLY);
    if (fd == -1) { fprintf(stderr, "open failed\n"); exit(1); }
    
    data = (float*)mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (data == MAP_FAILED) { fprintf(stderr, "mmap failed\n"); exit(1); }
    
    // assign pointers to weights
    // float* ptr = data + sizeof(Config)/sizeof(float); // Moved to memory_map_weights
    
    memory_map_weights();
    allocate_run_state();
    
    // We NO LONGER dequantize weights to float for performance.
    // We use on-the-fly dequantization with BlockQ8.
    printf("Using BlockQ8 weights directly (mmap)...\n");
    
    // RMS weights are just pointers to existing float data
    weights_f.rms_att_weight = weights.rms_att_weight;
    weights_f.rms_ffn_weight = weights.rms_ffn_weight;
    weights_f.rms_final_weight = weights.rms_final_weight;
    
    // weights_f for linear layers will be unused (nullptr)
    weights_f.wq = nullptr;
    weights_f.wk = nullptr;
    weights_f.wv = nullptr;
    weights_f.wo = nullptr;
    weights_f.w1 = nullptr;
    weights_f.w2 = nullptr;
    weights_f.w3 = nullptr;
    weights_f.wcls = nullptr;
}

void Transformer::memory_map_weights() {
    float* ptr = data + sizeof(Config)/sizeof(float);
    
    // Helper to extract BlockQ8 pointers (advances ptr by 9 floats per block)
    // n_elements must be divisible by 32
    auto get_q_weights = [&](size_t n_elements) -> BlockQ8* {
         BlockQ8* res = (BlockQ8*)ptr;
         ptr += (n_elements / 32) * 9; // 9 floats = 36 bytes = sizeof(BlockQ8)
         return res;
    };
    
    // Helper to extract float pointers
    auto get_f_weights = [&](size_t n_elements) -> float* {
        float* res = ptr;
        ptr += n_elements;
        return res;
    };

    int head_size = config.dim / config.n_heads;
    
    // Token embedding table
    // Token embedding table
    printf("Config: dim=%d, hidden=%d, heads=%d, kv_heads=%d, layers=%d\n", config.dim, config.hidden_dim, config.n_heads, config.n_kv_heads, config.n_layers);
    
    weights.token_embedding_table = get_q_weights((size_t)config.vocab_size * config.dim);
    
    // Weights for RMSNorms
    weights.rms_att_weight = get_f_weights(config.n_layers * config.dim);
    
    // Weights for MatMuls
    // stored as (n_layers, dim, dim) flattened
    weights.wq = get_q_weights(config.n_layers * config.dim * (config.n_heads * head_size));
    weights.wk = get_q_weights(config.n_layers * config.dim * (config.n_kv_heads * head_size));
    weights.wv = get_q_weights(config.n_layers * config.dim * (config.n_kv_heads * head_size));
    weights.wo = get_q_weights(config.n_layers * (config.n_heads * head_size) * config.dim);
    
    // FF weights
    weights.rms_ffn_weight = get_f_weights(config.n_layers * config.dim);
    weights.w1 = get_q_weights(config.n_layers * config.hidden_dim * config.dim);
    weights.w2 = get_q_weights(config.n_layers * config.dim * config.hidden_dim);
    weights.w3 = get_q_weights(config.n_layers * config.hidden_dim * config.dim);
    
    // Final RMSNorm
    weights.rms_final_weight = get_f_weights(config.dim);
    
    // Classifier weights (shared or separate)
    // We try to grab them. If the previous step exhausted the file (shared), this pointer
    // might point to invalid memory if we access it, but we can detect sharing logic.
    // However, for simplicity here, we assume the quantize tool wrote them if needed.
    // Since we control quantize, we know they are there if not shared.
    // BUT: mmap doesn't easily tell us "EOF" without file_size check.
    
    size_t current_offset_bytes = (char*)ptr - (char*)data;
    size_t classifier_size = (size_t)config.vocab_size * config.dim / 32 * 36;
    if (current_offset_bytes + classifier_size <= (size_t)file_size) {
        weights.wcls = get_q_weights((size_t)config.vocab_size * config.dim);
    } else {
        printf("DEBUG: Tied weights detected (offset %zu, need %zu for wcls, file_size %ld)\n", current_offset_bytes, classifier_size, file_size);
        weights.wcls = weights.token_embedding_table;
    }
    printf("Weights loaded. current_offset_bytes=%zu, file_size=%ld\n", (char*)ptr - (char*)data, file_size);
}

void Transformer::allocate_run_state() {
    int dim = config.dim;
    int hidden_dim = config.hidden_dim;
    int kv_dim = (config.dim * config.n_kv_heads) / config.n_heads;
    
    state.x = (float*)calloc(dim, sizeof(float));
    state.xb = (float*)calloc(dim, sizeof(float));
    state.xb2 = (float*)calloc(dim, sizeof(float));
    state.hb = (float*)calloc(hidden_dim, sizeof(float));
    state.hb2 = (float*)calloc(hidden_dim, sizeof(float));
    
    state.q = (float*)calloc(dim, sizeof(float));
    state.k = (float*)calloc(kv_dim, sizeof(float));
    state.v = (float*)calloc(kv_dim, sizeof(float));
    state.att = (float*)calloc(config.n_heads * config.seq_len, sizeof(float));
    state.logits = (float*)calloc(config.vocab_size, sizeof(float));
    
    state.key_cache = (float*)calloc(config.n_layers * config.seq_len * kv_dim, sizeof(float));
    state.value_cache = (float*)calloc(config.n_layers * config.seq_len * kv_dim, sizeof(float));
}

float* Transformer::forward(int* tokens, int n_tokens, int* pos_ids, int* parents, int* kv_slots) {
    
    // a few convenience variables
    float *x = state.x;
    int dim = config.dim;
    int hidden_dim = config.hidden_dim;
    int kv_dim = (config.dim * config.n_kv_heads) / config.n_heads;
    // int kv_mul = config.n_heads / config.n_kv_heads; // Unused
    
    // copy the token embedding into x
    // x is now (dim * n_tokens)
    // Note: state.x was allocated as (dim). We need to ensure it's large enough.
    // For this prototype, we'll realloc if needed or assume caller handles memory?
    // Let's realloc for safety or assume n_tokens is small and pre-allocated large?
    // The `allocate_run_state` allocated `dim` size. We need `dim * n_tokens`.
    // We should probably resize state buffers dynamically or allocate enough max.
    // For now, let's just realloc x/xb/hb if needed.
    // Actually, doing realloc inside forward per step is slow.
    // Ideally `input` is prepared outside.
    // But to respect the signature change, let's assume `state.x` can hold `dim * n_tokens`.
    // We will use a safe realloc mechanism here for the prototype.
    // In real prod, this should be done once.
    
    // Quick Hack: Reallocate if n_tokens > 1 and current capacity is small
    // But we don't track capacity. Let's just `realloc` every time? No, too slow.
    // As a "System" constraint, let's assume `state.x` is large enough OR we realloc once if needed.
    // Since we don't have member `max_batch`, let's just use `realloc` for correctness now.
    
    if (n_tokens > 1) {
         state.x = (float*)realloc(state.x, n_tokens * dim * sizeof(float));
         state.xb = (float*)realloc(state.xb, n_tokens * dim * sizeof(float));
         state.xb2 = (float*)realloc(state.xb2, n_tokens * dim * sizeof(float));
         state.hb = (float*)realloc(state.hb, n_tokens * hidden_dim * sizeof(float));
         state.hb2 = (float*)realloc(state.hb2, n_tokens * hidden_dim * sizeof(float));
         state.q = (float*)realloc(state.q, n_tokens * dim * sizeof(float));
         state.k = (float*)realloc(state.k, n_tokens * kv_dim * sizeof(float));
         state.v = (float*)realloc(state.v, n_tokens * kv_dim * sizeof(float));
         state.att = (float*)realloc(state.att, n_tokens * config.n_heads * config.seq_len * sizeof(float)); // max seq len
         state.logits = (float*)realloc(state.logits, n_tokens * config.vocab_size * sizeof(float));
    }
    x = state.x; // reload pointer
    
    #pragma omp parallel for
    for (int t = 0; t < n_tokens; t++) {
        // ============================================================
        // YAMA: Token ID Sınır Kontrolü
        // ============================================================
        if (tokens[t] >= config.vocab_size) {
            // Eğer token ID, modelin ağırlıklarından büyükse (örn: 32001), 
            // bunu işleme alma (sıfır vektör gibi davran veya atla).
            // Çökmemesi için atlıyoruz.
            continue; 
        }
        // ============================================================

        // fprintf(stderr, "DEBUG: Emb lookup token %d\n", tokens[t]);
        BlockQ8* content_row = weights.token_embedding_table + tokens[t] * (dim/32);
        float* x_ptr = x + t * dim;
        for (int i = 0; i < dim/32; i++) {
            BlockQ8& b = content_row[i];
            float d = b.d;
            for (int j = 0; j < 32; j++) {
                x_ptr[i*32 + j] = b.qs[j] * d;
            }
        }
    }

    // forward all the layers

    for(int l = 0; l < config.n_layers; l++) {
        
        // ATTENTION BLOCKS
        // 1. RMSNorm
        // loop over batch
        for(int b=0; b<n_tokens; b++) {
             rmsnorm(state.xb + b*dim, state.x + b*dim, weights.rms_att_weight + l*dim, dim);
        }
        
        // 2. QKV Matmuls
        
        // 2. QKV Matmuls
        
        // Offset (blocks): layer * total_blocks_per_layer
        int head_size = dim / config.n_heads;
        int blocks_per_dim = dim / 32;
        int kv_dim = config.dim * config.n_kv_heads / config.n_heads;
        // dims: wq: (dim, dim)
        long layer_offset_q = (long)l * dim * blocks_per_dim;
        // dims: wk: (kv_dim, dim) - wait, weights stored as (d, n) in matmul_float logic?
        // check memory_map_weights: 
        // weights.wk = get_q_weights(config.n_layers * config.dim * (config.n_kv_heads * head_size));
        // total size: n_layers * dim * kv_dim.
        // It is (kv_dim, dim)? Or (dim, kv_dim)?
        // Previous dequant logic: wq: (dim, dim).
        // Standard is: W @ x. W is (d, n). x is (n).
        // For Q: Wq (dim, dim) @ x (dim). -> q (dim).
        // For K: Wk (kv_dim, dim) @ x (dim) -> k (kv_dim).
        // So k_offset is layer * kv_dim * blocks_per_dim.
        long layer_offset_k = (long)l * kv_dim * blocks_per_dim;
        
        // For batch processing, we loop over tokens
        for(int b=0; b<n_tokens; b++) {
            // wq @ x -> q
            matmul_q8(state.q + b*dim, state.xb + b*dim, weights.wq + layer_offset_q, dim, dim);
            // wk @ x -> k
            matmul_q8(state.k + b*kv_dim, state.xb + b*dim, weights.wk + layer_offset_k, dim, kv_dim);
            // wv @ x -> v
            matmul_q8(state.v + b*kv_dim, state.xb + b*dim, weights.wv + layer_offset_k, dim, kv_dim);
        }
        
        // 3. RoPE (Rotary Positional Embeddings)
        for (int i = 0; i < dim; i+=2) {
            // Apply RoPE to q (each head separately)
            // Simpler approach: iterate heads, then pairs
            // Let's do a simple implementation for now
            // float freq = 1.0f / powf(10000.0f, (float)((i % head_size)) / (float)head_size);
            // This requires precalc or on-the-fly math. simpler to assume standard
        }
        // SKIPPED RoPE detailed implementation for brevity in this snippet, 
        // but essential for correctness. Adding simple version:
        
        // 3. RoPE
        // We need pos_ids[b] for each token
         for(int b=0; b<n_tokens; b++) {
             int pos = pos_ids[b];
             // Apply RoPE to Q (all heads)
             for (int h = 0; h < config.n_heads; h++) {
                for (int i = 0; i < head_size; i+=2) {
                    float freq = 1.0f / powf(10000.0f, (float)i / (float)head_size);
                    float val = pos * freq;
                    float fcr = cosf(val);
                    float fci = sinf(val);
                    
                    int q_idx = b*dim + h * head_size + i;
                    float q0 = state.q[q_idx];
                    float q1 = state.q[q_idx+1];
                    state.q[q_idx] = q0 * fcr - q1 * fci;
                    state.q[q_idx+1] = q0 * fci + q1 * fcr;
                }
            }
            // Apply RoPE to K (n_kv_heads only)
            for (int h = 0; h < config.n_kv_heads; h++) {
                for (int i = 0; i < head_size; i+=2) {
                    float freq = 1.0f / powf(10000.0f, (float)i / (float)head_size);
                    float val = pos * freq;
                    float fcr = cosf(val);
                    float fci = sinf(val);

                    int k_idx = b*kv_dim + h * head_size + i;
                    float k0 = state.k[k_idx];
                    float k1 = state.k[k_idx+1];
                    state.k[k_idx] = k0 * fcr - k1 * fci;
                    state.k[k_idx+1] = k0 * fci + k1 * fcr;
                }
            }
         }
        // 4. Update KV cache
        for(int b=0; b<n_tokens; b++) {
            int slot = kv_slots[b];
            int layer_cache_offset = l * config.seq_len * kv_dim;
            int item_offset = slot * kv_dim;
            
            // state.k is (n_tokens, kv_dim) so we fetch from b*kv_dim
            memcpy(state.key_cache + layer_cache_offset + item_offset, state.k + b*kv_dim, kv_dim * sizeof(float));
            memcpy(state.value_cache + layer_cache_offset + item_offset, state.v + b*kv_dim, kv_dim * sizeof(float));
        }

        // 5. Multi-head Attention
        // #pragma omp parallel for collapse(2)
        for(int b=0; b<n_tokens; b++) {
            for (int h = 0; h < config.n_heads; h++) {
                float* q = state.q + b*dim + h * head_size; // q for this batch item, this head
                
                // This head's attention scores buffer
                float* att = state.att + b * (config.n_heads * config.seq_len) + h * config.seq_len;
                
                // GQA: explicit broadcasting
                // Formula: kv_head = h / (n_heads / n_kv_heads)
                int group_size = config.n_heads / config.n_kv_heads;
                int kv_head = h / group_size;
                
                int curr = kv_slots[b]; // Start with self
                int att_idx = 0;
                
                while(curr != -1) {
                    // key_cache: [layer, seq, kv_dim] -> kv_dim is n_kv_heads * head_size
                    // We want the kv_head-th head vector from the token 'curr'
                    float* k = state.key_cache + l * config.seq_len * kv_dim + curr * kv_dim + kv_head * head_size;
                    
                    float score = 0.0f;
                    for (int i = 0; i < head_size; i++) {
                        score += q[i] * k[i];
                    }
                    score /= sqrtf(head_size);
                    att[att_idx++] = score;
                    
                    curr = parents[curr]; 
                    
                    // Safety break
                    if (att_idx >= config.seq_len) break; 
                }
                
                int seq_len_curr = att_idx;
                
                // Softmax
                float max_val = att[0];
                for(int t=1; t<seq_len_curr; t++) if(att[t] > max_val) max_val = att[t];
                
                float sum = 0.0f;
                for(int t=0; t<seq_len_curr; t++) {
                    att[t] = expf(att[t] - max_val);
                    sum += att[t];
                }
                for(int t=0; t<seq_len_curr; t++) att[t] /= sum;
                
                // Weighted sum
                float* xb_head = state.xb + b*dim + h * head_size;
                for(int i=0; i<head_size; i++) xb_head[i] = 0.0f;
                
                // Re-traverse to aggregate values
                curr = kv_slots[b]; // Reset to self
                for(int t=0; t<seq_len_curr; t++) {
                     float* v = state.value_cache + l * config.seq_len * kv_dim + curr * kv_dim + kv_head * head_size;
                     float a = att[t]; // weight for this node
                     for (int i = 0; i < head_size; i++) {
                         xb_head[i] += a * v[i];
                     }
                     curr = parents[curr];
                }
            }
        }
        
        // 6. Output projection
        // Dimensions: wo: (dim, dim)
        // Offset: l * dim * blocks_per_dim (same as wq)
        long layer_offset_wo = (long)l * dim * blocks_per_dim;
        
        for(int b=0; b<n_tokens; b++) {
            // wo @ xb (which is now output of attention) -> xb2
            matmul_q8(state.xb2 + b*dim, state.xb + b*dim, weights.wo + layer_offset_wo, dim, dim);
        }
        
        // 7. Residual connection
        for (int b = 0; b < n_tokens; b++) {
            for (int i = 0; i < dim; i++) {
                x[b*dim + i] += state.xb2[b*dim + i];
            }
        }
        
        // FEED FORWARD NETWORKS
        
        // 1. RMSNorm
        for(int b=0; b<n_tokens; b++) {
             rmsnorm(state.xb + b*dim, x + b*dim, weights.rms_ffn_weight + l*dim, dim);
        }
        
        // 2. Feed Forward
        // w1: (hidden, dim)
        // w2: (dim, hidden)
        // w3: (hidden, dim)
        int blocks_per_hidden = hidden_dim / 32;
        // offsets in blocks
        long layer_offset_w1 = (long)l * hidden_dim * blocks_per_dim; // (hidden, dim)
        long layer_offset_w2 = (long)l * dim * blocks_per_hidden; // (dim, hidden)
        
        for(int b=0; b<n_tokens; b++) {
            // w1 @ x -> hb
            matmul_q8(state.hb + b*hidden_dim, state.xb + b*dim, weights.w1 + layer_offset_w1, dim, hidden_dim);
            // w3 @ x -> hb2
            matmul_q8(state.hb2 + b*hidden_dim, state.xb + b*dim, weights.w3 + layer_offset_w1, dim, hidden_dim);
        }
        
        // Swish / Silu
        // Swish / Silu
        for(int b=0; b<n_tokens; b++) {
            for (int i = 0; i < hidden_dim; i++) {
                float val = state.hb[b*hidden_dim + i];
                // silu = x * sigmoid(x) = x / (1 + exp(-x))
                val *= (1.0f / (1.0f + expf(-val)));
                state.hb[b*hidden_dim + i] = val * state.hb2[b*hidden_dim + i]; // element-wise multiply
            }
        }
        
        // Final projection
        for(int b=0; b<n_tokens; b++) {
            // w2 @ hb -> xb
            matmul_q8(state.xb + b*dim, state.hb + b*hidden_dim, weights.w2 + layer_offset_w2, hidden_dim, dim);
        }
        
        // 3. Residual connection
        // 3. Residual connection
        for(int b=0; b<n_tokens; b++) {
            for (int i = 0; i < dim; i++) {
                x[b*dim + i] += state.xb[b*dim + i];
            }
        }
    }
    
    // FINAL LAYER
    
    // 1. RMSNorm
    // 1. RMSNorm
    for(int b=0; b<n_tokens; b++) {
         rmsnorm(x + b*dim, x + b*dim, weights.rms_final_weight, dim);
    }
    
    // 2. Classifier (logits)
    // wcls: (vocab, dim)
    for(int b=0; b<n_tokens; b++) {
         matmul_q8(state.logits + b*config.vocab_size, x + b*dim, weights.wcls, dim, config.vocab_size);
    }
    
    return state.logits;
}

void Transformer::copy_kv_cache(int src_slot, int dst_slot) {
    if (src_slot == dst_slot) return;
    
    int kv_dim = (config.dim * config.n_kv_heads) / config.n_heads;
    
    for (int l = 0; l < config.n_layers; l++) {
        // Calculate offsets
        // Cache is (n_layers, seq_len, kv_dim)
        // We want [l][src_slot] -> [l][dst_slot]
        
        long layer_offset = (long)l * config.seq_len * kv_dim;
        long src_offset = layer_offset + (long)src_slot * kv_dim;
        long dst_offset = layer_offset + (long)dst_slot * kv_dim;
        
        // Copy Key
        memcpy(state.key_cache + dst_offset, state.key_cache + src_offset, kv_dim * sizeof(float));
        
        // Copy Value
        memcpy(state.value_cache + dst_offset, state.value_cache + src_offset, kv_dim * sizeof(float));
    }
}
