#ifndef COMMON_H
#define COMMON_H

#include <cstdint>
#include <cstdio>
#include <vector>
#include <map>
#include <string>

// Global constants
constexpr int MAX_SEQ_LEN = 2048; // Can be overridden by model config

// Hyperparameters for the Llama architecture
struct Config {
    int dim;        // Transformer dimension
    int hidden_dim; // for FFN layers
    int n_layers;   // number of layers
    int n_heads;    // number of query heads
    int n_kv_heads; // number of key/value heads (can be < n_heads for multiquery)
    int vocab_size; // vocabulary size
    int seq_len;    // max sequence length
};

// BlockQ8 definition for quantization
struct BlockQ8 {
    float d;       // delta/scale
    int8_t qs[32]; // quants
};

// Transformer Weights (pointers to memory mapped data)
struct TransformerWeights {
    // Token embedding table
    BlockQ8* token_embedding_table; // (vocab_size, dim)
    
    // Weights for RMSNorms (remain float32)
    float* rms_att_weight; // (layer, dim)
    float* rms_ffn_weight; // (layer, dim)
    
    // Weights for MatMuls (quantized)
    BlockQ8* wq; // (layer, dim, n_heads * head_size)
    BlockQ8* wk; // (layer, dim, n_kv_heads * head_size)
    BlockQ8* wv; // (layer, dim, n_kv_heads * head_size)
    BlockQ8* wo; // (layer, n_heads * head_size, dim)
    
    // Weights for FFN
    BlockQ8* w1; // (layer, hidden_dim, dim)
    BlockQ8* w2; // (layer, dim, hidden_dim)
    BlockQ8* w3; // (layer, hidden_dim, dim)
    
    // Final RMSNorm
    float* rms_final_weight; // (dim,)
    
    // (Optional) Classifier weights for the logits, usually shared with embedding
    BlockQ8* wcls; 
};

// Run State for inference (activations, kv cache)
struct RunState {
    // Current state arrays
    float* x;      // activation at current time stamp (dim,)
    float* xb;     // buffer inside main loop (dim,)
    float* xb2;    // another buffer (dim,)
    float* hb;     // buffer for hidden dimension in the FFN (hidden_dim,)
    float* hb2;    // another buffer for hidden dimension (hidden_dim,)
    float* q;      // query (dim,)
    float* k;      // key (dim,)
    float* v;      // value (dim,)
    float* att;    // buffer for scores/attention values (n_heads, seq_len)
    float* logits; // output logits
    
    // KV Cache
    float* key_cache;   // (layer, seq_len, dim)
    float* value_cache; // (layer, seq_len, dim)
};

#endif // COMMON_H
