#ifndef MODEL_H
#define MODEL_H

#include "common.h"
#include <string>

class Transformer {
public:
    Config config{};
    TransformerWeights weights{};
    // float weights for Accelerate/BLAS
    struct TransformerWeightsFloat {
        float* token_embedding_table;
        float* rms_att_weight;
        float* rms_ffn_weight;
        float* wq;
        float* wk;
        float* wv;
        float* wo;
        float* w1;
        float* w2;
        float* w3;
        float* rms_final_weight;
        float* wcls;
    } weights_f;
    float* memory_for_weights; // unified buffer for all dequantized weights
    RunState state{};
    
    // Memory mapping details
    int fd;
    float* data;
    size_t file_size; // Kept as size_t for mmap size
    
    int mapping_vocab_size;
    
    Transformer();
    ~Transformer();
    
    // Load the model from a file (using mmap)
    void build(const char* checkpoint_path);
    
    // Batch forward for Tree-Speculative Decoding
    // tokens: array of size n_tokens
    // n_tokens: number of tokens in this batch
    // pos_ids: array of size n_tokens, the positional ID for each token (for RoPE)
    // parents: array of size n_tokens, the KV cache index of the parent for each token. -1 if no parent.
    // kv_slots: array of size n_tokens, the KV cache index where we should write THIS token's KV.
    // Returns: pointer to logits (flattened: n_tokens * vocab_size)
    float* forward(int* tokens, int n_tokens, int* pos_ids, int* parents, int* kv_slots);

    // Copy KV cache from src_slot to dst_slot for all layers
    void copy_kv_cache(int src_slot, int dst_slot);
    
private:
    void memory_map_weights();
    void allocate_run_state();
};

#endif // MODEL_H
