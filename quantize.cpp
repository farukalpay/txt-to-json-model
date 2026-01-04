#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cstring>
#include <iostream>
#include <cstdint>

// Copy the Config struct to ensure binary compatibility
struct Config {
    int dim;        // transformer dimension
    int hidden_dim; // for ffn layers
    int n_layers;   // number of layers
    int n_heads;    // number of query heads
    int n_kv_heads; // number of key/value heads (can be < n_heads because of multiquery)
    int vocab_size; // vocabulary size, usually 256 (byte-level)
    int seq_len;    // max sequence length
};

// BlockQ8 definition
struct BlockQ8 {
    float d;       // delta/scale
    int8_t qs[32]; // quants
};

void quantize(float* in_data, FILE* out_file, int n_elements) {
    const int block_size = 32;
    if (n_elements % block_size != 0) {
        fprintf(stderr, "Error: Tensor size %d is not divisible by block size %d\n", n_elements, block_size);
        exit(1);
    }
    
    int n_blocks = n_elements / block_size;
    std::vector<BlockQ8> blocks(n_blocks);
    
    for (int i = 0; i < n_blocks; i++) {
        float* block_data = in_data + i * block_size;
        
        // 1. Find max absolute value
        float max_val = 0.0f;
        for (int j = 0; j < block_size; j++) {
            float val = fabsf(block_data[j]);
            if (val > max_val) max_val = val;
        }
        
        // 2. Calculate scale
        // We map max_val to 127.
        float scale = max_val / 127.0f;
        if (scale == 0.0f) scale = 1.0f; // avoid div by zero, data is all zero
        
        blocks[i].d = scale;
        
        // 3. Quantize
        for (int j = 0; j < block_size; j++) {
            float val = block_data[j];
            int8_t q = (int8_t)roundf(val / scale);
            blocks[i].qs[j] = q;
        }
    }
    
    fwrite(blocks.data(), sizeof(BlockQ8), n_blocks, out_file);
}

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <input_float_model> <output_q8_model>\n", argv[0]);
        return 1;
    }
    
    const char* in_path = argv[1];
    const char* out_path = argv[2];
    
    FILE* f_in = fopen(in_path, "rb");
    if (!f_in) { fprintf(stderr, "Failed to open input: %s\n", in_path); return 1; }
    
    FILE* f_out = fopen(out_path, "wb");
    if (!f_out) { fprintf(stderr, "Failed to open output: %s\n", out_path); fclose(f_in); return 1; }
    
    // Read Config
    Config config;
    if (fread(&config, sizeof(Config), 1, f_in) != 1) { fprintf(stderr, "Failed to read config\n"); return 1; }
    if (config.vocab_size < 0) config.vocab_size = -config.vocab_size;
    
    // Write Config
    fwrite(&config, sizeof(Config), 1, f_out);
    
    // Calculate sizes
    int dim = config.dim;
    int hidden_dim = config.hidden_dim;
    int head_size = dim / config.n_heads; // assuming this logic holds
    int n_layers = config.n_layers;
    int vocab_size = config.vocab_size;
    
    // Helper to read/write raw floats (Norms are not quantized)
    auto process_raw = [&](int count) {
        std::vector<float> buf(count);
        fread(buf.data(), sizeof(float), count, f_in);
        fwrite(buf.data(), sizeof(float), count, f_out);
    };
    
    // Helper to read float, quantize, write BlockQ8
    auto process_quant = [&](int count) {
        std::vector<float> buf(count);
        if (fread(buf.data(), sizeof(float), count, f_in) != count) {
            fprintf(stderr, "Error reading weights for quantization\n");
            exit(1);
        }
        quantize(buf.data(), f_out, count);
    };

    // Helper for padding embeddings/classifier
    auto process_quant_pad = [&](int original_vocab, int target_vocab) {
        // Read original
        int count = original_vocab * dim;
        std::vector<float> buf(count);
        if (fread(buf.data(), sizeof(float), count, f_in) != count) {
             fprintf(stderr, "Error reading weights for padded quantization\n");
             exit(1);
        }
        // Quantize original part
        quantize(buf.data(), f_out, count);
        
        // Quantize padding (zeros)
        int pad_vocab = target_vocab - original_vocab;
        if (pad_vocab > 0) {
            int pad_count = pad_vocab * dim;
            std::vector<float> pad_buf(pad_count, 0.0f);
            quantize(pad_buf.data(), f_out, pad_count);
        }
    };
    
    printf("Quantizing model...\n");
    
    bool do_pad = (vocab_size == 32000); 
    // bool do_pad = false; // FORCE NO PAD for testing
    int target_vocab_size = do_pad ? 32003 : vocab_size;

    if (do_pad) {
        printf("NOTE: Padding vocabulary from %d to %d\n", vocab_size, target_vocab_size);
        // We need to rewrite the config in the file with new vocab size
        long current_pos = ftell(f_out);
        fseek(f_out, 0, SEEK_SET); // Go to start
        config.vocab_size = target_vocab_size; // Update struct
        fwrite(&config, sizeof(Config), 1, f_out);
        fseek(f_out, current_pos, SEEK_SET); // Return to data pos
    }
    
    // 1. Token Embeddings
    printf("- Token Embeddings\n");
    if (do_pad) {
        process_quant_pad(vocab_size, target_vocab_size);
    } else {
        process_quant(vocab_size * dim);
    }
    
    // 2. RMS Att Weights
    printf("- RMS Att Weights\n");
    process_raw(n_layers * dim);
    
    // 3. WQ
    printf("- WQ\n");
    process_quant(n_layers * dim * (config.n_heads * head_size));
    
    // 4. WK
    printf("- WK\n");
    process_quant(n_layers * dim * (config.n_kv_heads * head_size));
    
    // 5. WV
    printf("- WV\n");
    process_quant(n_layers * dim * (config.n_kv_heads * head_size));
    
    // 6. WO
    printf("- WO\n");
    process_quant(n_layers * (config.n_heads * head_size) * dim);
    
    // 7. RMS FFN Weights
    printf("- RMS FFN Weights\n");
    process_raw(n_layers * dim);
    
    // 8. W1
    printf("- W1\n");
    process_quant(n_layers * hidden_dim * dim);
    
    // 9. W2
    printf("- W2\n");
    process_quant(n_layers * dim * hidden_dim);
    
    // 10. W3
    printf("- W3\n");
    process_quant(n_layers * hidden_dim * dim);
    
    // 11. Final RMSNorm
    printf("- Final Norm\n");
    process_raw(dim);
    
    // 12. Classifier Weights
    // The original loader logic was a bit fuzzy on wcls. 
    // Usually in these files, there is NO explicit wcls if it is shared.
    // If the file continues, we quantize it.
    
    
    // Check if more data exists for classifier weights
    long current_pos = ftell(f_in);
    fseek(f_in, 0, SEEK_END);
    long end_pos = ftell(f_in);
    fseek(f_in, current_pos, SEEK_SET);
    
    long remaining_bytes = end_pos - current_pos;
    long expected_wcls_bytes = (long)vocab_size * dim * sizeof(float);
    
    if (remaining_bytes >= expected_wcls_bytes) {
        printf("- Classifier Weights (separate)\n");
        if (do_pad) {
            process_quant_pad(vocab_size, target_vocab_size);
        } else {
            process_quant(vocab_size * dim);
        }
    } else {
        printf("- Classifier Weights (shared)\n");
        // If shared, we already padded embeddings, so we are good implicitly map-wise?
        // Wait, if it's shared, the model loader reuses the pointer. 
        // We padded the embeddings block, so the pointer will point to the padded block.
        // So effectively valid.
    }
    
    fclose(f_in);
    fclose(f_out);
    
    printf("Done. Model saved to %s\n", out_path);
    
    return 0;
}
