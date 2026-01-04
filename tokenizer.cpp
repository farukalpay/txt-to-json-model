#include "tokenizer.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>

Tokenizer::Tokenizer() : vocab_memory(nullptr) {}

Tokenizer::~Tokenizer() {
    if (vocab_memory) {
        free(vocab_memory);
    }
}

void Tokenizer::build(const char* tokenizer_path, int model_vocab_size) {
    FILE *f = fopen(tokenizer_path, "rb");
    if (!f) {
        fprintf(stderr, "Error: Couldn't open tokenizer file %s\n", tokenizer_path);
        exit(1);
    }
    
    // Read max_token_length
    if (fread(&max_token_length, sizeof(int), 1, f) != 1) { fprintf(stderr, "failed read\n"); exit(1); }
    
    // Determine vocab size. In some formats, it's in the file, in others we rely on the model config.
    // The karpathy llama2.c tokenizer.bin format usually starts with:
    // max_token_length (int)
    // Then loop: float score, int len, char* string
    
    vocab_size = model_vocab_size;
    vocab.resize(vocab_size);
    vocab_scores.resize(vocab_size);
    
    // Calculate total memory needed for strings to avoid many small mallocs?
    // For simplicity, we just malloc one big chunk if possible, or read sequentially.
    // Let's read sequentially.
    
    for (int i = 0; i < vocab_size; i++) {
        if (fread(&vocab_scores[i], sizeof(float), 1, f) != 1) { fprintf(stderr, "failed read score\n"); exit(1); }
        int len;
        if (fread(&len, sizeof(int), 1, f) != 1) { fprintf(stderr, "failed read len\n"); exit(1); }
        
        // Read string
        std::string str_piece;
        str_piece.resize(len);
        if (fread(&str_piece[0], 1, len, f) != (size_t)len) { fprintf(stderr, "failed read string\n"); exit(1); }
        
        vocab[i] = str_piece;
    }
    
    fclose(f);
}

std::string Tokenizer::decode(int prev_token, int token) {
    // Simple decoding: just return the string from the vocab
    (void)prev_token;
    // Real BPE decode might treat spaces/bytes specially, but strictly for llama2.c:
    // "piece" is just the raw bytes.
    // However, we might want to handle raw bytes output if the piece starts with 0x...
    
    if (token < 0 || token >= vocab_size) {
        return "";
    }
    
    std::string piece = vocab[token];
    
    // careful with raw bytes (like <0x0A>) handling if strict, 
    // but for minimal implementation returning the stored string is usually enough.
    const char* piece_cstr = piece.c_str();
    
    // Check for <0xXX> pattern
    if (piece.length() == 6 && piece_cstr[0] == '<' && piece_cstr[1] == '0' && piece_cstr[2] == 'x' && piece_cstr[5] == '>') {
        int val = 0;
        // fast parse hex
        for (int i = 3; i < 5; i++) {
            val = val * 16;
            char c = piece_cstr[i];
            if (c >= '0' && c <= '9') val += c - '0';
            else if (c >= 'A' && c <= 'F') val += c - 'A' + 10;
            else if (c >= 'a' && c <= 'f') val += c - 'a' + 10;
        }
        char c_val = (char)val;
        return std::string(1, c_val);
    }
    
    return piece;
}

std::vector<int> Tokenizer::encode(const std::string& text, bool bos) {
    std::vector<int> tokens;
    if (bos) tokens.push_back(1); // <s>
    
    // Very simple byte-level fallback for now since full BPE encode is complex without scores/merges loaded
    // However, for the System Prompt, we typically use ASCII chars.
    // Llama 2 tokenizer usually treats each byte as a token or uses standard pieces.
    // To properly encode "{" or "JSON", we need to find the token ID.
    
    // Greedy matching (slow but sufficient for short prompts)
    std::string processing = text;
    while (!processing.empty()) {
        int best_id = -1;
        int best_len = 0;
        
        // Try to match longest prefix from vocab
        // This is O(Vocab * Len), very slow, but okay for 100 char prompt once.
        for (int i=0; i < vocab_size; i++) {
             // Skip special tokens?
             if (vocab[i].empty()) continue;
             if (vocab[i].length() > processing.length()) continue;
             
             if (processing.substr(0, vocab[i].length()) == vocab[i]) {
                 if ((int)vocab[i].length() > best_len) {
                     best_len = vocab[i].length();
                     best_id = i;
                 }
             }
        }
        
        if (best_id != -1) {
            tokens.push_back(best_id);
            processing = processing.substr(best_len);
        } else {
            // Unknown char? Skip one byte
            processing = processing.substr(1);
        }
    }
    return tokens;
}
