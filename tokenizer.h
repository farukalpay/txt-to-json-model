#ifndef TOKENIZER_H
#define TOKENIZER_H

#include "common.h"
#include <string>
#include <vector>
#include <map>

struct TokenIndex {
    std::string str;
    int id;
};

class Tokenizer {
public:
    Tokenizer();
    ~Tokenizer();

    void build(const char* tokenizer_path, int vocab_size);
    std::string decode(int prev_token, int token);
    std::vector<int> encode(const std::string& text, bool bos);
    
    std::vector<std::string> vocab;
    std::vector<float> vocab_scores;
    int vocab_size;
    unsigned int max_token_length;
    unsigned char byte_pieces[512]; // stores all single-byte strings
    
private:
    char* vocab_memory;
};

#endif // TOKENIZER_H
