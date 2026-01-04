#include <iostream>
#include <vector>
#include <string>
#include "tokenizer.h"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <tokenizer_path> <vocab_size>" << std::endl;
        return 1;
    }
    const char* path = argv[1];
    int vocab_size = std::stoi(argv[2]);

    Tokenizer tokenizer;
    tokenizer.build(path, vocab_size);

    std::cout << "Vocab Size: " << tokenizer.vocab_size << std::endl;
    for (int i = 0; i < 10; ++i) {
        std::cout << "Token " << i << ": [" << tokenizer.vocab[i] << "]" << std::endl;
    }
    for (int i = vocab_size - 10; i < vocab_size; ++i) {
        std::cout << "Token " << i << ": [" << tokenizer.vocab[i] << "]" << std::endl;
    }
    return 0;
}
