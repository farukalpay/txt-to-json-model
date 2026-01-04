#include <iostream>
#include <cstdio>
#include "common.h"

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "Usage: " << argv[0] << " <model_path>" << std::endl; return 1; }
    FILE* f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 1; }
    Config config;
    if (fread(&config, sizeof(Config), 1, f) != 1) { std::cerr << "fread failed" << std::endl; return 1; }
    fclose(f);
    std::cout << "Model: " << argv[1] << std::endl;
    std::cout << "dim: " << config.dim << std::endl;
    std::cout << "hidden_dim: " << config.hidden_dim << std::endl;
    std::cout << "n_layers: " << config.n_layers << std::endl;
    std::cout << "n_heads: " << config.n_heads << std::endl;
    std::cout << "n_kv_heads: " << config.n_kv_heads << std::endl;
    std::cout << "vocab_size: " << config.vocab_size << std::endl;
    std::cout << "seq_len: " << config.seq_len << std::endl;
    return 0;
}
