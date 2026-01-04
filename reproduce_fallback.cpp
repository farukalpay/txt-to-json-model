
#include "grammar_sampler.h"
#include <iostream>
#include <vector>
#include <cassert>

int main() {
    // 1. Mock Vocab
    std::vector<std::string> vocab;
    for (int i=0; i<32000; i++) vocab.push_back("TOKEN_" + std::to_string(i));
    
    // Set specific tokens of interest
    vocab[2053] = ",\\"; // The bad token
    vocab[29908] = "\""; // The good token
    vocab[376] = " \"";
    
    // 2. Init Sampler
    GrammarSampler sampler;
    sampler.build(vocab);
    
    // 3. Force stuck state
    sampler.current_state.state_id = GrammarFSM::STATE_IN_KEY_STRING;
    // trie_node is null by default or we can force it
    sampler.current_state.trie_node = nullptr; // Stuck!
    
    // 4. Test apply_constraints
    float logits[32000];
    for(int i=0; i<32000; i++) logits[i] = 0.0f;
    
    std::cout << "Running apply_constraints..." << std::endl;
    sampler.apply_constraints(logits, 32000);
    
    // 5. Check results
    // We expect valid_count=0, so fallback triggered.
    // We want to see if 29908 (quote) is boosted, or 2053 (bad token).
    
    if (logits[2053] > 0.0f) {
        std::cout << "FAIL: Fallback chose 2053 (bad token)" << std::endl;
    } else if (logits[29908] > 0.0f) {
         std::cout << "SUCCESS: Fallback chose 29908 (quote)" << std::endl;
    } else {
         std::cout << "FAIL: Fallback chose neither?" << std::endl;
         for(int i=2000; i<2060; i++) {
             if (logits[i] > 0) std::cout << "Chose " << i << ": " << vocab[i] << std::endl;
         }
    }
    
    return 0;
}
