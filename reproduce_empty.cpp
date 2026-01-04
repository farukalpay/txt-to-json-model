#include "grammar_sampler.h"
#include "tokenizer.h"
#include <iostream>
#include <vector>
#include <string>

int main() {
    // Mock vocab
    std::vector<std::string> vocab = {"<unk>", "<s>", "</s>", "{", "}", "\"", ":", ",", "name", "age", "height", " ", "  ", "\n", "<0x22>", " ", "  ", "}}"};
    int vocab_size = vocab.size();

    GrammarSampler sampler;
    sampler.build(vocab);
    sampler.allowed_keys = {"name", "age", "height"};

    std::cout << "Initial state: " << sampler.current_state.state_id << " (" << GrammarFSM::state_to_string(sampler.current_state.state_id) << ")" << std::endl;

    // 1. Accept '{'
    sampler.accept_token(3, "{");
    std::cout << "After '{', state: " << sampler.current_state.state_id << " (" << GrammarFSM::state_to_string(sampler.current_state.state_id) << ")" << std::endl;

    // 2. Apply constraints
    std::vector<float> logits(vocab_size, 0.0f);
    
    // Explicitly check transition for }}
    int next_s_double = sampler.fsm.transition_table[sampler.current_state.state_id * vocab_size + 17];
    std::cout << "Transition for '}}' (17) from OBJ_KEY_START: " << (int)next_s_double << " (" << GrammarFSM::state_to_string(next_s_double) << ")" << std::endl;

    int next_s_sp1 = sampler.fsm.transition_table[sampler.current_state.state_id * vocab_size + 11];
    std::cout << "Transition for ' ' (11) from OBJ_KEY_START: " << (int)next_s_sp1 << " (" << GrammarFSM::state_to_string(next_s_sp1) << ")" << std::endl;

    int next_s_sp2 = sampler.fsm.transition_table[sampler.current_state.state_id * vocab_size + 15];
    std::cout << "Transition for ' ' (15) from OBJ_KEY_START: " << (int)next_s_sp2 << " (" << GrammarFSM::state_to_string(next_s_sp2) << ")" << std::endl;

    sampler.apply_constraints(logits.data(), vocab_size);

    std::cout << "Allowed tokens after '{':" << std::endl;
    for (int i = 0; i < vocab_size; i++) {
        if (logits[i] > -1e8f) {
            std::cout << "  - [" << i << "] '" << vocab[i] << "' (logit=" << logits[i] << ")" << std::endl;
        }
    }

    return 0;
}
