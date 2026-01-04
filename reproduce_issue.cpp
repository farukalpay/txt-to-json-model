#include "grammar_sampler.h"
#include <iostream>
#include <vector>
#include <cassert>
#include <cstring>

// Mock vocab 
std::vector<std::string> mock_vocab = {
    "<unk>", // 0
    "<s>",   // 1
    "</s>",  // 2
    "{",     // 3
    "\"",    // 4
    ":",     // 5
    ",",     // 6
    "}",     // 7
    "theme", // 8
    "value", // 9
    " \"",   // 10
    " \"theme", // 11 - Partial or full key start
    "\"theme\"", // 12 - Full key
    "temp"   // 13
};

void print_blocked_status(GrammarSampler& sampler, const std::string& context) {
    float logits[100];
    for (int i=0; i<100; i++) logits[i] = 10.0f; // All preferred
    
    sampler.apply_constraints(logits, mock_vocab.size());
    
    printf("--- %s ---\n", context.c_str());
    for(size_t i=0; i<mock_vocab.size(); i++) {
        if (logits[i] < -1e8f) {
            printf("Token %zu '%s': BLOCKED\n", i, mock_vocab[i].c_str());
        } else {
            printf("Token %zu '%s': ALLOWED\n", i, mock_vocab[i].c_str());
        }
    }
}

int main() {
    GrammarSampler sampler;
    sampler.build(mock_vocab);

    // 1. Start object
    sampler.accept_token(3, "{"); 
    
    // 2. Insert first key "theme"
    // We simulate the tokens: "theme" (8), then " (4)? 
    // Or just "theme" (12)
    // The vocab has "theme" (8) which is just content? No, quotes matter.
    // Let's assume standard decomposition: " (4) + theme (8) + " (4)
    sampler.accept_token(4, "\"");
    sampler.accept_token(8, "theme");
    sampler.accept_token(4, "\""); // Completed key: "theme"
    
    sampler.accept_token(5, ":");
    sampler.accept_token(4, "\"");
    sampler.accept_token(9, "value");
    sampler.accept_token(4, "\"");
    sampler.accept_token(6, ",");
    
    // Now in OBJ_KEY_START
    assert(sampler.current_state.state_id == GrammarFSM::STATE_OBJ_KEY_START);
    
    // "theme" is now in used_keys
    // Let's verify we CANNOT start "theme" again.
    
    // Scenario A: Token is "\"theme" (11) (Start of key)
    // If logic is correct, this SHOULD be blocked if "theme" is leaf.
    // In our mock vocab, "theme" is effectively leaf (no "themes").
    
    // But currently, the bug is that it IS allowed.
    printf("Evaluating logits at start of second key (duplicate 'theme' exists)...\n");
    print_blocked_status(sampler, "Start of Key 2");
    
    // 3. Trap Step
    // Simulate user picking token 11 " \"theme" (which puts "theme" in buffer)
    // Token 11 is " \"theme". Note the space and quote. 
    // Wait, vocab[11] is " \"theme".
    // Does transition table handle this?
    // GrammarFSM checks `"` to enter IN_KEY.
    
    printf("\nInjecting token ' \"theme' (start of duplicate)...\n");
    sampler.accept_token(11, " \"theme"); 
    
    // Now state should be IN_KEY_STRING, buffer="theme".
    // Valid continuation is '"' (4).
    
    printf("State: %s\n", GrammarFSM::state_to_string(sampler.current_state.state_id));
    printf("Buffer: '%s'\n", sampler.current_key_buffer.c_str());
    
    // 4. Verify Trap
    // Apply constraints. All valid continuations should be blocked because of duplication.
    // Specifically, '"' (4) should be blocked.
    
    printf("\nEvaluating logits INSIDE the trap...\n");
    print_blocked_status(sampler, "Inside Trap");
    
    // Check if EVERYTHING is blocked (except maybe unk or special tokens)
    return 0;
}
