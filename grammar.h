#ifndef GRAMMAR_H
#define GRAMMAR_H

#include <vector>
#include <string>
#include <iostream>
#include <cstring>
#include <algorithm>

// Lightweight State Tracker
struct FSMState {
    int state_id;
    int stack_depth;
    // For partial string matching state (simple version: just track if we are in a string)
    // To handle "partial tokens" robustly in a single pass, we can just treat the state
    // as refined states.
};

class GrammarFSM {
public:
    // States
    enum StateId {
        STATE_START = 0,        // Expects '{'
        STATE_OBJ_KEY_START,    // Expects '"' (start of key) or '}' (end of empty obj)
        STATE_IN_KEY_STRING,    // Inside key string, expects chars or '"'
        STATE_COLON,            // Expects ':'
        STATE_VALUE_START,      // Expects value start
        STATE_IN_Val_STRING,    // Inside value string
        STATE_IN_PRIMITIVE,     // Inside a number/bool/null
        STATE_COMMA_OR_END,     // Expects ',' or '}'
        STATE_INVALID = -1
    };

    // We use a flat transition table: [current_state * vocab_size + token_id] -> next_state
    std::vector<int8_t> transition_table;
    int vocab_size;
    
    GrammarFSM() : vocab_size(0) {}

    void build(const std::vector<std::string>& vocab) {
        vocab_size = vocab.size();
        int num_states = 9; // Size of enum (excluding INVALID)
        transition_table.resize(num_states * vocab_size);

        printf("Building GrammarFSM for %d tokens...\n", vocab_size);

        // Precompute checks for all tokens
        for (int s = 0; s < num_states; ++s) {
            for (int t = 0; t < vocab_size; ++t) {
                transition_table[s * vocab_size + t] = compute_transition((StateId)s, vocab[t]);
            }
        }
    }
    
    // Check if a token is valid for the current state
    bool is_valid(const FSMState& ctx, int token_id) const {
        if (token_id < 0 || token_id >= vocab_size) return false;
        int next = transition_table[ctx.state_id * vocab_size + token_id];
        
        if (next != STATE_INVALID) {
             if (ctx.state_id == STATE_COMMA_OR_END || ctx.state_id == STATE_OBJ_KEY_START) {
                 if (is_closing_brace_token(token_id)) {
                     if (ctx.stack_depth <= 0) return false;
                 }
             }
             return true;
        }
        return false;
    }

    // Advance the state. Returns new state.
    FSMState advance(const FSMState& ctx, int token_id, const std::string& token_str) {
        FSMState next_ctx = ctx;
        int next_s = transition_table[ctx.state_id * vocab_size + token_id];
        
        if (next_s == STATE_INVALID) return ctx; 

        next_ctx.state_id = next_s;
        
        for (char c : token_str) {
            if (c == '{') next_ctx.stack_depth++;
            else if (c == '}') next_ctx.stack_depth--;
        }
        
        return next_ctx;
    }

private:
    bool is_closing_brace_token(int /*token_id*/) const {
        return false; 
    }

    int8_t compute_transition(StateId start_state, const std::string& token) {
        if (token.find("<0x") == 0) return STATE_INVALID; 
        if (token == "<unk>" || token == "<s>" || token == "</s>") return STATE_INVALID;

        StateId curr = start_state;
        
        for (size_t i = 0; i < token.size(); ++i) {
            char c = token[i];
            
            switch (curr) {
                case STATE_START: 
                    if (isspace(c)) continue;
                    if (c == '{') curr = STATE_OBJ_KEY_START; 
                    else return STATE_INVALID; 
                    break;

                case STATE_OBJ_KEY_START: 
                    if (isspace(c)) continue;
                    if (c == '"') curr = STATE_IN_KEY_STRING;
                    else if (c == '}') curr = STATE_COMMA_OR_END; 
                    else return STATE_INVALID;
                    break;
                
                case STATE_IN_KEY_STRING:
                    if (c == '"') {
                        if (i > 0 && token[i-1] == '\\') { }
                        else curr = STATE_COLON; 
                    }
                    break;
                
                case STATE_COLON:
                    if (isspace(c)) continue;
                    if (c == ':') curr = STATE_VALUE_START;
                    else return STATE_INVALID;
                    break;
                
                case STATE_VALUE_START:
                    if (isspace(c)) continue;
                    if (c == '"') curr = STATE_IN_Val_STRING;
                    else if (c == '{') curr = STATE_OBJ_KEY_START; 
                    else if (c == '[') return STATE_INVALID; // No arrays for now
                    else if (isalnum(c) || c == '-' || c == '.') {
                         curr = STATE_IN_PRIMITIVE; 
                    }
                    else return STATE_INVALID; 
                    break;
                    
                case STATE_IN_Val_STRING:
                     if (c == '"') {
                        if (i > 0 && token[i-1] == '\\') { }
                        else curr = STATE_COMMA_OR_END;
                    }
                    break;

                case STATE_IN_PRIMITIVE:
                    // If we see space, comma, or }, we end primitive
                    if (isspace(c)) { curr = STATE_COMMA_OR_END; continue; }
                    if (c == ',') curr = STATE_OBJ_KEY_START;
                    else if (c == '}') curr = STATE_COMMA_OR_END;
                    else if (isalnum(c) || c == '-' || c == '.') {
                        // Stay in primitive
                    }
                    else return STATE_INVALID;
                    break;
                
                case STATE_COMMA_OR_END:
                    if (isspace(c)) continue;
                    if (c == ',') curr = STATE_OBJ_KEY_START;
                    else if (c == '}') curr = STATE_COMMA_OR_END; 
                    else return STATE_INVALID;
                    break;

                default:
                    return STATE_INVALID;
            }
        }
        return (int8_t)curr;
    }
};

#endif // GRAMMAR_H
