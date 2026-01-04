#ifndef GRAMMAR_SAMPLER_H
#define GRAMMAR_SAMPLER_H

#include <vector>
#include <string>
#include <map>
#include <set>
#include <cstdint>
#include "tokenizer.h"

// --- Shadow Schema Trie ---

struct KeyTrieNode {
    std::map<char, KeyTrieNode*> children;
    bool is_end_of_key;
    union {
        uint8_t tag; // 0x01: VT_NUMERIC, 0x02: VT_STRING, 0x03: VT_BOOLEAN, 0x04: VT_NUMERIC_UNIT
        struct {
            uint8_t base_type : 3; // VT base (supports up to 0x07)
            uint8_t subtype : 5;   // e.g. 1 for cm, 2 for mi
        };
    };
    std::string full_key; // Store the full key string for reverse lookup/duplicate checks
    KeyTrieNode() : is_end_of_key(false), tag(0x02), full_key("") {} 
};

class TokenTrie {
public:
    KeyTrieNode* root;

    TokenTrie();
    ~TokenTrie();
    void insert(const std::string& key, uint8_t tag = 0x02);
    KeyTrieNode* traverse(KeyTrieNode* start_node, const std::string& fragment) const;
    bool is_end(KeyTrieNode* node) const;
private:
    void delete_node(KeyTrieNode* node);
};

// --- GrammarFSM ---

struct FSMState {
    int state_id;
    int stack_depth;
    KeyTrieNode* trie_node; // nullptr = root or off-path
};

class GrammarFSM {
public:
    enum StateId {
        STATE_START = 0,
        STATE_OBJ_KEY_START,   // Expecting "
        STATE_IN_KEY_STRING,   // Inside "key"
        STATE_COLON,           // Expecting :
        STATE_VALUE_START,     // Expecting value start (", {, number, etc)
        STATE_IN_Val_STRING,   // Inside "value"
        STATE_IN_PRIMITIVE,    // Inside true, false, null, 123...
        STATE_COMMA_OR_END,    // Expecting , or }
        STATE_INVALID = -1
    };

    int vocab_size;
    TokenTrie key_trie;
    std::vector<int8_t> transition_table; // [num_states * vocab_size]

    GrammarFSM();
    void build(const std::vector<std::string>& vocab);
    
    // Core Transition Logic
    FSMState advance(const FSMState& ctx, int token_id, const std::string& token_str);
    int8_t compute_transition(StateId start_state, const std::string& token);

    // Helpers
    static const char* state_to_string(int state_id);

private:
    void init_trie();
};

// --- GrammarSampler ---

class GrammarSampler {
public:
    GrammarFSM fsm;
    FSMState current_state;
    const std::vector<std::string>* vocab_ptr;

    // Controlled Chaos & Tracking
    std::vector<std::set<std::string>> used_keys_stack; 
    std::string current_key_buffer;
    int value_token_count;
    const int VALUE_TOKEN_LIMIT = 20;

    int brace_balance; // Explicit brace tracking
    int stuck_counter; // For mangled key detection

    GrammarSampler();

    void build(const std::vector<std::string>& vocab);
    void apply_constraints(float* logits, int vocab_size);
    void accept_token(int token_id, const std::string& token_str);
    
    // Type-Aware Logic
    enum ValueType {
        VT_STRING = 0x02,
        VT_NUMERIC = 0x01, 
        VT_BOOLEAN = 0x03,
        VT_NUMERIC_UNIT = 0x04,
        VT_SEMANTIC_STR = 0x05
    };
    ValueType target_value_type;
    uint8_t current_subtype;
    std::map<std::string, ValueType> key_type_map;
    
    // Semantic Extraction
    std::vector<std::string> story_entities;
    std::set<std::string> allowed_keys; // Whitelist
    std::map<std::string, std::string> entity_bindings; // Key -> Value force map
    
    // Value Forcing State
    bool force_value_mode;
    std::string forced_value;
    std::string pending_forced_value; 
    size_t forced_idx;

    void parse_entities(const std::string& prompt);

    // Generic Config
    void set_total_token_limit(int limit);

    // Graceful Closure & Numeric Refinement State
    int global_token_count;
    int total_token_limit;
    int closure_threshold;
    
    // Numeric Refinement
    bool primitive_has_dot;
    int primitive_token_count;
    int primitive_digit_count; // Tracks total digits in current number
    std::string last_token_str;

    void init_type_map();

    FSMState get_state() const { return current_state; }

    static std::string sanitize_json(const std::string& input);
};

#endif // GRAMMAR_SAMPLER_H
