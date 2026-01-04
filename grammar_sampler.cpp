#include "grammar_sampler.h"
#include <iostream>
#include <algorithm>
#include <cmath>
#include <regex>

// ======================================================================================
// TokenTrie Implementation (Pointer-Based for Shadow Schema)
// ======================================================================================

TokenTrie::TokenTrie() {
    root = new KeyTrieNode();
}

TokenTrie::~TokenTrie() {
    delete_node(root);
}

void TokenTrie::delete_node(KeyTrieNode* node) {
    if (!node) return;
    for (auto& pair : node->children) {
        delete_node(pair.second);
    }
    delete node;
}

void TokenTrie::insert(const std::string& key, uint8_t tag) {
    KeyTrieNode* curr = root;
    for (char c : key) {
        if (curr->children.find(c) == curr->children.end()) {
            curr->children[c] = new KeyTrieNode();
        }
        curr = curr->children[c];
    }
    curr->is_end_of_key = true;
    curr->full_key = key; // Store full key
    curr->tag = tag;
}

KeyTrieNode* TokenTrie::traverse(KeyTrieNode* start_node, const std::string& fragment) const {
    if (!start_node) return nullptr;
    KeyTrieNode* curr = start_node;
    for (char c : fragment) {
        auto it = curr->children.find(c);
        if (it == curr->children.end()) {
            return nullptr;
        }
        curr = it->second;
    }
    return curr;
}

bool TokenTrie::is_end(KeyTrieNode* node) const {
    return node && node->is_end_of_key;
}

// ======================================================================================
// GrammarFSM Implementation
// ======================================================================================

GrammarFSM::GrammarFSM() : vocab_size(0) {
    init_trie();
}

void GrammarFSM::init_trie() {
    // Basic keys only for structural FSM transition table building
    std::vector<std::string> keys = {
        "id", "name", "title", "description", "content", "type", "value", "data",
        "items", "properties", "required", "format", "enum", "default", "examples",
        "user", "role", "system", "assistant", "message", "timestamp", "created_at",
        "updated_at", "date", "time", "url", "link", "image", "src", "href",
        "width", "height", "size", "length", "count", "total", "page", "limit",
        "offset", "status", "code", "success", "error", "details",
        "info", "config", "settings", "options", "params", "query", "body",
        "response", "request", "header", "footer", "menu", "nav", "sidebar",
        "main", "article", "section", "category", "tag", "tags", "author",
        "email", "password", "username", "login", "auth", "token", "session",
        "api_key", "uuid", "guid", "hash", "salt", "version", "revision",
        "lang", "language", "locale", "timezone", "currency", "price", "cost",
        "amount", "subtotal", "tax", "shipping", "discount", "total_price",
        "order", "invoice", "payment", "card", "method", "transaction", "balance",
        "account", "profile", "preferences", "notifications", "alerts",
        "friends", "followers", "following", "likes", "comments", "shares",
        "posts", "stories", "feed", "timeline", "search", "results", "filters",
        "sort", "order_by", "group_by", "stats", "analytics", "metrics", "logs",
        "events", "actions", "triggers", "conditions", "rules", "policies",
        "permissions", "roles", "groups", "teams", "project", "task", "job",
        "workflow", "pipeline", "build", "deploy", "stage", "env", "environment",
        "host", "port", "protocol", "uri", "path", "file", "folder", "directory",
        "extension", "mime", "encoding", "charset", "compression", "quality",
        "max", "min", "avg", "median", "mode", "std_dev", "variance", "sum",
        "start", "end", "duration", "interval", "period", "frequency", "schedule",
        "calendar", "day", "month", "year", "hour", "minute", "second", "millis",
        "location", "address", "city", "state", "country", "zip", "postal_code",
        "test_key", "example", "sample", "demo", "trial", "active", "enabled",
        "visible", "hidden", "deleted", "archived", "completed", "pending", "failed",
        "input", "output", "source", "target", "dest", "destination", "origin",
        "color", "background", "foreground", "font", "style", "theme", "layout",
        "col", "row", "grid", "flex", "align", "justify", "gap", "margin", "padding",
        "border", "radius", "shadow", "opacity", "z_index", "position", "top", "left",
        "right", "bottom", "overflow", "clip", "transform", "transition", "animation",
        "event", "callback", "handler", "listener", "observer", "subject", "topic",
        "queue", "stack", "heap", "map", "set", "list", "array", "object", "string",
        "number", "integer", "boolean", "null", "float", "double", "decimal",
        "age", "summary"
    };
    
    // Note: The tags will be set during GrammarSampler::build's trie reconstruction
    for (const auto& k : keys) {
        key_trie.insert(k);
    }
}

// --- Recursive Lookahead for Dead-End Detection ---
// [STORY-AWARE] Strict Reachability Check
// Returns TRUE if there is at least one path from this node that leads to a key that is:
// 1. NOT in used_keys
// 2. AND in allowed_keys (if whitelist exists)
bool can_reach_valid_key(KeyTrieNode* node, const std::set<std::string>& used_keys, const std::set<std::string>& allowed_keys, int depth = 0) {
    if (!node) return false;
    if (depth > 20) return true; // Safety exit

    if (node->is_end_of_key) {
         bool specific_allowed = (allowed_keys.empty() || allowed_keys.find(node->full_key) != allowed_keys.end());
         bool unused = (used_keys.find(node->full_key) == used_keys.end());
         
         if (specific_allowed && unused) {
             return true; // Found a valid target!
         }
    }
    
    if (node->children.empty()) {
        return false;
    }
    
    for (auto const& [key, val] : node->children) {
        if (can_reach_valid_key(val, used_keys, allowed_keys, depth + 1)) {
             return true; 
        }
    }
    return false; 
}

void GrammarFSM::build(const std::vector<std::string>& vocab) {
    vocab_size = vocab.size();
    int num_states = 10; // Reserve enough IDs based on enum
    transition_table.resize(num_states * vocab_size);

    printf("Building GrammarFSM for %d tokens...\n", vocab_size);
    for (int s = 0; s < num_states; ++s) {
        for (int t = 0; t < vocab_size; ++t) {
            transition_table[s * vocab_size + t] = compute_transition((StateId)s, vocab[t]);
        }
    }
}

const char* GrammarFSM::state_to_string(int state_id) {
    switch(state_id) {
        case STATE_START: return "START";
        case STATE_OBJ_KEY_START: return "OBJ_KEY_START";
        case STATE_IN_KEY_STRING: return "IN_KEY_STRING";
        case STATE_COLON: return "COLON";
        case STATE_VALUE_START: return "VALUE_START";
        case STATE_IN_Val_STRING: return "IN_Val_STRING";
        case STATE_IN_PRIMITIVE: return "IN_PRIMITIVE";
        case STATE_COMMA_OR_END: return "COMMA_OR_END";
        case STATE_INVALID: return "INVALID";
        default: return "UNKNOWN";
    }
}

int8_t GrammarFSM::compute_transition(StateId start_state, const std::string& token) {
    std::string effective_token = token;
    if (token.length() == 6 && token[0] == '<' && token[1] == '0' && token[2] == 'x' && token[5] == '>') {
        int val = 0;
        for (int i = 3; i < 5; i++) {
            val *= 16;
            char c = token[i];
            if (c >= '0' && c <= '9') val += c - '0';
            else if (c >= 'A' && c <= 'F') val += c - 'A' + 10;
            else if (c >= 'a' && c <= 'f') val += c - 'a' + 10;
        }
        effective_token = std::string(1, (char)val);
    }

    StateId curr = start_state;
    bool in_string = (curr == STATE_IN_KEY_STRING || curr == STATE_IN_Val_STRING);

    // DBG("compute_transition: tok='%s' eff='%s' start_s=%d", token.c_str(), effective_token.c_str(), (int)start_state);

    for (size_t i = 0; i < effective_token.size(); ++i) {
        char c = effective_token[i];

        // Skip whitespace if not inside a string
        if (!in_string && isspace(c)) continue;

        switch (curr) {
            case STATE_START: 
                if (c == '{') curr = STATE_OBJ_KEY_START; 
                else return STATE_INVALID; 
                break;

            case STATE_OBJ_KEY_START: 
                if (c == '"') { curr = STATE_IN_KEY_STRING; in_string = true; }
                else if (c == '}') curr = STATE_COMMA_OR_END; 
                else return STATE_INVALID;
                break;
            
            case STATE_IN_KEY_STRING:
                if (c == '"') {
                    if (i > 0 && effective_token[i-1] == '\\') { }
                    else { curr = STATE_COLON; in_string = false; }
                } 
                break;
            
            case STATE_COLON:
                if (c == ':') curr = STATE_VALUE_START;
                else return STATE_INVALID;
                break;
            
            case STATE_VALUE_START:
                if (c == '"') { curr = STATE_IN_Val_STRING; in_string = true; }
                else if (c == '{') curr = STATE_OBJ_KEY_START; 
                else if (isdigit(c) || c == '-') curr = STATE_IN_PRIMITIVE;
                else if (c == 't' || c == 'f' || c == 'n') curr = STATE_IN_PRIMITIVE;
                else return STATE_INVALID;
                break;
                
            case STATE_IN_Val_STRING:
                 if (c == '"') {
                    if (i > 0 && effective_token[i-1] == '\\') { }
                    else { curr = STATE_COMMA_OR_END; in_string = false; }
                }
                break;

            case STATE_IN_PRIMITIVE:
                if (c == ',') curr = STATE_OBJ_KEY_START;
                else if (c == '}') curr = STATE_COMMA_OR_END;
                else if (isalnum(c) || c == '.' || c == '+' || c == 'e' || c == 'E') { }
                else if (isspace(c)) { curr = STATE_COMMA_OR_END; } 
                else return STATE_INVALID;
                break;
            
            case STATE_COMMA_OR_END:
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

FSMState GrammarFSM::advance(const FSMState& ctx, int token_id, const std::string& token_str) {
    FSMState next_ctx = ctx;
    int next_s = transition_table[ctx.state_id * vocab_size + token_id];
    
    if (next_s == STATE_INVALID) return ctx; 

    next_ctx.state_id = next_s;
    
    if (next_s == STATE_IN_KEY_STRING && ctx.state_id != STATE_IN_KEY_STRING) {
        size_t quote_pos = token_str.find('"');
        if (quote_pos != std::string::npos) {
            std::string content = token_str.substr(quote_pos + 1);
            size_t second_q = content.find('"');
            if (second_q != std::string::npos) {
                next_ctx.trie_node = key_trie.root; 
            } else {
                next_ctx.trie_node = key_trie.traverse(key_trie.root, content);
            }
        } 
    } 
    else if (ctx.state_id == STATE_IN_KEY_STRING && next_s == STATE_IN_KEY_STRING) {
         if (ctx.trie_node) {
             next_ctx.trie_node = key_trie.traverse(ctx.trie_node, token_str);
         }
    }
    else if (ctx.state_id == STATE_IN_KEY_STRING && next_s != STATE_IN_KEY_STRING) {
        next_ctx.trie_node = nullptr;
    }
    
    return next_ctx;
}

// ======================================================================================
// GrammarSampler Implementation
// ======================================================================================

GrammarSampler::GrammarSampler() 
    : value_token_count(0), brace_balance(0), stuck_counter(0), 
      target_value_type(VT_STRING), current_subtype(0),
      force_value_mode(false), forced_value(""), pending_forced_value(""), forced_idx(0),
      global_token_count(0), total_token_limit(2048), closure_threshold(2012),
      primitive_has_dot(false), primitive_token_count(0), primitive_digit_count(0), last_token_str("")
{
    init_type_map();
    current_state = {GrammarFSM::STATE_START, 0, fsm.key_trie.root};
    used_keys_stack.push_back({});
}

void GrammarSampler::set_total_token_limit(int limit) {
    total_token_limit = limit;
    closure_threshold = (limit > 36) ? (limit - 36) : 0;
}

void GrammarSampler::parse_entities(const std::string& prompt) {
    story_entities.clear();
    entity_bindings.clear();
    allowed_keys.clear();

    std::smatch m;
    
    // Helper to find last match
    auto find_last = [&](std::regex& rx, int group_idx, int alt_group_idx = -1) -> std::string {
        std::string last_val = "";
        auto begin = std::sregex_iterator(prompt.begin(), prompt.end(), rx);
        auto end = std::sregex_iterator();
        for (std::sregex_iterator i = begin; i != end; ++i) {
            std::smatch match = *i;
            if (alt_group_idx != -1 && match[alt_group_idx].matched) last_val = match[alt_group_idx].str();
            else last_val = match[group_idx].str();
        }
        return last_val;
    };
    
    // AGE
    std::regex age_rx("(aged?|year old)\\s*(\\d+)|(\\d+)\\s*(year old|years old)", std::regex_constants::icase);
    // Group 2 is first alt, Group 3 is second alt
    std::string age_val = find_last(age_rx, 2, 3);
    if (!age_val.empty()) {
        entity_bindings["age"] = age_val; 
        allowed_keys.insert("age");
        story_entities.push_back(age_val);
    }

    // HEIGHT
    std::regex height_strict("(\\d+)\\s*(cm|m|ft)", std::regex_constants::icase);
    // Need custom loop for height to include unit
    auto begin_h = std::sregex_iterator(prompt.begin(), prompt.end(), height_strict);
    auto end_h = std::sregex_iterator();
    std::string height_val = "";
    for (std::sregex_iterator i = begin_h; i != end_h; ++i) {
         std::smatch match = *i;
         std::string num = match[1].str();
         std::string unit = match[2].matched ? (" " + match[2].str()) : "";
         height_val = "\"" + num + unit + "\"";
         story_entities.push_back(num); // Add num to entities logic
    }
    if (!height_val.empty()) {
        entity_bindings["height"] = height_val;
        allowed_keys.insert("height");
    }

    // NAME: More robust regex
    std::regex name_rx("(named|name is|name is called|named as)\\s+([A-Z][a-z]+)", std::regex_constants::icase);
    std::string name_val = find_last(name_rx, 2);
    
    if (name_val.empty()) {
        // Fallback for "Character: Ozan" or simple "Ozan" in capitalized context
        std::regex name_fallback("([A-Z][a-z]+)\\s+(was|is|goes|saw)", std::regex_constants::icase);
        name_val = find_last(name_fallback, 1);
    }
    
    if (!name_val.empty()) {
        entity_bindings["name"] = "\"" + name_val + "\"";
        allowed_keys.insert("name");
        story_entities.push_back(name_val);
    }

    allowed_keys.insert("title");
    allowed_keys.insert("summary");
    allowed_keys.insert("description"); 

// printf("DEBUG: Semantic Extraction Result:\n");
    // for (auto const& [k, v] : entity_bindings) printf("  - ['%s'] => %s\n", k.c_str(), v.c_str());
}

void GrammarSampler::init_type_map() {
    std::vector<std::string> numerics = {"id", "width", "size", "length", "count", "total", "page", "limit", "age"};
    for (const auto& k : numerics) key_type_map[k] = VT_NUMERIC;
    
    key_type_map["height"] = VT_NUMERIC_UNIT; 
    
    std::vector<std::string> strings = {"description", "content", "type", "value", "data", "text", "summary"};
    for (const auto& k : strings) key_type_map[k] = VT_STRING;

    std::vector<std::string> semantics = {"name", "title", "location"};
    for (const auto& k : semantics) key_type_map[k] = VT_SEMANTIC_STR;
}

void GrammarSampler::build(const std::vector<std::string>& vocab) {
    fsm.build(vocab);
    vocab_ptr = &vocab;
    current_state = {GrammarFSM::STATE_START, 0, fsm.key_trie.root};
    used_keys_stack.clear();
    used_keys_stack.push_back({});
}

void GrammarSampler::accept_token(int token_id, const std::string& token_str) {
    if (token_id != 0 && token_id != 2) printf("DEBUG: Accepted token %d ('%s') State: %d\n", token_id, token_str.c_str(), current_state.state_id);
    if (token_id == 0 || token_id == 2) return; 
    
    FSMState prev_state = current_state;
    current_state = fsm.advance(current_state, token_id, token_str);

    // --- CONTEXT-AWARE TRACKING ---
    bool in_string = (prev_state.state_id == GrammarFSM::STATE_IN_KEY_STRING || 
                      prev_state.state_id == GrammarFSM::STATE_IN_Val_STRING ||
                      current_state.state_id == GrammarFSM::STATE_IN_KEY_STRING ||
                      current_state.state_id == GrammarFSM::STATE_IN_Val_STRING);

    if (!in_string) {
        for (char c : token_str) {
            if (c == '{') {
                brace_balance++;
                used_keys_stack.push_back({}); 
            } else if (c == '}') {
                brace_balance--;
                if (used_keys_stack.size() > 1) used_keys_stack.pop_back();
            }
        }
    }

    // --- ROBUST BINDING ACTIVATION (Composite Token Support) ---
    // [FIX] Detect value entry even if we skipped COLON state or processed it inside one token
    bool is_value_state = (current_state.state_id == GrammarFSM::STATE_VALUE_START ||
                           current_state.state_id == GrammarFSM::STATE_IN_Val_STRING ||
                           current_state.state_id == GrammarFSM::STATE_IN_PRIMITIVE);
    
    // We check if we just finished a key (pending is set) AND we are now in a value state (or ready to be)
    if (!pending_forced_value.empty() && is_value_state) {
         force_value_mode = true;
         forced_value = pending_forced_value;
         forced_idx = 0;
         
         // Advance index based on what we already consumed in this token
         // We need to find where the value started in the token_str
         // Heuristic: search for ':'
         size_t colon = token_str.find(':');
         if (colon != std::string::npos) {
             std::string val_part = token_str.substr(colon + 1);
             // Skip spaces in val_part match
             size_t val_char_idx = 0;
             while(val_char_idx < val_part.length() && isspace(val_part[val_char_idx])) val_char_idx++;
             
             // Now match characters
             while(val_char_idx < val_part.length() && forced_idx < (int)forced_value.length()) {
                 if (val_part[val_char_idx] == forced_value[forced_idx]) {
                     forced_idx++;
                 }
                 val_char_idx++;
             }
         }
         
         pending_forced_value = "";
    }

    // Advance force mode
    if (force_value_mode) {
         // This logic runs for SUBSEQUENT tokens.
         // For current token, we already handled it above if it triggered the mode.
         // But accept_token is called AFTER the token is chosen.
         // So for standard unforced tokens (like the first one), we just need to ensure `forced_idx` is correct.
         // The block above sets initial forced_idx.
         // But what if we were ALREADY in force mode?
         if (pending_forced_value.empty()) { // Only if we didn't JUST trigger it
             for (char c : token_str) {
                 if (forced_idx < (int)forced_value.length() && c == forced_value[forced_idx]) forced_idx++;
             }
         }
         if (forced_idx >= (int)forced_value.length()) force_value_mode = false;
    }

    // --- KEY CAPTURE ---
    if (prev_state.state_id == GrammarFSM::STATE_IN_KEY_STRING || 
        (prev_state.state_id == GrammarFSM::STATE_OBJ_KEY_START && token_str.find('"') != std::string::npos)) {
        
        size_t start = (prev_state.state_id == GrammarFSM::STATE_OBJ_KEY_START) ? (token_str.find('"') + 1) : 0;
        size_t end = token_str.find('"', start);
        
         if (end != std::string::npos) {
            current_key_buffer += token_str.substr(start, end - start);
            if (!used_keys_stack.empty()) {
                used_keys_stack.back().insert(current_key_buffer);
            }
            
            if (key_type_map.count(current_key_buffer)) {
                target_value_type = key_type_map[current_key_buffer];
            } else {
                target_value_type = VT_STRING;
            }

            if (entity_bindings.count(current_key_buffer)) pending_forced_value = entity_bindings[current_key_buffer];
            current_key_buffer = "";
        } else {
            current_key_buffer += token_str.substr(start);
        }
    }

    global_token_count++;
    if (current_state.state_id == GrammarFSM::STATE_VALUE_START || 
        current_state.state_id == GrammarFSM::STATE_IN_Val_STRING || 
        current_state.state_id == GrammarFSM::STATE_IN_PRIMITIVE) {
            value_token_count++;
            
            // Track digits for integer overflow prevention
            if (current_state.state_id == GrammarFSM::STATE_IN_PRIMITIVE) {
                for (char c : token_str) {
                    if (isdigit(c)) primitive_digit_count++;
                }
            } else {
                // Reset if not in primitive (e.g. might have just left it or not started)
                // Actually, if we just acted on a primitive and moved to comma, we reset.
                // But here we are IN the state. 
                // If we moved OUT of primitive, primitive_digit_count should be reset.
                // Wait, 'current_state' is the NEW state.
                // If new state is NOT primitive, reset.
                // But logic above: if (IN_PRIMITIVE) count.
                // We need an else block for the primitive check specifically.
            }
    } else {
        value_token_count = 0;
    }
    
    // Explicit reset if not in primitive state
    if (current_state.state_id != GrammarFSM::STATE_IN_PRIMITIVE) {
        primitive_digit_count = 0;
        primitive_has_dot = false; // Reset dot tracking too
    }
}

void GrammarSampler::apply_constraints(float* logits, int vocab_size) {
    if (!vocab_ptr) return;
    int actual_vocab_size = vocab_ptr->size();

    // --- 0. FORCE MODE ---
    if (force_value_mode && forced_idx < (int)forced_value.length()) {
        std::string rem = forced_value.substr(forced_idx);
        bool any = false;
        for (int i = 0; i < vocab_size; i++) {
            std::string s = (*vocab_ptr)[i];
            if (s.empty()) { logits[i] = -1e9f; continue; }
            
            bool match = (rem.find(s) == 0);
            if (!match && s.length() > 1 && s[0] == ' ' && rem.find(s.substr(1)) == 0) match = true;
            
            if (match) { logits[i] += 100.0f; any = true; }
            else logits[i] = -1e9f;
        }
        if (any) return; 
        force_value_mode = false; 
    }

    // --- 1. GLOBAL BLOCKERS ---
    for (int i = 0; i < vocab_size; ++i) {
        if (i < 2000) {
            std::string s = (*vocab_ptr)[i];
            bool is_essential = (s == "{" || s == "}" || s == "\"" || s == ":" || s == "," || s == " " || s == "\n");
            if (!is_essential) {
                logits[i] = -1e9f;
            }
        }
    }

    const int8_t* row = &fsm.transition_table[current_state.state_id * fsm.vocab_size];
    bool is_key_state = (current_state.state_id == GrammarFSM::STATE_OBJ_KEY_START || 
                         current_state.state_id == GrammarFSM::STATE_IN_KEY_STRING);
    bool is_structural = (current_state.state_id == GrammarFSM::STATE_OBJ_KEY_START || 
                         current_state.state_id == GrammarFSM::STATE_COLON ||
                         current_state.state_id == GrammarFSM::STATE_VALUE_START ||
                         current_state.state_id == GrammarFSM::STATE_COMMA_OR_END);

    // Whitelist check
    bool all_keys_used = false;
    if (!allowed_keys.empty() && !used_keys_stack.empty()) {
        all_keys_used = true;
        for (const auto& k : allowed_keys) {
            if (used_keys_stack.back().find(k) == used_keys_stack.back().end()) { 
                all_keys_used = false; break; 
            }
        }
    }

    int valid_count = 0;
    bool is_pushed_value = (current_state.state_id == GrammarFSM::STATE_VALUE_START || 
                            current_state.state_id == GrammarFSM::STATE_IN_Val_STRING || 
                            current_state.state_id == GrammarFSM::STATE_IN_PRIMITIVE);
    bool force_close = (value_token_count >= VALUE_TOKEN_LIMIT);

    for (int i = 0; i < vocab_size; i++) {
        if (i >= actual_vocab_size) { logits[i] = -1e9f; continue; } // Safety Check

        if (logits[i] <= -1e8f) continue;
        int next_s = row[i];
        if (next_s == GrammarFSM::STATE_INVALID) { logits[i] = -1e9f; continue; }

        std::string s = (*vocab_ptr)[i];
        std::string effective_s = s;
        if (s.length() == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
            int val = 0;
            for (int j = 3; j < 5; j++) {
                val *= 16;
                char c = s[j];
                if (c >= '0' && c <= '9') val += c - '0';
                else if (c >= 'A' && c <= 'F') val += c - 'A' + 10;
                else if (c >= 'a' && c <= 'f') val += c - 'a' + 10;
            }
            effective_s = std::string(1, (char)val);
        }

        // [MOVED] Structural Space Pruning extracted to Iron Fist logic logic


        // Closure Logic: Aggressive once all keys are found
        if (all_keys_used) {
             // [FIX] Only block new keys (structural) if we are in a position to start a new key.
             // Do NOT block ':' (COLON state) or value start!
             bool can_close_here = (current_state.state_id == GrammarFSM::STATE_OBJ_KEY_START || 
                                    current_state.state_id == GrammarFSM::STATE_COMMA_OR_END);

             if (effective_s.find('}') != std::string::npos && effective_s.find(',') == std::string::npos) {
                 logits[i] += 200.0f; // Strongly prefer PURE closing!
             } else if (can_close_here && is_structural && effective_s.find('}') == std::string::npos) {
                 logits[i] = -1e9f; continue; // Block new keys or commas
             }
        }

        if (current_state.state_id == GrammarFSM::STATE_COLON) {
            if (effective_s.find(':') != std::string::npos) {
                logits[i] += 500.0f; 
            }
        }

        // Identify needed mandatory keys once per call for efficiency
        std::set<std::string> needed_mandatory_keys;
        if (is_key_state) {
            std::vector<std::string> mandatory = {"name", "age", "height"};
            for (const auto& m : mandatory) {
                if (allowed_keys.count(m) && used_keys_stack.back().find(m) == used_keys_stack.back().end()) {
                    needed_mandatory_keys.insert(m);
                }
            }
        }

        // Object Repetition Prevention: If root is closed, stop structural progress!
        if (brace_balance <= 0 && current_state.state_id == GrammarFSM::STATE_COMMA_OR_END) {
             if (effective_s.find('{') != std::string::npos || effective_s.find(',') != std::string::npos || 
                 effective_s.find('}') != std::string::npos || effective_s.find('"') != std::string::npos) {
                  logits[i] = -1e9f; continue;
             }
        }

        // Numeric Hygiene: block dot if already has one or if at end
        if (target_value_type == VT_NUMERIC && next_s == GrammarFSM::STATE_IN_PRIMITIVE) {
             if (effective_s.find('.') != std::string::npos && primitive_has_dot) {
                  logits[i] = -1e9f; continue;
             }
             
             // Integer Limit Enforcement (4 Digits) - Aggressive
             if (primitive_digit_count >= 4) {
                 // Check if this token adds MORE digits
                 bool adds_digits = false;
                 for (char c : effective_s) {
                     if (isdigit(c)) { adds_digits = true; break; }
                 }
                 
                 if (adds_digits) {
                     logits[i] = -1e9f; continue;
                 } else {
                     // Strongly encourage breakout if we hit the limit
                     // e.g. comma, brace, space
                     if (effective_s.find(',') != std::string::npos || effective_s.find('}') != std::string::npos) {
                         logits[i] += 100.0f; 
                     }
                 }
             }
        }
        
        // Iron Fist (Keys)
        // ... (existing logic)

        // Entity Prioritization: If bounded entities are unused, discourage generic fields
        if (current_state.state_id == GrammarFSM::STATE_OBJ_KEY_START) {
            bool has_unsatisfied_entities = false;
            for (const auto& k : allowed_keys) {
                if (k == "name" || k == "age" || k == "height") {
                    if (used_keys_stack.back().find(k) == used_keys_stack.back().end()) {
                        has_unsatisfied_entities = true; break;
                    }
                }
            }
            if (has_unsatisfied_entities && (effective_s.find("summary") != std::string::npos || effective_s.find("description") != std::string::npos || effective_s.find("title") != std::string::npos)) {
                logits[i] -= 80.0f; // Strongly discourage generic keys
            }
        }

        // Structural Space Penalty: Break whitespace loops
        if (is_structural && effective_s.find_first_not_of(" ") == std::string::npos) {
            if (next_s == current_state.state_id) {
                logits[i] -= 100.0f; // HARD loop prevention
            } else {
                logits[i] -= 5.0f; // Soft discouragement for state-changing spaces
            }
        }

        // Iron Fist (Keys)
        if (is_key_state) {
            // [TRIMMED] Space handling moved above to global structural check
            if (is_structural && effective_s.find_first_not_of(" ") == std::string::npos) {
                valid_count++;
                continue; 
            }

            KeyTrieNode* start = (current_state.state_id == GrammarFSM::STATE_OBJ_KEY_START) ? fsm.key_trie.root : current_state.trie_node;
            
            // [FIX] Off-Trie Rescue: If we are already lost (start is null), stop enforcing strict Trie.
            if (!start && current_state.state_id == GrammarFSM::STATE_IN_KEY_STRING) {
                // We are off the rails. Allow " to close, allow simple chars to continue.
                if (effective_s.find('"') != std::string::npos) {
                    logits[i] += 50.0f; // Please close this broken key
                } else {
                    // Slight penalty to discourage long broken keys
                    logits[i] -= 5.0f;
                }
                if (logits[i] > -1e8f) valid_count++;
                continue; 
            }

            std::string content = "";
            bool closes = false;
            if (current_state.state_id == GrammarFSM::STATE_OBJ_KEY_START) {
                size_t q = effective_s.find('"');
                if (q == std::string::npos) { 
                    if (effective_s.find('}') == std::string::npos) { logits[i] = -1e9f; continue; } 
                } else {
                    std::string p = effective_s.substr(q+1);
                    size_t q2 = p.find('"');
                    if (q2 != std::string::npos) { content = p.substr(0, q2); closes = true; }
                    else content = p;
                }
            } else {
                size_t q = effective_s.find('"');
                if (q != std::string::npos) { content = effective_s.substr(0, q); closes = true; }
                else content = effective_s;
            }

            KeyTrieNode* node = fsm.key_trie.traverse(start, content);
            if (!node) { logits[i] = -1e9f; continue; }

            // Deep Proactive Guidance:
            // Check if this token leads to any mandatory key (even partially)
            // If so, boost it to force progress along the mandatory path.
            if (!needed_mandatory_keys.empty()) {
                if (can_reach_valid_key(node, used_keys_stack.back(), needed_mandatory_keys)) {
                     logits[i] += 500.0f;
                }
            }
            if (closes && !node->is_end_of_key) { 
                logits[i] = -1e9f; continue; 
            }
            
            // If we have specific allowed keys, enforce them. 
            // Otherwise, any key in the Trie is valid.
            if (!allowed_keys.empty()) {
                if (!can_reach_valid_key(node, used_keys_stack.back(), allowed_keys)) { 
                    logits[i] = -1e9f; continue; 
                }
            }

            if (closes) {
                std::string full = (current_state.state_id == GrammarFSM::STATE_OBJ_KEY_START) ? content : (current_key_buffer + content);
                
                if (!allowed_keys.empty()) {
                    if (allowed_keys.find(full) == allowed_keys.end()) { 
                        logits[i] = -1e9f; continue; 
                    }
                    if (used_keys_stack.back().count(full)) { 
                        logits[i] = -1e9f; continue; 
                    }
                }

                // [FIX] Strict Type Constraint for Composite Tokens
                // If the token contains the value start (e.g. '": "O'), verify it matches the key's type/binding.
                size_t val_start_pos = effective_s.find(':', (current_state.state_id == GrammarFSM::STATE_OBJ_KEY_START ? effective_s.find('"')+1 : 0));
                if (val_start_pos != std::string::npos && val_start_pos + 1 < effective_s.length()) {
                     char first_val_char = effective_s[val_start_pos + 1];
                     // Skip space if any
                     if (first_val_char == ' ' && val_start_pos + 2 < effective_s.length()) first_val_char = effective_s[val_start_pos + 2];
                     else if (first_val_char == ' ') first_val_char = 0; // Just space, no value start yet

                     if (first_val_char != 0) {
                         ValueType type = VT_STRING; // Default
                         if (key_type_map.count(full)) type = key_type_map[full];
                         else if (node) type = (ValueType)node->base_type;

                         bool type_mismatch = false;
                         if (type == VT_NUMERIC || type == VT_NUMERIC_UNIT) {
                             if (!isdigit(first_val_char) && first_val_char != '-' && first_val_char != '.') type_mismatch = true;
                         } else if (type == VT_STRING || type == VT_SEMANTIC_STR) {
                             if (first_val_char != '"') type_mismatch = true;
                         } else if (type == VT_BOOLEAN) {
                             if (first_val_char != 't' && first_val_char != 'f') type_mismatch = true;
                         }

                         if (type_mismatch) { logits[i] = -1e9f; continue; }

                         // Check Binding Consistency
                         if (entity_bindings.count(full)) {
                             std::string expected = entity_bindings[full];
                             std::string remnant = effective_s.substr(val_start_pos + 1);
                             // Trim leading space from remnant for comparison
                             size_t non_space = remnant.find_first_not_of(" ");
                             if (non_space != std::string::npos) {
                                 remnant = remnant.substr(non_space);
                                 if (expected.find(remnant) != 0) {
                                     logits[i] = -1e9f; continue; // Violates forced value
                                 }
                             }
                         }
                     }
                }
            }
        }

        // Object Closure Guard: Prevent closing if mandatory entities are missing
        // [FIX] deadlock prevention: Only block '}' if we have at least one valid key reachable!
        if (effective_s.find('}') != std::string::npos) {
            bool has_unsatisfied_entities = false;
            for (const auto& k : allowed_keys) {
                if (k == "name" || k == "age" || k == "height") {
                    if (used_keys_stack.back().find(k) == used_keys_stack.back().end()) {
                        has_unsatisfied_entities = true; break;
                    }
                }
            }
            if (has_unsatisfied_entities && !all_keys_used) {
                 // Ensure we don't deadlock: Only block } if there's actually a valid key we can pick
                 // For now, we assume the Trie logic below allows at least one key.
                 // But if everything else is masked, we are in trouble.
                 // We'll rely on the Fallback to picking a key if valid_count hits 0.
                 logits[i] -= 100.0f; // Strongly discourage, but don't hard block (allows fallback to pick it if desperate)
                 // content = ""; // Don't block hard: logits[i] = -1e9f; 
                 // We prefer the model to pick a key, but if it CAN'T, let it close rather than loop.
            }
        }

        // Bird's Wing (Values) with Strict Limit
        if (is_pushed_value && force_close) {
             if (effective_s.find('"') != std::string::npos || effective_s.find(',') != std::string::npos || effective_s.find('}') != std::string::npos) {
                  logits[i] += 150.0f; // Force the end of the value
             } else {
                  logits[i] = -1e9f; continue; 
             }
        }

        // Semantic Logit Injection: Boost tokens matching story entities
        if (is_pushed_value && !force_close) {
            bool matches_any_entity = false;
            for (const auto& entity : story_entities) {
                if (entity.find(effective_s) != std::string::npos || effective_s.find(entity) != std::string::npos) {
                    matches_any_entity = true; break;
                }
            }
            if (matches_any_entity) {
                logits[i] += 40.0f; // Strong boost for story-relevant tokens
            }
        }
        if (next_s == GrammarFSM::STATE_IN_Val_STRING && (target_value_type == VT_NUMERIC || target_value_type == VT_NUMERIC_UNIT)) { logits[i] = -1e9f; continue; }
        if (next_s == GrammarFSM::STATE_IN_PRIMITIVE && (target_value_type == VT_STRING || target_value_type == VT_SEMANTIC_STR)) { logits[i] = -1e9f; continue; }

        // Strict Numeric Hygiene for VT_NUMERIC
        if (next_s == GrammarFSM::STATE_IN_PRIMITIVE && target_value_type == VT_NUMERIC) {
            // Only allow digits, minus, and dot (if not already dot)
            bool numeric_char = false;
            for (char c : effective_s) {
                if (isdigit(c) || c == '-' || c == '.') numeric_char = true;
                else if (isspace(c) || c == ',' || c == '}') { /* Allow terminators */ }
                else { numeric_char = false; break; }
            }
            if (!numeric_char && !effective_s.empty() && effective_s.find_first_not_of(" ,}") != std::string::npos) {
                logits[i] = -1e9f; continue;
            }
        }

        if (logits[i] > -1e8f) valid_count++;
    }

    if (valid_count == 0) {
        printf("DEBUG: Fallback triggered (current_state=%s)\n", GrammarFSM::state_to_string(current_state.state_id));
        
        bool found_fallback = false;

        // EMERGENCY ESCAPE: If in string/key, FORCE a valid extension OR a quote
        if (current_state.state_id == GrammarFSM::STATE_IN_KEY_STRING || 
            current_state.state_id == GrammarFSM::STATE_IN_Val_STRING) {
            
            // [FIX] Try to find specific valid extensions first!
            KeyTrieNode* start = current_state.trie_node;
            bool found_extension = false;

            if (current_state.state_id == GrammarFSM::STATE_IN_KEY_STRING && start) {
                for (int i=0; i<vocab_size; i++) {
                    std::string s = (*vocab_ptr)[i];
                    KeyTrieNode* next = fsm.key_trie.traverse(start, s);
                    // Check if this extension is valid
                    if (next && can_reach_valid_key(next, used_keys_stack.back(), allowed_keys)) {
                         logits[i] = 100.0f; found_extension = true; found_fallback = true;
                         printf("DEBUG: Fallback RECOVERY -> guiding to token %d ('%s')\n", i, s.c_str());
                         break; // Found one, take it!
                    }
                }
            }

            if (!found_extension) {
                // If no extension, THEN force quote
                for (int i=0; i<vocab_size; i++) {
                    std::string s = (*vocab_ptr)[i];
                    if (s == "\"" || s == " \"") {
                         printf("DEBUG: Fallback EMERGENCY BREAK -> forcing quote token %d ('%s')\n", i, s.c_str());
                         logits[i] = 100.0f;
                         found_fallback = true;
                         break; 
                    }
                }
            }
        }

        if (!found_fallback) {
            for (int i=0; i<vocab_size; i++) {
                if (i < 2000) continue; 
                if (row[i] != GrammarFSM::STATE_INVALID) {
                    std::string s = (*vocab_ptr)[i];
                    std::string eff = s;
                    if (s.length() == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') eff = " "; 
                    
                    if (eff.find_first_not_of(" ") == std::string::npos || 
                        eff.find('}') != std::string::npos || eff.find(',') != std::string::npos || eff.find(':') != std::string::npos) {
                        printf("DEBUG: Fallback chose token %d ('%s')\n", i, s.c_str());
                        logits[i] = 10.0f; 
                        found_fallback = true;
                        break; 
                    }
                }
            }
        }
        
        // Super fallback if still nothing
        if (!found_fallback) {
             printf("DEBUG: Fallback FAILED completely. Unmasking all valid structural transitions.\n");
             for(int i=0; i<vocab_size; i++) {
                 if (row[i] != GrammarFSM::STATE_INVALID) logits[i] = -10.0f; // Give a chance
             }
        }
    }
}

std::string GrammarSampler::sanitize_json(const std::string& input) {
    std::string output = input;
    
    // (1) Remove trailing dots before } or , (regex: "(\d+)\.\s*([},])" → "$1$2")
    output = std::regex_replace(output, std::regex(R"((\d+)\.\s*([},]))"), "$1$2");
    
    // (2) Trim extra spaces after colons and normalize to single space (regex: ":\s+" → ": ")
    output = std::regex_replace(output, std::regex(R"(:\s+)"), ": ");
    
    // (3) Trim extra spaces inside string values before closing quote (regex: "\s+\"" → "\"")
    output = std::regex_replace(output, std::regex(R"(\s+\")"), "\"");
    
    return output;
}
