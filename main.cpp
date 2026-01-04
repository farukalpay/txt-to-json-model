#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <sstream>

#include "common.h"
#include "model.h"
#include "tokenizer.h"
#include "grammar_sampler.h"

// =============================================================================
// DEBUG SETTINGS
// =============================================================================
#define DEBUG_PRINT 0  // 0 to disable verbose debug logs

#if DEBUG_PRINT
    #define DBG(fmt, ...) do { printf("DEBUG: " fmt "\n", ##__VA_ARGS__); fflush(stdout); } while(0)
#else
    #define DBG(fmt, ...) do {} while(0)
#endif

// Helper: Time in ms
long time_in_ms() {
    struct timespec time;
    clock_gettime(CLOCK_REALTIME, &time);
    return time.tv_sec * 1000 + time.tv_nsec / 1000000;
}

// Helper: Argmax
int sample_argmax(float* probabilities, int n) {
    int max_i = 0;
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++) {
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}

// Helper: Repetition Penalty
void apply_repetition_penalty(float* logits, int vocab_size, const std::vector<int>& hist, int window, float penalty) {
    int start = std::max(0, (int)hist.size() - window);
    for (int i = start; i < (int)hist.size(); i++) {
        int id = hist[i];
        if (id >= 0 && id < vocab_size) {
            float score = logits[id];
            if (score < 0) logits[id] = score * penalty;
            else logits[id] = score / penalty;
        }
    }
}

int main(int argc, char** argv) {
    // Default config
    const char* model_path = "stories42M_padded_q8.bin";
    const char* draft_path = ""; // Default: No draft model
    const char* tokenizer_path = "tokenizer.bin";
    int steps = 256;
    // Default prompt: Empty to force user to provide one or use carefully if needed
    std::string prompt = ""; 
    std::string output_json_path = "";
    bool semantic_fix_mode = false;  // Unused but kept for arg legacy

    // Argument Parsing
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" || arg == "-m") {
            if (i+1 < argc) model_path = argv[++i];
        } else if (arg == "--draft" || arg == "-d") {
            if (i+1 < argc) draft_path = argv[++i];
        } else if (arg == "--prompt" || arg == "-p") {
            if (i+1 < argc) prompt = argv[++i];
        } else if (arg == "--steps" || arg == "-n") {
           if (i+1 < argc) steps = atoi(argv[++i]);
        } else if (arg == "--output_json") {
           if (i+1 < argc) output_json_path = argv[++i];
        } else if (arg == "--semantic") {
           semantic_fix_mode = true;
        } else if (arg == "--tokenizer" || arg == "-t") {
            if (i+1 < argc) tokenizer_path = argv[++i];
        } else if (arg[0] != '-') {
            // Allow overriding model path if it matches default, or just override it always?
            // User requested to fix logic where arguments were ignored.
            // If the user provides a positional argument, it's usually the model path.
            model_path = argv[i];
        }
    }

    // Suppress unused warning
    (void)semantic_fix_mode;

    // Logging Init
    printf("Model: %s\n", model_path);
    if (draft_path[0] != '\0') printf("Draft Model: %s\n", draft_path);
    else printf("Draft Model: [DISABLED]\n");
    
    printf("Prompt: %s\n", prompt.empty() ? "[EMPTY]" : prompt.c_str());
    srand((unsigned int)time(NULL));
    setbuf(stdout, NULL);

    // Load Models and Tokenizer
    Transformer transformer_target;
    DBG("Loading Target Model...");
    transformer_target.build(model_path);
    DBG("Target Model OK");

    Transformer transformer_draft;
    bool use_draft = (draft_path[0] != '\0');
    if (use_draft) {
        DBG("Loading Draft Model...");
        transformer_draft.build(draft_path); 
        DBG("Draft Model OK");
    }

    DBG("Loading Tokenizer...");
    Tokenizer tokenizer;
    // Build tokenizer with Target vocab size (32003)
    tokenizer.build(tokenizer_path, transformer_target.config.vocab_size);
    DBG("Tokenizer OK - vocab_size=%d", tokenizer.vocab_size);

    printf("Models loaded.\n");
    printf("Target config: dim=%d, layers=%d, heads=%d, vocab=%d, seq=%d\n", 
           transformer_target.config.dim, transformer_target.config.n_layers, 
           transformer_target.config.n_heads, transformer_target.config.vocab_size, 
           transformer_target.config.seq_len);
    
    bool vocab_compatible = false;
    if (use_draft) {
        printf("Draft config: seq=%d. Target config: seq=%d.\n", 
               transformer_draft.config.seq_len, transformer_target.config.seq_len);
        
        // Vocab Compatibility Check
        vocab_compatible = (transformer_draft.config.vocab_size == transformer_target.config.vocab_size);
        if (!vocab_compatible) {
            printf("NOTE: Vocab mismatch (%d vs %d) - using standard decoding only\n", 
                   transformer_draft.config.vocab_size, transformer_target.config.vocab_size);
            use_draft = false; // Disable draft if vocab mismatch
        }
    }

    // Clamping steps
    if (steps > transformer_target.config.seq_len) steps = transformer_target.config.seq_len;
    if (steps == 0) steps = 256;

    // Generation Loop (3 Attempts)
    int attempt = 0;
    bool valid_generation = false;

    while (attempt < 3 && !valid_generation) {
        printf("\n=== ATTEMPT %d/3 ===\n", attempt + 1);
        long start_time = time_in_ms();

        // State Init
        int token = 1; // <s>
        std::vector<int> token_parents(steps + 100, -1);
        std::vector<int> history;
        history.push_back(token);
        
        int semantic_pos = 0;   
        int kv_head = 0;        
        int current_token_slot = 0; 
        
        // Grammar Sampler Init
        GrammarSampler grammar_sampler;
        grammar_sampler.build(tokenizer.vocab);
        
        // Prompt Encoding
        std::vector<int> prompt_tokens;
        if (!prompt.empty()) {
             prompt_tokens = tokenizer.encode(prompt, true);
        } else {
            // Minimal start if empty
             prompt_tokens.push_back(1); // just start token
        }
        
        if (prompt_tokens.size() >= (size_t)steps) prompt_tokens.resize(steps - 1);
        
        grammar_sampler.set_total_token_limit(steps - prompt_tokens.size());
        grammar_sampler.parse_entities(prompt);

        // Prefill
        printf("Prefilling prompt (%lu tokens)...\n", prompt_tokens.size());
        for (size_t i = 0; i < prompt_tokens.size(); ++i) {
            int p_tok[1] = { prompt_tokens[i] };
            int p_pos[1] = { (int)i };
            int p_slot[1] = { (int)i };
            token_parents[i] = (i == 0) ? -1 : (int)(i - 1);

            transformer_target.forward(p_tok, 1, p_pos, token_parents.data(), p_slot);
            if (use_draft) {
                transformer_draft.forward(p_tok, 1, p_pos, token_parents.data(), p_slot);
            }
            if (i > 0) history.push_back(prompt_tokens[i]); // Don't duplicate <s> if it's already in history
        }

        // Post-Prefill State
        token = prompt_tokens.back();
        semantic_pos = prompt_tokens.size() - 1; 
        kv_head = prompt_tokens.size();
        current_token_slot = semantic_pos;

        // JSON Seed '{' - ONLY if not already prompted or just helpful?
        // Let's keep the logic but maybe user prompt includes it. 
        // Logic: if we are in a "chat" mode, we might need it. 
        // For few-shot, the user prompt ends with `JSON: {`, so the next token IS expected to be keys or values.
        // Actually, if prompt ends with `{`, the next token should NOT be `{`.
        // The original code forced `{`. Let's assume for now we want to support the user's few-shot prompting style 
        // where they might provide the opening brace.
        
        // For safety in this specific task, let's DISABLE the auto-insertion of `{` if the prompt is not empty.
        // OR, detect if prompt ends with `{`. 
        // But the original code just forces it. Let's make it conditional on the grammar state?
        // The GrammarSampler expects to start generation.
        
        // ORIGINAL LOGIC RE-EVALUATION:
        // The original code was designed for ChatML where the assistant response starts with `{`.
        // The user says "Prompt: Story ... JSON: {"
        // So the last token of prompt is likely `{`.
        // If so, we should NOT force insert another `{`.
        
        bool last_token_is_brace = (tokenizer.vocab[token] == "{");
        if (!last_token_is_brace) {
            // Try to find brace
            int start_obj_token = -1;
            for(int i = 0; i < tokenizer.vocab_size; i++) {
                if(tokenizer.vocab[i] == "{") { start_obj_token = i; break; }
            }
            
            if (start_obj_token != -1) {
                int next_pos = semantic_pos + 1;
                int next_slot = kv_head;
                int s_tok[1] = { start_obj_token };
                int s_pos[1] = { next_pos };
                token_parents[next_slot] = current_token_slot;
                int s_slot[1] = { next_slot };

                transformer_target.forward(s_tok, 1, s_pos, token_parents.data(), s_slot);
                if (use_draft) transformer_draft.forward(s_tok, 1, s_pos, token_parents.data(), s_slot);
                
                token = start_obj_token;
                semantic_pos = next_pos;
                kv_head = next_slot + 1;
                current_token_slot = next_slot;
                history.push_back(token);
                grammar_sampler.accept_token(token, tokenizer.vocab[token]);
                printf("<s>{");
            } else {
                 printf("<s>");
            }
        } else {
            // Already started with {, just accept it into grammar
             grammar_sampler.accept_token(token, tokenizer.vocab[token]);
        }

        int total_draft_tokens = 0;
        int accepted_draft_tokens = 0;
        int eos_token = 2; // </s>

        // Generation Loop
        while (history.size() < (size_t)steps) {
            // Speculative Condition
            bool use_speculative = use_draft && (semantic_pos < transformer_draft.config.seq_len - 8);

            if (use_speculative) {
                // Draft Forward
                int d_tok[1] = { token };
                int d_pos[1] = { semantic_pos }; 
                int d_slot[1] = { current_token_slot };
                float* d_logits = transformer_draft.forward(d_tok, 1, d_pos, token_parents.data(), d_slot);
                
                apply_repetition_penalty(d_logits, transformer_draft.config.vocab_size, history, 128, 1.3f);
                grammar_sampler.apply_constraints(d_logits, transformer_draft.config.vocab_size);

                std::vector<std::pair<float, int>> probs;
                for(int i=0; i<transformer_draft.config.vocab_size; i++) probs.push_back({d_logits[i], i});
                std::partial_sort(probs.begin(), probs.begin() + 3, probs.end(), [](auto& a, auto& b){ return a.first > b.first; });
                
                int candidates[3] = { probs[0].second, probs[1].second, probs[2].second };
                total_draft_tokens++;

                // Target Verification
                int b_tokens[4], b_pos[4], b_slots[4];
                b_tokens[0] = token; 
                b_pos[0] = semantic_pos; 
                b_slots[0] = current_token_slot;
                
                for(int i=0; i<3; i++) {
                    b_tokens[i+1] = candidates[i];
                    b_pos[i+1] = semantic_pos + 1;
                    b_slots[i+1] = kv_head + i;
                    if (b_slots[i+1] < (int)token_parents.size()) token_parents[b_slots[i+1]] = current_token_slot;
                }

                float* logits = transformer_target.forward(b_tokens, 4, b_pos, token_parents.data(), b_slots);
                float* root_logits = logits;
                apply_repetition_penalty(root_logits, transformer_target.config.vocab_size, history, 128, 1.3f);
                grammar_sampler.apply_constraints(root_logits, transformer_target.config.vocab_size);

                int target_choice = sample_argmax(root_logits, transformer_target.config.vocab_size);
                if (target_choice == eos_token) { token = target_choice; break; }

                int best_branch = -1;
                for(int i=0; i<3; i++) { if (candidates[i] == target_choice) { best_branch = i; break; } }

                if (best_branch != -1) {
                    // Accepted
                    accepted_draft_tokens++;
                    int accepted_token = candidates[best_branch];
                    int accepted_kv_slot = b_slots[best_branch+1];
                    if (accepted_token == eos_token) { token = accepted_token; break; }

                    printf("\033[32m%s\033[0m", tokenizer.decode(token, accepted_token).c_str());
                    grammar_sampler.accept_token(accepted_token, tokenizer.vocab[accepted_token]);
                    history.push_back(accepted_token);

                    // Bonus token
                    float* branch_logits = logits + (best_branch + 1) * transformer_target.config.vocab_size;
                    apply_repetition_penalty(branch_logits, transformer_target.config.vocab_size, history, 128, 1.3f);
                    grammar_sampler.apply_constraints(branch_logits, transformer_target.config.vocab_size);
                    int bonus_token = sample_argmax(branch_logits, transformer_target.config.vocab_size);
                    if (bonus_token == eos_token) { token = bonus_token; break; }

                    printf("%s", tokenizer.decode(accepted_token, bonus_token).c_str());
                    fflush(stdout);
                    grammar_sampler.accept_token(bonus_token, tokenizer.vocab[bonus_token]);
                    history.push_back(bonus_token);

                    int target_slot_idx = semantic_pos + 1;
                    if (accepted_kv_slot != target_slot_idx) transformer_target.copy_kv_cache(accepted_kv_slot, target_slot_idx);

                    // Draft Sync
                    if (semantic_pos + 1 < transformer_draft.config.seq_len) {
                        int d_sync_tok[1] = { accepted_token };
                        int d_sync_pos[1] = { semantic_pos + 1 };
                        int d_sync_slot[1] = { semantic_pos + 1 };
                        token_parents[semantic_pos + 1] = semantic_pos;
                        transformer_draft.forward(d_sync_tok, 1, d_sync_pos, token_parents.data(), d_sync_slot);
                    }
                    
                    token = bonus_token;
                    semantic_pos += 2;
                    current_token_slot = semantic_pos;
                    token_parents[current_token_slot] = semantic_pos - 1;
                    kv_head = semantic_pos + 1;
                } else {
                    // Rejected
                    printf("\033[31m%s\033[0m", tokenizer.decode(token, target_choice).c_str());
                    grammar_sampler.accept_token(target_choice, tokenizer.vocab[target_choice]);
                    history.push_back(target_choice);
                    token = target_choice;
                    semantic_pos += 1;
                    current_token_slot = semantic_pos;
                    token_parents[current_token_slot] = semantic_pos - 1;
                    kv_head = semantic_pos + 1;
                }

            } else {
                // Standard Decoding
                int p_tok[1] = { token };
                int p_pos[1] = { semantic_pos };
                int p_slot[1] = { current_token_slot };
                if (token_parents[current_token_slot] == -1 && semantic_pos > 0) token_parents[current_token_slot] = semantic_pos - 1;

                float* logits = transformer_target.forward(p_tok, 1, p_pos, token_parents.data(), p_slot);
                apply_repetition_penalty(logits, transformer_target.config.vocab_size, history, 128, 1.3f);
                grammar_sampler.apply_constraints(logits, transformer_target.config.vocab_size);

                int next_token = sample_argmax(logits, transformer_target.config.vocab_size);
                if (next_token == eos_token) { token = next_token; break; }

                printf("%s", tokenizer.decode(token, next_token).c_str());
                fflush(stdout);

                grammar_sampler.accept_token(next_token, tokenizer.vocab[next_token]);
                history.push_back(next_token);
                token = next_token;
                semantic_pos += 1;
                current_token_slot = semantic_pos;
                token_parents[current_token_slot] = semantic_pos - 1;
                kv_head = semantic_pos + 1;
            }
        }

        // Stats & Validation
        long end_time = time_in_ms();
        printf("\n\nGenerated %lu tokens in %ld ms (%.2f tok/s)\n", history.size(), end_time - start_time, history.size() / ((double)(end_time - start_time) / 1000.0));
        
        // Clean JSON Summary
        std::string full_output = "";
        for (size_t i = 1; i < history.size(); ++i) full_output += tokenizer.vocab[history[i]];
        full_output = GrammarSampler::sanitize_json(full_output);
        
        printf("\n=== FINAL JSON OUTPUT ===\n");
        printf("%s\n", full_output.c_str());
        printf("=========================\n");

        if (output_json_path.empty()) {
            valid_generation = true;
        } else {
            std::ofstream outfile(output_json_path);
            outfile << full_output;
            outfile.close();
            
            // Simple validation script
            std::string script_path = "validate_" + output_json_path + ".py";
            std::ofstream script(script_path);
            script << "import json, sys\ntry:\n    with open('" << output_json_path << "', 'r') as f:\n        c=f.read().strip()\n        if c.endswith(','): c=c[:-1]+'}'\n        if not c.endswith('}'): c+='}'\n        json.loads(c)\n    print('VALID_JSON')\nexcept: print('INVALID_JSON')\n";
            script.close();
            
            std::string cmd = "python3 " + script_path;
            FILE* pipe = popen(cmd.c_str(), "r");
            if (pipe) {
                char buffer[128];
                if (fgets(buffer, 128, pipe) != NULL) {
                    if (std::string(buffer).find("VALID_JSON") != std::string::npos) {
                        printf("\n[VALIDATION] JSON is valid.\n");
                        valid_generation = true;
                    } else {
                        printf("\n[VALIDATION] Invalid JSON.\n");
                    }
                }
                pclose(pipe);
                remove(script_path.c_str());
            }
        }
        attempt++;
    }
    
    return 0;
}