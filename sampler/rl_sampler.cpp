// llama-rl-sampler: domain-aware CPU sampler for off-policy RL (final project, Part A).
//
// What it does
//   A1  shared-prefix reuse: the system prompt + schema (identical for every task) is prefilled ONCE
//       into sequence 0 and stays resident. For each task the question suffix is prefilled into seq 1,
//       copied to seqs 2..G with llama_memory_seq_cp, and all G sequences are decoded in one batch.
//   A2  grammar-constrained decoding (optional, --grammar): a lazy GBNF grammar that activates when
//       the model opens a ```sql block. The stored behaviour logprob is the MASKED one (the distribution
//       the sampler really drew from); the unmasked logprob and the mask id are stored as well.
//   naive  baseline: G independent runs, each prefilling the full prompt alone (--mode naive).
//   rescore  teacher-forced rescoring of stored completions (check C1), two layouts:
//              batch  = whole completion in one forward pass (independent numerical path)
//              replay = same batch composition as sampling (G sequences stepped together)
//   check-tokens  llama.cpp tokenisation of the rendered prompt text == the Hugging Face ids.
//
// Grammar masks are cached: llama.cpp's grammar check walks all 128k tokens (~50 ms per sequence-step on a
// laptop core), but the allowed set is a pure function of the grammar's parse state (stacks + partial
// UTF-8), and a text-to-SQL answer visits only a handful of states.  The cache key is that state, made
// position-independent by numbering grammar elements, so a hit returns exactly what the full check would.
// --grammar-verify N re-runs the full check on the first N hits and aborts on any difference.
//
// Sampling defines mu exactly: temperature 1, no top-k / top-p / min-p, no repetition penalty.
// We do not use llama.cpp's sampler chain; we compute log softmax(l) over the full vocabulary in
// double precision and draw by inverse CDF with a per-(seed, task, g) RNG, so the logged
// logprob is exactly the probability the token was drawn with.

#include "llama.h"
#include "llama-grammar.h"   // internal (pinned commit): direct grammar access for exact mask caching

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using json = nlohmann::json;

// ---------------------------------------------------------------------------------------------
// arguments

struct Args {
    std::string model, prompts, out, mode = "a1", lora, grammar_file, grammar_trigger = "```[sS][qQ][lL]";
    std::string rescore, rescore_layout = "batch", masks_out, check_tokens;
    int G = 8, max_new = 384, threads = 4, n_batch = 2048, rescore_limit = 20, grammar_verify = 0;
    uint64_t seed = 1234;
    float lora_scale = 1.0f;
    bool greedy = false, kv_unified = false, verbose = false, no_repack = false, kv_f32 = false, no_mmap = false;
    int fa = -1;  // -1 auto, 0 off, 1 on
};

static void usage() {
    fprintf(stderr,
        "usage:\n"
        "  llama-rl-sampler -m model.gguf --prompts prompts.json --out raw.jsonl [options]\n"
        "  llama-rl-sampler -m model.gguf --prompts prompts.json --rescore rollouts.jsonl --out rescored.jsonl\n"
        "  llama-rl-sampler -m model.gguf --check-tokens prompts.json\n"
        "options:\n"
        "  --mode a1|naive         shared-prefix batched sampler (default) or G independent runs\n"
        "  -G N                    completions per task (default 8)\n"
        "  --max-new N             max new tokens (default 384)\n"
        "  --seed S                base seed (default 1234)\n"
        "  -t N                    threads (default 4)\n"
        "  --grammar F.gbnf        A2: lazy GBNF grammar; --grammar-trigger REGEX (default ```sql)\n"
        "  --masks-out F.json      where to write the grammar mask table (default <out>.masks.json)\n"
        "  --grammar-verify N      re-check the first N mask-cache hits with the full grammar walk (debug)\n"
        "  --lora F.gguf           LoRA adapter on top of the base (--lora-scale s)\n"
        "  --greedy                argmax instead of sampling (check C5)\n"
        "  --kv-unified            one KV buffer shared by all sequences (default: one stream per sequence)\n"
        "  --fa on|off|auto        flash attention (default auto)\n"
        "  --no-repack             do not repack weights (CPU extra buffers); decode and prefill then share kernels\n"
        "  --no-mmap               read the model into memory instead of mmap (lower peak RSS, Project 1)\n"
        "  --kv-f32                f32 KV cache (default f16): no f16 rounding of K/V, so logprobs do not depend on batch shape\n"
        "  --rescore-layout batch|replay, --rescore-limit N (completions, default 20; 0 = all)\n");
}

static bool parse_args(int argc, char ** argv, Args & a) {
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", k.c_str()); exit(1); }
            return argv[++i];
        };
        if (k == "-m") a.model = next();
        else if (k == "--prompts") a.prompts = next();
        else if (k == "--out") a.out = next();
        else if (k == "--mode") a.mode = next();
        else if (k == "-G") a.G = std::stoi(next());
        else if (k == "--max-new") a.max_new = std::stoi(next());
        else if (k == "--seed") a.seed = std::stoull(next());
        else if (k == "-t") a.threads = std::stoi(next());
        else if (k == "--n-batch") a.n_batch = std::stoi(next());
        else if (k == "--grammar") a.grammar_file = next();
        else if (k == "--grammar-trigger") a.grammar_trigger = next();
        else if (k == "--masks-out") a.masks_out = next();
        else if (k == "--grammar-verify") a.grammar_verify = std::stoi(next());
        else if (k == "--lora") a.lora = next();
        else if (k == "--lora-scale") a.lora_scale = std::stof(next());
        else if (k == "--greedy") a.greedy = true;
        else if (k == "--kv-unified") a.kv_unified = true;
        else if (k == "--no-repack") a.no_repack = true;
        else if (k == "--kv-f32") a.kv_f32 = true;
        else if (k == "--no-mmap") a.no_mmap = true;
        else if (k == "--fa") { auto v = next(); a.fa = v == "on" ? 1 : v == "off" ? 0 : -1; }
        else if (k == "--rescore") a.rescore = next();
        else if (k == "--rescore-layout") a.rescore_layout = next();
        else if (k == "--rescore-limit") a.rescore_limit = std::stoi(next());
        else if (k == "--check-tokens") a.check_tokens = next();
        else if (k == "-v") a.verbose = true;
        else if (k == "-h" || k == "--help") { usage(); exit(0); }
        else { fprintf(stderr, "unknown argument %s\n", k.c_str()); usage(); return false; }
    }
    if (a.model.empty()) { usage(); return false; }
    return true;
}

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
    std::stringstream ss; ss << f.rdbuf(); return ss.str();
}

// ---------------------------------------------------------------------------------------------
// prompts

struct Task { std::string task_id, text; std::vector<llama_token> suffix; };
struct Prompts { std::vector<llama_token> prefix; std::vector<Task> tasks; size_t max_suffix = 0; };

static Prompts load_prompts(const std::string & path) {
    json j = json::parse(read_file(path));
    Prompts p;
    p.prefix = j.at("prefix_ids").get<std::vector<llama_token>>();
    for (auto & t : j.at("tasks")) {
        Task k;
        k.task_id = t.at("task_id").get<std::string>();
        k.suffix  = t.at("suffix_ids").get<std::vector<llama_token>>();
        k.text    = t.value("text", "");
        p.max_suffix = std::max(p.max_suffix, k.suffix.size());
        p.tasks.push_back(std::move(k));
    }
    return p;
}

// ---------------------------------------------------------------------------------------------
// RNG: one independent stream per (seed, task, completion index) so runs are reproducible and the
// naive and A1 samplers draw with the same random numbers (useful to compare them token by token).

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static uint64_t fnv1a(const std::string & s) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}
static std::mt19937_64 make_rng(uint64_t seed, const std::string & task_id, int g) {
    return std::mt19937_64(splitmix64(splitmix64(seed) ^ splitmix64(fnv1a(task_id)) ^ splitmix64((uint64_t) g + 7)));
}
static double uniform01(std::mt19937_64 & rng) { return (double) (rng() >> 11) * (1.0 / 9007199254740992.0); }

// ---------------------------------------------------------------------------------------------
// grammar masks: every distinct allowed set seen during sampling gets an id; the table is written
// next to the rollouts so the trainer can apply exactly the same mask if it wants to.

struct MaskTable {
    std::unordered_map<uint64_t, std::vector<int>> by_hash;  // hash -> candidate mask ids
    std::vector<std::pair<bool, std::vector<int32_t>>> masks; // (is_allow_list, ids)
    int get(bool allow, const std::vector<int32_t> & ids) {
        uint64_t h = allow ? 0x51ed27ULL : 0x2545F49ULL;
        for (int32_t v : ids) h = splitmix64(h ^ (uint64_t) v);
        auto & cands = by_hash[h];
        for (int c : cands) if (masks[c].first == allow && masks[c].second == ids) return c;
        masks.emplace_back(allow, ids);
        cands.push_back((int) masks.size() - 1);
        return (int) masks.size() - 1;
    }
    json to_json() const {
        json j = json::array();
        for (size_t i = 0; i < masks.size(); i++)
            j.push_back({{"id", i}, {"type", masks[i].first ? "allow" : "deny"}, {"ids", masks[i].second}});
        return j;
    }
};

// ---------------------------------------------------------------------------------------------
// grammar state (one per sequence) and the shared mask cache

struct Grammar {
    llama_grammar * g = nullptr;
    std::unordered_map<const llama_grammar_element *, int> eid;   // element pointer -> stable number
    ~Grammar() { if (g) llama_grammar_free_impl(g); }
};

static Grammar * make_grammar_state(const std::string & gbnf, const std::string & trigger, const llama_vocab * vocab) {
    if (gbnf.empty()) return nullptr;
    const char * pat = trigger.c_str();
    auto * G = new Grammar();
    G->g = llama_grammar_init_impl(vocab, gbnf.c_str(), "root", true, &pat, 1, nullptr, 0);
    if (!G->g) { fprintf(stderr, "grammar failed to parse\n"); exit(1); }
    int n = 0;
    for (const auto & rule : G->g->rules) for (const auto & el : rule) G->eid[&el] = n++;
    return G;
}

// Accept a sampled token into the grammar.  The lazy grammar is inactive until the trigger ("```sql") appears;
// a token that completes the trigger and goes on with text the grammar forbids (e.g. "```" + "sqlite": the
// trigger matches "```sql", then "ite" is rejected) cannot be masked beforehand, and llama.cpp throws.  That
// completion ends there (finish "grammar"; its answer block is malformed, so the verifier gives 0).
static bool grammar_accept(Grammar * G, llama_token t) {
    try {
        llama_grammar_accept_impl(*G->g, t);
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

// exact, position-independent key of the parse state
static std::string grammar_key(const Grammar & G) {
    std::vector<std::string> st;
    st.reserve(G.g->stacks.size());
    for (const auto & stack : G.g->stacks) {
        std::string k;
        for (const auto * el : stack) { int id = G.eid.at(el); k.append((const char *) &id, sizeof(id)); }
        st.push_back(std::move(k));
    }
    std::sort(st.begin(), st.end());
    std::string key;
    key.append((const char *) &G.g->partial_utf8.value, sizeof(uint32_t));
    key.append((const char *) &G.g->partial_utf8.n_remain, sizeof(int));
    for (auto & k : st) { uint32_t len = (uint32_t) k.size(); key.append((const char *) &len, 4); key += k; }
    return key;
}

// ---------------------------------------------------------------------------------------------
// one position: the distribution mu(. | context), optionally masked by the grammar

struct StepOut { llama_token tok; double lp; double lp_unmasked; int mask_id; };

struct Stepper {
    const llama_vocab * vocab = nullptr;
    int n_vocab = 0;
    MaskTable * masks = nullptr;
    int verify_left = 0;
    std::vector<llama_token_data> cur;
    std::vector<char> denied;
    std::unordered_map<std::string, int> cache;   // grammar state -> mask id (-1: nothing denied)
    double grammar_ms = 0, softmax_ms = 0;
    long n_masked = 0, n_steps = 0, n_full_checks = 0, n_cache_hits = 0;

    // full llama.cpp check over the whole vocabulary -> deny flags
    void full_check(Grammar * G) {
        cur.resize(n_vocab);
        for (int i = 0; i < n_vocab; i++) cur[i] = {i, 0.0f, 0.0f};
        llama_token_data_array arr = {cur.data(), (size_t) n_vocab, -1, false};
        llama_grammar_apply_impl(*G->g, &arr);
        denied.assign(n_vocab, 0);
        for (int i = 0; i < n_vocab; i++) {
            if (cur[i].id != i) { fprintf(stderr, "grammar reordered candidates\n"); exit(1); }
            denied[i] = std::isinf(cur[i].logit) && cur[i].logit < 0;
        }
        n_full_checks++;
    }
    int mask_from_denied() {
        long n_denied = 0;
        for (int i = 0; i < n_vocab; i++) n_denied += denied[i];
        if (n_denied == 0) return -1;
        if (n_denied == n_vocab) { fprintf(stderr, "grammar masked every token\n"); exit(1); }
        const bool allow = n_denied > n_vocab / 2;   // store the shorter list
        std::vector<int32_t> ids;
        for (int i = 0; i < n_vocab; i++) if ((bool) denied[i] != allow) ids.push_back(i);
        return masks->get(allow, ids);
    }
    void denied_from_mask(int mask_id) {
        const auto & m = masks->masks[mask_id];
        denied.assign(n_vocab, m.first ? 1 : 0);
        for (int32_t id : m.second) denied[id] = m.first ? 0 : 1;
    }

    // mask id for the current grammar state (computed once per distinct state)
    int grammar_mask(Grammar * G) {
        if (!G || G->g->awaiting_trigger) return -1;
        std::string key = grammar_key(*G);
        auto it = cache.find(key);
        if (it != cache.end()) {
            n_cache_hits++;
            if (verify_left > 0) {
                verify_left--;
                full_check(G);
                if (mask_from_denied() != it->second) { fprintf(stderr, "grammar cache mismatch\n"); exit(1); }
            }
            return it->second;
        }
        full_check(G);
        int id = mask_from_denied();
        cache.emplace(std::move(key), id);
        return id;
    }

    // forced >= 0: score that token instead of sampling (teacher forcing)
    StepOut step(const float * logits, Grammar * G, std::mt19937_64 * rng, llama_token forced, bool greedy) {
        double t0 = now_ms();
        n_steps++;
        // unmasked log-normaliser (temperature 1)
        float m = -INFINITY;
        for (int i = 0; i < n_vocab; i++) m = std::max(m, logits[i]);
        double s = 0.0;
        for (int i = 0; i < n_vocab; i++) s += std::exp((double) (logits[i] - m));
        const double lse_full = m + std::log(s);
        softmax_ms += now_ms() - t0;

        double tg = now_ms();
        const int mask_id = grammar_mask(G);
        const bool masked = mask_id >= 0;
        double lse = lse_full;
        if (masked) {
            n_masked++;
            denied_from_mask(mask_id);
            float mm = -INFINITY;
            for (int i = 0; i < n_vocab; i++) if (!denied[i]) mm = std::max(mm, logits[i]);
            double ss = 0.0;
            for (int i = 0; i < n_vocab; i++) if (!denied[i]) ss += std::exp((double) (logits[i] - mm));
            lse = mm + std::log(ss);
        }
        grammar_ms += now_ms() - tg;
        auto allowed = [&](int i) { return !masked || !denied[i]; };

        llama_token tok = forced;
        if (forced < 0) {
            if (greedy) {
                float best = -INFINITY;
                for (int i = 0; i < n_vocab; i++) if (allowed(i) && logits[i] > best) { best = logits[i]; tok = i; }
            } else {
                // inverse CDF over the (masked) softmax, in token-id order
                const double u = uniform01(*rng);
                double acc = 0.0;
                tok = -1;
                int last_ok = -1;
                for (int i = 0; i < n_vocab; i++) {
                    if (!allowed(i)) continue;
                    acc += std::exp((double) logits[i] - lse);
                    last_ok = i;
                    if (acc > u) { tok = i; break; }
                }
                if (tok < 0) tok = last_ok;  // rounding: u fell beyond the accumulated mass
            }
        }
        StepOut o;
        o.tok = tok;
        o.lp_unmasked = (double) logits[tok] - lse_full;
        o.lp = allowed(tok) ? (double) logits[tok] - lse : -INFINITY;
        o.mask_id = mask_id;
        return o;
    }
};

// ---------------------------------------------------------------------------------------------
// llama.cpp context helpers

struct Engine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_adapter_lora * lora = nullptr;
    int n_vocab = 0;
    llama_batch batch{};
    int batch_cap = 0;
    long prefill_tokens = 0, decode_tokens = 0;
    double prefill_ms = 0, decode_ms = 0;

    void load(const Args & a) {
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        if (a.no_repack) mp.use_extra_bufts = false;   // same matmul kernel for 1 row and for many rows
        if (a.no_mmap) mp.load_mode = LLAMA_LOAD_MODE_NONE;  // = Project 1 "-lm none": mmap added 1.27 GB peak RSS for 3B
        model = llama_model_load_from_file(a.model.c_str(), mp);
        if (!model) { fprintf(stderr, "cannot load %s\n", a.model.c_str()); exit(1); }
        vocab = llama_model_get_vocab(model);
        n_vocab = llama_vocab_n_tokens(vocab);
        if (!a.lora.empty()) {
            lora = llama_adapter_lora_init(model, a.lora.c_str());
            if (!lora) { fprintf(stderr, "cannot load LoRA %s\n", a.lora.c_str()); exit(1); }
        }
    }
    void make_ctx(const Args & a, int n_seq, int n_ctx, bool unified) {
        if (ctx) { llama_free(ctx); ctx = nullptr; }
        auto cp = llama_context_default_params();
        cp.n_ctx = n_ctx;
        cp.n_batch = a.n_batch;
        cp.n_ubatch = std::min(512, a.n_batch);
        cp.n_seq_max = n_seq;
        cp.n_threads = a.threads;
        cp.n_threads_batch = a.threads;
        cp.kv_unified = unified;
        if (a.kv_f32) { cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32; }
        cp.no_perf = true;
        cp.flash_attn_type = a.fa < 0 ? LLAMA_FLASH_ATTN_TYPE_AUTO : a.fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctx = llama_init_from_model(model, cp);
        if (!ctx) { fprintf(stderr, "cannot create context (n_ctx=%d, n_seq=%d)\n", n_ctx, n_seq); exit(1); }
        if (lora) {
            float sc = a.lora_scale;
            if (llama_set_adapters_lora(ctx, &lora, 1, &sc) != 0) { fprintf(stderr, "cannot set LoRA\n"); exit(1); }
        }
        if (batch_cap < a.n_batch) {
            if (batch_cap) llama_batch_free(batch);
            batch = llama_batch_init(a.n_batch, 0, 1);
            batch_cap = a.n_batch;
        }
    }
    llama_memory_t mem() { return llama_get_memory(ctx); }
    void clear_batch() { batch.n_tokens = 0; }
    void add(llama_token t, llama_pos pos, llama_seq_id s, bool out) {
        const int i = batch.n_tokens++;
        batch.token[i] = t; batch.pos[i] = pos; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = s; batch.logits[i] = out;
    }
    void decode(bool is_prefill) {
        const double t0 = now_ms();
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "llama_decode failed (%d tokens)\n", batch.n_tokens); exit(1); }
        (is_prefill ? prefill_ms : decode_ms) += now_ms() - t0;
        (is_prefill ? prefill_tokens : decode_tokens) += batch.n_tokens;
    }
    // prefill tokens[from..] into seq s starting at pos0; outputs for indices in want_out (relative to tokens)
    // returns, for each requested output, a copy of its logits
    std::vector<std::vector<float>> prefill(const Args & a, const std::vector<llama_token> & toks, llama_pos pos0,
                                            llama_seq_id s, const std::vector<int> & want_out) {
        std::vector<std::vector<float>> outs;
        std::vector<char> is_out(toks.size(), 0);
        for (int i : want_out) is_out[i] = 1;
        for (size_t i0 = 0; i0 < toks.size(); i0 += a.n_batch) {
            clear_batch();
            const size_t i1 = std::min(toks.size(), i0 + (size_t) a.n_batch);
            std::vector<int> idx;
            for (size_t i = i0; i < i1; i++) { add(toks[i], pos0 + (llama_pos) i, s, is_out[i]); if (is_out[i]) idx.push_back(batch.n_tokens - 1); }
            decode(true);
            for (int bi : idx) { const float * l = llama_get_logits_ith(ctx, bi); outs.emplace_back(l, l + n_vocab); }
        }
        return outs;
    }
};

// The generated text exactly as generated: the tokens' pieces joined.  llama_detokenize() would apply the
// old Hugging Face clean_up_tokenization_spaces rule, which llama.cpp hard-codes for Llama-3's BPE vocab
// ("the 'students'" -> "the'students'"); transformers 5 does not, and the verifier must see literal SQL.
static std::string detok(const llama_vocab * vocab, const std::vector<llama_token> & toks) {
    std::string s;
    char buf[256];
    for (auto x : toks) {
        if (llama_vocab_is_eog(vocab, x)) continue;
        int n = llama_token_to_piece(vocab, x, buf, (int32_t) sizeof buf, 0, false);
        if (n >= 0) { s.append(buf, n); continue; }
        std::string big(-n, '\0');
        n = llama_token_to_piece(vocab, x, big.data(), (int32_t) big.size(), 0, false);
        s.append(big.data(), std::max(0, n));
    }
    return s;
}

// ---------------------------------------------------------------------------------------------
// one group of G completions for one task. Precondition (a1): seq 0 holds the prefix at [0, P).
// If `forced` is given, the stored tokens are replayed instead of sampled (rescore, replay layout).

struct Completion { std::vector<llama_token> toks; std::vector<double> lp, lp_un; std::vector<int> mask; std::string finish; };

static std::vector<Completion> run_group_a1(const Args & a, Engine & E, Stepper & S, const Prompts & P, const Task & T,
                                            const std::string & gbnf, const std::vector<std::vector<llama_token>> * forced) {
    const int G = forced ? (int) forced->size() : a.G;
    const llama_pos P0 = (llama_pos) P.prefix.size();
    // 1. suffix into seq 1 (after sharing the resident prefix), 2. copy to seqs 2..G
    llama_memory_seq_cp(E.mem(), 0, 1, -1, -1);
    auto last = E.prefill(a, T.suffix, P0, 1, {(int) T.suffix.size() - 1});
    for (int g = 2; g <= G; g++) llama_memory_seq_cp(E.mem(), 1, g, -1, -1);

    std::vector<Completion> C(G);
    std::vector<Grammar *> gram(G, nullptr);
    std::vector<std::mt19937_64> rng;
    for (int g = 0; g < G; g++) { gram[g] = make_grammar_state(gbnf, a.grammar_trigger, E.vocab); rng.push_back(make_rng(a.seed, T.task_id, g)); }
    std::vector<int> out_idx(G, -1);  // batch index of each sequence's logits; -1 = use `last`
    std::vector<char> active(G, 1);
    const llama_pos pos_first = P0 + (llama_pos) T.suffix.size();

    for (int step = 0;; step++) {
        E.clear_batch();
        for (int g = 0; g < G; g++) {
            if (!active[g]) continue;
            const float * logits = out_idx[g] < 0 ? last[0].data() : llama_get_logits_ith(E.ctx, out_idx[g]);
            llama_token f = forced ? (*forced)[g][step] : -1;
            StepOut o = S.step(logits, gram[g], &rng[g], f, a.greedy);
            auto & c = C[g];
            c.toks.push_back(o.tok); c.lp.push_back(o.lp); c.lp_un.push_back(o.lp_unmasked); c.mask.push_back(o.mask_id);
            const bool eog = llama_vocab_is_eog(E.vocab, o.tok);
            const bool done_forced = forced && (int) c.toks.size() == (int) (*forced)[g].size();
            if (eog || (int) c.toks.size() >= a.max_new || done_forced) {
                c.finish = eog ? "stop" : "length";
                active[g] = 0;
                continue;
            }
            if (gram[g] && !grammar_accept(gram[g], o.tok)) { c.finish = "grammar"; active[g] = 0; continue; }
            out_idx[g] = E.batch.n_tokens;
            E.add(o.tok, pos_first + step, g + 1, true);
        }
        if (E.batch.n_tokens == 0) break;
        E.decode(false);
    }
    for (int g = 1; g <= G; g++) llama_memory_seq_rm(E.mem(), g, -1, -1);
    for (auto * g : gram) delete g;
    return C;
}

// naive baseline: G independent runs, the full prompt is prefilled every time, batch of 1
static std::vector<Completion> run_group_naive(const Args & a, Engine & E, Stepper & S, const Prompts & P, const Task & T,
                                               const std::string & gbnf) {
    std::vector<llama_token> full = P.prefix;
    full.insert(full.end(), T.suffix.begin(), T.suffix.end());
    std::vector<Completion> C(a.G);
    for (int g = 0; g < a.G; g++) {
        llama_memory_clear(E.mem(), true);
        auto last = E.prefill(a, full, 0, 0, {(int) full.size() - 1});
        Grammar * gram = make_grammar_state(gbnf, a.grammar_trigger, E.vocab);
        auto rng = make_rng(a.seed, T.task_id, g);
        auto & c = C[g];
        std::vector<float> logits = last[0];
        for (int step = 0;; step++) {
            StepOut o = S.step(logits.data(), gram, &rng, -1, a.greedy);
            c.toks.push_back(o.tok); c.lp.push_back(o.lp); c.lp_un.push_back(o.lp_unmasked); c.mask.push_back(o.mask_id);
            const bool eog = llama_vocab_is_eog(E.vocab, o.tok);
            if (eog || (int) c.toks.size() >= a.max_new) { c.finish = eog ? "stop" : "length"; break; }
            if (gram && !grammar_accept(gram, o.tok)) { c.finish = "grammar"; break; }
            E.clear_batch();
            E.add(o.tok, (llama_pos) full.size() + step, 0, true);
            E.decode(false);
            const float * l = llama_get_logits_ith(E.ctx, 0);
            logits.assign(l, l + E.n_vocab);
        }
        delete gram;
    }
    return C;
}

// rescore one completion in one forward pass (batch layout)
static Completion rescore_batch(const Args & a, Engine & E, Stepper & S, const Prompts & P, const Task & T,
                                const std::string & gbnf, const std::vector<llama_token> & y) {
    const llama_pos P0 = (llama_pos) P.prefix.size();
    llama_memory_seq_cp(E.mem(), 0, 1, -1, -1);
    std::vector<llama_token> toks = T.suffix;
    toks.insert(toks.end(), y.begin(), y.end() - 1);              // the last token is never an input
    std::vector<int> want;
    for (size_t t = 0; t < y.size(); t++) want.push_back((int) (T.suffix.size() - 1 + t));
    auto L = E.prefill(a, toks, P0, 1, want);
    llama_memory_seq_rm(E.mem(), 1, -1, -1);
    Grammar * gram = make_grammar_state(gbnf, a.grammar_trigger, E.vocab);
    Completion c;
    for (size_t t = 0; t < y.size(); t++) {
        StepOut o = S.step(L[t].data(), gram, nullptr, y[t], false);
        c.toks.push_back(y[t]); c.lp.push_back(o.lp); c.lp_un.push_back(o.lp_unmasked); c.mask.push_back(o.mask_id);
        if (gram && !llama_vocab_is_eog(E.vocab, y[t]) && t + 1 < y.size() && !grammar_accept(gram, y[t])) break;
    }
    delete gram;
    return c;
}

static json completion_json(const llama_vocab * vocab, const std::vector<Completion> & C, bool with_masks) {
    json j;
    j["token_ids"] = json::array(); j["behavior_logprobs"] = json::array(); j["finish_reasons"] = json::array();
    j["texts"] = json::array();
    if (with_masks) { j["unmasked_logprobs"] = json::array(); j["mask_ids"] = json::array(); }
    for (auto & c : C) {
        j["token_ids"].push_back(c.toks);
        std::vector<double> lp = c.lp;
        j["behavior_logprobs"].push_back(lp);
        j["finish_reasons"].push_back(c.finish);
        j["texts"].push_back(detok(vocab, c.toks));
        if (with_masks) { j["unmasked_logprobs"].push_back(c.lp_un); j["mask_ids"].push_back(c.mask); }
    }
    return j;
}

int main(int argc, char ** argv) {
    Args a;
    if (!parse_args(argc, argv, a)) return 1;
    llama_log_set([](ggml_log_level lvl, const char * text, void * ud) {
        if (lvl >= GGML_LOG_LEVEL_WARN || *(bool *) ud) fputs(text, stderr);
    }, &a.verbose);

    Engine E;
    E.load(a);

    // ---- check-tokens: llama.cpp tokenisation of the rendered text must equal the HF ids
    if (!a.check_tokens.empty()) {
        Prompts P = load_prompts(a.check_tokens);
        int bad = 0;
        for (auto & t : P.tasks) {
            std::vector<llama_token> want = P.prefix;
            want.insert(want.end(), t.suffix.begin(), t.suffix.end());
            std::vector<llama_token> got(t.text.size() + 16);
            int n = llama_tokenize(E.vocab, t.text.c_str(), (int32_t) t.text.size(), got.data(), (int32_t) got.size(), false, true);
            got.resize(std::max(0, n));
            if (got != want) {
                bad++;
                size_t k = 0; while (k < got.size() && k < want.size() && got[k] == want[k]) k++;
                fprintf(stderr, "MISMATCH %s: first difference at token %zu (llama.cpp %zu tokens, HF %zu)\n", t.task_id.c_str(), k, got.size(), want.size());
            }
        }
        printf("{\"tasks\": %zu, \"mismatches\": %d, \"n_vocab\": %d}\n", P.tasks.size(), bad, E.n_vocab);
        return bad ? 2 : 0;
    }

    Prompts P = load_prompts(a.prompts);
    const std::string gbnf = a.grammar_file.empty() ? "" : read_file(a.grammar_file);
    MaskTable masks;
    Stepper S;
    S.vocab = E.vocab; S.n_vocab = E.n_vocab; S.masks = &masks; S.verify_left = a.grammar_verify;
    const int P0 = (int) P.prefix.size();
    if (a.out.empty()) { fprintf(stderr, "--out is required\n"); return 1; }
    std::ofstream out(a.out);
    const double t_start = now_ms();

    if (!a.rescore.empty()) {
        // ---------------- C1: teacher-forced rescoring of stored completions
        std::map<std::string, const Task *> by_id;
        for (auto & t : P.tasks) by_id[t.task_id] = &t;
        std::ifstream rf(a.rescore);
        std::string line;
        int done = 0;
        const bool replay = a.rescore_layout == "replay";
        const int max_c = std::max(P0 + (int) P.max_suffix + a.max_new + 16, 256);
        const int n_seq = replay ? a.G + 1 : 2;
        E.make_ctx(a, n_seq, a.kv_unified ? P0 + (n_seq - 1) * ((int) P.max_suffix + a.max_new) + 256 : max_c * n_seq, a.kv_unified);
        E.prefill(a, P.prefix, 0, 0, {});
        while (std::getline(rf, line) && (a.rescore_limit <= 0 || done < a.rescore_limit)) {
            if (line.empty()) continue;
            json r = json::parse(line);
            auto it = by_id.find(r.at("task_id").get<std::string>());
            if (it == by_id.end()) continue;
            auto ys = r.at("token_ids").get<std::vector<std::vector<llama_token>>>();
            json o = {{"task_id", it->first}, {"layout", a.rescore_layout}};
            if (replay) {
                // the whole group, stepped together exactly as during sampling
                auto C = run_group_a1(a, E, S, P, *it->second, gbnf, &ys);
                o.update(completion_json(E.vocab, C, !gbnf.empty()));
                o["completion_index"] = json::array();
                for (size_t g = 0; g < ys.size(); g++) o["completion_index"].push_back(g);
                done += (int) ys.size();
            } else {
                std::vector<Completion> C;
                o["completion_index"] = json::array();
                for (size_t g = 0; g < ys.size() && (a.rescore_limit <= 0 || done < a.rescore_limit); g++, done++) {
                    if (ys[g].empty()) continue;
                    C.push_back(rescore_batch(a, E, S, P, *it->second, gbnf, ys[g]));
                    C.back().finish = "rescored";
                    o["completion_index"].push_back(g);
                }
                o.update(completion_json(E.vocab, C, !gbnf.empty()));
            }
            out << o.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
            out.flush();
        }
        fprintf(stderr, "rescored %d completions\n", done);
        return 0;
    }

    // ---------------- sampling
    const bool naive = a.mode == "naive";
    if (naive) {
        E.make_ctx(a, 1, std::max(256, P0 + (int) P.max_suffix + a.max_new + 16), false);
    } else {
        const int per_seq = P0 + (int) P.max_suffix + a.max_new + 16;
        const int n_ctx = a.kv_unified ? P0 + a.G * ((int) P.max_suffix + a.max_new) + 256 : per_seq * (a.G + 1);
        E.make_ctx(a, a.G + 1, n_ctx, a.kv_unified);
        E.prefill(a, P.prefix, 0, 0, {});   // A1: the shared prefix, once for the whole run
    }
    const double t_after_prefix = now_ms();
    const long prefix_prefill = E.prefill_tokens;

    for (size_t ti = 0; ti < P.tasks.size(); ti++) {
        const Task & T = P.tasks[ti];
        const double t0 = now_ms();
        const long pf0 = E.prefill_tokens, dc0 = E.decode_tokens;
        const double pms0 = E.prefill_ms, dms0 = E.decode_ms, gms0 = S.grammar_ms, sms0 = S.softmax_ms;
        auto C = naive ? run_group_naive(a, E, S, P, T, gbnf) : run_group_a1(a, E, S, P, T, gbnf, nullptr);
        json o = {{"task_id", T.task_id}};
        o.update(completion_json(E.vocab, C, !gbnf.empty()));
        if (!gbnf.empty()) {
            // mask table first (atomically), then the task line: every complete line can be resolved after a crash
            const std::string mp = a.masks_out.empty() ? a.out + ".masks.json" : a.masks_out;
            { std::ofstream mf(mp + ".tmp"); mf << masks.to_json().dump() << "\n"; }
            std::rename((mp + ".tmp").c_str(), mp.c_str());
        }
        long gen = 0; for (auto & c : C) gen += (long) c.toks.size();
        o["timing"] = {
            {"wall_ms", now_ms() - t0},
            {"prefill_tokens", E.prefill_tokens - pf0}, {"prefill_ms", E.prefill_ms - pms0},
            {"decode_tokens", E.decode_tokens - dc0}, {"decode_ms", E.decode_ms - dms0},
            {"generated_tokens", gen}, {"grammar_ms", S.grammar_ms - gms0}, {"softmax_ms", S.softmax_ms - sms0}};
        out << o.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
        out.flush();
        fprintf(stderr, "[%zu/%zu] %s  %ld tokens  %.1f s\n", ti + 1, P.tasks.size(), T.task_id.c_str(), gen, (now_ms() - t0) / 1000.0);
    }

    json summary = {
        {"mode", a.mode}, {"G", a.G}, {"max_new", a.max_new}, {"seed", a.seed}, {"threads", a.threads},
        {"kv_unified", a.kv_unified}, {"flash_attn", a.fa}, {"no_repack", a.no_repack}, {"kv_f32", a.kv_f32}, {"no_mmap", a.no_mmap}, {"greedy", a.greedy}, {"grammar", a.grammar_file},
        {"grammar_trigger", a.grammar_trigger}, {"lora", a.lora}, {"lora_scale", a.lora_scale},
        {"n_tasks", P.tasks.size()}, {"prefix_tokens", P0}, {"prefix_prefill_tokens", prefix_prefill},
        {"prefix_prefill_ms", t_after_prefix - t_start}, {"total_ms", now_ms() - t_start},
        {"prefill_tokens", E.prefill_tokens}, {"prefill_ms", E.prefill_ms}, {"decode_tokens", E.decode_tokens},
        {"decode_ms", E.decode_ms}, {"grammar_ms", S.grammar_ms}, {"softmax_ms", S.softmax_ms},
        {"masked_steps", S.n_masked}, {"steps", S.n_steps}, {"n_masks", masks.masks.size()},
        {"grammar_full_checks", S.n_full_checks}, {"grammar_cache_hits", S.n_cache_hits}, {"grammar_verified", a.grammar_verify}};
    std::ofstream(a.out + ".summary.json") << summary.dump(2) << "\n";
    if (!gbnf.empty()) {
        std::string mp = a.masks_out.empty() ? a.out + ".masks.json" : a.masks_out;
        std::ofstream(mp) << masks.to_json().dump() << "\n";
    }
    llama_batch_free(E.batch);
    llama_free(E.ctx);
    llama_model_free(E.model);
    return 0;
}
