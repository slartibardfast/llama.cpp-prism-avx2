// Isolate the intermediate-rollback bug in MTP MTP-IR with a deterministic
// three-path state comparison on a real hybrid model.
//
// Kernel intermediate test (test-gdn-intermediate-state.cpp) passes 27/27 at
// the 0.8B model's dimensions (S_v=128, H=16, CPU+Vulkan). But MTP-IR with
// intermediate-only rollback produces garbled output and ~0% acceptance. We
// need to know whether the bug is (a) in our graph-integration layer, (b)
// Vulkan-specific (e.g. ggml_cpy for conv_input_keep), or (c) rollback logic.
//
// This test compares the recurrent state after three different paths that
// should all end at the same "after T" state:
//
//   Path A (ground truth)      : decode [T]                       → S_A
//   Path B (intermediate)       : decode [T, D] + rollback(token=0) → S_B (claimed = S_A)
//   Path C (snapshot+rerun)     : decode [T, D] + restore(S0) + decode [T] → S_C
//
// All three start from the same post-prompt baseline state S0. We snapshot
// via llama_state_seq_get_data_ext(..., PARTIAL_ONLY) — the same mechanism
// test-mtp-snapshot.cpp uses and the MTP-IR snapshot+rerun path uses.
//
// Outcome interpretation (see plan file Step 8):
//   A == B on both backends           → rollback correct, server bug elsewhere
//   A != B on Vulkan only             → Vulkan-specific (conv_input_keep, scheduler)
//   A != B on CPU and Vulkan          → generic rollback logic bug
//   A != C (on either backend)        → snapshot mechanism itself broken (unlikely)

#include "arg.h"
#include "common.h"
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static llama_token greedy(llama_context * ctx) {
    const float * logits = llama_get_logits_ith(ctx, -1);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    llama_token best = 0;
    float best_l = logits[0];
    for (int i = 1; i < n_vocab; i++) {
        if (logits[i] > best_l) {
            best_l = logits[i];
            best = i;
        }
    }
    return best;
}

struct diff_report {
    float    max_diff        = 0.0f;
    size_t   first_diff_at   = (size_t) -1;
    size_t   n_diff_floats   = 0;
    size_t   total_floats    = 0;
};

// Compare two byte buffers as float32 arrays (both snapshots are produced by
// llama_state_seq_get_data_ext which writes contiguous state rows). This
// isn't 100% accurate — the serialized format has non-float headers/metadata
// — but first_diff_at and n_diff_floats are still informative indicators.
static diff_report compare_states(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    diff_report r;
    const size_t n = std::min(a.size(), b.size());
    r.total_floats = n / sizeof(float);
    for (size_t i = 0; i + sizeof(float) <= n; i += sizeof(float)) {
        float fa, fb;
        std::memcpy(&fa, a.data() + i, sizeof(float));
        std::memcpy(&fb, b.data() + i, sizeof(float));
        const float d = std::fabs(fa - fb);
        if (d > 1e-9f) {
            r.n_diff_floats++;
            if (r.first_diff_at == (size_t) -1) {
                r.first_diff_at = i / sizeof(float);
            }
        }
        if (d > r.max_diff) {
            r.max_diff = d;
        }
    }
    if (a.size() != b.size()) {
        fprintf(stderr, "  [warn] size mismatch: %zu vs %zu\n", a.size(), b.size());
    }
    return r;
}

// --- PARTIAL_ONLY serialization parser ---
// Format (from src/llama-memory-recurrent.cpp state_write):
//   cell_count(u32) + [pos(i32) + n_seq_id(u32) + seq_ids(i32*)] per cell
//   s_trans(u32) + n_layer(u32)
//   For each valid R layer: r_type(i32) + r_row_size(u64) + per_cell_r_data
//   For each valid S layer: s_type(i32) + s_row_size(u64) + per_cell_s_data
// Valid layers are the recurrent-capable layers (non-null r_l/s_l); null
// layers aren't written. R section uses r_row_size; S section uses s_row_size;
// we distinguish them because s_row_size >> r_row_size in typical SSM models.
struct layer_entry {
    size_t data_off;
    size_t data_size;
    char   kind;  // 'r' or 's'
};

static std::vector<layer_entry> parse_partial_only(const std::vector<uint8_t> & buf) {
    std::vector<layer_entry> out;
    size_t off = 0;

    // cell_count
    if (off + 4 > buf.size()) return out;
    uint32_t cell_count;
    std::memcpy(&cell_count, buf.data() + off, 4); off += 4;

    // cell metadata
    for (uint32_t c = 0; c < cell_count; c++) {
        if (off + 8 > buf.size()) return out;
        off += 4;  // pos
        uint32_t n_seq_id;
        std::memcpy(&n_seq_id, buf.data() + off, 4); off += 4;
        off += (size_t) n_seq_id * 4;
    }

    // s_trans + n_layer
    if (off + 8 > buf.size()) return out;
    off += 8;

    // Entries: first group has some row_size (R rows), second group has a different row_size (S rows).
    size_t first_row_size = 0;
    while (off + 12 <= buf.size()) {
        uint64_t row_size;
        std::memcpy(&row_size, buf.data() + off + 4, 8);
        const size_t data_off = off + 12;
        const size_t data_end = data_off + (size_t) row_size;
        if (data_end > buf.size()) break;

        if (first_row_size == 0) first_row_size = row_size;
        layer_entry e;
        e.data_off  = data_off;
        e.data_size = (size_t) row_size;
        e.kind      = (row_size == first_row_size) ? 'r' : 's';
        out.push_back(e);

        off = data_end;
    }
    return out;
}

static void report_per_layer_diff(const char * tag, const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    const auto ea = parse_partial_only(a);
    const auto eb = parse_partial_only(b);
    if (ea.size() != eb.size() || ea.empty()) {
        fprintf(stderr, "[%s] per-layer: entry count mismatch or empty (%zu vs %zu)\n",
                tag, ea.size(), eb.size());
        return;
    }

    fprintf(stderr, "[%s] per-layer diff (layer index is position within valid-recurrent group):\n", tag);
    int r_idx = 0, s_idx = 0;
    float worst_r = 0.0f, worst_s = 0.0f;
    int   worst_r_at = -1, worst_s_at = -1;
    for (size_t i = 0; i < ea.size(); i++) {
        if (ea[i].kind != eb[i].kind || ea[i].data_size != eb[i].data_size) {
            fprintf(stderr, "  entry %zu: structural mismatch\n", i);
            continue;
        }
        const size_t n_floats = ea[i].data_size / sizeof(float);
        float max_d = 0.0f;
        size_t n_diff = 0;
        for (size_t f = 0; f < n_floats; f++) {
            float va, vb;
            std::memcpy(&va, a.data() + ea[i].data_off + f * sizeof(float), sizeof(float));
            std::memcpy(&vb, b.data() + eb[i].data_off + f * sizeof(float), sizeof(float));
            const float d = std::fabs(va - vb);
            if (d > 1e-9f) n_diff++;
            if (d > max_d) max_d = d;
        }
        const int layer_i = (ea[i].kind == 'r') ? r_idx++ : s_idx++;
        fprintf(stderr, "  %c[%2d]: max_diff=%.3e  n_diff=%zu / %zu\n",
                ea[i].kind, layer_i, max_d, n_diff, n_floats);
        if (ea[i].kind == 'r' && max_d > worst_r) { worst_r = max_d; worst_r_at = layer_i; }
        if (ea[i].kind == 's' && max_d > worst_s) { worst_s = max_d; worst_s_at = layer_i; }
    }
    fprintf(stderr, "[%s] worst R: layer %d max_diff=%.3e | worst S: layer %d max_diff=%.3e\n",
            tag, worst_r_at, worst_r, worst_s_at, worst_s);
}

static void print_report(const char * name, const diff_report & r, float tolerance) {
    const bool ok = r.max_diff <= tolerance;
    fprintf(stderr, "[%s] max_diff=%.6e n_diff=%zu / %zu first_at=",
            name, r.max_diff, r.n_diff_floats, r.total_floats);
    if (r.first_diff_at == (size_t) -1) {
        fprintf(stderr, "none");
    } else {
        fprintf(stderr, "%zu", r.first_diff_at);
    }
    fprintf(stderr, " → %s\n", ok ? "PASS" : "FAIL");
}

int main(int argc, char ** argv) {
    common_params params;
    params.prompt         = "The capital of France is";
    params.n_predict      = 0;          // we control decodes manually
    params.sampling.seed  = 42;
    params.sampling.temp  = 0.0f;
    params.n_ctx          = 2048;
    params.n_parallel     = 1;
    params.kv_unified     = true;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    common_init_result_ptr init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx   = init->context();
    if (!model || !ctx) {
        fprintf(stderr, "failed to init\n");
        return 1;
    }

    fprintf(stderr, "=== test-intermediate-rollback ===\n");
    fprintf(stderr, "model: %s\n", params.model.path.c_str());
    fprintf(stderr, "prompt: %s\n", params.prompt.c_str());
    fprintf(stderr, "n_gpu_layers: %d (0 = CPU, 999 = offload all)\n", params.n_gpu_layers);

    // --- 1. Process the prompt to establish a non-trivial baseline state ---
    std::vector<llama_token> prompt_tokens = common_tokenize(ctx, params.prompt, true);
    const int n_prompt = (int) prompt_tokens.size();
    fprintf(stderr, "prompt tokens: %d\n", n_prompt);

    llama_batch batch = llama_batch_init(params.n_ctx, 0, 1);
    common_batch_clear(batch);
    for (int i = 0; i < n_prompt; i++) {
        common_batch_add(batch, prompt_tokens[i], i, {0}, i == n_prompt - 1);
    }
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "FAIL: prompt decode\n");
        return 2;
    }

    const int pos_of_T = n_prompt;
    const llama_token T = greedy(ctx);
    const llama_token D = 42;  // fixed unrelated token; rollback must restore to "after T"
    fprintf(stderr, "T (greedy next after prompt) = %d\n", T);
    fprintf(stderr, "D (fixed unrelated draft)    = %d\n", D);
    fprintf(stderr, "pos_of_T = %d\n", pos_of_T);

    // --- 2. Snapshot the post-prompt (baseline S0) state ---
    const llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    const size_t snap_size = llama_state_seq_get_size_ext(ctx, 0, flags);
    if (snap_size == 0) {
        fprintf(stderr, "FAIL: snapshot size 0\n");
        return 3;
    }
    std::vector<uint8_t> S0(snap_size);
    if (llama_state_seq_get_data_ext(ctx, S0.data(), S0.size(), 0, flags) != snap_size) {
        fprintf(stderr, "FAIL: baseline snapshot\n");
        return 4;
    }
    fprintf(stderr, "baseline snapshot: %zu bytes\n", snap_size);

    // --- 3. Path A: ground truth = decode [T] from S0 ---
    fprintf(stderr, "\n--- Path A: ground truth 1-token decode [T=%d] ---\n", T);
    common_batch_clear(batch);
    common_batch_add(batch, T, pos_of_T, {0}, true);
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "FAIL: Path A decode\n"); return 10; }

    std::vector<uint8_t> S_A(snap_size);
    if (llama_state_seq_get_data_ext(ctx, S_A.data(), S_A.size(), 0, flags) != snap_size) {
        fprintf(stderr, "FAIL: S_A snapshot\n"); return 11;
    }

    // Restore S0 and trim KV back to pos_of_T
    if (llama_state_seq_set_data_ext(ctx, S0.data(), S0.size(), 0, flags) != snap_size) {
        fprintf(stderr, "FAIL: restore S0 before path B\n"); return 12;
    }
    llama_memory_seq_rm(llama_get_memory(ctx), 0, pos_of_T, -1);

    // --- 4. Path B: 2-token batch [T, D] + intermediate rollback(token=0) ---
    fprintf(stderr, "\n--- Path B: 2-token batch + llama_rollback_delta_net_state ---\n");
    common_batch_clear(batch);
    common_batch_add(batch, T, pos_of_T,     {0}, true);
    common_batch_add(batch, D, pos_of_T + 1, {0}, true);
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "FAIL: Path B decode\n"); return 20; }

    // Intermediate rollback writes "after-T" state into the cache.
    // target_pos is the position of T (the last accepted token).
    const bool rb_ok = llama_rollback_delta_net_state(ctx, /*token_idx=*/0, /*seq_id=*/0, /*target_pos=*/pos_of_T);
    fprintf(stderr, "llama_rollback_delta_net_state: %s\n", rb_ok ? "ok" : "FAILED");
    // Trim KV cache: remove the rejected D position. Rollback already
    // updated the recurrent cell's pos metadata via set_tail_pos.
    llama_memory_seq_rm(llama_get_memory(ctx), 0, pos_of_T + 1, -1);

    std::vector<uint8_t> S_B(snap_size);
    if (llama_state_seq_get_data_ext(ctx, S_B.data(), S_B.size(), 0, flags) != snap_size) {
        fprintf(stderr, "FAIL: S_B snapshot\n"); return 21;
    }

    // Restore S0 for path D (null-rollback diagnostic)
    if (llama_state_seq_set_data_ext(ctx, S0.data(), S0.size(), 0, flags) != snap_size) {
        fprintf(stderr, "FAIL: restore S0 before path D\n"); return 22;
    }
    llama_memory_seq_rm(llama_get_memory(ctx), 0, pos_of_T, -1);

    // --- 4b. Path D: 2-token batch WITHOUT rollback (diagnostic) ---
    // This shows what the kernel actually wrote to the cache (= "after [T, D]" final state).
    // If rollback is a no-op, path B would equal path D. If rollback is reading the wrong
    // slot (e.g. accidentally writing back the final state), path B would also equal path D.
    fprintf(stderr, "\n--- Path D: 2-token batch (NO rollback) — diagnostic baseline ---\n");
    common_batch_clear(batch);
    common_batch_add(batch, T, pos_of_T,     {0}, true);
    common_batch_add(batch, D, pos_of_T + 1, {0}, true);
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "FAIL: Path D decode\n"); return 23; }

    std::vector<uint8_t> S_D(snap_size);
    if (llama_state_seq_get_data_ext(ctx, S_D.data(), S_D.size(), 0, flags) != snap_size) {
        fprintf(stderr, "FAIL: S_D snapshot\n"); return 24;
    }

    // Restore S0 for path C
    if (llama_state_seq_set_data_ext(ctx, S0.data(), S0.size(), 0, flags) != snap_size) {
        fprintf(stderr, "FAIL: restore S0 before path C\n"); return 25;
    }
    llama_memory_seq_rm(llama_get_memory(ctx), 0, pos_of_T, -1);

    // --- 5. Path C: snapshot+rerun control (known-good) ---
    fprintf(stderr, "\n--- Path C: 2-token batch + snapshot restore + rerun [T] ---\n");
    common_batch_clear(batch);
    common_batch_add(batch, T, pos_of_T,     {0}, true);
    common_batch_add(batch, D, pos_of_T + 1, {0}, true);
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "FAIL: Path C first decode\n"); return 30; }

    // Restore S0 (wipes the 2-token batch's effect on recurrent state)
    if (llama_state_seq_set_data_ext(ctx, S0.data(), S0.size(), 0, flags) != snap_size) {
        fprintf(stderr, "FAIL: Path C restore\n"); return 31;
    }
    llama_memory_seq_rm(llama_get_memory(ctx), 0, pos_of_T, -1);

    // Rerun [T] as a fresh single-token batch
    common_batch_clear(batch);
    common_batch_add(batch, T, pos_of_T, {0}, true);
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "FAIL: Path C rerun\n"); return 32; }

    std::vector<uint8_t> S_C(snap_size);
    if (llama_state_seq_get_data_ext(ctx, S_C.data(), S_C.size(), 0, flags) != snap_size) {
        fprintf(stderr, "FAIL: S_C snapshot\n"); return 33;
    }

    // --- 6. Compare ---
    fprintf(stderr, "\n=== Results ===\n");
    // CPU is bit-identical (max_diff=0). Vulkan accumulates ~5e-6 per-layer kernel
    // noise across 18 layers → residual ~1e-3 even with GGML_VK_DISABLE_MMVQ=1 on
    // NAVI21. Pre-Step-8 bug was 19.0; without MMVQ workaround it's 0.131. This
    // tolerance catches both while admitting the documented Vulkan residual.
    const float tol = 5e-3f;
    const diff_report ac = compare_states(S_A, S_C);
    const diff_report ab = compare_states(S_A, S_B);
    const diff_report bc = compare_states(S_B, S_C);
    const diff_report ad = compare_states(S_A, S_D);  // diagnostic
    const diff_report bd = compare_states(S_B, S_D);  // diagnostic

    print_report("A vs C (snapshot+rerun sanity)",       ac, tol);
    print_report("A vs B (intermediate vs ground-truth)", ab, tol);
    print_report("B vs C (intermediate vs snapshot+rerun)", bc, tol);
    print_report("A vs D (ground-truth vs no-rollback)",   ad, tol);
    print_report("B vs D (intermediate vs no-rollback)",   bd, tol);

    // Per-layer breakdown for A vs B — the comparison that matters.
    // If R layers all ~1e-6 and S layers all ~1e-6: residual is kernel precision × layer count (fundamental).
    // If layer 0 R or S is already ~1e-2+: upstream op diverges before any delta-net runs.
    // If diff grows monotonically with layer index: per-layer amplification; fix the most affected op.
    fprintf(stderr, "\n");
    report_per_layer_diff("A vs B", S_A, S_B);

    // Dump values around first_diff_at to localize
    auto dump_region = [&](const char * name, const std::vector<uint8_t> & a,
                           const std::vector<uint8_t> & b, size_t first_float_idx) {
        if (first_float_idx == (size_t) -1 || first_float_idx * sizeof(float) + 16 * sizeof(float) > a.size()) return;
        fprintf(stderr, "[dump @ float %zu] %s:\n", first_float_idx, name);
        fprintf(stderr, "  a = ");
        for (int k = 0; k < 8; k++) {
            float v; std::memcpy(&v, a.data() + (first_float_idx + k) * sizeof(float), sizeof(float));
            fprintf(stderr, "%9.4f ", v);
        }
        fprintf(stderr, "\n  b = ");
        for (int k = 0; k < 8; k++) {
            float v; std::memcpy(&v, b.data() + (first_float_idx + k) * sizeof(float), sizeof(float));
            fprintf(stderr, "%9.4f ", v);
        }
        fprintf(stderr, "\n");
    };

    if (ab.first_diff_at != (size_t) -1) {
        dump_region("A vs B", S_A, S_B, ab.first_diff_at);
    }
    if (bd.first_diff_at != (size_t) -1) {
        dump_region("B vs D", S_B, S_D, bd.first_diff_at);
    }

    llama_batch_free(batch);

    int rc = 0;
    if (ac.max_diff > tol) { fprintf(stderr, "\nFAIL: snapshot+rerun doesn't match ground truth — snapshot mechanism broken\n"); rc = 40; }
    if (ab.max_diff > tol) { fprintf(stderr, "\nFAIL: intermediate rollback doesn't match ground truth — rollback has a bug\n"); rc = 41; }
    if (rc == 0) { fprintf(stderr, "\nALL PASSES ✓ — intermediate rollback is correct on this backend\n"); }
    return rc;
}
