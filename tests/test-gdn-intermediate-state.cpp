/*
 * test-gdn-intermediate-state.cpp — verify per-token intermediate state output
 *
 * Tests the emit_intermediates=1 mode of GATED_DELTA_NET where the kernel
 * writes per-token recurrent state snapshots into the output tensor.
 *
 * Runs on EVERY available backend (CPU, Vulkan0, Vulkan1, ...).
 * The CPU results serve as the reference; GPU results must match.
 *
 * Build (CPU):    cmake --build build-cpu --target test-gdn-intermediate-state
 * Build (Vulkan): cmake --build build-vk  --target test-gdn-intermediate-state
 * Run:            build-vk/bin/test-gdn-intermediate-state
 */

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>

static int n_pass = 0, n_fail = 0;

static void check(const char * name, bool cond) {
    printf("  %-70s %s\n", name, cond ? "PASS" : "FAIL");
    if (cond) n_pass++; else n_fail++;
}

static float det_rand(uint32_t * state) {
    *state = *state * 1103515245u + 12345u;
    return ((float)(*state >> 16) / 32768.0f) - 1.0f;
}

static void fill_random(float * data, int n, uint32_t * rng) {
    for (int i = 0; i < n; i++) {
        data[i] = det_rand(rng);
    }
}

static float max_abs_diff(const float * a, const float * b, int n) {
    float mx = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

// Run GATED_DELTA_NET on a specific backend.
// Returns output data in dst_data (caller pre-allocates).
static bool run_gdn(
    ggml_backend_t backend,
    int S_v, int H, int n_tokens, int n_seqs,
    const float * q_data, const float * k_data, const float * v_data,
    const float * g_data, const float * beta_data, const float * state_data,
    int emit_intermediates,
    float * dst_data, int64_t dst_nelems)
{
    const int64_t ne_qkv[4]   = { S_v, H, n_tokens, n_seqs };
    const int64_t ne_g[4]     = { 1, H, n_tokens, n_seqs };
    const int64_t ne_beta[4]  = { 1, H, n_tokens, n_seqs };
    const int64_t ne_state[4] = { S_v * S_v * H * n_seqs, 1, 1, 1 };

    const size_t ctx_size = ggml_tensor_overhead() * 10 + 1024*1024;
    struct ggml_init_params params = { ctx_size, NULL, true };
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;

    struct ggml_tensor * q     = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_qkv);
    struct ggml_tensor * k     = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_qkv);
    struct ggml_tensor * v     = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_qkv);
    struct ggml_tensor * g     = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_g);
    struct ggml_tensor * beta  = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_beta);
    struct ggml_tensor * state = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_state);

    struct ggml_tensor * result;
    if (emit_intermediates) {
        result = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, true);
    } else {
        result = ggml_gated_delta_net(ctx, q, k, v, g, beta, state);
    }
    ggml_set_output(result);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, result);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(q,     q_data,     0, ggml_nbytes(q));
    ggml_backend_tensor_set(k,     k_data,     0, ggml_nbytes(k));
    ggml_backend_tensor_set(v,     v_data,     0, ggml_nbytes(v));
    ggml_backend_tensor_set(g,     g_data,     0, ggml_nbytes(g));
    ggml_backend_tensor_set(beta,  beta_data,  0, ggml_nbytes(beta));
    ggml_backend_tensor_set(state, state_data, 0, ggml_nbytes(state));

    enum ggml_status status = ggml_backend_graph_compute(backend, gf);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "run_gdn: graph compute failed with status %d\n", (int)status);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    const int64_t result_nelems = ggml_nelements(result);
    if (result_nelems > dst_nelems) {
        fprintf(stderr, "run_gdn: result has %lld elems, dst has %lld\n",
                (long long)result_nelems, (long long)dst_nelems);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_get(result, dst_data, 0, result_nelems * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

// Run the full test suite on one backend, using pre-computed CPU reference data.
static void run_suite(
    ggml_backend_t backend,
    const char * backend_name,
    int S_v, int H, int n_tokens, int n_seqs,
    const float * q, const float * k, const float * v,
    const float * g, const float * beta, const float * initial_state,
    // CPU reference data (from sequential single-token runs)
    const std::vector<std::vector<float>> & ref_seq_states,
    const float * ref_batch_final_state)
{
    const int state_size = S_v * S_v * H * n_seqs;
    const int64_t attn_elems = (int64_t)S_v * H * n_tokens * n_seqs;
    const int64_t out_elems_normal = attn_elems + state_size;
    const int64_t out_elems_inter = attn_elems + (int64_t)state_size * n_tokens;
    const int single_attn_elems = S_v * H * 1 * n_seqs;
    const int64_t single_out_elems = single_attn_elems + state_size;

    printf("\n========== %s ==========\n", backend_name);

    // --- Test A: 3-token batch (emit_intermediates=0) ---
    printf("--- Test A: 3-token batch (normal) ---\n");
    std::vector<float> out_batch(out_elems_normal);
    bool ok = run_gdn(backend, S_v, H, n_tokens, n_seqs,
        q, k, v, g, beta, initial_state,
        0, out_batch.data(), out_elems_normal);

    char label[256];
    snprintf(label, sizeof(label), "[%s] 3-token batch runs", backend_name);
    check(label, ok);

    if (ok) {
        const float * final_st = out_batch.data() + attn_elems;
        float d = max_abs_diff(final_st, ref_batch_final_state, state_size);
        snprintf(label, sizeof(label), "[%s] batch final_state matches CPU ref (diff=%.2e)", backend_name, d);
        check(label, d < 1e-4f);
    }

    // --- Test B: 3-token batch (emit_intermediates=1) ---
    printf("--- Test B: 3-token batch (emit_intermediates=1) ---\n");
    std::vector<float> out_inter(out_elems_inter);
    ok = run_gdn(backend, S_v, H, n_tokens, n_seqs,
        q, k, v, g, beta, initial_state,
        1, out_inter.data(), out_elems_inter);

    snprintf(label, sizeof(label), "[%s] 3-token batch (intermediates) runs", backend_name);
    check(label, ok);

    if (ok) {
        for (int t = 0; t < n_tokens; t++) {
            const float * inter_st = out_inter.data() + attn_elems + t * state_size;
            float d = max_abs_diff(inter_st, ref_seq_states[t].data(), state_size);
            snprintf(label, sizeof(label), "[%s] intermediate state_t%d matches CPU ref (diff=%.2e)", backend_name, t, d);
            check(label, d < 1e-4f);
        }

        // Last intermediate == batch final state
        const float * last = out_inter.data() + attn_elems + (n_tokens - 1) * state_size;
        float d = max_abs_diff(last, ref_batch_final_state, state_size);
        snprintf(label, sizeof(label), "[%s] last intermediate == batch final_state (diff=%.2e)", backend_name, d);
        check(label, d < 1e-4f);
    }

    // --- Test C: Rollback from intermediate state_t1 ---
    printf("--- Test C: Rollback from intermediate state_t1 ---\n");
    if (ok && n_tokens >= 3) {
        const float * state_t1 = out_inter.data() + attn_elems + 1 * state_size;

        // Extract token 2's inputs
        std::vector<float> q2(S_v * H), k2(S_v * H), v2(S_v * H);
        std::vector<float> g2(H), b2(H);
        for (int h = 0; h < H; h++) {
            for (int s = 0; s < S_v; s++) {
                q2[h * S_v + s] = q[((0 * n_tokens + 2) * H + h) * S_v + s];
                k2[h * S_v + s] = k[((0 * n_tokens + 2) * H + h) * S_v + s];
                v2[h * S_v + s] = v[((0 * n_tokens + 2) * H + h) * S_v + s];
            }
            g2[h] = g[((0 * n_tokens + 2) * H + h) * 1];
            b2[h] = beta[((0 * n_tokens + 2) * H + h) * 1];
        }

        std::vector<float> rb_out(single_out_elems);
        bool rb_ok = run_gdn(backend, S_v, H, 1, n_seqs,
            q2.data(), k2.data(), v2.data(), g2.data(), b2.data(), state_t1,
            0, rb_out.data(), single_out_elems);

        snprintf(label, sizeof(label), "[%s] rollback decode runs", backend_name);
        check(label, rb_ok);

        if (rb_ok) {
            const float * rb_state = rb_out.data() + single_attn_elems;
            float d = max_abs_diff(rb_state, ref_seq_states[2].data(), state_size);
            snprintf(label, sizeof(label), "[%s] rollback state matches CPU ref state_t2 (diff=%.2e)", backend_name, d);
            check(label, d < 1e-4f);
        }
    }
}

int main() {
    printf("=== GATED_DELTA_NET intermediate state test (multi-backend) ===\n");

    const int S_v = 32;  // must be 32/64/128 to match Vulkan shader variants
    const int H = 1;
    const int n_seqs = 1;
    const int n_tokens = 3;

    const int qkv_size = S_v * H * n_tokens * n_seqs;
    const int g_size = 1 * H * n_tokens * n_seqs;
    const int state_size = S_v * S_v * H * n_seqs;

    // Deterministic inputs
    uint32_t rng = 42;
    std::vector<float> q(qkv_size), k(qkv_size), v(qkv_size);
    std::vector<float> g(g_size), beta(g_size);
    std::vector<float> initial_state(state_size);

    fill_random(q.data(), qkv_size, &rng);
    fill_random(k.data(), qkv_size, &rng);
    fill_random(v.data(), qkv_size, &rng);
    for (int i = 0; i < g_size; i++) g[i] = det_rand(&rng) * 0.1f;
    for (int i = 0; i < g_size; i++) beta[i] = fabsf(det_rand(&rng)) * 0.5f;
    fill_random(initial_state.data(), state_size, &rng);

    // ============================================================
    // Phase 1: Generate CPU reference data via sequential single-token runs
    // ============================================================
    printf("\n--- CPU reference: sequential single-token runs ---\n");

    ggml_backend_t cpu_backend = ggml_backend_cpu_init();

    std::vector<std::vector<float>> ref_seq_states(n_tokens);
    const int single_attn_elems = S_v * H * 1 * n_seqs;
    const int64_t single_out_elems = single_attn_elems + state_size;

    std::vector<float> current_state = initial_state;
    for (int t = 0; t < n_tokens; t++) {
        std::vector<float> single_out(single_out_elems);

        std::vector<float> qt(S_v * H), kt(S_v * H), vt(S_v * H);
        std::vector<float> gt(H), bt(H);
        for (int h = 0; h < H; h++) {
            for (int s = 0; s < S_v; s++) {
                qt[h * S_v + s] = q[((0 * n_tokens + t) * H + h) * S_v + s];
                kt[h * S_v + s] = k[((0 * n_tokens + t) * H + h) * S_v + s];
                vt[h * S_v + s] = v[((0 * n_tokens + t) * H + h) * S_v + s];
            }
            gt[h] = g[((0 * n_tokens + t) * H + h) * 1];
            bt[h] = beta[((0 * n_tokens + t) * H + h) * 1];
        }

        bool ok = run_gdn(cpu_backend, S_v, H, 1, n_seqs,
            qt.data(), kt.data(), vt.data(), gt.data(), bt.data(), current_state.data(),
            0, single_out.data(), single_out_elems);
        if (!ok) {
            fprintf(stderr, "FATAL: CPU reference token %d failed\n", t);
            return 1;
        }

        ref_seq_states[t].resize(state_size);
        memcpy(ref_seq_states[t].data(), single_out.data() + single_attn_elems, state_size * sizeof(float));
        current_state = ref_seq_states[t];

        printf("  ref state_t%d[0..3]: %.6f %.6f %.6f %.6f\n", t,
            ref_seq_states[t][0], ref_seq_states[t][1], ref_seq_states[t][2], ref_seq_states[t][3]);
    }

    // CPU batch final state (for cross-check)
    const int64_t attn_elems = (int64_t)S_v * H * n_tokens * n_seqs;
    const int64_t out_elems_normal = attn_elems + state_size;
    std::vector<float> cpu_batch_out(out_elems_normal);
    run_gdn(cpu_backend, S_v, H, n_tokens, n_seqs,
        q.data(), k.data(), v.data(), g.data(), beta.data(), initial_state.data(),
        0, cpu_batch_out.data(), out_elems_normal);
    const float * ref_batch_final = cpu_batch_out.data() + attn_elems;

    // ============================================================
    // Phase 2: Run test suite on each available backend
    // ============================================================

    // CPU
    run_suite(cpu_backend, "CPU",
        S_v, H, n_tokens, n_seqs,
        q.data(), k.data(), v.data(), g.data(), beta.data(), initial_state.data(),
        ref_seq_states, ref_batch_final);
    ggml_backend_free(cpu_backend);

    // Vulkan backends
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        const char * dev_name = ggml_backend_dev_name(dev);
        const char * dev_desc = ggml_backend_dev_description(dev);

        ggml_backend_t gpu_backend = ggml_backend_dev_init(dev, NULL);
        if (!gpu_backend) {
            printf("\n[%s] (%s) — failed to init, skipping\n", dev_name, dev_desc);
            continue;
        }

        char suite_name[256];
        snprintf(suite_name, sizeof(suite_name), "%s (%s)", dev_name, dev_desc);
        run_suite(gpu_backend, suite_name,
            S_v, H, n_tokens, n_seqs,
            q.data(), k.data(), v.data(), g.data(), beta.data(), initial_state.data(),
            ref_seq_states, ref_batch_final);
        ggml_backend_free(gpu_backend);
    }

    printf("\n=== Results: %d passed, %d failed ===\n", n_pass, n_fail);
    return n_fail > 0 ? 1 : 0;
}
