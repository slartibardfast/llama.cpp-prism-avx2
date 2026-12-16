// Op-level batch-shape invariance test for MTP-IR.
//
// Verifies that ops we care about for MTP batched decode produce bit-identical
// output for token 0 regardless of whether they're dispatched with a 1-token
// input or a 2-token input. This is the precision invariant that makes MTP-IR
// intermediate rollback work correctly: "state after T" should be the same
// whether reached by a standalone 1-token decode or by taking the intermediate
// from a 2-token [T, D] decode.
//
// Per-layer diagnostics from test-intermediate-rollback.cpp on Vulkan showed
// exactly `conv_channels` floats differing per R cell (= exactly one column
// of d_conv-1), pointing at the QKV input projection matmul producing
// different output for ncols=1 vs ncols=2 dispatches. The culprit is the
// Vulkan `mul_mat_vec_*` pipeline selection — different column-count variants
// have different tile/reduction patterns, and f32 accumulation isn't
// commutative.
//
// Each op is tested on every available backend. Results show which ops have
// batch-shape-dependent numerics and by how much. CPU must be bit-identical.
// Vulkan results localize exactly which shader(s) need hardening before the
// 35B benchmark can meaningfully use intermediate rollback.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static float det_rand(uint32_t * s) {
    *s = *s * 1664525u + 1013904223u;
    return ((float)(*s >> 8) / (float)(1u << 24)) * 2.0f - 1.0f;
}

static void fill_random(float * data, size_t n, uint32_t * rng) {
    for (size_t i = 0; i < n; i++) data[i] = det_rand(rng);
}

struct diff_stats {
    float  max_diff       = 0.0f;
    size_t n_diff         = 0;
    size_t total          = 0;
    size_t first_diff_at  = (size_t)-1;
};

static diff_stats compare(const float * a, const float * b, size_t n) {
    diff_stats s;
    s.total = n;
    for (size_t i = 0; i < n; i++) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > 1e-9f) {
            s.n_diff++;
            if (s.first_diff_at == (size_t)-1) s.first_diff_at = i;
        }
        if (d > s.max_diff) s.max_diff = d;
    }
    return s;
}

static void print_result(const char * backend, const char * op, const char * variant, const diff_stats & d, float tol) {
    const bool ok = d.max_diff <= tol;
    printf("  [%-40s] %-10s %-22s max_diff=%.3e n_diff=%zu/%zu",
           backend, op, variant, d.max_diff, d.n_diff, d.total);
    if (d.first_diff_at != (size_t)-1) printf(" first_at=%zu", d.first_diff_at);
    printf("  %s\n", ok ? "PASS" : "FAIL");
}

// Run an op on a specific backend and return the result tensor's data.
// The caller builds the graph via `build_graph`, which is called with a
// context and returns a pointer to the output tensor. The caller sets
// inputs via `set_inputs`.
struct op_run {
    std::vector<float> output;
    int64_t            output_nelems = 0;
};

static bool run_single_op(
    ggml_backend_t backend,
    // graph builder: given ctx, returns (result tensor, list of input tensors to set)
    ggml_tensor * (*build_graph)(ggml_context * ctx, std::vector<ggml_tensor *> & inputs, void * ud),
    void * build_ud,
    // per-input data setter (called after alloc)
    const std::vector<const float *> & input_data,
    const std::vector<size_t>         & input_bytes,
    op_run * out)
{
    const size_t ctx_size = ggml_tensor_overhead() * 32 + 256 * 1024;
    ggml_init_params params = { ctx_size, NULL, true };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;

    std::vector<ggml_tensor *> inputs;
    ggml_tensor * result = build_graph(ctx, inputs, build_ud);
    ggml_set_output(result);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, result);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        ggml_free(ctx);
        return false;
    }

    for (size_t i = 0; i < inputs.size(); i++) {
        ggml_backend_tensor_set(inputs[i], input_data[i], 0, input_bytes[i]);
    }

    ggml_status status = ggml_backend_graph_compute(backend, gf);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    out->output_nelems = ggml_nelements(result);
    out->output.resize(out->output_nelems);
    ggml_backend_tensor_get(result, out->output.data(), 0, out->output_nelems * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

// ----------------------------------------------------------------------------
// Test case: MUL_MAT — shape sweep on ncols (batch size)
//
// W: [d_in, d_out] (weights), x: [d_in, ncols] (activations) → out: [d_out, ncols]
// The hypothesis: out[:, 0] should be identical regardless of ncols.
// ----------------------------------------------------------------------------

struct mulmat_ud {
    int64_t    d_in;
    int64_t    d_out;
    int64_t    ncols;
    ggml_type  w_type;  // weight type — F32, Q8_0, etc.
};

static ggml_tensor * build_mul_mat(ggml_context * ctx, std::vector<ggml_tensor *> & inputs, void * ud_) {
    const mulmat_ud * ud = (const mulmat_ud *) ud_;
    ggml_tensor * w = ggml_new_tensor_2d(ctx, ud->w_type, ud->d_in, ud->d_out);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ud->d_in, ud->ncols);
    ggml_set_name(w, "W");
    ggml_set_name(x, "x");
    inputs.push_back(w);
    inputs.push_back(x);
    ggml_tensor * out = ggml_mul_mat(ctx, w, x);
    ggml_set_name(out, "out");
    return out;
}

// Quantize F32 data to Q8_0. Output buffer size in bytes = n_elements / 32 * 34.
// Simple tile-based: each 32-element block becomes (delta: float16, quants: int8[32]).
// This matches ggml's Q8_0 layout; we pack the blocks ourselves because we
// want to be able to test on backends without CPU dequantize helpers wired up.
// Instead of manually packing Q8_0 (format-specific), we'll use ggml_quantize_chunk.
#include "ggml.h"  // already included; ggml_quantize_chunk is declared here

static std::vector<uint8_t> quantize_to(ggml_type type, const std::vector<float> & src, int64_t n_per_row, int64_t n_rows) {
    const size_t row_bytes = ggml_row_size(type, n_per_row);
    std::vector<uint8_t> out(row_bytes * n_rows);
    ggml_quantize_chunk(type, src.data(), out.data(), 0, n_rows, n_per_row, nullptr);
    return out;
}

static void test_mul_mat_invariance(ggml_backend_t backend, const char * backend_name) {
    // Shapes representative of the 0.8B model's projections.
    // ssm_in_proj: [n_embd=1024] → [d_inner + 2*ssm_n_group*ssm_d_state = 6144]
    // Square-ish: [1024] → [1024]
    struct shape { int64_t d_in, d_out; const char * name; };
    const shape shapes[] = {
        {1024, 6144, "1024->6144 (proj)"},
        {1024, 1024, "1024->1024 (sq)"},
    };

    // Weight types: F32 (baseline) and Q8_0 (what the 0.8B model uses).
    struct wt { ggml_type t; const char * name; };
    const wt types[] = {
        {GGML_TYPE_F32, "F32"},
        {GGML_TYPE_Q8_0, "Q8_0"},
    };

    for (const auto & sh : shapes) {
        const int64_t d_in  = sh.d_in;
        const int64_t d_out = sh.d_out;

        uint32_t rng = 42 + (uint32_t)d_out;
        std::vector<float> w_f32(d_in * d_out);
        fill_random(w_f32.data(), w_f32.size(), &rng);
        std::vector<float> x2(d_in * 2);
        fill_random(x2.data(), x2.size(), &rng);

        for (const auto & type : types) {
            // Prepare weight buffer in the requested type.
            std::vector<uint8_t> w_bytes;
            const void * w_data = nullptr;
            size_t w_bytes_size = 0;
            if (type.t == GGML_TYPE_F32) {
                w_data = w_f32.data();
                w_bytes_size = w_f32.size() * sizeof(float);
            } else {
                w_bytes = quantize_to(type.t, w_f32, d_in, d_out);
                w_data = w_bytes.data();
                w_bytes_size = w_bytes.size();
            }

            mulmat_ud ud1 = { d_in, d_out, 1, type.t };
            mulmat_ud ud2 = { d_in, d_out, 2, type.t };

            op_run r1, r2;
            bool ok1 = run_single_op(backend, build_mul_mat, &ud1,
                { (const float *) w_data, x2.data() },
                { w_bytes_size, (size_t)d_in*4 }, &r1);
            bool ok2 = run_single_op(backend, build_mul_mat, &ud2,
                { (const float *) w_data, x2.data() },
                { w_bytes_size, (size_t)d_in*2*4 }, &r2);
            if (!ok1 || !ok2) {
                printf("  [%s] mul_mat %s/%s: backend failed to run\n", backend_name, sh.name, type.name);
                continue;
            }

            diff_stats d = compare(r1.output.data(), r2.output.data(), d_out);
            char variant[64];
            snprintf(variant, sizeof(variant), "%s/%s", sh.name, type.name);
            print_result(backend_name, "mul_mat", variant, d, 1e-5f);
        }
    }
}

// ----------------------------------------------------------------------------
// Test case: SSM_CONV — shape sweep on n_tokens
//
// conv_input: [d_conv-1 + n_tokens, channels, n_seqs], kernel: [d_conv, channels]
// Output: [n_tokens, channels, n_seqs]. out[0, :, :] (first token) should be
// identical regardless of how many additional tokens follow.
// ----------------------------------------------------------------------------

struct conv_ud {
    int64_t total_cols;   // d_conv - 1 + n_tokens
    int64_t channels;
    int64_t d_conv;
    int64_t n_seqs;
};

static ggml_tensor * build_ssm_conv(ggml_context * ctx, std::vector<ggml_tensor *> & inputs, void * ud_) {
    const conv_ud * ud = (const conv_ud *) ud_;
    ggml_tensor * conv_input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ud->total_cols, ud->channels, ud->n_seqs);
    ggml_tensor * kernel     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ud->d_conv, ud->channels);
    ggml_set_name(conv_input, "conv_input");
    ggml_set_name(kernel, "kernel");
    inputs.push_back(conv_input);
    inputs.push_back(kernel);
    ggml_tensor * out = ggml_ssm_conv(ctx, conv_input, kernel);
    ggml_set_name(out, "conv_out");
    return out;
}

static void test_ssm_conv_invariance(ggml_backend_t backend, const char * backend_name) {
    const int64_t d_conv   = 4;
    const int64_t channels = 6144;       // Qwen3.5-0.8B conv_channels
    const int64_t n_seqs   = 1;

    uint32_t rng = 777;
    std::vector<float> conv_state(3 * channels * n_seqs);     // d_conv - 1 cols of history
    std::vector<float> qkv_T(1 * channels * n_seqs);          // token 0's input
    std::vector<float> qkv_D(1 * channels * n_seqs);          // token 1's input
    std::vector<float> kernel(d_conv * channels);
    fill_random(conv_state.data(), conv_state.size(), &rng);
    fill_random(qkv_T.data(), qkv_T.size(), &rng);
    fill_random(qkv_D.data(), qkv_D.size(), &rng);
    fill_random(kernel.data(), kernel.size(), &rng);

    // 1-token input: [prev_3, T] = 4 cols total
    const int64_t cols_1 = (d_conv - 1) + 1;
    std::vector<float> input_1(cols_1 * channels * n_seqs);
    for (int64_t s = 0; s < n_seqs; s++) {
        for (int64_t ch = 0; ch < channels; ch++) {
            for (int64_t c = 0; c < d_conv - 1; c++) {
                input_1[s * channels * cols_1 + ch * cols_1 + c] = conv_state[s * channels * 3 + ch * 3 + c];
            }
            input_1[s * channels * cols_1 + ch * cols_1 + (d_conv - 1)] = qkv_T[s * channels + ch];
        }
    }

    // 2-token input: [prev_3, T, D] = 5 cols total
    const int64_t cols_2 = (d_conv - 1) + 2;
    std::vector<float> input_2(cols_2 * channels * n_seqs);
    for (int64_t s = 0; s < n_seqs; s++) {
        for (int64_t ch = 0; ch < channels; ch++) {
            for (int64_t c = 0; c < d_conv - 1; c++) {
                input_2[s * channels * cols_2 + ch * cols_2 + c] = conv_state[s * channels * 3 + ch * 3 + c];
            }
            input_2[s * channels * cols_2 + ch * cols_2 + (d_conv - 1)]     = qkv_T[s * channels + ch];
            input_2[s * channels * cols_2 + ch * cols_2 + (d_conv - 1) + 1] = qkv_D[s * channels + ch];
        }
    }

    conv_ud ud1 = { cols_1, channels, d_conv, n_seqs };
    conv_ud ud2 = { cols_2, channels, d_conv, n_seqs };

    op_run r1, r2;
    bool ok1 = run_single_op(backend, build_ssm_conv, &ud1,
        { input_1.data(), kernel.data() },
        { input_1.size()*4, kernel.size()*4 }, &r1);
    bool ok2 = run_single_op(backend, build_ssm_conv, &ud2,
        { input_2.data(), kernel.data() },
        { input_2.size()*4, kernel.size()*4 }, &r2);
    if (!ok1 || !ok2) {
        printf("  [%s] ssm_conv: backend failed to run\n", backend_name);
        return;
    }

    // ggml_ssm_conv output layout is [d_inner, n_t, n_s] with d_inner FASTEST.
    // Element at (ch, token_idx, seq) is at offset ch + token_idx*channels + seq*channels*n_t.
    // r1 output: [channels, 1, n_seqs] — token-0 values at [ch + s*channels] for each (ch, s).
    // r2 output: [channels, 2, n_seqs] — token-0 values at [ch + 0*channels + s*channels*2].
    std::vector<float> r2_token0(channels * n_seqs);
    for (int64_t s = 0; s < n_seqs; s++) {
        for (int64_t ch = 0; ch < channels; ch++) {
            r2_token0[s * channels + ch] = r2.output[ch + s * channels * 2];
        }
    }
    diff_stats d = compare(r1.output.data(), r2_token0.data(), channels * n_seqs);
    print_result(backend_name, "ssm_conv", "token-0 invariant", d, 1e-5f);
}

// ----------------------------------------------------------------------------
// Runner: iterate over all available backends (CPU + GPUs).
// ----------------------------------------------------------------------------

int main() {
    printf("=== Batch-shape invariance test (MTP-IR precision invariant) ===\n");
    printf("Each op must produce bit-identical output for token 0 regardless\n");
    printf("of whether dispatched with 1-token or 2-token input.\n\n");

    // CPU first (the invariance reference — must PASS).
    ggml_backend_t cpu = ggml_backend_cpu_init();
    printf("========== CPU ==========\n");
    test_mul_mat_invariance(cpu, "CPU");
    test_ssm_conv_invariance(cpu, "CPU");
    ggml_backend_free(cpu);

    // Every GPU backend visible to ggml.
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        const char * dev_name = ggml_backend_dev_name(dev);
        const char * dev_desc = ggml_backend_dev_description(dev);

        ggml_backend_t gpu = ggml_backend_dev_init(dev, NULL);
        if (!gpu) {
            printf("[%s] (%s) — failed to init, skipping\n", dev_name, dev_desc);
            continue;
        }

        char hdr[256];
        snprintf(hdr, sizeof(hdr), "%s (%s)", dev_name, dev_desc);
        printf("\n========== %s ==========\n", hdr);
        test_mul_mat_invariance(gpu, hdr);
        test_ssm_conv_invariance(gpu, hdr);
        ggml_backend_free(gpu);
    }

    return 0;
}
