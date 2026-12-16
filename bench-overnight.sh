#!/bin/bash
# Overnight benchmark: MTP sequential spec decode on Qwen3.5-0.8B
# Target: ~8 hours balanced across CPU / 6800 XT / Vega.
# All runs sequential — never overlapping.
#
# Uses llama-cli -st (single-turn, exits after one generation).
# Baseline uses non-MTP GGUF. MTP tests use MTP GGUF.

set -uo pipefail

MODEL_BASE="/opt/models/qwen3.5-0.8b/Qwen3.5-0.8B-Q8_0.gguf"
MODEL_MTP="/opt/models/qwen3.5-0.8b/Qwen3.5-0.8B-Q8_0-MTP.gguf"
CPU_BIN="/home/llm/src/qwen35-mtp/build-cpu/bin/llama-cli"
VK_BIN="/home/llm/src/qwen35-mtp/build-vk/bin/llama-cli"
OUTDIR="/home/llm/src/qwen35-mtp/bench-results"
SUMMARY="$OUTDIR/summary.log"

PROMPTS=(
    "The capital of France is"
    "Write a Python function that takes a list of integers and returns the sorted list using merge sort"
    "Once upon a time in a faraway kingdom there lived a dragon who"
)
PROMPT_LABELS=(factual code creative)

mkdir -p "$OUTDIR"
: > "$SUMMARY"

log() { echo "$@" | tee -a "$SUMMARY"; }

# Abort if other inference is running
for proc in llama-cli llama-bench llama-completion; do
    if pgrep -x "$proc" > /dev/null 2>&1; then
        log "ERROR: $proc is running. Aborting."
        exit 1
    fi
done

log "=== MTP Sequential Spec Decode Benchmark ==="
log "Start: $(date -Iseconds)"
log "Baseline model: $(basename "$MODEL_BASE")"
log "MTP model:      $(basename "$MODEL_MTP")"
log ""

# Extract generated text after </think> tag.
extract_generated() {
    sed -n '/^<\/think>/,$ p' "$1" 2>/dev/null | tail -n +2 | head -c 200 | tr '\n' ' '
}

# run_one <tag> <binary> <model> <prompt> <n_predict> <ngl> <env_var=value>...
run_one() {
    local tag="$1" bin="$2" model="$3" prompt="$4" n_predict="$5" ngl="$6"
    shift 6

    local stdout_f="$OUTDIR/${tag}.stdout"
    local stderr_f="$OUTDIR/${tag}.stderr"
    local t0
    t0=$(date +%s%3N)

    env "$@" "$bin" \
        -m "$model" \
        -p "$prompt" \
        -n "$n_predict" \
        -ngl "$ngl" \
        --temp 0 \
        --no-warmup \
        --no-display-prompt \
        -st \
        >"$stdout_f" 2>"$stderr_f" || true

    local t1
    t1=$(date +%s%3N)
    local wall_ms=$(( t1 - t0 ))

    # MTP accept/reject stats
    local accepted rejected total mtp_stat
    accepted=$(grep -c "ACCEPTED" "$stderr_f" 2>/dev/null) || accepted=0
    rejected=$(grep -c "REJECTED" "$stderr_f" 2>/dev/null) || rejected=0
    total=$((accepted + rejected))
    mtp_stat="no_mtp"
    if [ "$total" -gt 0 ]; then
        local pct=$((accepted * 100 / total))
        mtp_stat="accept=${accepted}/${total}(${pct}%)"
    fi

    # Effective tok/s from wall time (includes model load, ~constant per backend)
    local stdout_bytes
    stdout_bytes=$(wc -c < "$stdout_f" 2>/dev/null) || stdout_bytes=0

    log "  $tag: wall=${wall_ms}ms out=${stdout_bytes}B $mtp_stat"
}

# run_config <label> <binary> <model> <prompt_idx> <n_predict> <ngl> <n_reps> <env_var=value>...
run_config() {
    local label="$1" bin="$2" model="$3" pidx="$4" n_predict="$5" ngl="$6" n_reps="$7"
    shift 7
    local prompt="${PROMPTS[$pidx]}"
    local plabel="${PROMPT_LABELS[$pidx]}"

    log "--- $label [$plabel] ---"
    for rep in $(seq 1 "$n_reps"); do
        run_one "${label}_${plabel}_r${rep}" "$bin" "$model" "$prompt" "$n_predict" "$ngl" "$@"
    done
}

# Correctness check: compare generated text after </think>.
check_correctness() {
    local baseline_tag="$1" mtp_tag="$2" label="$3"
    local base_out mtp_out
    base_out=$(extract_generated "$OUTDIR/${baseline_tag}.stdout")
    mtp_out=$(extract_generated "$OUTDIR/${mtp_tag}.stdout")

    if [ -z "$base_out" ] && [ -z "$mtp_out" ]; then
        log "  CORRECTNESS SKIP: $label (no output extracted)"
    elif [ "${base_out:0:80}" = "${mtp_out:0:80}" ]; then
        log "  CORRECTNESS OK: $label"
    else
        log "  CORRECTNESS FAIL: $label"
        log "    baseline: ${base_out:0:80}"
        log "    mtp:      ${mtp_out:0:80}"
    fi
}

# =========================================================================
# CPU tests: n=512, 3 reps, 3 prompts × 4 modes = 36 runs (~30 min)
# =========================================================================
log "========== CPU TESTS (n=512, 3 reps) =========="
for pidx in 0 1 2; do
    run_config "cpu_noMTP"  "$CPU_BIN" "$MODEL_BASE" "$pidx" 512 0 3
    run_config "cpu_MTPk1"  "$CPU_BIN" "$MODEL_MTP"  "$pidx" 512 0 3 LLAMA_MTP_K_MAX=1
    run_config "cpu_MTPk2"  "$CPU_BIN" "$MODEL_MTP"  "$pidx" 512 0 3 LLAMA_MTP_K_MAX=2
    run_config "cpu_MTPk3"  "$CPU_BIN" "$MODEL_MTP"  "$pidx" 512 0 3 LLAMA_MTP_K_MAX=3

    pl="${PROMPT_LABELS[$pidx]}"
    check_correctness "cpu_noMTP_${pl}_r1"  "cpu_MTPk1_${pl}_r1" "CPU k=1 [$pl]"
    check_correctness "cpu_noMTP_${pl}_r1"  "cpu_MTPk2_${pl}_r1" "CPU k=2 [$pl]"
    check_correctness "cpu_noMTP_${pl}_r1"  "cpu_MTPk3_${pl}_r1" "CPU k=3 [$pl]"
done

# =========================================================================
# 6800 XT tests: n=128, 2 reps, 3 prompts × 4 modes = 24 runs (~3.5 hr)
# =========================================================================
log ""
log "========== VULKAN 6800 XT TESTS (n=128, 2 reps) =========="
for pidx in 0 1 2; do
    run_config "6800xt_noMTP"  "$VK_BIN" "$MODEL_BASE" "$pidx" 128 999 2 GGML_VK_VISIBLE_DEVICES=0
    run_config "6800xt_MTPk1"  "$VK_BIN" "$MODEL_MTP"  "$pidx" 128 999 2 GGML_VK_VISIBLE_DEVICES=0 LLAMA_MTP_K_MAX=1
    run_config "6800xt_MTPk2"  "$VK_BIN" "$MODEL_MTP"  "$pidx" 128 999 2 GGML_VK_VISIBLE_DEVICES=0 LLAMA_MTP_K_MAX=2
    run_config "6800xt_MTPk3"  "$VK_BIN" "$MODEL_MTP"  "$pidx" 128 999 2 GGML_VK_VISIBLE_DEVICES=0 LLAMA_MTP_K_MAX=3

    pl="${PROMPT_LABELS[$pidx]}"
    check_correctness "6800xt_noMTP_${pl}_r1"  "6800xt_MTPk1_${pl}_r1" "6800XT k=1 [$pl]"
    check_correctness "6800xt_noMTP_${pl}_r1"  "6800xt_MTPk2_${pl}_r1" "6800XT k=2 [$pl]"
    check_correctness "6800xt_noMTP_${pl}_r1"  "6800xt_MTPk3_${pl}_r1" "6800XT k=3 [$pl]"
done

# =========================================================================
# Vega tests: n=128, 2 reps, 3 prompts × 4 modes = 24 runs (~3.5 hr)
# =========================================================================
log ""
log "========== VULKAN VEGA TESTS (n=128, 2 reps) =========="
for pidx in 0 1 2; do
    run_config "vega_noMTP"  "$VK_BIN" "$MODEL_BASE" "$pidx" 128 999 2 GGML_VK_VISIBLE_DEVICES=1
    run_config "vega_MTPk1"  "$VK_BIN" "$MODEL_MTP"  "$pidx" 128 999 2 GGML_VK_VISIBLE_DEVICES=1 LLAMA_MTP_K_MAX=1
    run_config "vega_MTPk2"  "$VK_BIN" "$MODEL_MTP"  "$pidx" 128 999 2 GGML_VK_VISIBLE_DEVICES=1 LLAMA_MTP_K_MAX=2
    run_config "vega_MTPk3"  "$VK_BIN" "$MODEL_MTP"  "$pidx" 128 999 2 GGML_VK_VISIBLE_DEVICES=1 LLAMA_MTP_K_MAX=3

    pl="${PROMPT_LABELS[$pidx]}"
    check_correctness "vega_noMTP_${pl}_r1"  "vega_MTPk1_${pl}_r1" "Vega k=1 [$pl]"
    check_correctness "vega_noMTP_${pl}_r1"  "vega_MTPk2_${pl}_r1" "Vega k=2 [$pl]"
    check_correctness "vega_noMTP_${pl}_r1"  "vega_MTPk3_${pl}_r1" "Vega k=3 [$pl]"
done

log ""
log "=== COMPLETE ==="
log "End: $(date -Iseconds)"
log ""
log "--- Correctness Summary ---"
pass_count=$(grep -c "CORRECTNESS OK" "$SUMMARY") || pass_count=0
fail_count=$(grep -c "CORRECTNESS FAIL" "$SUMMARY") || fail_count=0
skip_count=$(grep -c "CORRECTNESS SKIP" "$SUMMARY") || skip_count=0
log "PASS: $pass_count  FAIL: $fail_count  SKIP: $skip_count"
