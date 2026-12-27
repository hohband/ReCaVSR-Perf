#include <metal_stdlib>
using namespace metal;

// Exact scaled dot-product attention kernel for Cross-Attention & short-sequence Self-Attention:
//   Q: [q_len, num_heads, head_dim] half
//   K: [k_len, num_kv_heads, head_dim] half
//   V: [k_len, num_kv_heads, head_dim] half
//   O: [q_len, num_heads, head_dim] half
// Supports GQA (num_heads divisible by num_kv_heads) with Q register preload,
// simd_sum reduction, and rmax + 32 lazy online softmax.
// One threadgroup computes one (query_token, head) output vector (recommended tcnt=32).
kernel void sdpa_online_f16(
    device const half* Q            [[buffer(0)]],
    device const half* K            [[buffer(1)]],
    device const half* V            [[buffer(2)]],
    device half*       O            [[buffer(3)]],
    constant uint32_t& q_len        [[buffer(4)]],
    constant uint32_t& k_len        [[buffer(5)]],
    constant uint32_t& num_heads    [[buffer(6)]],
    constant uint32_t& num_kv_heads [[buffer(7)]],
    constant uint32_t& head_dim     [[buffer(8)]],
    constant float&    scale        [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tcnt [[threads_per_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint32_t q_idx = tgid % q_len;
    uint32_t h = tgid / q_len;
    if (q_idx >= q_len || h >= num_heads) return;

    uint32_t gqa_ratio = max(1u, num_heads / num_kv_heads);
    uint32_t kvh = h / gqa_ratio;

    device const half* q_ptr = Q + (q_idx * num_heads + h) * head_dim;
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t n_slots = 0;
    for (uint32_t d = tid; d < head_dim; d += tcnt) {
        q_reg[n_slots++] = float(q_ptr[d]);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float rmax = -INFINITY;
    float l_run = 0.0f;
    const float scale_log2 = scale * 1.4426950408889634f;
    threadgroup float sg_part[4];

    for (uint32_t k_idx = 0; k_idx < k_len; ++k_idx) {
        device const half* k_ptr = K + (k_idx * num_kv_heads + kvh) * head_dim;
        float partial = 0.0f;
        for (uint32_t s = 0, d = tid; d < head_dim; d += tcnt, ++s) {
            partial += q_reg[s] * float(k_ptr[d]);
        }

        float dot = simd_sum(partial);
        if (tcnt > 32) {
            if (lane == 0) sg_part[sgid] = dot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_sg = tcnt >> 5;
            float total = 0.0f;
            for (uint g = 0; g < n_sg; ++g) total += sg_part[g];
            dot = total;
        }

        float s_log2 = dot * scale_log2;
        if (s_log2 > rmax) {
            float new_rmax = s_log2 + 32.0f;
            float alpha = (rmax == -INFINITY) ? 0.0f : exp2(rmax - new_rmax);
            l_run *= alpha;
            for (uint32_t s = 0; s < n_slots; ++s) acc[s] *= alpha;
            rmax = new_rmax;
        }
        float p = exp2(s_log2 - rmax);
        l_run += p;

        device const half* v_ptr = V + (k_idx * num_kv_heads + kvh) * head_dim;
        for (uint32_t s = 0, d = tid; d < head_dim; d += tcnt, ++s) {
            acc[s] += p * float(v_ptr[d]);
        }
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    device half* o_ptr = O + (q_idx * num_heads + h) * head_dim;
    for (uint32_t s = 0, d = tid; d < head_dim; d += tcnt, ++s) {
        o_ptr[d] = half(acc[s] * inv_l);
    }
}
