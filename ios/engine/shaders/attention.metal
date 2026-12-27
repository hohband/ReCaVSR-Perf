#include <metal_stdlib>
using namespace metal;

// Exact scaled dot-product attention kernel for Cross-Attention & short-sequence Self-Attention:
//   Q: [q_len, num_heads, head_dim] half
//   K: [k_len, num_kv_heads, head_dim] half
//   V: [k_len, num_kv_heads, head_dim] half
//   O: [q_len, num_heads, head_dim] half
// Supports GQA (num_heads divisible by num_kv_heads) and uses FP32 online softmax.
// One threadgroup computes one (query_token, head) output vector.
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
    uint tcnt [[threads_per_threadgroup]]
) {
    uint32_t q_idx = tgid % q_len;
    uint32_t h = tgid / q_len;
    if (q_idx >= q_len || h >= num_heads) return;

    uint32_t gqa_ratio = max(1u, num_heads / num_kv_heads);
    uint32_t kvh = h / gqa_ratio;

    device const half* q_ptr = Q + (q_idx * num_heads + h) * head_dim;

    // Accumulator stored per thread for elements tid, tid+tcnt, ... (max head_dim=256)
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_run = -INFINITY;
    float l_run = 0.0f;

    threadgroup float dot_part[128];

    for (uint32_t k_idx = 0; k_idx < k_len; ++k_idx) {
        device const half* k_ptr = K + (k_idx * num_kv_heads + kvh) * head_dim;
        float partial = 0.0f;
        for (uint32_t d = tid; d < head_dim; d += tcnt) {
            partial += float(q_ptr[d]) * float(k_ptr[d]);
        }
        dot_part[tid] = partial;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = tcnt >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) dot_part[tid] += dot_part[tid + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float score = dot_part[0] * scale;
        float m_new = max(m_run, score);
        float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);
        float p = exp(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;

        device const half* v_ptr = V + (k_idx * num_kv_heads + kvh) * head_dim;
        uint32_t slot = 0;
        for (uint32_t d = tid; d < head_dim; d += tcnt) {
            acc[slot] = acc[slot] * alpha + p * float(v_ptr[d]);
            slot++;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    device half* o_ptr = O + (q_idx * num_heads + h) * head_dim;
    uint32_t slot = 0;
    for (uint32_t d = tid; d < head_dim; d += tcnt) {
        o_ptr[d] = half(acc[slot] * inv_l);
        slot++;
    }
}
