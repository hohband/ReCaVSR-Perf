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

// Tiled multi-Q cross-attention kernel for DiT (head_dim=128, 4 Q-tokens per threadgroup):
//   128 threads = 4 simdgroups (each simdgroup handles 1 Q-token of head h).
//   Cooperatively caches 4 K/V tokens in threadgroup memory -> 4x fewer K/V DRAM reads!
kernel void sdpa_cross_tiled_d128_f16(
    device const half* Q            [[buffer(0)]],
    device const half* K            [[buffer(1)]],
    device const half* V            [[buffer(2)]],
    device half*       O            [[buffer(3)]],
    constant uint32_t& q_len        [[buffer(4)]],
    constant uint32_t& k_len        [[buffer(5)]],
    constant uint32_t& num_heads    [[buffer(6)]],
    constant float&    scale        [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], // (q_block_of_4, head)
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    uint32_t h = tgid.y;
    uint32_t q_idx = tgid.x * 4u + sgid;
    if (h >= num_heads) return;
    bool active = (q_idx < q_len);

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (active) {
        device const half* qp = Q + (q_idx * num_heads + h) * 128u;
        q0 = float(qp[lane]);
        q1 = float(qp[lane + 32u]);
        q2 = float(qp[lane + 64u]);
        q3 = float(qp[lane + 96u]);
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float rmax = -INFINITY;
    float l_run = 0.0f;
    const float scale_log2 = scale * 1.4426950408889634f;

    threadgroup half sh_k[4 * 128];
    threadgroup half sh_v[4 * 128];
    const uint32_t j_ld = tid >> 5;          // 0..3
    const uint32_t d4_ld = (tid & 31u) << 2; // 0, 4, ..., 124

    for (uint32_t base = 0; base < k_len; base += 4u) {
        uint32_t nk = min(4u, k_len - base);
        if (j_ld < nk) {
            uint32_t kv_off = ((base + j_ld) * num_heads + h) * 128u + d4_ld;
            *reinterpret_cast<threadgroup half4*>(sh_k + j_ld * 128u + d4_ld) =
                *reinterpret_cast<device const half4*>(K + kv_off);
            *reinterpret_cast<threadgroup half4*>(sh_v + j_ld * 128u + d4_ld) =
                *reinterpret_cast<device const half4*>(V + kv_off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint32_t j = 0; j < nk; ++j) {
                threadgroup const half* kp = sh_k + j * 128u;
                float partial = q0 * float(kp[lane])
                              + q1 * float(kp[lane + 32u])
                              + q2 * float(kp[lane + 64u])
                              + q3 * float(kp[lane + 96u]);
                float s_log2 = simd_sum(partial) * scale_log2;
                if (s_log2 > rmax) {
                    float new_rmax = s_log2 + 32.0f;
                    float alpha = (rmax == -INFINITY) ? 0.0f : exp2(rmax - new_rmax);
                    l_run *= alpha;
                    a0 *= alpha; a1 *= alpha; a2 *= alpha; a3 *= alpha;
                    rmax = new_rmax;
                }
                float p = exp2(s_log2 - rmax);
                l_run += p;
                threadgroup const half* vp = sh_v + j * 128u;
                a0 += p * float(vp[lane]);
                a1 += p * float(vp[lane + 32u]);
                a2 += p * float(vp[lane + 64u]);
                a3 += p * float(vp[lane + 96u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        device half* op = O + (q_idx * num_heads + h) * 128u;
        op[lane]       = half(a0 * inv_l);
        op[lane + 32u] = half(a1 * inv_l);
        op[lane + 64u] = half(a2 * inv_l);
        op[lane + 96u] = half(a3 * inv_l);
    }
}
