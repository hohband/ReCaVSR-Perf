// ReCaVSR native CUDA: data-movement / layout / elementwise kernels.
#pragma once
#include "recavsr_kernels.cuh"

// f32 -> bf16 over n elements (2 per thread), written at y[off:]
__global__ void f32_to_bf16_kernel(const float* __restrict__ x, bf16* __restrict__ y, long off,
                                   long n) {
    long i = (long)(blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n) {
        *reinterpret_cast<uint32_t*>(y + off + i) = pack_bf16(x[i], x[i + 1]);
    } else if (i < n) {
        y[off + i] = to_bf(x[i]);
    }
}

// LQ4xProj conv1 im2col: lq [3][F][960][1280] bf16 (frame b = global - comb_start) ->
// out [rows][27648] with K index = tap*768 + c0*256 + py*16 + px ; row = (t - t_first)*4800 + y*80 + x
// tap = dt*9 + dy*3 + dx. Output frame t reads input frames g = 2t + dt - 3 (replicate if g < 0).
__global__ void im2col_conv1_kernel(const bf16* __restrict__ lq, int comb_start, int t_first, int H,
                                    int W, int row0, bf16* __restrict__ out) {
    int row = blockIdx.x + row0;
    int t = row / 4800 + t_first;
    int rem = row % 4800;
    int y = rem / 80, x = rem % 80;
    bf16* orow = out + (long)blockIdx.x * 27648;
    const __nv_bfloat162 z = __floats2bfloat162_rn(0.f, 0.f);
    uint32_t zero = *reinterpret_cast<const uint32_t*>(&z);
    uint4 z4 = make_uint4(zero, zero, zero, zero);
    for (int c = threadIdx.x; c < 3456; c += blockDim.x) {
        int tap = c / 96, r = c % 96;
        int dt = tap / 9, dy = (tap % 9) / 3, dx = tap % 3;
        int c0 = r / 32, py = (r % 32) / 2, px8 = (r % 2) * 8;
        int g = 2 * t + dt - 3;
        int b = max(g, 0) - comb_start;
        int by = y + dy - 1, bx = x + dx - 1;  // unshuffled block indices on the 60x80 grid
        int Y = 16 * by + py, X = 16 * bx + px8;  // pixel coordinates inside that 16x16 block
        uint4* dst = reinterpret_cast<uint4*>(orow + tap * 768 + c0 * 256 + py * 16 + px8);
        if (by >= 0 && by < H / 16 && bx >= 0 && bx < W / 16) {
            const bf16* src = lq + ((long)c0 * 24 + b) * H * W + (long)Y * W + X;
            uint16_t v[8];
#pragma unroll
            for (int e = 0; e < 8; e++) v[e] = *reinterpret_cast<const uint16_t*>(src + e);
            *dst = *reinterpret_cast<const uint4*>(v);
        } else {
            *dst = z4;
        }
    }
}

// LQ4xProj conv2 im2col: c1 [rows][2048] with row = (f - c1_start)*4800 + Y*80 + X ->
// out [rows][73728] K = tap*2048 + c. Output frame t reads conv1 frames g = 2t + dt - 3.
__global__ void im2col_conv2_kernel(const bf16* __restrict__ c1, int c1_start, int t_first, int row0,
                                    bf16* __restrict__ out) {
    int row = blockIdx.x + row0;
    int t = row / 1200 + t_first;
    int rem = row % 1200;
    int y = rem / 40, x = rem % 40;
    bf16* orow = out + (long)blockIdx.x * 73728;
    const __nv_bfloat162 z = __floats2bfloat162_rn(0.f, 0.f);
    uint32_t zero = *reinterpret_cast<const uint32_t*>(&z);
    uint4 z4 = make_uint4(zero, zero, zero, zero);
    for (int c = threadIdx.x; c < 9216; c += blockDim.x) {
        int tap = c / 256, c8 = (c % 256) * 8;
        int dt = tap / 9, dy = (tap % 9) / 3, dx = tap % 3;
        int g = 2 * t + dt - 3;
        int b = max(g, 0) - c1_start;
        int Y = 2 * y + dy - 1, X = 2 * x + dx - 1;
        uint4* dst = reinterpret_cast<uint4*>(orow + tap * 2048 + c8);
        if (Y >= 0 && Y < 60 && X >= 0 && X < 80) {
            const bf16* src = c1 + ((long)(b * 60 + Y) * 80 + X) * 2048 + c8;
            *dst = *reinterpret_cast<const uint4*>(src);
        } else {
            *dst = z4;
        }
    }
}

// Patch embedding im2col for a latent [48][T][60][80] (f32 in) -> [T*1200][192] bf16,
// K = c*4 + dy*2 + dx. Input pointer is the first frame of the block.
__global__ void im2col_patch_kernel(const float* __restrict__ lat, bf16* __restrict__ out, int T,
                                    long n) {
    long g = (long)(blockIdx.x * blockDim.x + threadIdx.x) * 2;
    for (long q = g; q < g + 2; q++) {
        if (q >= n) break;
        int row = (int)(q / 192), k = (int)(q % 192);
        int t = row / 1200, r = row % 1200, y = r / 40, x = r % 40;
        int c = k / 4, dy = (k % 4) / 2, dx = k % 2;
        float v = lat[((long)c * T + t) * 4800 + (2 * y + dy) * 80 + (2 * x + dx)];
        out[(long)row * 192 + k] = to_bf(v);
    }
}
__global__ void im2col_patch_bf16_kernel(const bf16* __restrict__ lat, bf16* __restrict__ out, int T,
                                         long n) {
    long g = (long)(blockIdx.x * blockDim.x + threadIdx.x) * 2;
    for (long q = g; q < g + 2; q++) {
        if (q >= n) break;
        int row = (int)(q / 192), k = (int)(q % 192);
        int t = row / 1200, r = row % 1200, y = r / 40, x = r % 40;
        int c = k / 4, dy = (k % 4) / 2, dx = k % 2;
        out[(long)row * 192 + k] = lat[((long)c * T + t) * 4800 + (2 * y + dy) * 80 + (2 * x + dx)];
    }
}

// FlashDecoder LR stem packing: lq [3][F][960][1280] bf16 (frame f0 + fi) ->
// packed [F*4800][768], K = c*256 + py*16 + px. One 16-byte chunk per thread.
__global__ void lr_pack_stem_kernel(const bf16* __restrict__ lq, int f0, int frames,
                                    bf16* __restrict__ packed) {
    long g = (long)(blockIdx.x * blockDim.x + threadIdx.x);
    long total = (long)frames * 4800 * 96;
    if (g >= total) return;
    int c = (int)(g % 96);
    long tok = g / 96;
    int f = (int)(tok / 4800) + f0, r = (int)(tok % 4800), y = r / 80, x = r % 80;
    int c0 = c / 32, py = (c % 32) / 2, px8 = (c % 2) * 8;
    const bf16* src = lq + ((long)c0 * 24 + f) * 960 * 1280 + (long)(16 * y + py) * 1280 + 16 * x + px8;
    *reinterpret_cast<uint4*>(packed + tok * 768 + c * 8) = *reinterpret_cast<const uint4*>(src);
}

// grouped[g*4800 + tok][j*48 + c] = features[(4g + j)*4800 + tok][c]   (16-byte chunks)
__global__ void group_early_kernel(const bf16* __restrict__ feat, int groups, bf16* __restrict__ grouped) {
    long g = (long)(blockIdx.x * blockDim.x + threadIdx.x);
    long total = (long)groups * 4800 * 24;
    if (g >= total) return;
    int c = (int)(g % 24);
    long otok = g / 24;
    int gi = (int)(otok / 4800), tok = (int)(otok % 4800);
    int j = c / 6, c8 = (c % 6) * 8;
    const bf16* src = feat + ((long)(4 * gi + j) * 4800 + tok) * 48 + c8;
    *reinterpret_cast<uint4*>(grouped + otok * 192 + c * 8) = *reinterpret_cast<const uint4*>(src);
}

// latent normalisation: lat f32 [48][4800] -> out [4800][48] bf16 with
// out = bf16(bf16(lat)*std[c] + mean[c])  (two BF16 roundings like the PyTorch session)
__global__ void latent_norm_kernel(const float* __restrict__ result, int T2, int lat_index,
                                   const bf16* __restrict__ mean, const bf16* __restrict__ stdv,
                                   bf16* __restrict__ out) {
    long g = (long)(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= 4800L * 48) return;
    int c = (int)(g % 48), tok = (int)(g / 48);
    float v = __bfloat162float(to_bf(result[((long)c * T2 + lat_index) * 4800 + tok])) * ldf(stdv + c);
    out[g] = to_bf(__bfloat162float(to_bf(v)) + ldf(mean + c));
}

// temporal projection: tp [4800][2048] + late [4*4800][512] -> out [4*4800][512]
__global__ void tp_permute_add_kernel(const bf16* __restrict__ tp, const bf16* __restrict__ late,
                                      bf16* __restrict__ out) {
    long g = (long)(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= 4L * 4800 * 64) return;
    int d8 = (int)(g % 64);   // 16-byte chunk index within a 512-wide row
    long q = g / 64;
    int tok = (int)(q % 4800), f = (int)(q / 4800);
    uint4 a = *reinterpret_cast<const uint4*>(tp + (long)tok * 2048 + f * 512 + d8 * 8);
    uint4 b = *reinterpret_cast<const uint4*>(late + (long)(f * 4800 + tok) * 512 + d8 * 8);
    uint4 r;
    r.x = pack_bf16(lo_f(a.x) + lo_f(b.x), hi_f(a.x) + hi_f(b.x));
    r.y = pack_bf16(lo_f(a.y) + lo_f(b.y), hi_f(a.y) + hi_f(b.y));
    r.z = pack_bf16(lo_f(a.z) + lo_f(b.z), hi_f(a.z) + hi_f(b.z));
    r.w = pack_bf16(lo_f(a.w) + lo_f(b.w), hi_f(a.w) + hi_f(b.w));
    *reinterpret_cast<uint4*>(out + (long)(f * 4800 + tok) * 512 + d8 * 8) = r;
}

// pixel shuffle + clamp + uint8: sp [4][4800][768] -> rgb u8 [frames][960][1280][3]
__global__ void pixel_shuffle_kernel(const bf16* __restrict__ sp, int frame_in, uint8_t* __restrict__ out) {
    long g = (long)(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= 960L * 1280) return;
    int Y = (int)(g / 1280), X = (int)(g % 1280);
    int y = Y >> 4, py = Y & 15, x = X >> 4, px = X & 15;
    const bf16* base = sp + ((long)frame_in * 4800 + y * 80 + x) * 768 + py * 16 + px;
    uint8_t* o = out + g * 3;
#pragma unroll
    for (int c = 0; c < 3; c++) {
        float v = ldf(base + c * 256);
        v = fminf(fmaxf(v, -1.f), 1.f);
        o[c] = (uint8_t)rintf((v + 1.f) * 127.5f);
    }
}

// unpatchify + flow: pred [T*1200][192] bf16, noise f32 [48][T][60][80] -> result f32
// result = noise - float(pred); recycle <- bf16(result[:, :, T-2:]) when T >= 2
__global__ void unpatchify_result_kernel(const bf16* __restrict__ pred, const float* __restrict__ noise,
                                         float* __restrict__ result, bf16* __restrict__ recycle,
                                         int T) {
    long g = (long)(blockIdx.x * blockDim.x + threadIdx.x);
    long n = 48L * T * 4800;
    if (g >= n) return;
    int c = (int)(g / (T * 4800));
    long r = g % (T * 4800);
    int t = (int)(r / 4800), rem = (int)(r % 4800), y = rem / 80, x = rem % 80;
    int k = ((y & 1) * 2 + (x & 1)) * 48 + c;
    // token = (y/2, x/2); sub-patch (y&1, x&1); k = ((py*2+px)*48 + c) as in the reference unpatchify
    float v = noise[g] - __bfloat162float(pred[((long)t * 1200 + (y >> 1) * 40 + (x >> 1)) * 192 + k]);
    result[g] = v;
    if (t >= T - 2) recycle[(long)c * 2 * 4800 + (t - (T - 2)) * 4800 + rem] = to_bf(v);
}

// Copy a 2D plane [rows][cols] bf16 src[row_off + r][col_off + c] -> dst[r][c] (16 B chunks)
__global__ void copy_plane_kernel(const bf16* __restrict__ src, long src_off, bf16* __restrict__ dst,
                                  long n) {
    long g = (long)(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= n / 8) return;
    *reinterpret_cast<uint4*>(dst + g * 8) = *reinterpret_cast<const uint4*>(src + src_off + g * 8);
}

// Copy [rows][cols] bf16 rows from a strided source (row stride src_stride) to a contiguous destination.
__global__ void copy_strided_rows_kernel(const bf16* __restrict__ src, long src_stride, bf16* __restrict__ dst,
                                         long rows, long cols) {
    long g = (long)(blockIdx.x * blockDim.x + threadIdx.x) * 8;
    long total = rows * cols;
    if (g >= total) return;
    long r = g / cols, c = g % cols;
    const bf16* s = src + r * src_stride + c;
    bf16* d = dst + r * cols + c;
    if (c + 8 <= cols) {
        *reinterpret_cast<uint4*>(d) = *reinterpret_cast<const uint4*>(s);
    } else {
        for (long e = 0; e < 8 && c + e < cols; e++) d[e] = s[e];
    }
}
