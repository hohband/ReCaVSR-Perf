// ReCaVSR AMD Vulkan executor (RX 9060 XT / RDNA4). Driver-only at run time (vulkan-1.dll + static CRT).
// FP16 cooperative-matrix GEMMs/attention; host-side static schedule shared with the CUDA executor.
// Memory: part of the DiT weights resident on device (BF16 -> FP16), the remaining layers streamed per
// step from pinned host memory through a double-buffered device ring; copies run on a separate queue
// and overlap with compute through timeline semaphores. All numeric boundaries mirror the CUDA
// executor except that activations/weights are FP16 (finer than the reference's BF16).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "../common/recavsr_common.h"
#include "vk_common.h"
#include "vk_sha256.h"
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; }
static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static uint32_t cdiv(long a, long b) { return (uint32_t)((a + b - 1) / b); }
static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, f;
    if (e == 0) {
        if (m == 0) f = sign;
        else { e = 113; while (!(m & 0x400)) { m <<= 1; e--; } f = sign | (e << 23) | ((m & 0x3ff) << 13); }
    } else if (e == 31) f = sign | 0x7f800000u | (m << 13);
    else f = sign | ((e + 112) << 23) | (m << 13);
    return *reinterpret_cast<float*>(&f);
}
static inline uint16_t f32_to_f16(float x) {  // round-to-nearest-even, portable (load-time only)
    uint32_t f = *reinterpret_cast<uint32_t*>(&x);
    uint16_t sign = (uint16_t)((f >> 16) & 0x8000);
    uint32_t e = (f >> 23) & 0xff;
    uint32_t mant = f & 0x7fffff;
    if (e == 0xff) return (uint16_t)(sign | 0x7c00 | (mant ? 0x200 : 0));
    int32_t exp = (int32_t)e - 127 + 15;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00);
    if (e == 0) return sign;  // f32 subnormal -> zero
    if (exp < -10) return sign;
    if (exp <= 0) {  // f16 subnormal output
        mant |= 0x800000;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t r = mant >> shift, rem = mant & ((1u << shift) - 1);
        if (rem > (1u << (shift - 1)) || (rem == (1u << (shift - 1)) && (r & 1))) r++;
        return (uint16_t)(sign | r);
    }
    uint32_t r = mant >> 13, rem = mant & 0x1fff;  // drop the implicit bit: mant has 10 fraction bits here
    if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) r++;
    if (r == 0x400) { r = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7c00); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | r);
}
static uint16_t bf16_to_f16(uint16_t bf) {
    uint32_t f = (uint32_t)bf << 16;
    return f32_to_f16(*reinterpret_cast<float*>(&f));
}

// ---------------------------------------------------------------------------
// push constants (std430: 4-byte aligned)
struct GemmPC { uint32_t a, b, o, bias, res, gate; int32_t M, N, K, ldc; int32_t bsel; };
struct CopyPC { uint32_t x, o; int32_t stride, off, cols, rows; };
struct RmsSiluPC { uint32_t x, woff; int32_t D; float eps; };
struct LNModPC { uint32_t x, o, ops, shift, wb; int32_t T; int32_t bsel; };
struct RmsRopePC { uint32_t x, o, wq, spcos, spsin, tcos, tsin, tpos; int32_t xstride, T, TD; int32_t bsel; };
struct RopeTPC { uint32_t x, o, tcos, tsin; int32_t tpos, ntok, src_kv; };
struct Rope3dPC { uint32_t x, ct, st, ch, sh, cw, sw; int32_t heads, W, tpf, frame0, ntok; };
struct Rms512PC { uint32_t x, o, woff; int32_t rows; float eps; };
struct Rms64PC { uint32_t x, o, woff; int32_t in_stride, in_off, nrows; float eps; };
struct RowsPC { uint32_t x, o; int32_t rows; };
struct HPC { uint32_t x, o; int32_t H; int32_t rows; };
struct LatNormPC { uint32_t sf_off, o, mean, std; int32_t T2, lat; };
struct LqInPC { uint32_t dst, src, n; };
struct AddPC { uint32_t x, y, o, n; };
struct Im2c1PC { uint32_t lq, dst; int32_t comb_start, t_first, row0, H, W; };
struct Im2c2PC { uint32_t c1, dst; int32_t c1_start, t_first, row0; };
struct PatchPC { uint32_t src, src_f32, dst; int32_t T; uint32_t n; };
struct LrPackPC { uint32_t lq, o; int32_t f0, frames; };
struct GEPC { uint32_t x, o; int32_t groups; };
struct TpPC { uint32_t x, late, o; };
struct PxPC { uint32_t sp, ho; int32_t frame_in, frame_out; };
struct UnpatchPC { uint32_t pred, noise, result, recycle; int32_t T; };
struct Att128PC {
    uint32_t q, o, kplane[8], vplane[8], vin_kv; int32_t nplanes, T, QH, QW, KH, KW, WH, WW, head; float scale_log2e;
};
struct Att64PC {
    uint32_t q, o, kplane[8], vplane[8]; int32_t nplanes, QH, QW, KH, KW, WH, WW, frames; float scale_log2e;
};

struct Layout {
    struct LayerBlock {
        int buf;  // weights buffer index (0/1); ring is buffer 2
        long base, size;
        long wqkv, bqkv, nq, nk, wout1, bout1, norm2w, norm2b, wq2, bq2, nq2, wout2, bout2, wff1, bff1, wff2, bff2;
    };
    std::vector<LayerBlock> layer;
    long small_base, small_size, ring, ring_slot;
    size_t weights_bytes[3];  // buffer A, B, ring
    int max_resident = 0;
    long w_pe, b_pe, w_sr, b_sr, c1w, c1b, c2w, c2b, w_outp, b_outp, w_proj, b_proj;
    std::vector<long> cross_k, cross_v;
    long fd_wlp, fd_blp, fd_wstem, fd_bstem, fd_wearly, fd_wlate, fd_wtp, fd_btp, fd_wsp0, fd_bsp0, fd_wsp2, fd_bsp2, fd_mean, fd_std;
    struct FdBlk { long qkvw, qkvb, wout, bout, wgu, bgu, wdown, bdown; };
    FdBlk bb[12], rf[2];
    long modulation, ops, norm_shift, norm_ops, spcos, spsin, tcos, tsin, noise, qpos, c1n, c2n;  // qpos: [6][8] floats
    struct FdNorms { long kn, vn, att, ffn; };
    FdNorms bbn[12], rfn[2];
    long fd_ct, fd_st, fd_ch, fd_sh, fd_cw, fd_sw, fd_rt_ct, fd_rt_st, fd_rt_ch, fd_rt_sh, fd_rt_cw, fd_rt_sw, consts_size;
    long lq_comb, lq_hist, c1_comb, c1_hist, im2col, h, h2, n, q_rot, k_rot, attn, lq_tok, qk, ff1, pe_noise, pe_recycle, recycle, pred, k_scratch, cross_base;
    long d_lat, d_h, d_h2, d_n, d_qrot, d_attn, d_qkv, d_gateup, d_ff, d_packed, d_feat, d_feat4, d_grouped, d_early, d_late, d_tp, d_tpout, d_sp0, d_sp2, act_size;
    std::vector<long> kv_k, kv_v, kv_cap;
    long v_cur;  // current-step V planes [6][1200][3072] (f16) in the ACT buffer: the GEMM kernel writes Act only
    std::vector<long> bb_k, bb_v, rf_k, rf_v;
    long d_krot, kv_size;
    long result, scratch_size;
};

struct VkModel {
    VkContext vk;
    Manifest pkg;
    Router router;
    LayerSchedule sched;
    Layout L;
    std::string pkg_dir, shader_dir;
    VkContext::Buffer wbuf, wbuf2, wbuf3, cbuf, abuf, kvbuf, sbuf, hin, hout, stage;
    std::vector<VkContext::Buffer> hostw;  // one pinned host buffer per streamed DiT layer (each <= maxMemoryAllocationSize)
    VkDescriptorSet set;
    VkCommandPool cpool = VK_NULL_HANDLE, tpool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE, tcb = VK_NULL_HANDLE;
    VkQueryPool qpool = VK_NULL_HANDLE;
    VkSemaphore semC = VK_NULL_HANDLE, semX = VK_NULL_HANDLE;
    VkSemaphore semFree[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE}, semDone[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};  // binary per ring slot
    bool slot_first[2] = {true, true};
    int sync_mode = 0;  // 0 = host fences (safe), 1 = binary semaphores (VK_SYNC=bin)
    VkFence fence = VK_NULL_HANDLE;
    VkFence txFence = VK_NULL_HANDLE;  // weight-streaming copies (host waits before the dependent compute)
    VkFence dbgFence = VK_NULL_HANDLE;  // VK_SERIAL debug: fence on every submission
    uint64_t compute_val = 0, xfer_val = 0;
    std::vector<VkCommandBuffer> layerCbs;   // [step*30 + layer]
    std::vector<VkCommandBuffer> preCbs, postCbs, decCbs, lqCbs;  // per step
    struct Pip {
        Pipeline *gemm[4] = {nullptr}, *layernorm[2] = {nullptr}, *rmsrope[3] = {nullptr}, *patch[2] = {nullptr};
        Pipeline *rsilu = nullptr, *ropet = nullptr, *rope3d = nullptr, *rms512 = nullptr, *rms64 = nullptr, *copyrows = nullptr,
                 *swiglu = nullptr, *silu = nullptr, *lnorm = nullptr, *add = nullptr, *lqin = nullptr, *im2c1 = nullptr, *im2c2 = nullptr,
                 *lrpack = nullptr, *gearly = nullptr, *tpperm = nullptr, *pxsh = nullptr, *unpatch = nullptr, *att128 = nullptr, *att64 = nullptr;
    } P;
    int H = 960, W = 1280, TH = 30, TW = 40, LAT_H = 60, LAT_W = 80, layers = 30;
    double load_seconds = 0;
    size_t device_weights_bytes = 0, device_total_bytes = 0, host_pinned_weights_bytes = 0;
    std::vector<int> resident, streamed;
    std::string validate_dir;
    struct DumpSpec { std::string name; VkContext::Buffer* buf; long off_elems; long count; bool f32; };
    std::vector<DumpSpec> dumps;  // filled while recording in validate mode (offsets into dump host buffer)
    VkContext::Buffer dumpbuf;

    // ---------------------------------------------------------------- helpers
    // Every command buffer that dispatches pipelines must bind the descriptor set (all pipeline layouts are
    // built from vk.setLayout, so any of them can be used to bind it).
    // Evict every CU's L1 read cache (see l1flush.comp): wgs * 64 KB of reads from the FFN scratch region.
    void bindSet(VkCommandBuffer c) {
        vk.api.vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, P.gemm[0]->layout, 0, 1, &set, 0, nullptr);
    }
    // Dispatch-to-dispatch ordering. On the RX 9060 XT test system (driver 32.0.32029.2010) a shader-write ->
    // shader-read barrier alone did not make the tail of a 44 MB producer output visible to the next kernel
    // (a GEMM read stale rows beyond ~23 MB; re-running the GEMM gave the right answer). A full memory
    // write -> memory read/write barrier (all commands) restores correctness; VK_LIGHT_BARRIER=1 restores the
    // light barrier for experiments.
    void barrier(VkCommandBuffer c) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        static const bool light = getenv("VK_LIGHT_BARRIER") != nullptr;
        if (light) {
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vk.api.vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        } else {
            mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            vk.api.vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
    }
#define TRACEL() do { if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[trace] line %d\n", __LINE__); } while (0)
    void push(VkCommandBuffer c, Pipeline* p, const void* data, size_t size) {
        vk.api.vkCmdPushConstants(c, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)size, data);
    }
    int disp_count = 0;
    void disp(VkCommandBuffer c, Pipeline* p, uint32_t x, uint32_t y, uint32_t z) {
        // debug bisect: VK_MAX_DISP=N records only the first N dispatches of the whole pipeline
        if (const char* md = getenv("VK_MAX_DISP")) { if (disp_count >= atoi(md)) { disp_count++; return; } }
        if (const char* mf = getenv("VK_DISP_FROM")) { if (disp_count < atoi(mf)) { disp_count++; return; } }
        disp_count++;
        if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[trace] disp %s %ux%ux%u\n", p->name.c_str(), x, y, z);
        vk.api.vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeline);
        vk.api.vkCmdDispatch(c, x, y, z);
        barrier(c);
    }
    void gemm(VkCommandBuffer c, int epi, uint32_t a, uint32_t b, uint32_t o, uint32_t bias, uint32_t res, uint32_t gate, long M, long N, long K, long ldc = 0, int bsel = 0) {
        GemmPC pc{(uint32_t)a, (uint32_t)b, (uint32_t)o, bias == 0xFFFFFFFFu ? 0xFFFFFFFFu : bias, res, gate, (int32_t)M, (int32_t)N, (int32_t)K, (int32_t)(ldc ? ldc : N), bsel};
        push(c, P.gemm[epi], &pc, sizeof(pc));
        disp(c, P.gemm[epi], cdiv(N, 128), cdiv(M, 128), 1);
    }
    void copyElems(VkCommandBuffer c, VkContext::Buffer& src, long srcoff, VkContext::Buffer& dst, long dstoff, long elems) {
        VkBufferCopy cp{(VkDeviceSize)srcoff * 2, (VkDeviceSize)dstoff * 2, (VkDeviceSize)elems * 2};
        vk.api.vkCmdCopyBuffer(c, src.buffer, dst.buffer, 1, &cp);
        barrier(c);
    }
    void timestamp(VkCommandBuffer c) { vk.api.vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qpool, 0); }

    // ---------------------------------------------------------------- init
    bool init_context(const char* deviceSubstr) { return vk.init(true, deviceSubstr); }

    void plan_layout() {
        Layout& l = L;
        auto align = [](long x) { return (x + 127) / 128 * 128; };
        // per-layer block (relative offsets)
        Layout::LayerBlock lb{};
        long o = 0;
        auto put = [&](long n) { long r = o; o += n; return r; };
        lb.wqkv = put(9216L * 3072); lb.bqkv = put(9216); lb.nq = put(3072); lb.nk = put(3072);
        lb.wout1 = put(3072L * 3072); lb.bout1 = put(3072); lb.norm2w = put(3072); lb.norm2b = put(3072);
        lb.wq2 = put(3072L * 3072); lb.bq2 = put(3072); lb.nq2 = put(3072);
        lb.wout2 = put(3072L * 3072); lb.bout2 = put(3072);
        lb.wff1 = put(14336L * 3072); lb.bff1 = put(14336); lb.wff2 = put(3072L * 14336); lb.bff2 = put(3072);
        lb.size = align(o);
        l.layer.assign(30, lb);
        // small weights
        o = 0;
        l.w_pe = put(3072L * 192); l.b_pe = put(3072); l.w_sr = put(3072L * 3072); l.b_sr = put(3072);
        l.c1w = put(2048L * 27648); l.c1b = put(2048); l.c2w = put(3072L * 73728); l.c2b = put(3072);
        l.w_outp = put(3072L * 3072); l.b_outp = put(3072); l.w_proj = put(192L * 3072); l.b_proj = put(192);
        l.cross_k.resize(30); l.cross_v.resize(30);
        for (int i = 0; i < 30; i++) { l.cross_k[i] = 0; l.cross_v[i] = 0; }
        l.fd_wlp = put(512L * 48); l.fd_blp = put(512); l.fd_wstem = put(48L * 768); l.fd_bstem = put(48);
        l.fd_wearly = put(512L * 192); l.fd_wlate = put(512L * 48); l.fd_wtp = put(2048L * 512); l.fd_btp = put(2048);
        l.fd_wsp0 = put(2048L * 512); l.fd_bsp0 = put(2048); l.fd_wsp2 = put(768L * 2048); l.fd_bsp2 = put(768);
        l.fd_mean = put(48); l.fd_std = put(48);
        for (int i = 0; i < 30; i++) { l.cross_k[i] = l.cross_base + (long)i * 512 * 3072; l.cross_v[i] = l.cross_base + 30L * 512 * 3072 + (long)i * 512 * 3072; }
        auto fdblk = [&](Layout::FdBlk& b) {
            b.qkvw = put(768L * 512); b.qkvb = put(768); b.wout = put(512L * 512); b.bout = put(512);
            b.wgu = put(4096L * 512); b.bgu = put(4096); b.wdown = put(512L * 2048); b.bdown = put(512);
        };
        for (int i = 0; i < 12; i++) fdblk(l.bb[i]);
        for (int i = 0; i < 2; i++) fdblk(l.rf[i]);
        l.small_size = align(o);
        const size_t CAP = (size_t)2000 << 20;  // stay under maxMemoryAllocationSize (2048 MiB)
        int nA = (int)std::min<long long>(30, ((long long)CAP - (long long)l.small_size * 2) / ((long long)lb.size * 2));
        int nB = (int)std::min<long long>(30, (long long)CAP / ((long long)lb.size * 2));
        l.max_resident = nA + nB;
        int nr = std::min((int)resident.size(), l.max_resident);
        resident.resize(nr);
        streamed.clear();
        for (int i = nr; i < layers; i++) streamed.push_back(i);
        long offA = l.small_size, offB = 0;
        for (int i = 0; i < 30; i++) {
            if (i < nA && i < nr) { l.layer[i].buf = 0; l.layer[i].base = offA; offA += lb.size; }
            else if (i < nr) { l.layer[i].buf = 1; l.layer[i].base = offB; offB += lb.size; }
            else { l.layer[i].buf = -1; l.layer[i].base = 0; }
        }
        l.weights_bytes[0] = (size_t)offA * 2;
        l.weights_bytes[1] = (size_t)offB * 2;
        l.ring_slot = lb.size;
        l.ring = 0;
        l.weights_bytes[2] = (size_t)2 * l.ring_slot * 2;
        // consts
        o = 0;
        l.modulation = put(30L * 6 * 3072); l.ops = put(30L * 2 * 3072); l.norm_shift = put(3072); l.norm_ops = put(3072);
        l.spcos = put(1200L * 64); l.spsin = put(1200L * 64); l.tcos = put(22 * 22); l.tsin = put(22 * 22);
        l.noise = put(6L * 48 * 6 * 4800); l.qpos = put(6 * 8); l.c1n = put(2048); l.c2n = put(3072);
        for (int i = 0; i < 12; i++) { l.bbn[i] = {put(64), put(64), put(512), put(512)}; }
        for (int i = 0; i < 2; i++) { l.rfn[i] = {put(64), put(64), put(512), put(512)}; }
        l.fd_ct = put(8 * 16); l.fd_st = put(8 * 16); l.fd_ch = put(60 * 24); l.fd_sh = put(60 * 24); l.fd_cw = put(80 * 24); l.fd_sw = put(80 * 24);
        l.fd_rt_ct = put(8 * 16); l.fd_rt_st = put(8 * 16); l.fd_rt_ch = put(60 * 24); l.fd_rt_sh = put(60 * 24); l.fd_rt_cw = put(80 * 24); l.fd_rt_sw = put(80 * 24);
        l.consts_size = align(o);
        // act
        o = 0;
        l.lq_comb = put(3L * 24 * 960 * 1280); l.lq_hist = put(3L * 3 * 960 * 1280);
        l.c1_comb = put(14L * 4800 * 2048); l.c1_hist = put(3L * 4800 * 2048);
        l.im2col = put(40L * 1024 * 1024);  // 80 MB
        const long T = 7200;
        l.h = put(T * 3072); l.h2 = put(T * 3072); l.n = put(T * 3072); l.q_rot = put(T * 3072); l.k_rot = put(T * 3072); l.attn = put(T * 3072);
        l.lq_tok = put(T * 3072); l.qk = put(T * 6144); l.ff1 = put(T * 14336);
        l.pe_noise = put(T * 192); l.pe_recycle = put(T * 192); l.recycle = put(48L * 6 * 4800); l.pred = put(T * 192);
        l.k_scratch = put(8L * 1200 * 3072);
        l.v_cur = put(6L * 1200 * 3072);  // V GEMM output (written by the gemm kernel into Act)
        // FlashDecoder K/V caches live in Act: the rmsnorm64 kernel writes Act only (same for d_krot)
        l.bb_k.resize(12); l.bb_v.resize(12); l.rf_k.resize(2); l.rf_v.resize(2);
        for (int i = 0; i < 12; i++) { l.bb_k[i] = put(2L * 4800 * 128); l.bb_v[i] = put(2L * 4800 * 128); }
        for (int i = 0; i < 2; i++) { l.rf_k[i] = put(8L * 4800 * 128); l.rf_v[i] = put(8L * 4800 * 128); }
        l.d_krot = put(8L * 4800 * 128);
        l.d_lat = put(4800L * 48); l.d_h = put(4L * 4800 * 512); l.d_h2 = put(4L * 4800 * 512); l.d_n = put(4L * 4800 * 512);
        l.d_qrot = put(4L * 4800 * 512); l.d_attn = put(4L * 4800 * 512); l.d_qkv = put(4L * 4800 * 768);
        l.d_gateup = put(4L * 4800 * 4096); l.d_ff = put(4L * 4800 * 2048); l.d_packed = put(4L * 4800 * 768);
        l.d_feat = put(4L * 4800 * 48); l.d_feat4 = put(4L * 4800 * 48); l.d_grouped = put(4800L * 192);
        l.d_early = put(4800L * 512); l.d_late = put(4L * 4800 * 512); l.d_tp = put(4800L * 2048); l.d_tpout = put(4L * 4800 * 512);
        l.d_sp0 = put(4L * 4800 * 2048); l.d_sp2 = put(4L * 4800 * 768);
        l.cross_base = put(2L * 30 * 512 * 3072);
        l.act_size = align(o);
        if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[layout] act elements: lq_comb %ld c1_comb %ld im2col %ld h %ld h2 %ld n %ld q_rot %ld k_rot %ld attn %ld lq_tok %ld qk %ld ff1 %ld pe_noise %ld pe_recycle %ld recycle %ld pred %ld k_scratch %ld cross_base %ld act_size %ld\n",
            l.lq_comb, l.c1_comb, l.im2col, l.h, l.h2, l.n, l.q_rot, l.k_rot, l.attn, l.lq_tok, l.qk, l.ff1, l.pe_noise, l.pe_recycle, l.recycle, l.pred, l.k_scratch, l.cross_base, l.act_size);
        // kv
        o = 0;
        l.kv_k.resize(30); l.kv_v.resize(30); l.kv_cap.resize(30);
        for (int i = 0; i < 30; i++) {
            l.kv_cap[i] = router.capacity[i];
            if (router.capacity[i] == 0) { l.kv_k[i] = l.kv_v[i] = -1; continue; }
            l.kv_k[i] = put((long)router.capacity[i] * 1200 * 3072);
            l.kv_v[i] = put((long)router.capacity[i] * 1200 * 3072);
        }
        l.kv_size = align(o);
        l.result = 0; l.scratch_size = align(48L * 6 * 4800);
    }
};

// ---------------------------------------------------------------------------
// buffers, pipelines, package loading
// ---------------------------------------------------------------------------
struct ModelRuntime : VkModel {
    int n_query = 64;
    std::vector<uint64_t> ts;  // timestamp results

    void create_buffers() {
        for (;;) {
            // zero-sized weight regions (e.g. no resident layers in buffer B) still need a valid, bindable buffer
            VkContext::Buffer a = try_create(std::max<size_t>(16, L.weights_bytes[0]), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VkContext::Buffer b = try_create(std::max<size_t>(16, L.weights_bytes[1]), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VkContext::Buffer c = try_create(std::max<size_t>(16, L.weights_bytes[2]), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (a.buffer && b.buffer && c.buffer) { wbuf = a; wbuf2 = b; wbuf3 = c; break; }
            if (a.buffer) vk.api.vkDestroyBuffer(vk.device, a.buffer, nullptr);
            if (b.buffer) vk.api.vkDestroyBuffer(vk.device, b.buffer, nullptr);
            if (c.buffer) vk.api.vkDestroyBuffer(vk.device, c.buffer, nullptr);
            if (resident.empty()) { fprintf(stderr, "cannot allocate weight buffers\n"); exit(2); }
            resident.pop_back();
            plan_layout();
            fprintf(stderr, "[vk] out of device memory, reducing resident layers to %zu\n", resident.size());
        }
        device_weights_bytes = L.weights_bytes[0] + L.weights_bytes[1] + L.weights_bytes[2];
        cbuf = vk.createBuffer((size_t)L.consts_size * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        abuf = vk.createBuffer((size_t)L.act_size * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        kvbuf = vk.createBuffer((size_t)L.kv_size * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        sbuf = vk.createBuffer((size_t)L.scratch_size * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        device_total_bytes = device_weights_bytes + cbuf.size + abuf.size + kvbuf.size + sbuf.size;
        uint32_t hostFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if (vk.findMemory(hostFlags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != UINT32_MAX) hostFlags |= VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        const int rgb[6] = {21, 8, 8, 8, 8, 8};
        long total_vals = 0;
        for (int s = 0; s < 6; s++) total_vals += rgb[s] * 3L * 960 * 1280;
        hin = vk.createBuffer((size_t)total_vals * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags);
        hout = vk.createBuffer(61L * 960 * 1280 * 3, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostFlags);
        hostw.resize(streamed.size());
        for (size_t i = 0; i < streamed.size(); i++) hostw[i] = vk.createBuffer((size_t)L.ring_slot * 2, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostFlags, false);
        host_pinned_weights_bytes = (size_t)streamed.size() * L.ring_slot * 2;
        stage = vk.createBuffer(128u << 20, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostFlags, false);
        dumpbuf = vk.createBuffer((size_t)2000 << 20, VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostFlags, false);  // host dump area (validate; <= 2048 MiB allocation limit)
        set = vk.makeSet({wbuf.buffer, cbuf.buffer, abuf.buffer, kvbuf.buffer, sbuf.buffer, hin.buffer, hout.buffer, VK_NULL_HANDLE, wbuf2.buffer, wbuf3.buffer});
    }

    VkContext::Buffer try_create(size_t size, VkBufferUsageFlags usage, uint32_t memFlags) {
        VkContext::Buffer b;
        b.size = size;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = size;
        bi.usage = usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkResult r = vk.api.vkCreateBuffer(vk.device, &bi, nullptr, &b.buffer);
        if (r != VK_SUCCESS) return VkContext::Buffer{};
        VkMemoryRequirements req;
        vk.api.vkGetBufferMemoryRequirements(vk.device, b.buffer, &req);
        uint32_t chosen = UINT32_MAX;
        for (uint32_t i = 0; i < vk.memProps.memoryTypeCount; i++)
            if ((req.memoryTypeBits & (1u << i)) && (vk.memProps.memoryTypes[i].propertyFlags & memFlags) == memFlags) { chosen = i; break; }
        if (chosen == UINT32_MAX) { vk.api.vkDestroyBuffer(vk.device, b.buffer, nullptr); return VkContext::Buffer{}; }
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = chosen;
        r = vk.api.vkAllocateMemory(vk.device, &ai, nullptr, &b.memory);
        if (r != VK_SUCCESS) { vk.api.vkDestroyBuffer(vk.device, b.buffer, nullptr); return VkContext::Buffer{}; }
        VKCHK(vk.api.vkBindBufferMemory(vk.device, b.buffer, b.memory, 0));
        if (memFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) VKCHK(vk.api.vkMapMemory(vk.device, b.memory, 0, size, 0, &b.mapped));
        return b;
    }

    void create_pipelines() {
        VkDescriptorSetLayout sl = vk.setLayout;
        auto mk = [&](const char* name, size_t pcs, int spec = -1, int specval = 0) {
            std::vector<VkSpecializationMapEntry> e;
            std::vector<uint32_t> d;
            if (spec >= 0) { e.push_back({(uint32_t)spec, 0, 4}); d.push_back((uint32_t)specval); }
            return new Pipeline(vk, sl, shader_dir + "/" + name + ".spv", pcs, e, d);
        };
        for (int i = 0; i < 4; i++) P.gemm[i] = mk("gemm", sizeof(GemmPC), 0, i);
        P.layernorm[0] = mk("layernorm", sizeof(LNModPC), 0, 0);
        P.layernorm[1] = mk("layernorm", sizeof(LNModPC), 0, 1);
        for (int i = 0; i < 3; i++) P.rmsrope[i] = mk("rmsnorm_rope", sizeof(RmsRopePC), 0, i);
        P.patch[0] = mk("im2col_patch", sizeof(PatchPC), 0, 0);
        P.patch[1] = mk("im2col_patch", sizeof(PatchPC), 0, 1);
        P.rsilu = mk("rmsnorm_silu", sizeof(RmsSiluPC));
        P.ropet = mk("rope_temporal", sizeof(RopeTPC));
        P.rope3d = mk("rope3d", sizeof(Rope3dPC));
        P.rms512 = mk("rmsnorm512", sizeof(Rms512PC));
        P.rms64 = mk("rmsnorm64", sizeof(Rms64PC));
        P.copyrows = mk("copy_rows", sizeof(CopyPC));
        P.swiglu = mk("swiglu", sizeof(RowsPC));
        P.silu = mk("silu_rows", sizeof(HPC));
        P.lnorm = mk("latent_norm", sizeof(LatNormPC));
        P.add = mk("add", sizeof(AddPC));
        P.lqin = mk("lq_in", sizeof(LqInPC));
        P.im2c1 = mk("im2col_conv1", sizeof(Im2c1PC));
        P.im2c2 = mk("im2col_conv2", sizeof(Im2c2PC));
        P.lrpack = mk("lr_pack", sizeof(LrPackPC));
        P.gearly = mk("group_early", sizeof(GEPC));
        P.tpperm = mk("tp_permute", sizeof(TpPC));
        P.pxsh = mk("pixel_shuffle", sizeof(PxPC));
        P.unpatch = mk("unpatchify", sizeof(UnpatchPC));
        P.att128 = mk("attn_d128", sizeof(Att128PC));
        P.att64 = mk("attn_d64", sizeof(Att64PC));
    }

    void create_sync() {
        VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        ci.queueFamilyIndex = vk.computeFamily;
        VKCHK(vk.api.vkCreateCommandPool(vk.device, &ci, nullptr, &cpool));
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = cpool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VKCHK(vk.api.vkAllocateCommandBuffers(vk.device, &ai, &cb));
        if (vk.transferQueue != vk.computeQueue) {
            VkCommandPoolCreateInfo ti{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            ti.queueFamilyIndex = vk.transferFamily;
            VKCHK(vk.api.vkCreateCommandPool(vk.device, &ti, nullptr, &tpool));
            VkCommandBufferAllocateInfo tai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            tai.commandPool = tpool; tai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; tai.commandBufferCount = 1;
            VKCHK(vk.api.vkAllocateCommandBuffers(vk.device, &tai, &tcb));
        } else tcb = cb;
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = 1024;
        VKCHK(vk.api.vkCreateQueryPool(vk.device, &qi, nullptr, &qpool));
        for (auto pp : {&semFree[0], &semFree[1], &semDone[0], &semDone[1]}) {
            VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            VKCHK(vk.api.vkCreateSemaphore(vk.device, &si, nullptr, pp));
        }
        if (getenv("VK_SYNC") && std::string(getenv("VK_SYNC")) == "bin") sync_mode = 1;
        for (auto pp : {&semC, &semX}) {
            VkSemaphoreTypeCreateInfo st{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
            st.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            st.initialValue = 0;
            VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            si.pNext = &st;
            VKCHK(vk.api.vkCreateSemaphore(vk.device, &si, nullptr, pp));
        }
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VKCHK(vk.api.vkCreateFence(vk.device, &fi, nullptr, &fence));
        VKCHK(vk.api.vkCreateFence(vk.device, &fi, nullptr, &dbgFence));
        VKCHK(vk.api.vkCreateFence(vk.device, &fi, nullptr, &txFence));
        // device-local scratch buffers start zeroed (recycle etc.)
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKCHK(vk.api.vkBeginCommandBuffer(cb, &bi));
        bindSet(cb);
        vk.api.vkCmdFillBuffer(cb, abuf.buffer, 0, VK_WHOLE_SIZE, 0);
        vk.api.vkCmdFillBuffer(cb, kvbuf.buffer, 0, VK_WHOLE_SIZE, 0);
        vk.api.vkCmdFillBuffer(cb, sbuf.buffer, 0, VK_WHOLE_SIZE, 0);
        VKCHK(vk.api.vkEndCommandBuffer(cb));
        submit_now(cb, vk.computeQueue);
    }

    void submit_now(VkCommandBuffer c, VkQueue q) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c;
        VKCHK(vk.api.vkQueueSubmit(q, 1, &si, fence));
        VKCHK(vk.api.vkWaitForFences(vk.device, 1, &fence, VK_TRUE, UINT64_MAX));
        VKCHK(vk.api.vkResetFences(vk.device, 1, &fence));
        VKCHK(vk.api.vkResetCommandBuffer(c, 0));
    }

    // ---- package upload helpers ---------------------------------------------------------------
    VkFence upFence[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkCommandBuffer upCb[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};  // one command buffer per stage slot (reset only after its fence)
    bool upPending[2] = {false, false};
    void upload_begin() {
        for (int i = 0; i < 2; i++) {
            VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            VKCHK(vk.api.vkCreateFence(vk.device, &fi, nullptr, &upFence[i]));
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = cpool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
            VKCHK(vk.api.vkAllocateCommandBuffers(vk.device, &ai, &upCb[i]));
        }
    }
    void upload_finish() {
        for (int i = 0; i < 2; i++) {
            if (upPending[i]) { VKCHK(vk.api.vkWaitForFences(vk.device, 1, &upFence[i], VK_TRUE, UINT64_MAX)); upPending[i] = false; }
            if (upFence[i]) vk.api.vkDestroyFence(vk.device, upFence[i], nullptr);
            if (upCb[i]) vk.api.vkFreeCommandBuffers(vk.device, cpool, 1, &upCb[i]);
        }
    }
    // Copy one package tensor (bf16 -> f16 when to_f16, else raw f32) to a device buffer at a byte
    // offset or to host memory. Chunks overlap disk read/convert with the device copy.
    void upload_tensor(const std::string& name, VkBuffer dstBuf, size_t dstByteOff, uint16_t* dstHost, long numel, bool to_f16, bool bf16_to_f32 = false) {
        const TensorInfo& ti = pkg.info(name);
        if (getenv("VK_TRACE_UPLOAD")) fprintf(stderr, "[up] %-40s numel %10ld  dst %s off %zu end %zu (bufs: wbuf %zu wbuf2 %zu abuf %zu)\n", name.c_str(), numel, dstHost ? "host" : "device", dstByteOff, dstByteOff + (size_t)numel * 2,
                                                   wbuf.size, wbuf2.size, abuf.size);
        std::ifstream bf(pkg_dir + "/recavsr_b1.blob", std::ios::binary);
        bf.seekg(ti.offset);
        // package element size -> destination element size: bf16 -> f16 (2 -> 2), raw f32 (4 -> 4), bf16 -> f32 (2 -> 4)
        const int es_in = (to_f16 || bf16_to_f32) ? 2 : 4, es = bf16_to_f32 ? 4 : es_in;
        const long CH = (32L << 20) / es;              // elements per stage half (32 MB of destination data)
        const size_t SLOT_BYTES = (size_t)32 << 20;
        uint16_t* base = reinterpret_cast<uint16_t*>(stage.mapped);
        int nthreads = 24;
        for (long done = 0, i = 0; done < numel; done += CH, i++) {
            int h = i & 1;
            if (upPending[h]) { if (getenv("VK_TRACE_UPLOAD")) fprintf(stderr, "[up]   wait slot %d\n", h); VKCHK(vk.api.vkWaitForFences(vk.device, 1, &upFence[h], VK_TRUE, UINT64_MAX)); upPending[h] = false; }
            VKCHK(vk.api.vkResetFences(vk.device, 1, &upFence[h]));           // a fence must be unsignaled before it is submitted again
            VKCHK(vk.api.vkResetCommandBuffer(upCb[h], 0));  // safe: the previous use of this slot has completed
            long n = std::min(CH, numel - done);
            bool tr = getenv("VK_TRACE_UPLOAD") != nullptr;
            uint16_t* tgt = dstHost ? dstHost + done : base + (long)h * CH;
            if (bf16_to_f32) {  // bf16 package tensor -> f32 constants (the CUDA executor does this with bf16_to_f32_kernel)
                std::vector<uint16_t> tmp((size_t)n);
                bf.read(reinterpret_cast<char*>(tmp.data()), n * 2);
                float* out = reinterpret_cast<float*>(tgt);
                for (long k = 0; k < n; k++) { uint32_t bits = (uint32_t)tmp[k] << 16; memcpy(&out[k], &bits, 4); }
            } else {
            bf.read(reinterpret_cast<char*>(tgt), n * es_in);
            }
            if (tr) fprintf(stderr, "[up]   read %ld elems (good=%d)\n", n, (int)bf.good());
            if (to_f16) {
                std::vector<std::thread> th;
                for (int t = 0; t < nthreads; t++) th.emplace_back([&, t]() { for (long k = t; k < n; k += nthreads) tgt[k] = bf16_to_f16(tgt[k]); });
                for (auto& x : th) x.join();
            }
            if (tr) fprintf(stderr, "[up]   converted\n");
            if (!dstHost) {
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                VKCHK(vk.api.vkBeginCommandBuffer(upCb[h], &bi));
                bindSet(upCb[h]);
                VkBufferCopy cp{(VkDeviceSize)h * SLOT_BYTES, dstByteOff + (VkDeviceSize)done * es, (VkDeviceSize)n * es};
                if (bf16_to_f32 && (size_t)n * 4 > SLOT_BYTES) { fprintf(stderr, "chunk too large\n"); exit(2); }
                vk.api.vkCmdCopyBuffer(upCb[h], stage.buffer, dstBuf, 1, &cp);
                VKCHK(vk.api.vkEndCommandBuffer(upCb[h]));
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.commandBufferCount = 1;
                si.pCommandBuffers = &upCb[h];
                VKCHK(vk.api.vkQueueSubmit(vk.computeQueue, 1, &si, upFence[h]));
                upPending[h] = true;
                if (tr) fprintf(stderr, "[up]   submitted slot %d (src %zu dst %zu bytes %zu)\n", h, (size_t)h * SLOT_BYTES, dstByteOff + (size_t)done * es, (size_t)n * es);
            }
        }
    }
    void upload_wait_all() {
        for (int i = 0; i < 2; i++)
            if (upPending[i]) { VKCHK(vk.api.vkWaitForFences(vk.device, 1, &upFence[i], VK_TRUE, UINT64_MAX)); upPending[i] = false; }
    }

    void load_package() {
        double t0 = now_s();
        try { load_package_impl(); } catch (const std::exception& e) { fprintf(stderr, "[vk] exception during package load: %s\n", e.what()); exit(2); }
        load_seconds = now_s() - t0;
    }
    void load_package_impl() {
        pkg = Manifest::parse(pkg_dir + "/recavsr_b1.manifest");
        H = pkg.meta_i("height"); W = pkg.meta_i("width");
        TH = pkg.meta_i("token_h"); TW = pkg.meta_i("token_w");
        LAT_H = H / 16; LAT_W = W / 16;
        // router/layers/schedule were initialised in main() from the same manifest; do not parse again (append)
        plan_layout();
        upload_begin();
        memset(stage.mapped, 0, stage.size);
        auto W16 = [&](const std::string& n, long off, bool f16 = true) { upload_tensor(n, wbuf.buffer, (size_t)off * 2, nullptr, pkg.info(n).numel(), f16); };
        auto C32 = [&](const std::string& n, long off) { upload_tensor(n, cbuf.buffer, (size_t)off * 4, nullptr, pkg.info(n).numel(), false, pkg.info(n).dtype == "bf16"); };
        // small DiT weights
        W16("patch_embedding.weight", L.w_pe); W16("patch_embedding.bias", L.b_pe);
        W16("sr_proj.weight", L.w_sr); W16("sr_proj.bias", L.b_sr);
        W16("lq_proj.conv1.weight", L.c1w); W16("lq_proj.conv1.bias", L.c1b);
        W16("lq_proj.conv2.weight", L.c2w); W16("lq_proj.conv2.bias", L.c2b);
        W16("lq_proj.out_proj.weight", L.w_outp); W16("lq_proj.out_proj.bias", L.b_outp);
        W16("proj_out.weight", L.w_proj); W16("proj_out.bias", L.b_proj);
        for (int i = 0; i < layers; i++) {
            std::string b = "blocks." + std::to_string(i) + ".";
            upload_tensor(b + "cross_k", abuf.buffer, (size_t)L.cross_k[i] * 2, nullptr, pkg.info(b + "cross_k").numel(), true);
            upload_tensor(b + "cross_v", abuf.buffer, (size_t)L.cross_v[i] * 2, nullptr, pkg.info(b + "cross_v").numel(), true);
        }
        C32("lq_proj.norm1.weight", L.c1n); C32("lq_proj.norm2.weight", L.c2n);
        C32("norm_out.shift", L.norm_shift); C32("norm_out.one_plus_scale", L.norm_ops);
        C32("rope.spatial_pair_cos", L.spcos); C32("rope.spatial_pair_sin", L.spsin);
        C32("rope.temporal_cos", L.tcos); C32("rope.temporal_sin", L.tsin);
        for (int i = 0; i < 6; i++) C32("noise." + std::to_string(i), L.noise + (long)i * 48 * 6 * 4800);
        for (int i = 0; i < layers; i++) C32("blocks." + std::to_string(i) + ".modulation", L.modulation + (long)i * 6 * 3072);
        // ops = 1 + scale (index 1), 1 + cscale (index 4): computed on host
        {
            std::vector<float> ops((size_t)layers * 2 * 3072);
            std::vector<float> mod(6 * 3072);
            for (int i = 0; i < layers; i++) {
                std::ifstream bf(pkg_dir + "/recavsr_b1.blob", std::ios::binary);
                bf.seekg(pkg.info("blocks." + std::to_string(i) + ".modulation").offset);
                bf.read(reinterpret_cast<char*>(mod.data()), mod.size() * 4);
                for (int k = 0; k < 3072; k++) {
                    // layout expected by the shaders (same as the CUDA executor): [layers][3072] = 1+scale, then [layers][3072] = 1+cscale
                    ops[(size_t)i * 3072 + k] = 1.f + mod[1 * 3072 + k];
                    ops[(size_t)layers * 3072 + (size_t)i * 3072 + k] = 1.f + mod[4 * 3072 + k];
                }
            }
            upload_wait_all();
            std::memcpy(reinterpret_cast<char*>(stage.mapped), ops.data(), ops.size() * 4);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VKCHK(vk.api.vkBeginCommandBuffer(cb, &bi));
            bindSet(cb);
            VkBufferCopy cp{0, (VkDeviceSize)L.ops * 4, ops.size() * 4};
            vk.api.vkCmdCopyBuffer(cb, stage.buffer, cbuf.buffer, 1, &cp);
            VKCHK(vk.api.vkEndCommandBuffer(cb));
            submit_now(cb, vk.computeQueue);
        }
        // query temporal positions per step (floats)
        {
            upload_wait_all();
            std::vector<float> qp(6 * 8, 0.f);
            for (int st = 0, start = 0; st < 6; st++) {
                int fr = st == 0 ? 6 : 2;
                for (int j = 0; j < fr; j++) qp[st * 8 + j] = (float)(start + j);
                start += fr;
            }
            std::memcpy(reinterpret_cast<char*>(stage.mapped), qp.data(), qp.size() * 4);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VKCHK(vk.api.vkBeginCommandBuffer(cb, &bi));
            bindSet(cb);
            VkBufferCopy cp{0, (VkDeviceSize)L.qpos * 4, qp.size() * 4};
            vk.api.vkCmdCopyBuffer(cb, stage.buffer, cbuf.buffer, 1, &cp);
            VKCHK(vk.api.vkEndCommandBuffer(cb));
            submit_now(cb, vk.computeQueue);
        }
        // decoder weights
        W16("fd.latent_projection.weight", L.fd_wlp); W16("fd.latent_projection.bias", L.fd_blp);
        W16("fd.lr_stem.weight", L.fd_wstem); W16("fd.lr_stem.bias", L.fd_bstem);
        W16("fd.lr_early_projection.weight", L.fd_wearly); W16("fd.lr_late_projection.weight", L.fd_wlate);
        W16("fd.temporal_projection.weight", L.fd_wtp); W16("fd.temporal_projection.bias", L.fd_btp);
        W16("fd.spatial_projection.0.weight", L.fd_wsp0); W16("fd.spatial_projection.0.bias", L.fd_bsp0);
        W16("fd.spatial_projection.2.weight", L.fd_wsp2); W16("fd.spatial_projection.2.bias", L.fd_bsp2);
        W16("fd.latents_mean", L.fd_mean); W16("fd.latents_std", L.fd_std);
        for (int st = 0; st < 2; st++) {
            std::string sn = st == 0 ? "backbone" : "refinement";
            int depth = st == 0 ? 12 : 2;
            for (int i = 0; i < depth; i++) {
                std::string b = "fd." + sn + "." + std::to_string(i) + ".";
                Layout::FdBlk& fb = st == 0 ? L.bb[i] : L.rf[i];
                W16(b + "qkv.weight", fb.qkvw); W16(b + "qkv.bias", fb.qkvb);
                W16(b + "output.weight", fb.wout); W16(b + "output.bias", fb.bout);
                W16(b + "gate_up.weight", fb.wgu); W16(b + "gate_up.bias", fb.bgu);
                W16(b + "down.weight", fb.wdown); W16(b + "down.bias", fb.bdown);
                Layout::FdNorms& fn = st == 0 ? L.bbn[i] : L.rfn[i];
                C32(b + "key_norm.weight", fn.kn); C32(b + "value_norm.weight", fn.vn);
                C32(b + "attention_norm.weight", fn.att); C32(b + "feed_forward_norm.weight", fn.ffn);
            }
            std::string r = "fd." + sn + ".rope.";
            long* rt[6] = {st == 0 ? &L.fd_ct : &L.fd_rt_ct, st == 0 ? &L.fd_st : &L.fd_rt_st, st == 0 ? &L.fd_ch : &L.fd_rt_ch,
                           st == 0 ? &L.fd_sh : &L.fd_rt_sh, st == 0 ? &L.fd_cw : &L.fd_rt_cw, st == 0 ? &L.fd_sw : &L.fd_rt_sw};
            const char* rn[6] = {"cos_t", "sin_t", "cos_h", "sin_h", "cos_w", "sin_w"};
            for (int k = 0; k < 6; k++) C32(r + rn[k], *rt[k]);
        }
        // DiT layers: resident -> device, streamed -> pinned host (ring slot order)
        auto hwof = [&](int i) -> uint16_t* { size_t si = (size_t)(i - (int)resident.size()); return si < hostw.size() && hostw[si].mapped ? reinterpret_cast<uint16_t*>(hostw[si].mapped) : nullptr; };
        for (int i = 0; i < layers; i++) {
            std::string b = "blocks." + std::to_string(i) + ".";
            const Layout::LayerBlock& lb = L.layer[i];
            bool res = i < (int)resident.size();
            uint16_t* host_base = res ? nullptr : hwof(i);
            if (!res && !host_base) { fprintf(stderr, "[vk] no pinned host buffer for streamed layer %d\n", i); exit(2); }
            auto put = [&](const char* suf, long rel) {
                if (res) upload_tensor(b + suf, L.layer[i].buf == 0 ? wbuf.buffer : wbuf2.buffer, (size_t)(L.layer[i].base + rel) * 2, nullptr, pkg.info(b + suf).numel(), true);
                else upload_tensor(b + suf, VK_NULL_HANDLE, 0, host_base + rel, pkg.info(b + suf).numel(), true);
            };
            put("attn1.to_qkv.weight", lb.wqkv); put("attn1.to_qkv.bias", lb.bqkv); put("attn1.norm_q.weight", lb.nq); put("attn1.norm_k.weight", lb.nk);
            put("attn1.to_out.weight", lb.wout1); put("attn1.to_out.bias", lb.bout1);
            put("norm2.weight", lb.norm2w); put("norm2.bias", lb.norm2b);
            put("attn2.to_q.weight", lb.wq2); put("attn2.to_q.bias", lb.bq2); put("attn2.norm_q.weight", lb.nq2);
            put("attn2.to_out.weight", lb.wout2); put("attn2.to_out.bias", lb.bout2);
            put("ffn.net0.weight", lb.wff1); put("ffn.net0.bias", lb.bff1);
            put("ffn.net2.weight", lb.wff2); put("ffn.net2.bias", lb.bff2);
            if (i % 5 == 0) fprintf(stderr, "[vk] loaded DiT layer %d (%s)\n", i, res ? "resident" : "streamed");
        }
        upload_finish();
    }
};

// ---------------------------------------------------------------------------
// command recording (DiT step / layers / FlashDecoder) and the streaming run loop
// ---------------------------------------------------------------------------
struct Executor : ModelRuntime {
    struct StepGeom { int T2; long T; int t_rgb; int seen1, hist1, comb_start, t_first1, T1, seen2, hist2, c1_start; };
    StepGeom geom(int step) {
        StepGeom g{};
        g.T2 = step == 0 ? 6 : 2; g.T = (long)g.T2 * 1200; g.t_rgb = step == 0 ? 21 : 8;
        g.seen1 = step == 0 ? 0 : 21 + 8 * (step - 1);
        g.hist1 = std::min(3, g.seen1); g.comb_start = g.seen1 - g.hist1;
        int next_end1 = ((g.seen1 + 1) / 2) * 2, last_in1 = g.seen1 + g.t_rgb - 1, last_end1 = (last_in1 / 2) * 2;
        g.t_first1 = next_end1 / 2; g.T1 = 1 + (last_end1 - next_end1) / 2;
        g.seen2 = g.t_first1; g.hist2 = std::min(3, g.seen2); g.c1_start = g.seen2 - g.hist2;
        return g;
    }
    long layer_base(int l, int& bsel) {
        if (l < (int)resident.size()) { bsel = L.layer[l].buf; return L.layer[l].base; }
        int s = l - (int)resident.size();
        bsel = 2;
        return L.ring + (long)(s & 1) * L.ring_slot;
    }
    size_t dump_cursor = 0;
    int fd_dbg_i = -1;  // current FD block index (validation dumps)
    std::string fd_tag(const char* suf) { return "dec" + std::to_string(fd_dbg_step) + "_" + (max_planes_dbg ? "rf" : "bb") + std::to_string(fd_dbg_i) + "_" + suf; }
    int fd_dbg_step = 0; bool max_planes_dbg = false;
    void dump(VkCommandBuffer c, const char* name, VkBuffer src, long elem_off, long count, bool isf32) {
        if (validate_dir.empty()) return;
        size_t bytes = (size_t)count * (isf32 ? 4 : 2);
        dump_cursor = (dump_cursor + 255) / 256 * 256;
        size_t doff = dump_cursor;
        if (doff + bytes > dumpbuf.size) {  // never write past the dump area (device lost); skip with a warning
            static bool warned = false;
            if (!warned) { fprintf(stderr, "[vk] dump area (%.0f MiB) exhausted; skipping %s and later dumps\n", dumpbuf.size / 1048576.0, name); warned = true; }
            return;
        }
        dump_cursor += bytes;
        dumps.push_back({name, nullptr, (long)doff, count, isf32});
        VkBufferCopy cp{(VkDeviceSize)elem_off * (isf32 ? 4 : 2), doff, bytes};
        vk.api.vkCmdCopyBuffer(c, src, dumpbuf.buffer, 1, &cp);
        barrier(c);
    }
    void write_dumps() {
        for (auto& d : dumps) {
            std::ofstream f(validate_dir + "/" + d.name + (d.f32 ? ".f32" : ".f16"), std::ios::binary);
            f.write((const char*)dumpbuf.mapped + d.off_elems, (size_t)d.count * (d.f32 ? 4 : 2));
        }
        fprintf(stderr, "[vk] wrote %zu dumps to %s\n", dumps.size(), validate_dir.c_str());
    }
    int ts_index = 0;
    void ts(VkCommandBuffer c) {
        if (ts_index < 1020) vk.api.vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qpool, ts_index++);
    }

    // ---- LQ projection + patch embeddings ------------------------------------------------------
    // Host-input part of the LQ stage (reads the pinned f32 input buffer): recorded into its own command
    // buffer. On the RX 9060 XT test system a command buffer that touches host-visible memory and then runs
    // heavy device-local compute trips the Windows TDR (Event 4101 "display driver stopped responding").
    void record_lqin(VkCommandBuffer c, int step, long input_off_f32) {
        StepGeom g = geom(step);
        const long FRAME = 960L * 1280;  // one channel-frame
        ts(c);
        for (int ch = 0; ch < 3; ch++) {
            if (g.hist1)
                copyElems(c, abuf, L.lq_hist + (long)ch * 3 * FRAME, abuf, L.lq_comb + (long)ch * 24 * FRAME, (long)g.hist1 * FRAME);
            LqInPC pc{(uint32_t)(L.lq_comb + ((long)ch * 24 + g.hist1) * FRAME), (uint32_t)(input_off_f32 + (long)ch * g.t_rgb * FRAME), (uint32_t)(g.t_rgb * FRAME)};
            push(c, P.lqin, &pc, sizeof pc);
            disp(c, P.lqin, cdiv((long)g.t_rgb * FRAME, 1024), 1, 1);
            copyElems(c, abuf, L.lq_comb + ((long)ch * 24 + g.hist1 + g.t_rgb - 3) * FRAME, abuf, L.lq_hist + (long)ch * 3 * FRAME, 3 * FRAME);
        }
    }
    void record_pre(VkCommandBuffer c, int step, long input_off_f32) {
        StepGeom g = geom(step);
        (void)input_off_f32;
        ts(c);
        copyElems(c, abuf, L.c1_hist, abuf, L.c1_comb, (long)g.hist2 * 4800 * 2048);
        long c1_new = L.c1_comb + (long)g.hist2 * 4800 * 2048;
        const int CH1 = 1440;
        for (int r0 = 0; r0 < g.T1 * 4800; r0 += CH1) {
            int rows = std::min(CH1, g.T1 * 4800 - r0);
            Im2c1PC pc{(uint32_t)L.lq_comb, (uint32_t)L.im2col, g.comb_start, g.t_first1, r0, 960, 1280};
            push(c, P.im2c1, &pc, sizeof pc);
            disp(c, P.im2c1, rows, 1, 1);
            gemm(c, 0, L.im2col, L.c1w, c1_new + (long)r0 * 2048, L.c1b, 0, 0, rows, 2048, 27648, 2048);
        }
        if (step == 0 && getenv("VK_DUMP_LQ")) dump(c, "dit0_conv1", abuf.buffer, c1_new, (long)g.T1 * 4800 * 2048, false);
        {
            RmsSiluPC pc{(uint32_t)c1_new, (uint32_t)L.c1n, 2048, 1e-6f};
            push(c, P.rsilu, &pc, sizeof pc);
            disp(c, P.rsilu, (uint32_t)(g.T1 * 4800), 1, 1);
        }
        if (step == 0 && getenv("VK_DUMP_LQ")) dump(c, "dit0_act1", abuf.buffer, c1_new, (long)g.T1 * 4800 * 2048, false);
        copyElems(c, abuf, c1_new + (long)(g.T1 - 3) * 4800 * 2048, abuf, L.c1_hist, (long)3 * 4800 * 2048);
        const int CH2 = 512;
        for (int r0 = 0; r0 < g.T; r0 += CH2) {
            int rows = (int)std::min((long)CH2, g.T - r0);
            Im2c2PC pc{(uint32_t)L.c1_comb, (uint32_t)L.im2col, g.c1_start, (g.seen2 + 1) / 2, r0};
            push(c, P.im2c2, &pc, sizeof pc);
            disp(c, P.im2c2, rows, 1, 1);
            gemm(c, 0, L.im2col, L.c2w, L.n + (long)r0 * 3072, L.c2b, 0, 0, rows, 3072, 73728, 3072);
        }
        if (step == 0 && getenv("VK_DUMP_LQ")) dump(c, "dit0_conv2", abuf.buffer, L.n, g.T * 3072, false);
        {
            RmsSiluPC pc{(uint32_t)L.n, (uint32_t)L.c2n, 3072, 1e-6f};
            push(c, P.rsilu, &pc, sizeof pc);
            disp(c, P.rsilu, (uint32_t)g.T, 1, 1);
        }
        if (step == 0 && getenv("VK_DUMP_LQ")) dump(c, "dit0_act2", abuf.buffer, L.n, g.T * 3072, false);
        gemm(c, 0, L.n, L.w_outp, L.lq_tok, L.b_outp, 0, 0, g.T, 3072, 3072);
        if (step == 0) dump(c, ("dit" + std::to_string(step) + "_lq_proj").c_str(), abuf.buffer, L.lq_tok, g.T * 3072, false);
        ts(c);
        {
            PatchPC pc{0, (uint32_t)(L.noise + (long)step * 48 * 6 * 4800), (uint32_t)L.pe_noise, g.T2, (uint32_t)(g.T * 192)};
            push(c, P.patch[1], &pc, sizeof pc);
            disp(c, P.patch[1], cdiv(g.T * 192, 512), 1, 1);
            PatchPC pc2{(uint32_t)L.recycle, 0, (uint32_t)L.pe_recycle, g.T2, (uint32_t)(g.T * 192)};
            push(c, P.patch[0], &pc2, sizeof pc);
            disp(c, P.patch[0], cdiv(g.T * 192, 512), 1, 1);
            gemm(c, 0, L.pe_noise, L.w_pe, L.h, L.b_pe, 0, 0, g.T, 3072, 192);
            gemm(c, 0, L.pe_recycle, L.w_pe, L.n, L.b_pe, 0, 0, g.T, 3072, 192);
            gemm(c, 0, L.n, L.w_sr, L.h2, L.b_sr, 0, 0, g.T, 3072, 3072);
            AddPC a1{(uint32_t)L.h, (uint32_t)L.lq_tok, (uint32_t)L.h, (uint32_t)(g.T * 3072)};
            push(c, P.add, &a1, sizeof a1);
            disp(c, P.add, cdiv(g.T * 3072, 2048), 1, 1);
            AddPC a2{(uint32_t)L.h, (uint32_t)L.h2, (uint32_t)L.h, (uint32_t)(g.T * 3072)};
            push(c, P.add, &a2, sizeof a2);
            disp(c, P.add, cdiv(g.T * 3072, 2048), 1, 1);
        }
        if (step == 0) dump(c, ("dit" + std::to_string(step) + "_hidden0").c_str(), abuf.buffer, L.h, g.T * 3072, false);
        ts(c);
    }

    // ---- one DiT layer -------------------------------------------------------------------------
    uint32_t record_layer(VkCommandBuffer c, int step, int l, uint32_t h_in, uint32_t h_out) {
        StepGeom g = geom(step);
        ts(c);  // per-layer start timestamp
        const long T = g.T;
        int bsel = 0;
        const long base = layer_base(l, bsel);
        const Layout::LayerBlock& lb = L.layer[l];
        const uint32_t mod = (uint32_t)(L.modulation + (long)l * 6 * 3072);
        LNModPC ln{h_in, (uint32_t)L.n, (uint32_t)(L.ops + (long)l * 3072), mod, 0, (int32_t)T, 0};
        push(c, P.layernorm[0], &ln, sizeof ln);
        disp(c, P.layernorm[0], (uint32_t)T, 1, 1);
        // QK GEMM -> qk [T][6144]; V GEMM -> v_cur planes [T][3072] (Act buffer)
        {
            GemmPC pc{(uint32_t)L.n, (uint32_t)(base + lb.wqkv), (uint32_t)L.qk, (uint32_t)(base + lb.bqkv), 0, 0, (int32_t)T, 6144, 3072, 6144, bsel};
            push(c, P.gemm[0], &pc, sizeof pc);
            disp(c, P.gemm[0], cdiv(6144, 128), cdiv(T, 128), 1);
        }
        {
            GemmPC pc{(uint32_t)L.n, (uint32_t)(base + lb.wqkv + 6144L * 3072), (uint32_t)L.v_cur, (uint32_t)(base + lb.bqkv + 6144), 0, 0, (int32_t)T, 3072, 3072, 3072, bsel};
            push(c, P.gemm[0], &pc, sizeof pc);
            disp(c, P.gemm[0], cdiv(3072, 128), cdiv(T, 128), 1);
        }
        if (step == 0 && l == 0) dump(c, "dit0_block0_qkv", abuf.buffer, L.qk, T * 6144, false);
        RmsRopePC rq{(uint32_t)L.qk, (uint32_t)L.q_rot, (uint32_t)(base + lb.nq), (uint32_t)L.spcos, (uint32_t)L.spsin, (uint32_t)L.tcos, (uint32_t)L.tsin,
                     (uint32_t)(L.qpos + step * 8), 6144, (int32_t)T, 22, bsel};
        push(c, P.rmsrope[0], &rq, sizeof rq);
        disp(c, P.rmsrope[0], (uint32_t)T, 1, 1);
        RmsRopePC rk{(uint32_t)L.qk + 3072, (uint32_t)L.k_rot, (uint32_t)(base + lb.nk), (uint32_t)L.spcos, (uint32_t)L.spsin, (uint32_t)L.tcos, (uint32_t)L.tsin, 0, 6144, (int32_t)T, 22, bsel};
        push(c, P.rmsrope[1], &rk, sizeof rk);
        disp(c, P.rmsrope[1], (uint32_t)T, 1, 1);
        if (step == 0 && (l == 0 || (l == 7 && getenv("VK_DUMP_B7")))) {
            dump(c, ("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_norm1").c_str(), abuf.buffer, L.n, T * 3072, false);
            if (getenv("VK_DUMP_B7")) dump(c, ("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_qkv").c_str(), abuf.buffer, L.qk, T * 6144, false);
            dump(c, ("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_q_rot").c_str(), abuf.buffer, L.q_rot, T * 3072, false);
            dump(c, ("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_k_rot").c_str(), abuf.buffer, L.k_rot, T * 3072, false);
        }
        // temporal rotation of all visible planes into scratch
        Att128PC ap{};
        ap.q = (uint32_t)L.q_rot;
        ap.o = (uint32_t)L.attn;
        ap.T = (int32_t)T; ap.QH = TH; ap.QW = TW; ap.KH = TH; ap.KW = TW; ap.WH = 22; ap.WW = TW;
        ap.scale_log2e = 1.4426950408889634f / sqrtf(128.f);
        int n = 0;
        for (const PlaneRef& pr : sched.planes[step][l]) {
            RopeTPC rp{(uint32_t)(pr.cur ? L.k_rot + pr.k_off : L.kv_k[l] + pr.k_off), (uint32_t)(L.k_scratch + (long)n * 1200 * 3072),
                       (uint32_t)L.tcos, (uint32_t)L.tsin, pr.tpos, 1200, pr.cur ? 0 : 1};
            push(c, P.ropet, &rp, sizeof rp);
            disp(c, P.ropet, 1200, 1, 1);
            ap.kplane[n] = (uint32_t)(L.k_scratch + (long)n * 1200 * 3072);
            if (pr.cur) { ap.vplane[n] = (uint32_t)(L.v_cur + pr.v_off); ap.vin_kv |= 0u; }
            else { ap.vplane[n] = (uint32_t)(L.kv_v[l] + pr.v_off); ap.vin_kv |= (1u << n); }
            n++;
        }
        ap.nplanes = n;
        push(c, P.att128, &ap, sizeof ap);
        disp(c, P.att128, cdiv(T, 128), 1, 24);
        if (step == 0 && (l == 0 || l == 9)) dump(c, ("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_attn_out").c_str(), abuf.buffer, L.attn, T * 3072, false);
        {
            GemmPC pc{(uint32_t)L.attn, (uint32_t)(base + lb.wout1), h_out, (uint32_t)(base + lb.bout1), h_in, mod + 2 * 3072, (int32_t)T, 3072, 3072, 3072, bsel};
            push(c, P.gemm[2], &pc, sizeof pc);
            disp(c, P.gemm[2], cdiv(3072, 128), cdiv(T, 128), 1);
        }
        std::swap(h_in, h_out);  // h_in now holds the updated hidden
        if (step == 0 && (l == 0 || l == 9)) dump(c, ("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_h1").c_str(), abuf.buffer, h_in, T * 3072, false);
        LNModPC ln2{h_in, (uint32_t)L.n, 0, 0, (uint32_t)(base + lb.norm2w), (int32_t)T, bsel};
        push(c, P.layernorm[1], &ln2, sizeof ln2);
        disp(c, P.layernorm[1], (uint32_t)T, 1, 1);
        if (step == 0 && (l == 0 || l == 9)) dump(c, ("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_norm2").c_str(), abuf.buffer, L.n, T * 3072, false);
        gemm(c, 0, L.n, base + lb.wq2, L.q_rot, base + lb.bq2, 0, 0, T, 3072, 3072, 0, bsel);
        RmsRopePC rc{(uint32_t)L.q_rot, (uint32_t)L.q_rot, (uint32_t)(base + lb.nq2), 0, 0, 0, 0, 0, 3072, (int32_t)T, 22, bsel};
        push(c, P.rmsrope[2], &rc, sizeof rc);
        disp(c, P.rmsrope[2], (uint32_t)T, 1, 1);
        if (step == 0 && (l == 0 || l == 9)) dump(c, ("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_cross_q").c_str(), abuf.buffer, L.q_rot, T * 3072, false);
        {
            Att128PC cx{};
            cx.q = (uint32_t)L.q_rot; cx.o = (uint32_t)L.attn;
            cx.T = (int32_t)T; cx.QH = (int32_t)T; cx.QW = 1; cx.KH = 1; cx.KW = 512; cx.WH = (int32_t)T; cx.WW = 512;
            cx.scale_log2e = 1.4426950408889634f / sqrtf(128.f);
            cx.nplanes = 1;
            cx.kplane[0] = (uint32_t)L.cross_k[l];
            cx.vplane[0] = (uint32_t)L.cross_v[l];
            cx.vin_kv = 0;
            push(c, P.att128, &cx, sizeof cx);
            disp(c, P.att128, cdiv(T, 128), 1, 24);
        }
        if (step == 0 && (l == 0 || l == 9)) dump(c, ("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_cross_attn").c_str(), abuf.buffer, L.attn, T * 3072, false);
        {
            GemmPC pc{(uint32_t)L.attn, (uint32_t)(base + lb.wout2), h_out, (uint32_t)(base + lb.bout2), h_in, 0, (int32_t)T, 3072, 3072, 3072, bsel};
            push(c, P.gemm[3], &pc, sizeof pc);
            disp(c, P.gemm[3], cdiv(3072, 128), cdiv(T, 128), 1);
        }
        std::swap(h_in, h_out);
        if (step == 0 && (l == 0 || l == 9)) dump(c, ("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_h2").c_str(), abuf.buffer, h_in, T * 3072, false);
        LNModPC ln3{h_in, (uint32_t)L.n, (uint32_t)(L.ops + (long)layers * 3072 + (long)l * 3072), mod + 3 * 3072, 0, (int32_t)T, 0};
        push(c, P.layernorm[0], &ln3, sizeof ln3);
        disp(c, P.layernorm[0], (uint32_t)T, 1, 1);
        if (step == 0 && (l == 0 || l == 9)) dump(c, ("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_norm3").c_str(), abuf.buffer, L.n, T * 3072, false);
        gemm(c, 1, L.n, base + lb.wff1, L.ff1, base + lb.bff1, 0, 0, T, 14336, 3072, 0, bsel);
        if (step == 0 && l == 0 && getenv("VK_DUMP_FFN")) dump(c, ("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_ffn1_act").c_str(), abuf.buffer, L.ff1, T * 14336L, false);
        {
            GemmPC pc{(uint32_t)L.ff1, (uint32_t)(base + lb.wff2), h_out, (uint32_t)(base + lb.bff2), h_in, mod + 5 * 3072, (int32_t)T, 3072, 14336, 3072, bsel};
            push(c, P.gemm[2], &pc, sizeof pc);
            disp(c, P.gemm[2], cdiv(3072, 128), cdiv(T, 128), 1);
        }
        std::swap(h_in, h_out);
        // commits: K planes (act -> kv) and V planes (kv -> kv)
        for (auto& cm : sched.commits[step][l]) {
            copyElems(c, abuf, L.k_rot + (long)cm.first * 1200 * 3072, kvbuf, L.kv_k[l] + (long)cm.second * 1200 * 3072, 1200L * 3072);
            copyElems(c, abuf, L.v_cur + (long)cm.first * 1200 * 3072, kvbuf, L.kv_v[l] + (long)cm.second * 1200 * 3072, 1200L * 3072);
        }
        if (step == 0 && (l == 29 || ((l == 1 || l == 7 || l == 9 || l == 14) && getenv("VK_DUMP_B7"))))
            dump(c, ("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_out_hidden").c_str(), abuf.buffer, h_in, T * 3072, false);
        ts(c);
        ts(c);  // per-layer end timestamp
        return h_in;
    }
    uint32_t final_h[6] = {0, 0, 0, 0, 0, 0};  // hidden buffer after the last layer of each step

    void record_post(VkCommandBuffer c, int step) {
        StepGeom g = geom(step);
        const long T = g.T;
        LNModPC ln{final_h[step], (uint32_t)L.n, (uint32_t)L.norm_ops, (uint32_t)L.norm_shift, 0, (int32_t)T, 0};
        push(c, P.layernorm[0], &ln, sizeof ln);
        disp(c, P.layernorm[0], (uint32_t)T, 1, 1);
        if (step == 0) dump(c, ("dit" + std::to_string(step) + "_hidden_final").c_str(), abuf.buffer, final_h[step], T * 3072, false);
        if (step == 0) dump(c, ("dit" + std::to_string(step) + "_norm_mod").c_str(), abuf.buffer, L.n, T * 3072, false);
        gemm(c, 0, L.n, L.w_proj, L.pred, L.b_proj, 0, 0, T, 192, 3072);
        if (step == 0) dump(c, ("dit" + std::to_string(step) + "_prediction").c_str(), abuf.buffer, L.pred, T * 192, false);
        {
            UnpatchPC pc{(uint32_t)L.pred, (uint32_t)(L.noise + (long)step * 48 * 6 * 4800), (uint32_t)L.result, (uint32_t)L.recycle, g.T2};
            push(c, P.unpatch, &pc, sizeof pc);
            disp(c, P.unpatch, cdiv(48L * g.T2 * 4800, 512), 1, 1);
        }
        if (step == 0) dump(c, ("dit" + std::to_string(step) + "_result").c_str(), sbuf.buffer, L.result, 48L * g.T2 * 4800, true);
        ts(c);
    }

    // ---- FlashDecoder -------------------------------------------------------------------------
    void fd_block(VkCommandBuffer c, const Layout::FdBlk& w, const Layout::FdNorms& nm, uint32_t& h, uint32_t h_scratch, int rows, int qf,
                  int prev_frames, int max_planes, uint32_t kcache, uint32_t vcache, uint32_t krot, long ct, long st, long ch, long sh, long cw, long sw) {
        const float eps = 1e-5f;
        const int nf = prev_frames + qf;
        const int cache_first = std::max(0, prev_frames - (max_planes - qf));
        const int n_planes = nf - cache_first;
        fd_dbg_step = prev_frames / qf; max_planes_dbg = max_planes != 2;
        const bool dbg = !validate_dir.empty() && fd_dbg_step < 2 && ((max_planes == 2 && (fd_dbg_i == 0 || fd_dbg_i == 11)) || (max_planes != 2 && fd_dbg_i < 2));
        {
            Rms512PC pc{h, (uint32_t)L.d_n, (uint32_t)nm.att, rows, eps};
            push(c, P.rms512, &pc, sizeof pc);
            disp(c, P.rms512, (uint32_t)rows, 1, 1);
        }
        if (dbg) dump(c, fd_tag("normed").c_str(), abuf.buffer, L.d_n, (long)rows * 512, false);
        gemm(c, 0, L.d_n, (uint32_t)(w.qkvw), L.d_qkv, (uint32_t)(w.qkvb), 0, 0, rows, 768, 512);
        if (dbg) dump(c, fd_tag("qkv").c_str(), abuf.buffer, L.d_qkv, (long)rows * 768, false);
        for (int j = 0; j < qf; j++) {
            int frame = prev_frames + j, slot = frame % max_planes;
            uint32_t kp = kcache + (uint32_t)slot * 4800 * 128, vp = vcache + (uint32_t)slot * 4800 * 128;
            uint32_t qj = (uint32_t)L.d_qkv + (uint32_t)j * 4800 * 768;
            Rms64PC k{qj, kp, (uint32_t)nm.kn, 768, 512, 4800 * 2, eps};
            push(c, P.rms64, &k, sizeof k);
            disp(c, P.rms64, 4800 * 2, 1, 1);
            Rms64PC v{qj, vp, (uint32_t)nm.vn, 768, 640, 4800 * 2, eps};
            push(c, P.rms64, &v, sizeof v);
            disp(c, P.rms64, 4800 * 2, 1, 1);
        }
        if (dbg) { dump(c, fd_tag("kcache").c_str(), abuf.buffer, kcache, (long)max_planes * 4800 * 128, false); dump(c, fd_tag("vcache").c_str(), abuf.buffer, vcache, (long)max_planes * 4800 * 128, false); }
        {
            CopyPC cp{(uint32_t)L.d_qkv, (uint32_t)L.d_qrot, 768, 0, 512, rows};
            push(c, P.copyrows, &cp, sizeof cp);
            disp(c, P.copyrows, cdiv((long)rows * 64, 256), 1, 1);
        }
        {
            Rope3dPC rp{(uint32_t)L.d_qrot, (uint32_t)ct, (uint32_t)st, (uint32_t)ch, (uint32_t)sh, (uint32_t)cw, (uint32_t)sw, 8, LAT_W, 4800, prev_frames - cache_first, rows};
            push(c, P.rope3d, &rp, sizeof rp);
            disp(c, P.rope3d, (uint32_t)rows, 1, 1);
        }
        if (dbg) dump(c, fd_tag("qrot").c_str(), abuf.buffer, L.d_qrot, (long)rows * 512, false);
        for (int p = cache_first; p < nf; p++) {
            int slot = p % max_planes;
            uint32_t src = kcache + (uint32_t)slot * 4800 * 128;
            uint32_t dst = krot + (uint32_t)(p - cache_first) * 4800 * 128;
            copyElems(c, abuf, src, abuf, dst, 4800L * 128);
            Rope3dPC rp{dst, (uint32_t)ct, (uint32_t)st, (uint32_t)ch, (uint32_t)sh, (uint32_t)cw, (uint32_t)sw, 2, LAT_W, 4800, p - cache_first, 4800};
            push(c, P.rope3d, &rp, sizeof rp);
            disp(c, P.rope3d, 4800, 1, 1);
        }
        {
            Att64PC ap{};
            ap.q = (uint32_t)L.d_qrot; ap.o = (uint32_t)L.d_attn;
            ap.QH = LAT_H; ap.QW = LAT_W; ap.KH = LAT_H; ap.KW = LAT_W; ap.WH = 24; ap.WW = 24;
            ap.frames = qf;
            ap.scale_log2e = 1.4426950408889634f / sqrtf(64.f);
            ap.nplanes = n_planes;
            for (int p = cache_first; p < nf; p++) {
                ap.kplane[p - cache_first] = krot + (uint32_t)(p - cache_first) * 4800 * 128;
                ap.vplane[p - cache_first] = vcache + (uint32_t)((p % max_planes)) * 4800 * 128;
            }
            if (dbg) dump(c, fd_tag("krot").c_str(), abuf.buffer, krot, (long)n_planes * 4800 * 128, false);
            push(c, P.att64, &ap, sizeof ap);
            disp(c, P.att64, cdiv(LAT_W, 16), cdiv(LAT_H, 4), qf * 8);
        }
        if (dbg) dump(c, fd_tag("attn").c_str(), abuf.buffer, L.d_attn, (long)rows * 512, false);
        {
            GemmPC pc{(uint32_t)L.d_attn, (uint32_t)w.wout, h_scratch, (uint32_t)w.bout, h, 0, rows, 512, 512, 512};
            push(c, P.gemm[3], &pc, sizeof pc);
            disp(c, P.gemm[3], cdiv(512, 128), cdiv(rows, 128), 1);
        }
        if (dbg) dump(c, fd_tag("attnproj").c_str(), abuf.buffer, h_scratch, (long)rows * 512, false);
        std::swap(h, h_scratch);
        {
            Rms512PC pc{h, (uint32_t)L.d_n, (uint32_t)nm.ffn, rows, eps};
            push(c, P.rms512, &pc, sizeof pc);
            disp(c, P.rms512, (uint32_t)rows, 1, 1);
        }
        gemm(c, 0, L.d_n, (uint32_t)w.wgu, L.d_gateup, (uint32_t)w.bgu, 0, 0, rows, 4096, 512);
        {
            RowsPC pc{(uint32_t)L.d_gateup, (uint32_t)L.d_ff, rows};
            push(c, P.swiglu, &pc, sizeof pc);
            disp(c, P.swiglu, (uint32_t)rows, 1, 1);
        }
        {
            GemmPC pc{(uint32_t)L.d_ff, (uint32_t)w.wdown, h_scratch, (uint32_t)w.bdown, h, 0, rows, 512, 2048, 512};
            push(c, P.gemm[3], &pc, sizeof pc);
            disp(c, P.gemm[3], cdiv(512, 128), cdiv(rows, 128), 1);
        }
        std::swap(h, h_scratch);
    }

    // decode one latent frame; writes frames_out RGB frames to host out (frame index out_frame)
    void record_decode(VkCommandBuffer c, int dec_step, int T2, int lat, int lr_frame0_comb, int frames_out, int out_frame) {
        const bool first = dec_step == 0;
        const int take = first ? 1 : 4;
        ts(c);
        {
            LatNormPC pc{(uint32_t)L.result, (uint32_t)L.d_lat, (uint32_t)L.fd_mean, (uint32_t)L.fd_std, T2, lat};
            push(c, P.lnorm, &pc, sizeof pc);
            disp(c, P.lnorm, cdiv(4800L * 48, 256), 1, 1);
        }
        if (dec_step < 2) dump(c, ("dec" + std::to_string(dec_step) + "_lat").c_str(), abuf.buffer, L.d_lat, 4800L * 48, false);
        gemm(c, 0, L.d_lat, L.fd_wlp, L.d_h, L.fd_blp, 0, 0, 4800, 512, 48);
        if (dec_step < 2) dump(c, ("dec" + std::to_string(dec_step) + "_latproj").c_str(), abuf.buffer, L.d_h, 4800L * 512, false);
        {
            LrPackPC pc{(uint32_t)L.lq_comb, (uint32_t)L.d_packed, lr_frame0_comb, take};
            push(c, P.lrpack, &pc, sizeof pc);
            disp(c, P.lrpack, cdiv((long)take * 4800 * 96, 256), 1, 1);
        }
        if (dec_step < 2) dump(c, ("dec" + std::to_string(dec_step) + "_lr_packed").c_str(), abuf.buffer, L.d_packed, (long)take * 4800 * 96, false);
        gemm(c, 0, L.d_packed, L.fd_wstem, L.d_feat, L.fd_bstem, 0, 0, (long)take * 4800, 48, 768);
        if (dec_step < 2) dump(c, ("dec" + std::to_string(dec_step) + "_lr_features").c_str(), abuf.buffer, L.d_feat, (long)take * 4800 * 48, false);
        if (first) {
            for (int j = 0; j < 4; j++) copyElems(c, abuf, L.d_feat, abuf, L.d_feat4 + (long)j * 4800 * 48, 4800L * 48);
        } else {
            copyElems(c, abuf, L.d_feat, abuf, L.d_feat4, 4L * 4800 * 48);
        }
        {
            GEPC pc{(uint32_t)L.d_feat4, (uint32_t)L.d_grouped, 1};
            push(c, P.gearly, &pc, sizeof pc);
            disp(c, P.gearly, cdiv(4800L * 24, 256), 1, 1);
        }
        if (dec_step < 2) dump(c, ("dec" + std::to_string(dec_step) + "_lr_grouped").c_str(), abuf.buffer, L.d_grouped, 4800L * 192, false);
        gemm(c, 0, L.d_grouped, L.fd_wearly, L.d_early, 0xFFFFFFFFu, 0, 0, 4800, 512, 192);
        gemm(c, 0, L.d_feat4, L.fd_wlate, L.d_late, 0xFFFFFFFFu, 0, 0, 4 * 4800, 512, 48);
        if (dec_step < 2) { dump(c, ("dec" + std::to_string(dec_step) + "_lr_early").c_str(), abuf.buffer, L.d_early, 4800L * 512, false); dump(c, ("dec" + std::to_string(dec_step) + "_lr_late").c_str(), abuf.buffer, L.d_late, 4L * 4800 * 512, false); }
        {
            AddPC pc{(uint32_t)L.d_h, (uint32_t)L.d_early, (uint32_t)L.d_h, 4800L * 512};
            push(c, P.add, &pc, sizeof pc);
            disp(c, P.add, cdiv(4800L * 512, 2048), 1, 1);
        }
        if (dec_step < 2 || dec_step == 4) dump(c, ("dec" + std::to_string(dec_step) + "_h0").c_str(), abuf.buffer, L.d_h, 4800L * 512, false);
        uint32_t h = (uint32_t)L.d_h, hs = (uint32_t)L.d_h2;
        for (int i = 0; i < 12; i++) {
            fd_dbg_i = i;
            fd_block(c, L.bb[i], L.bbn[i], h, hs, 4800, 1, dec_step, 2, (uint32_t)L.bb_k[i], (uint32_t)L.bb_v[i], (uint32_t)L.d_krot,
                     L.fd_ct, L.fd_st, L.fd_ch, L.fd_sh, L.fd_cw, L.fd_sw);
            if (i == 0 || i == 11) if (dec_step < 2 || dec_step == 4) dump(c, ("dec" + std::to_string(dec_step) + "_bb" + std::to_string(i) + "_out").c_str(), abuf.buffer, h, 4800L * 512, false);
        }
        gemm(c, 0, h, L.fd_wtp, L.d_tp, L.fd_btp, 0, 0, 4800, 2048, 512);
        {
            TpPC pc{(uint32_t)L.d_tp, (uint32_t)L.d_late, (uint32_t)L.d_tpout};
            push(c, P.tpperm, &pc, sizeof pc);
            disp(c, P.tpperm, cdiv(4L * 4800 * 64, 256), 1, 1);
        }
        uint32_t h2 = (uint32_t)L.d_tpout, hs2 = (uint32_t)L.d_h;
        for (int i = 0; i < 2; i++) {
            fd_dbg_i = i;
            fd_block(c, L.rf[i], L.rfn[i], h2, hs2, 4 * 4800, 4, dec_step * 4, 8, (uint32_t)L.rf_k[i], (uint32_t)L.rf_v[i], (uint32_t)L.d_krot,
                     L.fd_rt_ct, L.fd_rt_st, L.fd_rt_ch, L.fd_rt_sh, L.fd_rt_cw, L.fd_rt_sw);
            if (i == 0 || i == 1) if (dec_step < 2 || dec_step == 4) dump(c, ("dec" + std::to_string(dec_step) + "_rf" + std::to_string(i) + "_out").c_str(), abuf.buffer, h2, 4L * 4800 * 512, false);
        }
        gemm(c, 0, h2, L.fd_wsp0, L.d_sp0, L.fd_bsp0, 0, 0, 4 * 4800, 2048, 512);
        {
            HPC pc{(uint32_t)L.d_sp0, (uint32_t)L.d_sp0, 2048, 4 * 4800};
            push(c, P.silu, &pc, sizeof pc);
            disp(c, P.silu, 4 * 4800, 1, 1);
        }
        gemm(c, 0, L.d_sp0, L.fd_wsp2, L.d_sp2, L.fd_bsp2, 0, 0, 4 * 4800, 768, 2048);
        const int f0 = first ? 3 : 0;
        for (int f = 0; f < frames_out; f++) {
            PxPC pc{(uint32_t)L.d_sp2, 0, f0 + f, out_frame + f};
            push(c, P.pxsh, &pc, sizeof pc);
            disp(c, P.pxsh, cdiv(960L * 320, 256), 1, 1);
        }
        ts(c);
    }

    // ---- record everything ------------------------------------------------------------------------
    long block_off_f32[6];
    void record_all() {
        const int rgb[6] = {21, 8, 8, 8, 8, 8}, lat[6] = {6, 2, 2, 2, 2, 2};
        long acc = 0;
        for (int s = 0; s < 6; s++) { block_off_f32[s] = acc; acc += rgb[s] * 3L * 960 * 1280; }
        ts_index = 0;
        dump_cursor = 0;
        dumps.clear();
        uint32_t count = 6 * layers + 24;
        std::vector<VkCommandBuffer> all(count);
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = cpool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = count;
        VKCHK(vk.api.vkAllocateCommandBuffers(vk.device, &ai, all.data()));
        layerCbs.assign(all.begin(), all.begin() + 6 * layers);
        preCbs.assign(all.begin() + 6 * layers, all.begin() + 6 * layers + 6);
        postCbs.assign(all.begin() + 6 * layers + 6, all.begin() + 6 * layers + 12);
        decCbs.assign(all.begin() + 6 * layers + 12, all.begin() + 6 * layers + 18);
        lqCbs.assign(all.begin() + 6 * layers + 18, all.end());
        int dec_step = 0, out_frame = 0;
        for (int s = 0; s < 6; s++) {
            StepGeom g = geom(s);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VKCHK(vk.api.vkBeginCommandBuffer(lqCbs[s], &bi));
            bindSet(lqCbs[s]);
            record_lqin(lqCbs[s], s, block_off_f32[s]);
            VKCHK(vk.api.vkEndCommandBuffer(lqCbs[s]));
            VKCHK(vk.api.vkBeginCommandBuffer(preCbs[s], &bi));
            bindSet(preCbs[s]);
            record_pre(preCbs[s], s, block_off_f32[s]);
            VKCHK(vk.api.vkEndCommandBuffer(preCbs[s]));
            if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[trace] recorded pre %d\n", s);
            uint32_t hcur = (uint32_t)L.h, hother = (uint32_t)L.h2;
            for (int l = 0; l < layers; l++) {
                VKCHK(vk.api.vkBeginCommandBuffer(layerCbs[s * layers + l], &bi));
                bindSet(layerCbs[s * layers + l]);
                record_layer(layerCbs[s * layers + l], s, l, hcur, hother);  // hidden moves to hother
                std::swap(hcur, hother);
                VKCHK(vk.api.vkEndCommandBuffer(layerCbs[s * layers + l]));
                if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[trace] recorded layer %d of step %d\n", l, s);
            }
            final_h[s] = hcur;
            VKCHK(vk.api.vkBeginCommandBuffer(postCbs[s], &bi));
            bindSet(postCbs[s]);
            record_post(postCbs[s], s);
            VKCHK(vk.api.vkEndCommandBuffer(postCbs[s]));
            VKCHK(vk.api.vkBeginCommandBuffer(decCbs[s], &bi));
            bindSet(decCbs[s]);
            int lr_off = 0;
            for (int k = 0; k < lat[s]; k++) {
                int take = dec_step == 0 ? 1 : 4;
                int frames_out = dec_step == 0 ? 1 : 4;
                record_decode(decCbs[s], dec_step, lat[s], k, g.hist1 + lr_off, frames_out, out_frame);
                out_frame += frames_out;
                lr_off += take;
                dec_step++;
            }
            VKCHK(vk.api.vkEndCommandBuffer(decCbs[s]));
        }
        total_ts = ts_index;
    }
    int total_ts = 0;

    // ---- run loop with per-layer streaming ---------------------------------------------------------
    bool submit2(VkCommandBuffer c, uint32_t waitCount, VkSemaphoreSubmitInfo* waits, VkSemaphoreSubmitInfo* signal, VkFence f) {
        VkCommandBufferSubmitInfo cbinfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        cbinfo.commandBuffer = c;
        VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        si.commandBufferInfoCount = 1;
        si.pCommandBufferInfos = &cbinfo;
        si.waitSemaphoreInfoCount = waitCount;
        si.pWaitSemaphoreInfos = waits;
        si.signalSemaphoreInfoCount = signal ? 1 : 0;
        si.pSignalSemaphoreInfos = signal;
        static int nsub = 0;
        if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[trace] submit2 #%d\n", nsub++);
        bool serial = getenv("VK_SERIAL") != nullptr;   // debug: fence every submission so a GPU fault is attributed to its command buffer
        if (serial && f == VK_NULL_HANDLE) { f = dbgFence; VKCHK(vk.api.vkResetFences(vk.device, 1, &dbgFence)); }  // keep caller-provided fences
        VKCHK(vk.api.vkQueueSubmit2(vk.computeQueue, 1, &si, f));
        if (serial) { double tw = now_s(); VKCHK(vk.api.vkWaitForFences(vk.device, 1, &f, VK_TRUE, UINT64_MAX)); fprintf(stderr, "[trace]   submission finished in %.3f s\n", now_s() - tw); }
        return true;
    }
    std::vector<VkCommandBuffer> txCbs;  // [step * n_streamed + s]
    VkFence slotFence[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};  // fences of the streamed-layer computes, per ring slot
    bool slot_busy[2] = {false, false};
    void record_transfers() {
        int ns = (int)streamed.size();
        txCbs.assign(6 * std::max(ns, 1), VK_NULL_HANDLE);
        if (!ns) return;
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = tpool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = (uint32_t)txCbs.size();
        VKCHK(vk.api.vkAllocateCommandBuffers(vk.device, &ai, txCbs.data()));
        for (int s = 0; s < 6; s++)
            for (int i = 0; i < ns; i++) {
                int slot = i & 1;
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                VKCHK(vk.api.vkBeginCommandBuffer(txCbs[s * ns + i], &bi));
                bindSet(txCbs[s * ns + i]);
                VkBufferCopy cp{0, (VkDeviceSize)(L.ring + (long)slot * L.ring_slot) * 2, (VkDeviceSize)L.ring_slot * 2};
                vk.api.vkCmdCopyBuffer(txCbs[s * ns + i], hostw[i].buffer, wbuf3.buffer, 1, &cp);
                VKCHK(vk.api.vkEndCommandBuffer(txCbs[s * ns + i]));
            }
    }
    void submit2_raw(VkCommandBuffer c, uint32_t waitCount, VkSemaphoreSubmitInfo* waits, uint32_t signalCount, VkSemaphoreSubmitInfo* sigs) {
        VkCommandBufferSubmitInfo cbinfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        cbinfo.commandBuffer = c;
        VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        si.commandBufferInfoCount = 1; si.pCommandBufferInfos = &cbinfo;
        si.waitSemaphoreInfoCount = waitCount; si.pWaitSemaphoreInfos = waits;
        si.signalSemaphoreInfoCount = signalCount; si.pSignalSemaphoreInfos = sigs;
        VKCHK(vk.api.vkQueueSubmit2(vk.computeQueue, 1, &si, VK_NULL_HANDLE));
    }
    void submit_transfer_bin(int cb_index, int slot) {
        VkCommandBufferSubmitInfo cbinfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        cbinfo.commandBuffer = txCbs[cb_index];
        VkSemaphoreSubmitInfo waits{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        waits.semaphore = semFree[slot]; waits.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        VkSemaphoreSubmitInfo sig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        sig.semaphore = semDone[slot]; sig.stageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        si.commandBufferInfoCount = 1; si.pCommandBufferInfos = &cbinfo;
        if (!slot_first[slot]) { si.waitSemaphoreInfoCount = 1; si.pWaitSemaphoreInfos = &waits; }
        slot_first[slot] = false;
        si.signalSemaphoreInfoCount = 1; si.pSignalSemaphoreInfos = &sig;
        VKCHK(vk.api.vkQueueSubmit2(vk.transferQueue, 1, &si, VK_NULL_HANDLE));
    }
    void submit_transfer(int cb_index, uint64_t waitVal, uint64_t signalVal) {
        VkCommandBufferSubmitInfo cbinfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        cbinfo.commandBuffer = txCbs[cb_index];
        VkSemaphoreSubmitInfo waits{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        waits.semaphore = semC; waits.value = waitVal; waits.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        VkSemaphoreSubmitInfo sig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        sig.semaphore = semX; sig.value = signalVal; sig.stageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        si.commandBufferInfoCount = 1; si.pCommandBufferInfos = &cbinfo;
        si.waitSemaphoreInfoCount = 1; si.pWaitSemaphoreInfos = &waits;
        si.signalSemaphoreInfoCount = 1; si.pSignalSemaphoreInfos = &sig;
        // Cross-queue timeline-semaphore hand-off (semC wait / semX signal) did not order the weight copy before
        // the dependent compute on the RX 9060 XT test system (driver 32.0.32029.2010): streamed layers computed
        // with partially copied weights. The copy is therefore fenced and the host waits for it before submitting
        // the compute command buffer; the copy still overlaps the previous layer's compute on the GPU because it
        // is submitted right after that layer and only waits on the slot's previous reader.
        VKCHK(vk.api.vkResetFences(vk.device, 1, &txFence));
        VKCHK(vk.api.vkQueueSubmit2(vk.transferQueue, 1, &si, txFence));
        VKCHK(vk.api.vkWaitForFences(vk.device, 1, &txFence, VK_TRUE, UINT64_MAX));
    }
    std::vector<uint64_t> run(int&n_out) {
        ts_index = 0;
        // reset query pool
        {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VKCHK(vk.api.vkBeginCommandBuffer(cb, &bi));
            bindSet(cb);
            vk.api.vkCmdResetQueryPool(cb, qpool, 0, 1024);
            // streaming state that is only partially overwritten by a run: the recycled latents (step 0 reads
            // 6 frames, unpatchify writes only the last 2) must start from zero on every run (CUDA: cudaMemsetAsync)
            vk.api.vkCmdFillBuffer(cb, abuf.buffer, (VkDeviceSize)L.recycle * 2, (VkDeviceSize)(48L * 6 * 4800) * 2, 0);
            VKCHK(vk.api.vkEndCommandBuffer(cb));
            submit_now(cb, vk.computeQueue);
        }
        if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[trace] query pool reset submitted\n");
        compute_val = 0;
        xfer_val = 0;
        uint64_t slot_last[2] = {0, 0};
        for (int s = 0; s < 6; s++) {
            VkSemaphoreSubmitInfo sig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
            sig.semaphore = semC; sig.value = ++compute_val; sig.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[trace] >> lqin %d\n", s);
            submit2(lqCbs[s], 0, nullptr, &sig, VK_NULL_HANDLE);
            if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[trace] >> pre %d\n", s);
            submit2(preCbs[s], 0, nullptr, &sig, VK_NULL_HANDLE);
            for (int l = 0; l < layers; l++) {
                bool is_streamed = l >= (int)resident.size();
                if (is_streamed) {
                    int si = l - (int)resident.size(), slot = si & 1;
                    if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[trace] >> layer %d,%d (streamed)\n", s, l);
                    // Slot reuse is ordered host-side: the previous streamed compute that read this slot must have
                    // finished before its weights are overwritten (cross-queue timeline waits proved unreliable on
                    // the RX 9060 XT test system). The copy itself still overlaps the previous layer's compute.
                    sig.value = ++compute_val;
                    if (sync_mode == 0) {
                        if (slot_busy[slot]) { VKCHK(vk.api.vkWaitForFences(vk.device, 1, &slotFence[slot], VK_TRUE, UINT64_MAX)); slot_busy[slot] = false; }
                        submit_transfer(s * (int)streamed.size() + si, slot_last[slot], ++xfer_val);  // returns after the copy fence
                        VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
                        wait.semaphore = semX; wait.value = xfer_val; wait.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                        if (!slotFence[slot]) { VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VKCHK(vk.api.vkCreateFence(vk.device, &fi, nullptr, &slotFence[slot])); }
                        VKCHK(vk.api.vkResetFences(vk.device, 1, &slotFence[slot]));
                        submit2(layerCbs[s * layers + l], 1, &wait, &sig, slotFence[slot]);
                        slot_busy[slot] = true;
                        slot_last[slot] = compute_val;
                    } else {
                        // binary semaphores per slot: transfer waits "free" (previous reader done) and signals "done";
                        // the compute waits "done" and signals "free" when it completes. No host blocking.
                        submit_transfer_bin(s * (int)streamed.size() + si, slot);
                        VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
                        wait.semaphore = semDone[slot]; wait.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                        VkSemaphoreSubmitInfo freeSig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
                        freeSig.semaphore = semFree[slot]; freeSig.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                        VkSemaphoreSubmitInfo sigs[2] = {sig, freeSig};
                        submit2_raw(layerCbs[s * layers + l], 1, &wait, 2, sigs);
                    }
                } else {
                    sig.value = ++compute_val;
                    if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[trace] >> layer %d,%d\n", s, l);
                    submit2(layerCbs[s * layers + l], 0, nullptr, &sig, VK_NULL_HANDLE);
                }
            }
            sig.value = ++compute_val;
            if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[trace] >> post %d\n", s);
            submit2(postCbs[s], 0, nullptr, &sig, VK_NULL_HANDLE);
            sig.value = ++compute_val;
            if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[trace] >> dec %d\n", s);
            submit2(decCbs[s], 0, nullptr, &sig, s == 5 ? fence : VK_NULL_HANDLE);
        }
        VKCHK(vk.api.vkWaitForFences(vk.device, 1, &fence, VK_TRUE, UINT64_MAX));
        VKCHK(vk.api.vkResetFences(vk.device, 1, &fence));
        std::vector<uint64_t> q(total_ts);
        VKCHK(vk.api.vkGetQueryPoolResults(vk.device, qpool, 0, total_ts, q.size() * 8, q.data(), 8, VK_QUERY_RESULT_64_BIT));
        return q;
    }
};

// ---------------------------------------------------------------------------
// probe / bandwidth / gemm self-test
// ---------------------------------------------------------------------------
static void mapprobe(VkContext& vk, const std::string& shader_dir) {
    uint32_t hostFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (vk.findMemory(hostFlags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != UINT32_MAX) hostFlags |= VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    VkContext::Buffer ab = vk.createBuffer(512 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags, false);
    VkContext::Buffer bb = vk.createBuffer(256 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags, false);
    VkContext::Buffer o = vk.createBuffer(8 * 256 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags, false);
    uint16_t* abh = (uint16_t*)ab.mapped;
    uint16_t one = (uint16_t)f32_to_f16(1.0f);
    for (int r = 0; r < 16; r++) for (int c = 0; c < 16; c++) abh[r * 16 + c] = (uint16_t)f32_to_f16((float)(r * 16 + c));
    for (int k = 0; k < 16; k++) for (int n = 0; n < 16; n++) { uint16_t v = (k == n) ? one : 0; abh[256 + k * 16 + n] = v; ((uint16_t*)bb.mapped)[k * 16 + n] = v; }
    VkDescriptorSet set = vk.makeSet({ab.buffer, bb.buffer, o.buffer, ab.buffer, ab.buffer, ab.buffer, ab.buffer, VK_NULL_HANDLE, ab.buffer, ab.buffer});
    float* r = (float*)o.mapped;
    Pipeline* mp = new Pipeline(vk, vk.setLayout, shader_dir + "/chaintest.spv", 0);
    vk.oneShot(mp, set, nullptr, 0, 1, 1, 1);
    const char* names[7] = {"LDS zero init + functional MulAdd", "constructor init + functional", "LDS zero init + void MulAdd",
                            "2x chained functional (expect 2x)", "component *= 0.5 (expect 0.5x)", "A from accumulator comps (chaining)", "B loaded ColumnMajor"};
    double expect[7] = {1, 1, 1, 2, 0.5, 1, 1};
    for (int k = 0; k < 7; k++) {
        int bad = 0; double maxe = 0;
        for (int i = 0; i < 256; i++) { double e = fabs(r[k * 256 + i] - expect[k] * i); maxe = std::max(maxe, e); if (e > 0.01) bad++; }
        printf("[probe] mode %d %-34s mismatches=%3d max|d| %g  (C[0..3] of lane 0: %g %g %g %g)\n", k, names[k], bad, maxe, r[k * 256], r[k * 256 + 1], r[k * 256 + 2], r[k * 256 + 3]);
    }
    // decode accumulator layout from mode 0: value = row*16 + col
    bool seen[16][16] = {}; int badmap = 0;
    for (int l = 0; l < 64; l++) for (int c = 0; c < 4; c++) {
        int v = (int)lround(r[l * 4 + c]); int row = v / 16, col = v % 16;
        if (v < 0 || v > 255 || seen[row][col]) badmap++;
        else seen[row][col] = true;
    }
    printf("[probe] accumulator layout decode: %s\n", badmap ? "INCONSISTENT" : "bijective");
    for (int l = 0; l < 64; l += 7) printf("[probe]   lane %2d: (row,col) = (%2d,%2d) (%2d,%2d) (%2d,%2d) (%2d,%2d)\n", l,
        (int)lround(r[l * 4]) / 16, (int)lround(r[l * 4]) % 16, (int)lround(r[l * 4 + 1]) / 16, (int)lround(r[l * 4 + 1]) % 16,
        (int)lround(r[l * 4 + 2]) / 16, (int)lround(r[l * 4 + 2]) % 16, (int)lround(r[l * 4 + 3]) / 16, (int)lround(r[l * 4 + 3]) % 16);
}

static void avc_coopmat_test(VkContext& vk, const std::string& shader_dir) {
    uint32_t hostFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (vk.findMemory(hostFlags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != UINT32_MAX) hostFlags |= VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    VkContext::Buffer bufs[3];
    bufs[0] = vk.createBuffer(256 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags, false);
    bufs[1] = vk.createBuffer(256 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags, false);
    bufs[2] = vk.createBuffer(256 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags, false);
    uint16_t* A = (uint16_t*)bufs[0].mapped; uint16_t* B = (uint16_t*)bufs[1].mapped;
    for (int i = 0; i < 256; i++) { A[i] = (uint16_t)f32_to_f16(((i * 7) % 13) * 0.25f - 1.5f); B[i] = (uint16_t)f32_to_f16(((i * 5) % 11) * 0.5f - 2.5f); }
    VkDescriptorSet set = vk.makeSet({bufs[0].buffer, bufs[1].buffer, bufs[2].buffer, bufs[2].buffer, bufs[2].buffer, bufs[2].buffer, bufs[2].buffer, VK_NULL_HANDLE, bufs[0].buffer, bufs[0].buffer});
    Pipeline* mp = new Pipeline(vk, vk.setLayout, shader_dir + "/avc_coopmat_test.spv", 0);
    vk.oneShot(mp, set, nullptr, 0, 1, 1, 1);
    float* C = (float*)bufs[2].mapped;
    double maxe = 0;
    for (int m = 0; m < 16; m++) for (int n = 0; n < 16; n++) {
        float acc = 0;
        for (int k = 0; k < 16; k++) acc += f16_to_f32(A[m * 16 + k]) * f16_to_f32(B[k * 16 + n]);
        maxe = std::max(maxe, (double)fabs(acc - C[m * 16 + n]));
    }
    printf("[avctest] 16x16x16 f16 MMA (LDS) max abs err = %g\n", maxe);
}

// Attention kernel self-test on synthetic data (24 heads, token stride 3072 as in the executor):
// local self-attention (window 22x40, 6 key planes) and cross-attention (256 queries, 512 keys),
// compared with a CPU reference following the same numerics (f16 inputs, f32 accumulation, exp2
// online softmax, P rounded to f16). Reference evaluated on every 4th query token.
static float attn_rng(uint32_t& st) {  // xorshift -> uniform in [-1, 1] (step 1e-3)
    st ^= st << 13; st ^= st >> 17; st ^= st << 5; return (int)(st % 2001) / 1000.f - 1.f; }
static void attn_test(VkContext& vk, const std::string& shader_dir) {
    uint32_t hostFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (vk.findMemory(hostFlags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != UINT32_MAX) hostFlags |= VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const int HQ = 24;
    const long T = 1200, NP = 6, TX = 256, KX = 512;
    const long q_elems = T * HQ * 128, k_elems = NP * T * HQ * 128, qx = TX * HQ * 128, kx = KX * HQ * 128;
    const long total = 2 * q_elems + 2 * k_elems + 2 * qx + 2 * kx;
    VkContext::Buffer buf = vk.createBuffer(total * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags, false);
    uint16_t* m = (uint16_t*)buf.mapped;
    uint32_t st = 12345u;
    for (long i = 0; i < total; i++) m[i] = (uint16_t)f32_to_f16(attn_rng(st) * 0.75f);
    const long qo = 0, oo = qo + q_elems, ko = 2 * q_elems, vo = ko + k_elems, qxo = vo + k_elems, oxo = qxo + qx, kxo = oxo + qx, vxo = kxo + kx;
    fprintf(stderr, "[attntest] creating pipeline\n");
    Pipeline* pl = new Pipeline(vk, vk.setLayout, shader_dir + "/attn_d128.spv", sizeof(Att128PC));
    fprintf(stderr, "[attntest] pipeline created; pipeline=%p\n", (void*)pl->pipeline);
    const float scale_log2e = 1.4426950408889634f / sqrtf(128.f);
    if (getenv("ATTN_BENCH")) {  // kernel-only timing: 6 planes x 1200 queries x 24 heads (= one DiT layer at T=7200)
        Att128PC ap{};
        ap.q = (uint32_t)qo; ap.o = (uint32_t)oo; ap.T = (int32_t)T; ap.QH = 30; ap.QW = 40; ap.KH = 30; ap.KW = 40; ap.WH = 22; ap.WW = 40;
        ap.scale_log2e = scale_log2e; ap.nplanes = NP;
        for (int p = 0; p < NP; p++) { ap.kplane[p] = (uint32_t)(ko + (long)p * T * HQ * 128); ap.vplane[p] = (uint32_t)(vo + (long)p * T * HQ * 128); }
        // device-local copy of the test buffers (host-visible buffers would make the timing PCIe-bound)
        VkContext::Buffer dbuf = vk.createBuffer(total * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
        vk.copyOnce(buf.buffer, dbuf.buffer, 0, 0, total * 2);
        VkDescriptorSet setb = vk.makeSet({dbuf.buffer, dbuf.buffer, dbuf.buffer, dbuf.buffer, dbuf.buffer, dbuf.buffer, dbuf.buffer, VK_NULL_HANDLE, dbuf.buffer, dbuf.buffer});
        int iters = atoi(getenv("ATTN_BENCH"));
        double best = 1e9, tsum = 0;
        for (int i = 0; i < iters; i++) { double t0 = now_s(); vk.oneShot(pl, setb, &ap, sizeof ap, cdiv(ap.T, 128), 1, HQ); double dt = (now_s() - t0) * 1000; best = std::min(best, dt); tsum += dt; }
        printf("[attnbench] T=%d planes=%d heads=%d: %.3f ms (mean over %d), best %.3f ms\n", (int)T, NP, HQ, tsum / iters, iters, best);
        return;
    }
    std::vector<float> ref(128);
    auto run = [&](Att128PC ap, long qbase, long obase, const char* name) {
        VkDescriptorSet set = vk.makeSet({buf.buffer, buf.buffer, buf.buffer, buf.buffer, buf.buffer, buf.buffer, buf.buffer, VK_NULL_HANDLE, buf.buffer, buf.buffer});
        double t0 = now_s();
        vk.oneShot(pl, set, &ap, sizeof ap, cdiv(ap.T, 128), 1, HQ);
        double ms = (now_s() - t0) * 1000.0;
        double maxe = 0, sume = 0; long cnt = 0, bad = 0, nan_out = 0;
        for (int h = 0; h < HQ; h++) for (int t = 0; t < ap.T; t += 4) {
            int local = t % (ap.QH * ap.QW), qy = local / ap.QW, qx = local % ap.QW;
            int top = std::min(std::max(qy - ap.WH / 2, 0), std::max(ap.QH - ap.WH, 0));
            int left = std::min(std::max(qx - ap.WW / 2, 0), std::max(ap.QW - ap.WW, 0));
            float mstat = -1e30f, sm = 0.f;
            for (int d = 0; d < 128; d++) ref[d] = 0.f;
            for (int p = 0; p < ap.nplanes; p++) {
                long kb = ((ap.nplanes == 1) ? kxo : ko) + (ap.nplanes == 1 ? 0 : (long)p * T * HQ * 128);
                long vb = ((ap.nplanes == 1) ? vxo : vo) + (ap.nplanes == 1 ? 0 : (long)p * T * HQ * 128);
                for (int ky = top; ky < std::min(top + ap.WH, ap.KH); ky++) for (int kx2 = left; kx2 < std::min(left + ap.WW, ap.KW); kx2++) {
                    long ki = (long)ky * ap.KW + kx2;
                    float dot = 0.f;
                    const uint16_t* qp = m + qbase + (t * HQ + h) * 128; const uint16_t* kp = m + kb + (ki * HQ + h) * 128;
                    for (int d = 0; d < 128; d++) dot += f16_to_f32(qp[d]) * f16_to_f32(kp[d]);
                    float v = dot * scale_log2e;
                    float mn = std::max(mstat, v), safe = mn == -1e30f ? 0.f : mn;
                    float pv = exp2f(v - safe), alpha = exp2f(mstat - safe);
                    const uint16_t* vp = m + vb + (ki * HQ + h) * 128;
                    for (int d = 0; d < 128; d++) ref[d] = ref[d] * alpha + pv * f16_to_f32(vp[d]);
                    sm = sm * alpha + pv; mstat = mn;
                }
            }
            const uint16_t* op = m + obase + (t * HQ + h) * 128;
            for (int d = 0; d < 128; d++) {
                float r = f16_to_f32((uint16_t)f32_to_f16(ref[d] / std::max(sm, 1e-20f)));
                float g = f16_to_f32(op[d]);
                if (isnan(g) || isinf(g)) { nan_out++; continue; }
                double e = fabs(r - g); maxe = std::max(maxe, e); sume += e; cnt++;
                if (e > 0.02) bad++;
                if (t == 0 && h == 0 && d < 4 && e > 0.02 && bad <= 4) printf("[attntest]   t0 h0 d%d: ref %.5f got %.5f (raw %04x)\n", d, r, g, op[d]);
            }
        }
        printf("[attntest] %-18s max|d| %.5f mean|d| %.6f bad(>0.02) %ld / %ld nan/inf %ld  (%.1f ms)\n", name, maxe, sume / std::max(cnt, 1L), bad, cnt, nan_out, ms);
    };
    {
        Att128PC ap{};
        ap.q = (uint32_t)qo; ap.o = (uint32_t)oo; ap.T = (int32_t)T; ap.QH = 30; ap.QW = 40; ap.KH = 30; ap.KW = 40; ap.WH = 22; ap.WW = 40;
        ap.scale_log2e = scale_log2e; ap.nplanes = (int32_t)NP;
        for (int p = 0; p < NP; p++) { ap.kplane[p] = (uint32_t)(ko + (long)p * T * HQ * 128); ap.vplane[p] = (uint32_t)(vo + (long)p * T * HQ * 128); }
        run(ap, qo, oo, "self 22x40 x6p");
    }
    {
        Att128PC cx{};
        cx.q = (uint32_t)qxo; cx.o = (uint32_t)oxo; cx.T = (int32_t)TX; cx.QH = (int32_t)TX; cx.QW = 1; cx.KH = 1; cx.KW = (int32_t)KX; cx.WH = (int32_t)TX; cx.WW = (int32_t)KX;
        cx.scale_log2e = scale_log2e; cx.nplanes = 1; cx.kplane[0] = (uint32_t)kxo; cx.vplane[0] = (uint32_t)vxo;
        run(cx, qxo, oxo, "cross 256q x512k");
    }
}


// FlashDecoder attention kernel self-test (D=64, GQA 8/2, 24x24 unshifted window): synthetic Q/K/V,
// compared with a CPU reference on every 4th query token of every head.
static void attn64_test(VkContext& vk, const std::string& shader_dir, int qf, int nplanes, int max_planes, int first_frame) {
    uint32_t hostFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (vk.findMemory(hostFlags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != UINT32_MAX) hostFlags |= VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const int QH = 60, QW = 80, WH = 24, WW = 24;
    const long qt = (long)qf * 4800, kt = (long)nplanes * 4800;
    const long q_elems = qt * 512, k_elems = kt * 128;
    const long total = 2 * q_elems + 2 * k_elems;
    VkContext::Buffer buf = vk.createBuffer(total * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags, false);
    uint16_t* m = (uint16_t*)buf.mapped;
    uint32_t st = 777u;
    for (long i = 0; i < total; i++) m[i] = (uint16_t)f32_to_f16(attn_rng(st) * 0.75f);
    const long qo = 0, oo = q_elems, ko = 2 * q_elems, vo = ko + k_elems;
    Pipeline* pl = new Pipeline(vk, vk.setLayout, shader_dir + "/attn_d64.spv", sizeof(Att64PC));
    Att64PC ap{};
    ap.q = (uint32_t)qo; ap.o = (uint32_t)oo; ap.QH = QH; ap.QW = QW; ap.KH = QH; ap.KW = QW; ap.WH = WH; ap.WW = WW;
    ap.frames = qf; ap.scale_log2e = 1.4426950408889634f / sqrtf(64.f); ap.nplanes = nplanes;
    for (int p = 0; p < nplanes; p++) { ap.kplane[p] = (uint32_t)(ko + (long)p * 4800 * 128); ap.vplane[p] = (uint32_t)(vo + (long)p * 4800 * 128); }
    (void)max_planes; (void)first_frame;
    VkDescriptorSet set = vk.makeSet({buf.buffer, buf.buffer, buf.buffer, buf.buffer, buf.buffer, buf.buffer, buf.buffer, VK_NULL_HANDLE, buf.buffer, buf.buffer});
    double t0 = now_s();
    vk.oneShot(pl, set, &ap, sizeof ap, cdiv(QW, 16), cdiv(QH, 4), qf * 8);
    double ms = (now_s() - t0) * 1000.0;
    double maxe = 0, sume = 0; long cnt = 0, bad = 0, nonfinite = 0;
    std::vector<float> ref(64);
    for (int f = 0; f < qf; f++) for (int h = 0; h < 8; h++) for (int tq = 0; tq < 4800; tq += 4) {
        int qy = tq / QW, qx = tq % QW;
        int kvh = h / 4;
        int top = qy - WH / 2, left = qx - WW / 2;
        float mstat = -1e30f, sm = 0.f;
        for (int d = 0; d < 64; d++) ref[d] = 0.f;
        for (int p = 0; p < nplanes; p++) {
            for (int ky = std::max(top, 0); ky < std::min(top + WH, QH); ky++) for (int kx = std::max(left, 0); kx < std::min(left + WW, QW); kx++) {
                long ki = (long)p * 4800 + ky * QW + kx;
                float dot = 0.f;
                const uint16_t* qp = m + qo + ((long)f * 4800 + tq) * 512 + h * 64; const uint16_t* kp = m + ko + ki * 128 + kvh * 64;
                for (int d = 0; d < 64; d++) dot += f16_to_f32(qp[d]) * f16_to_f32(kp[d]);
                float v = dot * ap.scale_log2e;
                float mn = std::max(mstat, v), safe = mn == -1e30f ? 0.f : mn;
                float pv = exp2f(v - safe), alpha = exp2f(mstat - safe);
                const uint16_t* vp = m + vo + ki * 128 + kvh * 64;
                for (int d = 0; d < 64; d++) ref[d] = ref[d] * alpha + pv * f16_to_f32(vp[d]);
                sm = sm * alpha + pv; mstat = mn;
            }
        }
        const uint16_t* op = m + oo + ((long)f * 4800 + tq) * 512 + h * 64;
        for (int d = 0; d < 64; d++) {
            float r = f16_to_f32((uint16_t)f32_to_f16(ref[d] / std::max(sm, 1e-20f)));
            float g = f16_to_f32(op[d]);
            if (isnan(g) || isinf(g)) { nonfinite++; continue; }
            double e = fabs(r - g); maxe = std::max(maxe, e); sume += e; cnt++;
            if (e > 0.02) { bad++; if (bad <= 6) printf("[attntest64]   f%d h%d qy=%d qx=%d d%d: ref %.5f got %.5f\n", f, h, qy, qx, d, r, g); }
        }
    }
    {
        static long histx[80], histy[60], histd[64], histc[4];
        memset(histx, 0, sizeof histx); memset(histy, 0, sizeof histy); memset(histd, 0, sizeof histd); memset(histc, 0, sizeof histc);
        for (int f = 0; f < qf; f++) for (int h = 0; h < 8; h++) for (int tq = 0; tq < 4800; tq++) {
            int qy = tq / QW, qx = tq % QW, kvh = h / 4, top = qy - WH / 2, left = qx - WW / 2;
            float mstat = -1e30f, sm = 0.f;
            for (int d = 0; d < 64; d++) ref[d] = 0.f;
            for (int p = 0; p < nplanes; p++) for (int ky = std::max(top, 0); ky < std::min(top + WH, QH); ky++) for (int kx = std::max(left, 0); kx < std::min(left + WW, QW); kx++) {
                long ki = (long)p * 4800 + ky * QW + kx; float dot = 0.f;
                const uint16_t* qp = m + qo + ((long)f * 4800 + tq) * 512 + h * 64; const uint16_t* kp = m + ko + ki * 128 + kvh * 64;
                for (int d = 0; d < 64; d++) dot += f16_to_f32(qp[d]) * f16_to_f32(kp[d]);
                float v = dot * ap.scale_log2e, mn = std::max(mstat, v), safe = mn == -1e30f ? 0.f : mn, pv = exp2f(v - safe), alpha = exp2f(mstat - safe);
                const uint16_t* vp = m + vo + ki * 128 + kvh * 64;
                for (int d = 0; d < 64; d++) ref[d] = ref[d] * alpha + pv * f16_to_f32(vp[d]);
                sm = sm * alpha + pv; mstat = mn;
            }
            const uint16_t* op = m + oo + ((long)f * 4800 + tq) * 512 + h * 64;
            for (int d = 0; d < 64; d++) {
                float r = f16_to_f32((uint16_t)f32_to_f16(ref[d] / std::max(sm, 1e-20f))), g = f16_to_f32(op[d]);
                if (fabs(r - g) > 0.02) { histx[qx]++; histy[qy]++; histd[d]++; histc[qx % 4]++; }
            }
        }
        printf("[attntest64] bad per qx (0..79):"); for (int i = 0; i < 80; i++) printf(" %ld", histx[i]); printf("\n");
        printf("[attntest64] bad per qx%%4: %ld %ld %ld %ld | per qy%%4:", histc[0], histc[1], histc[2], histc[3]);
        long yc[4] = {0, 0, 0, 0}; for (int i = 0; i < 60; i++) yc[i % 4] += histy[i]; printf(" %ld %ld %ld %ld\n", yc[0], yc[1], yc[2], yc[3]);
    }
    printf("[attntest64] qf=%d planes=%d  max|d| %.5f mean|d| %.6f bad(>0.02) %ld / %ld nonfinite %ld  (%.1f ms)\n", qf, nplanes, maxe, sume / std::max(cnt, 1L), bad, cnt, nonfinite, ms);
}

static VkContext::Buffer vk_create_quiet(VkContext& vk, size_t size) {
    VkContext::Buffer b; b.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = size; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (vk.api.vkCreateBuffer(vk.device, &bi, nullptr, &b.buffer) != VK_SUCCESS) return VkContext::Buffer{};
    VkMemoryRequirements req; vk.api.vkGetBufferMemoryRequirements(vk.device, b.buffer, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize = req.size;
    ai.memoryTypeIndex = vk.findMemory(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (vk.api.vkAllocateMemory(vk.device, &ai, nullptr, &b.memory) != VK_SUCCESS) { vk.api.vkDestroyBuffer(vk.device, b.buffer, nullptr); return VkContext::Buffer{}; }
    VKCHK(vk.api.vkBindBufferMemory(vk.device, b.buffer, b.memory, 0));
    return b;
}

// rmsnorm_silu self-test: 4 rows x 2048, first half of each row = 1.0, second half = 0.25, weight = 1
// -> expected rstd = 1/sqrt((0.5*1 + 0.5*0.0625) + eps) = 1.3693 (full row) vs 1.0 (first half only)
static void rmsilu_test(VkContext& vk, const std::string& shader_dir) {
    uint32_t hostFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (vk.findMemory(hostFlags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != UINT32_MAX) hostFlags |= VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    auto act = vk.createBuffer(4 * 2048 * 2 + 65536, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags, false);
    auto cst = vk.createBuffer(65536, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags, false);
    auto wbuf = vk.createBuffer(65536, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags, false);
    uint16_t* a = (uint16_t*)act.mapped; float* cf = (float*)cst.mapped;
    for (int r = 0; r < 4; r++) for (int c = 0; c < 2048; c++) a[r * 2048 + c] = f32_to_f16(c < 1024 ? 1.0f : 0.25f);
    for (int c = 0; c < 2048; c++) cf[256 + c] = 1.0f;
    struct PC { uint32_t x, woff; int32_t D; float eps; } pc{0, 256, 2048, 1e-6f};
    auto set = vk.makeSet({wbuf.buffer, cst.buffer, act.buffer, act.buffer, act.buffer, act.buffer, act.buffer, VK_NULL_HANDLE, wbuf.buffer, wbuf.buffer});
    Pipeline* pl = new Pipeline(vk, vk.setLayout, shader_dir + "/rmsnorm_silu.spv", sizeof pc);
    vk.oneShot(pl, set, &pc, sizeof pc, 4, 1, 1);
    for (int r = 0; r < 4; r++) {
        float v0 = f16_to_f32(a[r * 2048]), v1 = f16_to_f32(a[r * 2048 + 1024]);
        // invert silu numerically (bisection) to recover the normalised value
        auto inv = [](float t) { float lo = -20, hi = 20; for (int i = 0; i < 60; i++) { float m = (lo + hi) / 2, s = m / (1.f + expf(-m)); if (s < t) lo = m; else hi = m; } return (lo + hi) / 2; };
        printf("[rmsilutest] row %d: y(first half)=%.5f -> rstd %.4f ; y(second half)=%.5f -> rstd %.4f   (expected full-row 1.3693, first-half-only 1.0000)\n", r, v0, inv(v0), v1, inv(v1) / 0.25f);
    }
}

static void bandwidth(VkContext& vk, size_t bytes) {
    uint32_t hostFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    bool cached = vk.findMemory(hostFlags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != UINT32_MAX;
    if (cached) hostFlags |= VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    VkContext::Buffer hb = vk.createBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostFlags, false);
    VkContext::Buffer db = vk.createBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
    memset(hb.mapped, 1, bytes);
    double t0 = now_s();
    for (int i = 0; i < 4; i++) memcpy((char*)hb.mapped + 0, (char*)hb.mapped + bytes / 2, bytes / 2);
    double cpu_rate = (bytes / 2 * 4) / (now_s() - t0) / 1e9;
    printf("[bw] host memory type cached=%d, CPU memcpy rate %.1f GB/s\n", (int)cached, cpu_rate);
    for (int q = 0; q < 2; q++) {
        if (q == 1 && vk.transferQueue == vk.computeQueue) break;
        VkQueue queue = q == 0 ? vk.computeQueue : vk.transferQueue;
        VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        ci.queueFamilyIndex = q == 0 ? vk.computeFamily : vk.transferFamily;
        VkCommandPool pool;
        VKCHK(vk.api.vkCreateCommandPool(vk.device, &ci, nullptr, &pool));
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VkCommandBuffer cb;
        VKCHK(vk.api.vkAllocateCommandBuffers(vk.device, &ai, &cb));
        VkFence fence;
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VKCHK(vk.api.vkCreateFence(vk.device, &fi, nullptr, &fence));
        std::vector<double> rates;
        for (int it = 0; it < 6; it++) {
            VKCHK(vk.api.vkResetCommandBuffer(cb, 0));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VKCHK(vk.api.vkBeginCommandBuffer(cb, &bi));
            for (int k = 0; k < 4; k++) {
                VkBufferCopy cp{0, (VkDeviceSize)(k % 2) * (bytes / 2), bytes / 2};
                vk.api.vkCmdCopyBuffer(cb, hb.buffer, db.buffer, 1, &cp);
            }
            VKCHK(vk.api.vkEndCommandBuffer(cb));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1; si.pCommandBuffers = &cb;
            double t = now_s();
            VKCHK(vk.api.vkQueueSubmit(queue, 1, &si, fence));
            VKCHK(vk.api.vkWaitForFences(vk.device, 1, &fence, VK_TRUE, UINT64_MAX));
            VKCHK(vk.api.vkResetFences(vk.device, 1, &fence));
            rates.push_back((bytes / 2 * 4) / (now_s() - t) / 1e9);
        }
        printf("[bw] %s queue H2D pinned->device: %.2f GB/s (min %.2f, max %.2f)\n", q == 0 ? "compute" : "transfer",
               rates[3], *std::min_element(rates.begin() + 2, rates.end()), *std::max_element(rates.begin(), rates.end()));
    }
}

struct GemmTest {
    VkContext& vk;
    VkContext::Buffer w, c, act, w_d, act_d;  // *_d: device-local mirrors (GEMM_DEVICE_LOCAL=1)
    bool devloc = false;
    VkDescriptorSet set;
    Pipeline* pipe[4];
    bool v4 = false;
    GemmTest(VkContext& v, const std::string& sd) : vk(v) {
        uint32_t hostFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if (vk.findMemory(hostFlags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != UINT32_MAX) hostFlags |= VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        w = vk.createBuffer(std::max<size_t>((size_t)14336 * 3072, (size_t)2048 * 27648) * 2 + 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags, false);
        c = vk.createBuffer(65536, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags, false);
        act = vk.createBuffer((size_t)(7200 * 14336 + 7200 * 3072 + 7200 * 9216) * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags, false);
        if (getenv("GEMM_DEVICE_LOCAL")) {
            devloc = true;
            w_d = vk.createBuffer(w.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
            act_d = vk.createBuffer(act.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
            vk.copyOnce(w.buffer, w_d.buffer, 0, 0, w.size); vk.copyOnce(act.buffer, act_d.buffer, 0, 0, act.size);
        }
        set = devloc ? vk.makeSet({w_d.buffer, c.buffer, act_d.buffer, act_d.buffer, act_d.buffer, act_d.buffer, act_d.buffer, VK_NULL_HANDLE, w_d.buffer, act_d.buffer})
                     : vk.makeSet({w.buffer, c.buffer, act.buffer, act.buffer, act.buffer, act.buffer, act.buffer, VK_NULL_HANDLE, w.buffer, act.buffer});
        const char* sh = getenv("GEMM_SHADER"); std::string shader = sh ? sh : "gemm";
        v4 = false;  // gemm.comp takes f16 element offsets (shifts internally)
        for (int i = 0; i < 4; i++) {
            std::vector<VkSpecializationMapEntry> e{{(uint32_t)0, 0, 4}, {1, 4, 4}};
            std::vector<uint32_t> d{(uint32_t)i, getenv("GEMM_BCOL") ? (uint32_t)atoi(getenv("GEMM_BCOL")) : 1u};
            pipe[i] = new Pipeline(vk, vk.setLayout, sd + "/" + shader + ".spv", sizeof(GemmPC), e, d);
        }
    }
    static float frand(unsigned& s) { s = s * 1664525u + 1013904223u; return ((s >> 8) & 0xFFFF) / 65535.0f * 2.f - 1.f; }
    void run(long M, long N, long K, int iters, bool verify) {
        uint16_t* A = (uint16_t*)act.mapped;
        uint16_t* B = (uint16_t*)w.mapped;
        uint16_t* C = A + M * K;
        unsigned s = 1234u;
        for (long i = 0; i < M * K; i++) A[i] = (uint16_t)f32_to_f16(frand(s));
        for (long i = 0; i < N * K; i++) B[i] = (uint16_t)f32_to_f16(frand(s));
        if (devloc) { vk.copyOnce(act.buffer, act_d.buffer, 0, 0, act.size); vk.copyOnce(w.buffer, w_d.buffer, 0, 0, w.size); }  // inputs -> device buffers
        GemmPC pc{0, 0, (uint32_t)(M * K), 0xFFFFFFFFu, 0, 0, (int32_t)M, (int32_t)N, (int32_t)K, (int32_t)N};
        vk.oneShot(pipe[0], set, &pc, sizeof pc, cdiv(N, 128), cdiv(M, 128), 1);
        if (devloc && verify) vk.copyOnce(act_d.buffer, act.buffer, (VkDeviceSize)M * K * 2, (VkDeviceSize)M * K * 2, (VkDeviceSize)M * N * 2);  // read the output back
        if (verify) {
            double maxe = 0, sume = 0;
            long cnt = 0;
            for (long m = 0; m < M; m += (M * N <= 65536 ? 1L : std::max(1L, M / 64)))
                for (long n = 0; n < N; n += (M * N <= 65536 ? 1L : std::max(1L, N / 64))) {
                    float acc = 0;
                    for (long k = 0; k < K; k++) acc += f16_to_f32(A[m * K + k]) * f16_to_f32(B[n * K + k]);
                    float got = f16_to_f32(C[m * N + n]);
                    double e = fabs((double)acc - (double)got) / std::max(1e-3, (double)fabs(acc));
                    maxe = std::max(maxe, e); sume += e; cnt++;
                }
            printf("[gemm] M=%ld N=%ld K=%ld verify: max rel err %.3g mean %.3g (fp16 inputs/outputs, f32 acc)\n", M, N, K, maxe, sume / cnt);
            if (getenv("GEMM_DUAL")) {
                uint16_t* C2 = C + M * N; double maxe2 = 0;
                for (long m = 0; m < M; m++) for (long n = 0; n < N; n++) { float acc = 0; for (long k = 0; k < K; k++) acc += f16_to_f32(A[m * K + k]) * f16_to_f32(B[n * K + k]); maxe2 = std::max(maxe2, (double)fabs(acc - f16_to_f32(C2[m * N + n]))); }
                printf("[gemm]    f16vec4-written copy at o+M*N: max abs err %g ; C2[0][0..3] = %g %g %g %g\n", maxe2, f16_to_f32(C2[0]), f16_to_f32(C2[1]), f16_to_f32(C2[2]), f16_to_f32(C2[3]));
            }
            if (maxe > 0.1) {
                for (int r = 0; r < 3; r++) { printf("   row %d:", r); for (int n = 0; n < 16; n++) printf(" %g", f16_to_f32(C[r * N + n])); printf("\n"); }
                for (int n = 0; n < 6; n++) {
                    float acc = 0; for (long k = 0; k < K; k++) acc += f16_to_f32(A[k]) * f16_to_f32(B[n * K + k]);
                    (void)acc;
                }
            }
        }
        // timing
        VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        ci.queueFamilyIndex = vk.computeFamily;
        VkCommandPool pool;
        VKCHK(vk.api.vkCreateCommandPool(vk.device, &ci, nullptr, &pool));
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VkCommandBuffer cb;
        VKCHK(vk.api.vkAllocateCommandBuffers(vk.device, &ai, &cb));
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = iters + 1;
        VkQueryPool qp;
        VKCHK(vk.api.vkCreateQueryPool(vk.device, &qi, nullptr, &qp));
        VkFence fence;
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VKCHK(vk.api.vkCreateFence(vk.device, &fi, nullptr, &fence));
        VKCHK(vk.api.vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKCHK(vk.api.vkBeginCommandBuffer(cb, &bi));
        vk.api.vkCmdResetQueryPool(cb, qp, 0, iters + 1);
        vk.api.vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        vk.api.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[0]->pipeline);
        vk.api.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[0]->layout, 0, 1, &set, 0, nullptr);
        vk.api.vkCmdPushConstants(cb, pipe[0]->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        for (int i = 0; i < iters; i++) {
            vk.api.vkCmdDispatch(cb, cdiv(N, 128), cdiv(M, 128), 1);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vk.api.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            vk.api.vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qp, i + 1);
        }
        VKCHK(vk.api.vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        VKCHK(vk.api.vkQueueSubmit(vk.computeQueue, 1, &si, fence));
        VKCHK(vk.api.vkWaitForFences(vk.device, 1, &fence, VK_TRUE, UINT64_MAX));
        std::vector<uint64_t> q(iters + 1);
        VKCHK(vk.api.vkGetQueryPoolResults(vk.device, qp, 0, iters + 1, q.size() * 8, q.data(), 8, VK_QUERY_RESULT_64_BIT));
        std::vector<double> ms;
        for (int i = 0; i < iters; i++) ms.push_back((q[i + 1] - q[i]) * vk.timestampPeriodNs / 1e6);
        std::sort(ms.begin(), ms.end());
        double med = ms[ms.size() / 2];
        printf("[gemm] M=%ld N=%ld K=%ld: median %.3f ms (min %.3f) -> %.1f TFLOPS\n", M, N, K, med, ms[0], 2.0 * M * N * K / med / 1e9);
        vk.api.vkDestroyQueryPool(vk.device, qp, nullptr);
    }
};

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    std::string pkg_dir, shader_dir = "shaders", input_path, output_path, json_path, validate_dir, mode = "run", device;
    int runs = 3, warmups = 1, resident_layers = -1;
    bool do_bandwidth = false;
    if (getenv("VK_RESIDENT")) resident_layers = atoi(getenv("VK_RESIDENT"));
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--pkg") pkg_dir = next();
        else if (a == "--shaders") shader_dir = next();
        else if (a == "--input") input_path = next();
        else if (a == "--output") output_path = next();
        else if (a == "--json") json_path = next();
        else if (a == "--validate") validate_dir = next();
        else if (a == "--runs") runs = atoi(next().c_str());
        else if (a == "--warmup") warmups = atoi(next().c_str());
        else if (a == "--resident-layers") resident_layers = atoi(next().c_str());
        else if (a == "--device") device = next();
        else if (a == "--probe") mode = "probe";
        else if (a == "--gemm-test") mode = "gemm";
        else if (a == "--avctest") mode = "avctest";
        else if (a == "--attntest") mode = "attntest";
        else if (a == "--attntest64") mode = "attntest64";
        else if (a == "--alloctest") mode = "alloctest";
        else if (a == "--rmsilutest") mode = "rmsilutest";
        else if (a == "--copytest") mode = "copytest";
        else if (a == "--bandwidth") do_bandwidth = true;
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    double t_start = now_s();
    Executor ex;
    if (!ex.init_context(device.empty() ? nullptr : device.c_str())) return 1;
    if (mode == "probe") {
        vk_init_descriptors(ex.vk);
        mapprobe(ex.vk, shader_dir);
        if (do_bandwidth) bandwidth(ex.vk, 1ull << 30);
        return 0;
    }
    if (mode == "avctest") { vk_init_descriptors(ex.vk); avc_coopmat_test(ex.vk, shader_dir); return 0; }
    if (mode == "attntest") { vk_init_descriptors(ex.vk); attn_test(ex.vk, shader_dir); return 0; }
    if (mode == "rmsilutest") { vk_init_descriptors(ex.vk); rmsilu_test(ex.vk, shader_dir); return 0; }
    if (mode == "alloctest") {  // how much device-local memory can actually be allocated (256 MiB chunks)?
        std::vector<VkContext::Buffer> bufs; size_t total = 0;
        for (int i = 0; i < 64; i++) {
            VkContext::Buffer b = vk_create_quiet(ex.vk, (size_t)256 << 20);
            if (!b.buffer) break;
            bufs.push_back(b); total += (size_t)256 << 20;
        }
        printf("[alloctest] device-local allocations: %zu x 256 MiB = %.2f GiB (heap %.2f GiB)\n", bufs.size(), total / 1073741824.0, ex.vk.memProps.memoryHeaps[0].size / 1073741824.0);
        return 0;
    }
    if (mode == "attntest64") { vk_init_descriptors(ex.vk); attn64_test(ex.vk, shader_dir, 1, 2, 2, 0); attn64_test(ex.vk, shader_dir, 4, 8, 8, 4); attn64_test(ex.vk, shader_dir, 4, 5, 8, 16); return 0; }
    if (mode == "copytest") {
        vk_init_descriptors(ex.vk);
        uint32_t hostFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if (ex.vk.findMemory(hostFlags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != UINT32_MAX) hostFlags |= VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        auto ab = ex.vk.createBuffer(8192 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags, false);
        auto ob = ex.vk.createBuffer(8192 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostFlags, false);
        uint16_t* ah = (uint16_t*)ab.mapped;
        for (int i = 0; i < 8192; i++) ah[i] = (uint16_t)f32_to_f16((float)(i % 4096) * 0.25f);
        auto set = ex.vk.makeSet({ab.buffer, ab.buffer, ob.buffer, ob.buffer, ob.buffer, ab.buffer, ob.buffer, ob.buffer, VK_NULL_HANDLE, ab.buffer});
        const char* names[] = {"read f16vec4 scalar", "read f16vec4 std430", "", "", "", "", "", "", "", "", "write f16vec4 scalar", "write f16vec4 std430", "write f16vec2 scalar", "write f16 scalar", "write f16vec4 @((pc.res+idx*8)>>3)", "write f16vec2 @((pc.res+idx*8)>>2)", "", "", "LDS->f16vec4 divergent if(t<32)", "LDS->f16vec4 uniform", "LDS->f16vec4 locals + 2nd barrier", "LDS f16 -> f16vec4 divergent", "uvec4 global load -> LDS", "LDS -> uvec4 store"};
        (void)0;
        for (int m = 0; m < 28; m++) {
            if ((m >= 2 && m < 10) || m == 16 || m == 17 || m == 18 || m == 19 || m == 20 || m == 21 || m == 22) continue;
            std::vector<VkSpecializationMapEntry> e{{0, 0, 4}}; std::vector<uint32_t> d{(uint32_t)m};
            Pipeline* pl = new Pipeline(ex.vk, ex.vk.setLayout, shader_dir + "/copytest.spv", 8, e, d);
            struct { uint32_t res, ldc; } pc = {4096u, 128u};
            memset(ob.mapped, 0xEE, ob.size);
            ex.vk.oneShot(pl, set, &pc, sizeof pc, 1, 1, 1);
            int bad = 0; float* o = (float*)ob.mapped; uint16_t* oh = (uint16_t*)ob.mapped;
            int ncheck = (m >= 19) ? 256 : 4096;
            if (m >= 25 && m <= 27) { int bad = 0; for (int i = 0; i < 2048; i++) { float expect = f16_to_f32((uint16_t)f32_to_f16((float)(i % 4096) * 0.25f)); float got = f16_to_f32(oh[i]); if (fabs(got - expect) > 1e-3f) bad++; } printf("[copytest] mode %d: mismatches=%d first: %g %g %g %g\n", m, bad, f16_to_f32(oh[0]), f16_to_f32(oh[1]), f16_to_f32(oh[2]), f16_to_f32(oh[3])); continue; }
            if (m == 23) { int bad23 = 0; for (int i = 0; i < 2048; i++) { float expect = f16_to_f32((uint16_t)f32_to_f16((float)(i % 4096) * 0.25f)); float got = f16_to_f32(oh[i]); if (fabs(got - expect) > 1e-3f) bad23++; } printf("[copytest] mode 23: mismatches=%d first: %g %g %g %g\n", bad23, f16_to_f32(oh[0]), f16_to_f32(oh[1]), f16_to_f32(oh[2]), f16_to_f32(oh[3])); continue; }
            if (m == 0) { for (int i = 0; i < 2048; i++) { float expect = f16_to_f32((uint16_t)f32_to_f16((float)(i % 4096) * 0.25f)); float got = f16_to_f32(oh[i]); if (fabs(got - expect) > 1e-3f) bad++; } printf("[copytest] mode 23 (uvec4 global load -> LDS -> scalar out): mismatches=%d\n", bad); continue; }
            if (m == 24) { for (int i = 0; i < 256; i++) { float expect = (float)i; float got = f16_to_f32(oh[4096 + i]); if (fabs(got - expect) > 1e-3f) bad++; } printf("[copytest] mode 24 (LDS -> uvec4 store): mismatches=%d  first: %g %g %g %g\n", bad, f16_to_f32(oh[4096]), f16_to_f32(oh[4097]), f16_to_f32(oh[4098]), f16_to_f32(oh[4099])); continue; }
            for (int i = 0; i < ncheck; i++) {
                float expect = (m < 10) ? f16_to_f32((uint16_t)f32_to_f16((float)i * 0.25f)) : (m >= 14 ? (float)i : f16_to_f32((uint16_t)f32_to_f16((float)i)));
                float got = (m < 10) ? o[i] : f16_to_f32(oh[(m >= 14 ? 2048 : 0) + i]);
                if (fabs(got - expect) > 1e-3f) bad++;
            }
            if (m >= 14) printf("   raw u16 at f16 index 2048..2055: %04x %04x %04x %04x %04x %04x %04x %04x\n", oh[2048], oh[2049], oh[2050], oh[2051], oh[2052], oh[2053], oh[2054], oh[2055]);
            printf("[copytest] mode %2d (%-22s): mismatches=%d  raw u16[0..7]: %04x %04x %04x %04x %04x %04x %04x %04x\n", m, names[m], bad,
                   oh[0], oh[1], oh[2], oh[3], oh[4], oh[5], oh[6], oh[7]);
        }
        return 0;
    }
    if (mode == "gemm" && getenv("GEMM_STEP")) {
        vk_init_descriptors(ex.vk);
        GemmTest gt(ex.vk, shader_dir);
        const char* sh = getenv("GEMM_SHADER");
        (void)sh;
        gt.run(64, 64, 64, 2, true); gt.run(64, 64, 3072, 10, false);
        return 0;
    }
    if (mode == "gemm") {
        vk_init_descriptors(ex.vk);
        GemmTest gt(ex.vk, shader_dir);
        gt.run(128, 128, 64, 2, true);
        gt.run(1440, 2048, 27648, 2, true);   // LQ conv1 GEMM shape (large K)
        gt.run(4096, 6144, 3072, 2, true);    // DiT QK GEMM shape (N = 6144)
        gt.run(7200, 6144, 3072, 1, true);
        gt.run(256, 256, 3072, 4, true);
        gt.run(512, 512, 3072, 4, false);
        gt.run(2400, 3072, 3072, 6, false);
        gt.run(7200, 3072, 3072, 6, false);
        gt.run(7200, 14336, 3072, 6, false);
        gt.run(7200, 3072, 14336, 6, false);
        gt.run(2400, 3072, 14336, 6, false);
        gt.run(2400, 6144, 3072, 6, false);
        return 0;
    }
    if (pkg_dir.empty() || input_path.empty() || json_path.empty()) {
        fprintf(stderr, "usage: --probe [--bandwidth] | --gemm-test | full run: --pkg DIR --input b1_lq_blocks.f32 --output out.u8 --json report.json [--runs N --warmup W --resident-layers R --validate DIR]\n");
        return 1;
    }
    double t0 = now_s();
    ex.validate_dir = validate_dir;
    ex.shader_dir = shader_dir;
    ex.pkg_dir = pkg_dir;
    if (!validate_dir.empty()) { CreateDirectoryA(validate_dir.c_str(), nullptr); }
    ex.pkg = Manifest::parse(pkg_dir + "/recavsr_b1.manifest");
    ex.router.initial = ex.pkg.meta_i("kv_anchor_initial");
    ex.router.stride = ex.pkg.meta_i("kv_anchor_stride");
    ex.router.anchors = ex.pkg.meta_i("kv_anchor_capacity");
    ex.router.parse(ex.pkg.meta_s("kv_router_actions"));
    ex.layers = (int)ex.router.capacity.size();
    ex.sched = ::build_schedule(ex.router);
    // resident layer selection: user request or auto-fit
    ex.resident.clear();
    for (int i = 0; i < ex.layers; i++) ex.resident.push_back(i);
    ex.plan_layout();
    {
        size_t heap = ex.vk.memProps.memoryHeaps[0].size;
        size_t fixed = (size_t)ex.L.act_size * 2 + (size_t)ex.L.kv_size * 2 + (size_t)ex.L.consts_size * 4 + (size_t)ex.L.scratch_size * 4 +
                       (size_t)ex.L.small_size * 2 + (size_t)ex.L.weights_bytes[2] + 61L * 960 * 1280 * 3 + (64u << 20);
        // Measured allocatable device memory (the driver/desktop reserve is not visible in the heap size):
        // probe with 256 MiB chunks, then free them. Leave a 64 MiB margin.
        size_t usable = 0;
        {
            std::vector<VkContext::Buffer> probe;
            for (int i = 0; i < 64; i++) {
                VkContext::Buffer b = vk_create_quiet(ex.vk, (size_t)256 << 20);
                if (!b.buffer) break;
                probe.push_back(b); usable += (size_t)256 << 20;
            }
            for (auto& b : probe) { ex.vk.api.vkDestroyBuffer(ex.vk.device, b.buffer, nullptr); ex.vk.api.vkFreeMemory(ex.vk.device, b.memory, nullptr); }
        }
        size_t budget = std::min(heap - (size_t)(600u << 20), usable > (384u << 20) ? usable - (384u << 20) : usable);  // margin: desktop/driver drift between probe and allocation
        // note: MSVC `long` is 32-bit; use long long for byte counts that exceed 2 GiB
        long long room = (long long)budget - (long long)fixed;
        int n_fit = resident_layers >= 0 ? resident_layers : (int)std::min<long long>(ex.L.max_resident, room / ((long long)ex.L.ring_slot * 2));
        n_fit = std::max(0, std::min(n_fit, ex.L.max_resident));
        ex.resident.assign(n_fit, 0);
        for (int i = 0; i < n_fit; i++) ex.resident[i] = i;
        ex.plan_layout();
        fprintf(stderr, "[vk] heap %.2f GiB (measured allocatable %.2f GiB), fixed %.2f GiB, budget %.2f GiB, per-layer %.1f MiB -> n_fit %d (max %d), streamed %zu\n", heap / 1073741824.0, usable / 1073741824.0, fixed / 1073741824.0,
                budget / 1073741824.0, ex.L.ring_slot * 2 / 1048576.0, n_fit, ex.L.max_resident, ex.streamed.size());
        fprintf(stderr, "[vk] layout: act %.2f GiB, kv %.2f GiB, consts %.2f GiB, scratch %.2f GiB, small %.2f GiB, ring(2 slots) %.2f GiB, ring_slot %.1f MiB, out %.2f GiB\n",
                ex.L.act_size * 2 / 1073741824.0, ex.L.kv_size * 2 / 1073741824.0, ex.L.consts_size * 4 / 1073741824.0, ex.L.scratch_size * 4 / 1073741824.0,
                ex.L.small_size * 2 / 1073741824.0, ex.L.weights_bytes[2] / 1073741824.0, ex.L.ring_slot * 2 / 1048576.0, 61L * 960 * 1280 * 3 / 1073741824.0);
    }
    vk_init_descriptors(ex.vk);
    {
        auto fnMp2 = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(ex.vk.api.vkGetInstanceProcAddr(ex.vk.instance, "vkGetPhysicalDeviceMemoryProperties2"));
        VkPhysicalDeviceMemoryBudgetPropertiesEXT bud{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
        mp2.pNext = &bud;
        if (fnMp2) fnMp2(ex.vk.physical, &mp2);
        fprintf(stderr, "[vk] memory budget (VK_EXT_memory_budget): heap0 usage %.2f GiB, budget %.2f GiB; driver-reported heap %.2f GiB\n",
                bud.heapUsage[0] / 1073741824.0, bud.heapBudget[0] / 1073741824.0, ex.vk.memProps.memoryHeaps[0].size / 1073741824.0);
    }
    ex.create_buffers();
    if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[trace] buffers created\n");
    ex.create_pipelines();
    if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[trace] pipelines created\n");
    ex.create_sync();
    ex.load_package();
    fprintf(stderr, "[vk] package loaded in %.1fs: device weights %.2f GiB (A %.2f, B %.2f, ring %.2f), pinned host weights %.2f GiB, act %.2f GiB, kv %.2f GiB; device total %.2f GiB\n",
            ex.load_seconds, ex.device_weights_bytes / 1073741824.0, ex.L.weights_bytes[0] / 1073741824.0, ex.L.weights_bytes[1] / 1073741824.0,
            ex.L.weights_bytes[2] / 1073741824.0, ex.host_pinned_weights_bytes / 1073741824.0, (double)ex.L.act_size * 2 / 1073741824.0,
            ex.L.kv_size * 2 / 1073741824.0, ex.device_total_bytes / 1073741824.0);
    {
        FILE* f = fopen(input_path.c_str(), "rb");
        const int rgb[6] = {21, 8, 8, 8, 8, 8};
        long total_vals = 0;
        for (int s = 0; s < 6; s++) total_vals += rgb[s] * 3L * 960 * 1280;
        size_t got = fread(ex.hin.mapped, 4, total_vals, f);
        fclose(f);
        if (got != (size_t)total_vals) { fprintf(stderr, "input size mismatch %zu vs %ld\n", got, total_vals); return 1; }
    }
    if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[trace] input read\n");
    {
        auto fnMp2 = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(ex.vk.api.vkGetInstanceProcAddr(ex.vk.instance, "vkGetPhysicalDeviceMemoryProperties2"));
        VkPhysicalDeviceMemoryBudgetPropertiesEXT bud{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
        mp2.pNext = &bud;
        if (fnMp2) fnMp2(ex.vk.physical, &mp2);
        fprintf(stderr, "[vk] before run: heap0 usage %.2f / budget %.2f GiB; device buffers %.2f GiB; pinned host %.2f GiB\n",
                bud.heapUsage[0] / 1073741824.0, bud.heapBudget[0] / 1073741824.0, ex.device_total_bytes / 1073741824.0, ex.host_pinned_weights_bytes / 1073741824.0);
    }
    ex.record_all();
    if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[trace] record_all done\n");
    ex.record_transfers();
    if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[trace] record_transfers done\n");
    double first_loop = 0;
    std::vector<double> warm, steady;
    std::vector<std::string> hashes;
    std::vector<std::vector<uint64_t>> ts_runs;
    auto run_once = [&](bool validate) {
        double t = now_s();
        int n;
        auto q = ex.run(n);
        double loop = now_s() - t;
        ts_runs.push_back(q);
        Sha256 sha;
        sha.update(ex.hout.mapped, 61L * 960 * 1280 * 3);
        hashes.push_back(sha.hex());
        if (validate) ex.write_dumps();
        return loop;
    };
    first_loop = run_once(false);
    for (int i = 0; i < warmups; i++) { double t = run_once(false); warm.push_back(t); fprintf(stderr, "[vk] warmup %d: %.3fs\n", i, t); }
    hashes.clear();  // steady-state hashes only
    for (int i = 0; i < runs; i++) {
        bool val = !validate_dir.empty() && i == 0;
        double t = run_once(val);
        steady.push_back(t);
        fprintf(stderr, "[vk] run %d: %.3fs sha256=%s\n", i, t, hashes.back().c_str());
    }
    if (!output_path.empty()) {
        FILE* f = fopen(output_path.c_str(), "wb");
        fwrite(ex.hout.mapped, 1, 61L * 960 * 1280 * 3, f);
        fclose(f);
    }
    // phases from timestamps (per step: 3 pre + 30 layer + 1 post + 2 per decode step)
    // median helper is the free function median()
    std::vector<double> lq, emb, blocks, outp, dit, dec, dec_pre, dec_body;
    for (size_t r = 0; r < ts_runs.size(); r++) {
        auto& q = ts_runs[r];
        const double ns = ex.vk.timestampPeriodNs;
        size_t idx = 0;
        double v_lq = 0, v_emb = 0, v_blk = 0, v_out = 0, v_dec = 0, v_decpre = 0, v_decbody = 0;
        for (int st = 0; st < 6; st++) {
            int T2 = st == 0 ? 6 : 2;
            if (idx + 3 + 30 + 1 + 2 * T2 > q.size()) break;
            double a = q[idx] * ns, b = q[idx + 1] * ns, c = q[idx + 2] * ns, d = q[idx + 2 + 30] * ns, e = q[idx + 3 + 30] * ns;
            idx += 3 + 30 + 1;
            v_lq += b - a; v_emb += c - b; v_blk += d - c; v_out += e - d;
            double dv = 0;
            for (int k = 0; k < T2; k++) { double s0 = q[idx] * ns, s1 = q[idx + 1] * ns; dv += s1 - s0; idx += 2; }
            v_dec += dv;
            if (st == 0) v_decpre += dv; else v_decbody += dv;
        }
        lq.push_back(v_lq / 1e6); emb.push_back(v_emb / 1e6); blocks.push_back(v_blk / 1e6); outp.push_back(v_out / 1e6);
        dit.push_back((v_lq + v_emb + v_blk + v_out) / 1e6); dec.push_back(v_dec / 1e6);
        dec_pre.push_back(v_decpre / 1e6); dec_body.push_back(v_decbody / 1e6);
    }
    bool det = true;
    for (auto& h : hashes) det = det && (h == hashes[0]);
    FILE* j = fopen(json_path.c_str(), "w");
    fprintf(j, "{\n  \"backend\": \"vulkan-rdna4\",\n  \"gpu\": \"%s\",\n  \"vulkan_api\": \"%u.%u.%u\",\n  \"driver_version\": %u,\n", ex.vk.props.deviceName,
            VK_VERSION_MAJOR(ex.vk.props.apiVersion), VK_VERSION_MINOR(ex.vk.props.apiVersion), VK_VERSION_PATCH(ex.vk.props.apiVersion), ex.vk.props.driverVersion);
    fprintf(j, "  \"heap0_bytes\": %zu,\n  \"resident_layers\": %d,\n  \"streamed_layers\": %zu,\n  \"ring_slot_bytes\": %zu,\n", (size_t)ex.vk.memProps.memoryHeaps[0].size,
            (int)ex.resident.size(), ex.streamed.size(), (size_t)ex.L.ring_slot * 2);
    fprintf(j, "  \"device_weights_bytes\": %zu,\n  \"device_act_bytes\": %zu,\n  \"device_kv_bytes\": %zu,\n  \"device_total_bytes\": %zu,\n  \"host_pinned_weights_bytes\": %zu,\n  \"host_pinned_io_bytes\": %zu,\n",
            ex.device_weights_bytes, (size_t)ex.L.act_size * 2, (size_t)ex.L.kv_size * 2, ex.device_total_bytes, ex.host_pinned_weights_bytes, ex.hin.size + ex.hout.size);
    fprintf(j, "  \"load_package_s\": %.3f,\n  \"first_use_loop_s\": %.3f,\n", ex.load_seconds, first_loop);
    auto arr = [&](const char* name, std::vector<double> v) { fprintf(j, "  \"%s\": [", name); for (size_t i = 0; i < v.size(); i++) fprintf(j, "%s%.6f", i ? ", " : "", v[i]); fprintf(j, "],\n"); };
    arr("warmup_loop_s", warm);
    arr("steady_loop_s", steady);
    fprintf(j, "  \"steady_loop_median_s\": %.6f,\n  \"fps\": %.4f,\n", median(steady), 61.0 / median(steady));
    arr("lq_proj_total_ms", lq); arr("patch_embed_total_ms", emb); arr("dit_blocks_total_ms", blocks); arr("dit_out_total_ms", outp);
    arr("dit_total_ms", dit); arr("decoder_total_ms", dec); arr("decoder_prefix_ms", dec_pre); arr("decoder_body5_ms", dec_body);
    fprintf(j, "  \"output_sha256_per_run\": [");
    for (size_t i = 0; i < hashes.size(); i++) fprintf(j, "%s\"%s\"", i ? ", " : "", hashes[i].c_str());
    fprintf(j, "],\n");
    // per-layer timings of the last steady run. Timestamp sequence per step: lqin, pre, lq, patch,
    // then per layer (start, end) x layers, post, out, decode start/end per decoder step.
    if (!ts_runs.empty()) {
        auto& q = ts_runs.back();
        std::vector<uint64_t> t(q.begin(), q.end());
        auto ms = [&](size_t a, size_t b) { return double(t[b] - t[a]) * 1e-5; };  // timestampPeriod = 10 ns
        fprintf(j, "  \"phase_ms_last_run\": {");
        size_t idx = 0; bool first = true; size_t step1_idx = 0;
        std::vector<double> layer_exec, layer_gap, res, strm, res_gap, strm_gap;
        for (int st = 0; st < 6 && idx + 4 + 2 * (size_t)ex.layers + 2 + 2 <= t.size(); st++) {
            int ndec = (st == 0) ? 6 : 2;
            double lqin = ms(idx, idx + 1), pre_lq = ms(idx + 1, idx + 2), patch = ms(idx + 2, idx + 3), post = ms(idx + 4 + 2 * ex.layers, idx + 5 + 2 * ex.layers), outp = ms(idx + 5 + 2 * ex.layers, idx + 6 + 2 * ex.layers);
            double dec = 0; for (int d = 0; d < ndec; d++) dec += ms(idx + 6 + 2 * ex.layers + 2 * d + 1, idx + 6 + 2 * ex.layers + 2 * d + 2);
            if (!first) fprintf(j, ", ");
            first = false;
            fprintf(j, "\"step%d\": [%.1f, %.1f, %.1f, %.1f, %.1f, %.1f]", st, lqin, pre_lq, patch, post, outp, dec);
            if (st == 1) step1_idx = idx;
            for (int l = 0; l < ex.layers; l++) {
                size_t a = idx + 4 + 2 * l;
                double exec = ms(a, a + 1), gap = ms(a + 1, a + 2);
                (l < (int)ex.resident.size() ? res : strm).push_back(exec);
                (l < (int)ex.resident.size() ? res_gap : strm_gap).push_back(gap);
            }
            idx += 4 + 2 * ex.layers + 2 + 2 * ndec;
        }
        auto mean = [](std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0.0 : s / v.size(); };
        fprintf(j, "},\n");
        fprintf(j, "  \"layer_ms_last_run\": {\"resident_exec\": %.2f, \"resident_gap_after\": %.2f, \"streamed_exec\": %.2f, \"streamed_gap_after\": %.2f, \"layers\": %d},\n", mean(res), mean(res_gap), mean(strm), mean(strm_gap), ex.layers);
        fprintf(j, "  \"raw_deltas_step1\": [");
        for (size_t a = step1_idx; a + 1 < std::min(step1_idx + 80, t.size()); a++) fprintf(j, "%s%.1f", a > step1_idx ? ", " : "", ms(a, a + 1));
        fprintf(j, "],\n");
        fprintf(j, "  \"layer_trace_step1\": [");
        for (int l = 0; l < ex.layers; l++) { size_t a = step1_idx + 4 + 2 * l; fprintf(j, "%s[%.2f, %.2f]", l ? ", " : "", ms(a, a + 1), ms(a + 1, a + 2)); }
        fprintf(j, "],\n");
    }
    fprintf(j, "  \"deterministic_across_runs\": %s,\n  \"wall_total_s\": %.3f\n}\n", det ? "true" : "false", now_s() - t_start);
    fclose(j);
    fprintf(stderr, "[vk] steady median %.3fs (%.2f fps) det=%d\n", median(steady), 61.0 / median(steady), (int)det);
    return 0;
}
