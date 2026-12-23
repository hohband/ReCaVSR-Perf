// Native Vulkan B1 executor for RX 9060 XT 8 GB class devices (no PyTorch/ORT/TRT/cuBLAS/cuDNN).
// All DiT linear and LQ GEMM weights group-quantized INT8 G128 and resident in device-local VRAM;
// other weights FP16/FP32 resident. Coopmat FP16 compute with FP32 accumulators, FP16 activations.
// Pre-recorded command buffers; per-run host-visible D2H slots avoid idle/disk-write gaps between loops.
#include "vk_model_common.hpp"
#include <map>
#include <set>
#include <numeric>
#include <functional>

static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

struct WEntry { std::string name, kind; int N = 0, K = 0; uint64_t off = 0, bytes = 0; };
struct LayerStep { int ppast = 0, qt = 0, sel_size = 0, num_planes = 0; };

struct B1Engine {
    MVContext ctx;
    std::string spv_dir, model_dir, pack_dir, out_dir;
    std::map<std::string, VkPipeline> pipes;
    std::map<std::string, WEntry> we;
    std::unordered_map<std::string, uint64_t> fOff, w16OffHalf, scaleOffHalf, lqI8Off;
    uint64_t layerI8ByteOff[30][6];
    MBuf bF32, bScale, bScaleF32, bW16, i8Layer[30], i8Lq, i8StreamSlot, bHostStreamW, bLq, bMeta, bOutU8;
    std::string scales32_dir, weights_bin_name = "vk_b1_weights_g128_lqi8.bin";
    int host_stream_layers = 20, sync_batch = 8;
    uint64_t layer_rel_off[6] = {0}; uint64_t layer_i8_stride = 0;
    MBuf bLqTmp; // LQ temporary and generic scratch via named buffers below
    MBuf hHidden, hNorm, hQkv, hQrot, hKsp, hAttn, hLqOut, hPatchA, hIm2col, bConv1, hDiTCtx, hLatents;
    MBuf kvK[30], kvV[30], fdBk[12], fdBv[12], fdRk[2], fdRv[2], hFdCtxK_dummy; // FD ctx reuses hDiTCtx via offsets
    MBuf fdSmall;
    int hasCap[30] = {0};
    uint64_t fArenaBytes = 0, scaleHalfOffEnd = 0;
    static constexpr uint32_t CTX_V_HALF_OFF = 8u * 1200u * 3072u;
    static constexpr uint64_t MH = 1048576ULL;
    static constexpr uint32_t FD_EARLY = 0, FD_LATE = 4, FD_STEM_FEAT = 16, FD_EARLY_IN = 20, FD_LAT = 24, FD_STEM_IN = 28, FD_TP = 48;

    std::vector<uint32_t> meta_all;
    LayerStep ls_info[6][30];
    std::string actions[30];
    VkCommandPool rec_pool = VK_NULL_HANDLE;
    VkCommandBuffer cb_lq_front[6], cb_tail[6];
    std::vector<VkCommandBuffer> cb_dit_layers[6];
    std::vector<VkCommandBuffer> cb_fd_parts[16];
    VkCommandBuffer ts_begin = VK_NULL_HANDLE, ts_end = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> cb_d2h;
    std::vector<MBuf> host_out;
    VkQueryPool qpool = VK_NULL_HANDLE;
    uint64_t h_out_bytes = 61ULL * 960ULL * 1280ULL * 3ULL;

    VkPipeline pipe(const std::string& n) { auto it = pipes.find(n); if (it == pipes.end()) throw std::runtime_error("Missing pipeline " + n); return it->second; }

    void run_cb(VkCommandBuffer cb, const std::string& pname, std::initializer_list<std::pair<int, MBuf>> slots, const std::vector<uint32_t>& pv, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
        if (!gx || !gy || !gz) return;
        MBuf bufs[10]; for (int i = 0; i < 10; ++i) bufs[i] = ctx.dummy;
        for (auto& kv : slots) if (kv.first >= 0 && kv.first < 10) bufs[kv.first] = kv.second;
        uint32_t p[24] = {0}; for (size_t i = 0; i < pv.size() && i < 24; ++i) p[i] = pv[i];
        ctx.rec_dispatch(cb, pipe(pname), bufs, p, gx, gy, gz);
    }

    void barrier_transfer_in(VkCommandBuffer cb) {
        MVContext::barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    void barrier_transfer_out(VkCommandBuffer cb) {
        MVContext::barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    void copy_dev(VkCommandBuffer cb, MBuf& src, uint64_t so, MBuf& dst, uint64_t doff, uint64_t bytes) {
        barrier_transfer_in(cb);
        VkBufferCopy bc{doff, so, (VkDeviceSize)bytes}; // VkBufferCopy srcOffset, dstOffset, size
        // Fix order: struct is (srcOffset, dstOffset, size)
        VkBufferCopy b2{so, doff, (VkDeviceSize)bytes}; (void)bc;
        vkCmdCopyBuffer(cb, src.b, dst.b, 1, &b2);
        barrier_transfer_out(cb);
    }

    MBuf layer_slot_copy(VkCommandBuffer cb, int li, bool& from_slot) {
        if (li < host_stream_layers) {
            from_slot = true;
            barrier_transfer_in(cb);
            VkBufferCopy bc{(VkDeviceSize)(li * layer_i8_stride), 0, (VkDeviceSize)layer_i8_stride};
            vkCmdCopyBuffer(cb, bHostStreamW.b, i8StreamSlot.b, 1, &bc);
            barrier_transfer_out(cb);
            return i8StreamSlot;
        }
        from_slot = false; return i8Layer[li];
    }

    uint32_t flg(bool bias, int act) { return (bias ? 1u : 0u) | ((uint32_t)act << 8u); }

    void gemm_i8(VkCommandBuffer cb, MBuf A, uint32_t a_off, MBuf Bbuf, uint32_t b_byte, uint32_t s_half, MBuf C, uint32_t c_off,
                 int M, int N, int K, uint32_t bias_off, bool has_bias, int act = 0) {
        uint32_t p[24] = {0}; p[0] = M; p[1] = N; p[2] = K; p[3] = flg(has_bias, act); p[4] = a_off; p[5] = b_byte; p[6] = c_off; p[7] = s_half; p[8] = bias_off;
        run_cb(cb, "m_i8_gemm", {{0, A}, {2, C}, {3, bScaleF32}, {6, bF32}, {8, Bbuf}}, std::vector<uint32_t>(p, p + 24), (uint32_t)((N + 255) / 256), (uint32_t)((M + 191) / 192));
    }

    void gemm_f16(VkCommandBuffer cb, MBuf A, uint32_t a_off, const std::string& wname, MBuf C, uint32_t c_off,
                  int M, int N, int K, const std::string& bname, int act = 0) {
        bool hb = !bname.empty();
        uint32_t bo = hb ? (uint32_t)fOff.at(bname) : 0u;
        uint32_t p[24] = {0}; p[0] = M; p[1] = N; p[2] = K; p[3] = flg(hb, act); p[4] = a_off; p[5] = (uint32_t)w16OffHalf.at(wname); p[6] = c_off; p[8] = bo;
        run_cb(cb, "m_f16_gemm", {{0, A}, {1, bW16}, {2, C}, {6, bF32}}, std::vector<uint32_t>(p, p + 24), (uint32_t)((N + 127) / 128), (uint32_t)((M + 127) / 128));
    }

    void elem_add(VkCommandBuffer cb, MBuf a, uint32_t ao, MBuf b, uint32_t bo, MBuf out, uint32_t oo, uint64_t count) {
        run_cb(cb, "aux_elem", {{0, a}, {1, b}, {2, out}}, {0, (uint32_t)count, 0, 0, ao, bo, oo}, (uint32_t)((count + 255) / 256));
    }
    void elem_gate(VkCommandBuffer cb, MBuf h, uint32_t ho, MBuf p, uint32_t po, MBuf out, uint32_t oo, uint32_t gate_off, int rows, int N) {
        uint32_t count = (uint32_t)rows * N;
        run_cb(cb, "aux_elem", {{0, h}, {1, p}, {2, out}, {6, bF32}}, {1, count, (uint32_t)N, gate_off, ho, po, oo}, (count + 255u) / 256u);
    }
    void ln_mod(VkCommandBuffer cb, MBuf x, MBuf out, int rows, int mode, uint32_t w_off = 0, uint32_t b_off = 0, uint32_t sh_off = 0, uint32_t sc_off = 0) {
        run_cb(cb, "aux_ln_mod", {{0, x}, {1, out}, {6, bF32}}, {(uint32_t)rows, 3072, (uint32_t)mode, 0, 0, w_off, b_off, sh_off, sc_off}, (uint32_t)rows);
    }
    void rms(VkCommandBuffer cb, MBuf x, MBuf out, int rows, int N, int ist, int ost, float eps, uint32_t w_off) {
        run_cb(cb, "aux_rms", {{0, x}, {1, out}, {6, bF32}}, {(uint32_t)rows, (uint32_t)N, (uint32_t)ist, (uint32_t)ost, 0, 0, w_off, fbits(eps)}, (uint32_t)rows);
    }

    static std::vector<int> retained(const std::vector<int>& candidates, const std::string& action) {
        std::map<std::string, int> rec = {{"none",0},{"recent_1",1},{"recent_2",2},{"recent_4",4},{"anchor",0},{"recent_2_anchor",2},{"recent_4_anchor",4}};
        int rw = rec[action]; std::vector<int> ids = candidates;
        std::sort(ids.begin(), ids.end()); ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        std::vector<bool> keep(ids.size(), false);
        for (int j = std::max(0, (int)ids.size() - rw); j < (int)ids.size(); ++j) keep[j] = true;
        if (action.find("anchor") != std::string::npos) {
            std::vector<int> anc; for (int i = 0; i < (int)ids.size(); ++i) if (ids[i] >= 5 && (ids[i] - 5) % 6 == 0) anc.push_back(i);
            for (int j = std::max(0, (int)anc.size() - 2); j < (int)anc.size(); ++j) keep[anc[j]] = true;
        }
        std::vector<int> out; for (int i = 0; i < (int)ids.size(); ++i) if (keep[i]) out.push_back(ids[i]); return out;
    }

    void precompute_meta() {
        const char* acts[30] = {"none","none","recent_1","none","recent_2","none","recent_2","recent_4","none","recent_2_anchor",
            "recent_4","recent_4_anchor","recent_2","recent_4_anchor","anchor","recent_4_anchor","recent_2","recent_4_anchor",
            "recent_2_anchor","recent_4","recent_2","none","recent_2_anchor","recent_2","none","recent_2","none","recent_1","none","none"};
        for (int i = 0; i < 30; ++i) actions[i] = acts[i];
        meta_all.assign(6 * 30 * 64, 0);
        std::vector<int> ids[30]; int start_lat = 0;
        for (int step = 0; step < 6; ++step) {
            int qt = (step == 0) ? 6 : 2, origin = std::max(0, start_lat + qt - 22), qpos[8] = {0};
            for (int t = 0; t < qt; ++t) qpos[t] = start_lat + t - origin;
            for (int li = 0; li < 30; ++li) {
                auto& old = ids[li]; int ppast = (int)old.size();
                if (ppast + qt > 8) throw std::runtime_error("Context planes > 8");
                std::vector<int> cand = old; for (int t = 0; t < qt; ++t) cand.push_back(start_lat + t);
                std::vector<int> sel = retained(cand, actions[li]);
                int* hm = (int*)&meta_all[(step * 30 + li) * 64];
                for (int t = 0; t < qt; ++t) hm[t] = qpos[t];
                for (int j = 0; j < ppast; ++j) hm[8 + j] = old[j] - origin;
                for (int t = 0; t < qt; ++t) hm[8 + ppast + t] = qpos[t];
                for (int j = 0; j < (int)sel.size(); ++j) {
                    auto it = std::lower_bound(old.begin(), old.end(), sel[j]);
                    hm[24 + j] = (it != old.end() && *it == sel[j]) ? (int)(it - old.begin()) : (1000 + (sel[j] - start_lat));
                }
                ls_info[step][li] = {ppast, qt, (int)sel.size(), ppast + qt};
                old = sel;
            }
            start_lat += qt;
        }
    }

    void load_manifest_and_weights() {
        std::string mf_path = model_dir + "/vk_b1_weights_g128_lqi8.txt";
        std::ifstream mf(mf_path); if (!mf) throw std::runtime_error("Cannot open manifest txt " + mf_path);
        int cnt = 0, group = 0; mf >> cnt >> group; if (group != 128) throw std::runtime_error("Expected G128");
        std::vector<WEntry> list; for (int i = 0; i < cnt; ++i) { WEntry e; mf >> e.name >> e.kind >> e.N >> e.K >> e.off >> e.bytes; we[e.name] = e; list.push_back(e); }

        // Compute arena sizes with 256B alignment.
        uint64_t f_bytes = 0, s_bytes = 0, w_bytes = 0, lq_i8_bytes = 0, layer_i8_bytes[30] = {0};
        std::unordered_map<std::string, uint64_t> f_dst_off, s_dst_off, w_dst_off, lq_i8_dst_off;
        for (auto& e : list) {
            if (e.kind == "f32") { f_dst_off[e.name] = f_bytes; f_bytes = mv_align256(f_bytes + e.bytes); }
            else if (e.kind == "f16scale") { s_dst_off[e.name] = s_bytes; s_bytes = mv_align256(s_bytes + e.bytes); }
            else if (e.kind == "fp16bkn" || e.kind == "fp16") { w_dst_off[e.name] = w_bytes; w_bytes = mv_align256(w_bytes + e.bytes); }
            else if (e.kind == "i8w") {
                if (e.name.rfind("b", 0) == 0) {
                    size_t dot = e.name.find('.'); int li = std::stoi(e.name.substr(1, dot - 1));
                    // Per-layer offsets assigned after loop below.
                } else { lq_i8_dst_off[e.name] = lq_i8_bytes; lq_i8_bytes = mv_align256(lq_i8_bytes + e.bytes); }
            }
        }
        for (int li = 0; li < 30; ++li) {
            const char* suf[6] = {"qkv.w","selfout.w","cq.w","crossout.w","ff1.w","ff2.w"};
            for (int s = 0; s < 6; ++s) {
                auto& e = we.at("b" + std::to_string(li) + "." + suf[s]);
                layerI8ByteOff[li][s] = (uint64_t)layer_i8_bytes[li]; layer_i8_bytes[li] = mv_align256((uint64_t)layer_i8_bytes[li] + e.bytes);
            }
        }
        const uint64_t noise_bytes = 48ULL * 16ULL * 60ULL * 80ULL * 4ULL;
        uint64_t noise_dst_off = f_bytes; f_bytes = mv_align256(f_bytes + noise_bytes);
        uint64_t noise_f_elem_off = noise_dst_off / 4;

        bF32 = ctx.alloc(f_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        bScale = ctx.alloc(256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        bW16 = ctx.alloc(w_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        layer_i8_stride = layer_i8_bytes[0];
        for (int s = 0; s < 6; ++s) layer_rel_off[s] = layerI8ByteOff[0][s];
        i8Lq = ctx.alloc(lq_i8_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        fprintf(stderr, "[vk] allocating i8 layer buffers stride=%.1fMB stream_layers=%d...\n", layer_i8_stride/1048576.0, host_stream_layers);
        for (int li = 0; li < 30; ++li) {
            if (li < host_stream_layers) i8Layer[li] = MBuf{};
            else i8Layer[li] = ctx.alloc(layer_i8_bytes[li], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        }
        if (host_stream_layers > 0) {
            i8StreamSlot = ctx.alloc(layer_i8_stride, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
            bHostStreamW = ctx.alloc(layer_i8_stride * (uint64_t)host_stream_layers, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
            fprintf(stderr, "[vk] allocated stream slot and host stream buffer (host mapped at %p)\n", bHostStreamW.mapped);
        }

        for (auto& kv : f_dst_off) fOff[kv.first] = kv.second / 4;
        for (auto& e : list) if (e.kind == "f32scale") scaleOffHalf[e.name] = fOff[e.name];
        for (auto& kv : s_dst_off) scaleOffHalf[kv.first] = kv.second / 2;
        for (auto& kv : w_dst_off) w16OffHalf[kv.first] = kv.second / 2;
        for (auto& kv : lq_i8_dst_off) lqI8Off[kv.first] = kv.second;

        // Sequential staging upload directly from disk files.
        FILE* wf = fopen((model_dir + "/" + weights_bin_name).c_str(), "rb"); if (!wf) throw std::runtime_error("Cannot open weight bin");
        const size_t CH = 32ULL << 20; MBuf st = ctx.alloc(CH, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
        VkCommandPool cp = ctx.make_cmd_pool();
        auto upload_slice = [&](MBuf& dst, uint64_t dst_off, uint64_t file_off, uint64_t bytes, FILE* f) {
            uint64_t done = 0;
            while (done < bytes) {
                size_t n = (size_t)std::min<uint64_t>(CH, bytes - done);
                _fseeki64(f, (long long)(file_off + done), SEEK_SET);
                if (fread(st.mapped, 1, n, f) != n) throw std::runtime_error("Short read during weight upload");
                VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; mr.memory = st.m; mr.size = VK_WHOLE_SIZE; vkFlushMappedMemoryRanges(ctx.dev, 1, &mr);
                VkCommandBuffer cb = ctx.alloc_cmd(cp, false);
                VkBufferCopy bc{0, (VkDeviceSize)(dst_off + done), (VkDeviceSize)n}; vkCmdCopyBuffer(cb, st.b, dst.b, 1, &bc);
                MVContext::barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
                ctx.end_cmd(cb); ctx.submit_wait(cb);
                VkCommandPool p2 = cp; (void)p2;
                // Free command buffer via function pointer loaded in header.
                vkFreeCommandBuffers(ctx.dev, cp, 1, &cb);
                done += n;
            }
        };
        auto upload_from_entry = [&](const std::string& name, MBuf& dst, uint64_t dst_off) {
            auto& e = we.at(name); upload_slice(dst, dst_off, e.off, e.bytes, wf);
        };
        for (auto& e : list) {
            if (e.kind == "f32") upload_from_entry(e.name, bF32, f_dst_off[e.name]);
            else if (e.kind == "f32scale") upload_from_entry(e.name, bF32, f_dst_off[e.name]);
            else if (e.kind == "fp16bkn" || e.kind == "fp16") upload_from_entry(e.name, bW16, w_dst_off[e.name]);
            else if (e.kind == "i8w") {
                if (e.name.rfind("b", 0) == 0) {
                    int li = std::stoi(e.name.substr(1, e.name.find('.') - 1));
                    const char* suf[6] = {"qkv.w","selfout.w","cq.w","crossout.w","ff1.w","ff2.w"};
                    int si = 0; for (int s = 0; s < 6; ++s) if (e.name == "b" + std::to_string(li) + "." + suf[s]) si = s;
                    if (li < host_stream_layers) {
                        uint64_t hoff = (uint64_t)li * layer_i8_stride + layer_rel_off[si];
                        _fseeki64(wf, (long long)e.off, SEEK_SET);
                        if (fread((char*)bHostStreamW.mapped + hoff, 1, (size_t)e.bytes, wf) != (size_t)e.bytes) throw std::runtime_error("Short read host stream layer");
                    } else upload_from_entry(e.name, i8Layer[li], layerI8ByteOff[li][si]);
                } else upload_from_entry(e.name, i8Lq, lq_i8_dst_off[e.name]);
            }
        }
        fclose(wf);
        if (host_stream_layers > 0) { VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; mr.memory = bHostStreamW.m; mr.size = VK_WHOLE_SIZE; vkFlushMappedMemoryRanges(ctx.dev, 1, &mr); }
        fprintf(stderr, "[vk] weight upload phase complete.\n");

        // Noise into fArena.
        std::string noise_path = pack_dir + "/noise_fp32.bin";
        FILE* nf = fopen(noise_path.c_str(), "rb"); if (!nf) throw std::runtime_error("Cannot open noise_fp32.bin");
        upload_slice(bF32, noise_dst_off, 0, noise_bytes, nf); fclose(nf);
        fOff["__noise"] = noise_f_elem_off;
        ctx.free_buf(st); vkDestroyCommandPool(ctx.dev, cp, nullptr);

        // LQ BF16 input raw.
        std::string lq_path = pack_dir + "/lq_video_bf16.bin";
        auto lq_raw = mv_read_file(lq_path); bLq = ctx.alloc(lq_raw.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false); ctx.upload(bLq, lq_raw.data(), lq_raw.size());
        if (!scales32_dir.empty()) {
            auto sraw = mv_read_file(scales32_dir + "/vk_scales_f32.bin");
            bScaleF32 = ctx.alloc(sraw.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false); ctx.upload(bScaleF32, sraw.data(), sraw.size());
            std::ifstream sm(scales32_dir + "/vk_scales_f32.txt"); std::string key; uint64_t off; int n_sc = 0;
            while (sm >> key >> off) { scaleOffHalf[key] = off; ++n_sc; }
            fprintf(stderr, "[vk] loaded %d FP32 scale overrides\n", n_sc);
        }
    }

    void alloc_runtime_and_meta() {
        precompute_meta();
        bMeta = ctx.alloc(meta_all.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false); ctx.upload(bMeta, meta_all.data(), meta_all.size() * 4);
        uint32_t S = 7264;
        hHidden = ctx.alloc((uint64_t)S * 3072 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        hNorm = ctx.alloc((uint64_t)S * 3072 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        hQkv = ctx.alloc((uint64_t)S * 14336 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        hQrot = ctx.alloc((uint64_t)S * 3072 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        hKsp = ctx.alloc((uint64_t)S * 3072 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        hAttn = ctx.alloc((uint64_t)S * 3072 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        hLqOut = ctx.alloc((uint64_t)S * 3072 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        hPatchA = ctx.alloc((uint64_t)S * 192 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        hIm2col = ctx.alloc(1024ULL * 73728ULL * 2ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        bConv1 = ctx.alloc(16ULL * 4800ULL * 2048ULL * 2ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        hDiTCtx = ctx.alloc(2ULL * CTX_V_HALF_OFF * 2ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        hLatents = ctx.alloc(48ULL * 16ULL * 60ULL * 80ULL * 2ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        bOutU8 = ctx.alloc(h_out_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        fdSmall = ctx.alloc(60 * MH * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);

        // KV capacities identical to CUDA executor.
        std::map<std::string, int> rec = {{"none",0},{"recent_1",1},{"recent_2",2},{"recent_4",4},{"anchor",0},{"recent_2_anchor",2},{"recent_4_anchor",4}};
        for (int i = 0; i < 30; ++i) {
            int cap = rec[actions[i]] + (actions[i].find("anchor") != std::string::npos ? 2 : 0);
            hasCap[i] = cap > 0 ? 1 : 0;
            if (cap > 0) { kvK[i] = ctx.alloc((uint64_t)cap * 1200 * 3072 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false); kvV[i] = ctx.alloc((uint64_t)cap * 1200 * 3072 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false); }
        }
        for (int i = 0; i < 12; ++i) { fdBk[i] = ctx.alloc((uint64_t)4800 * 128 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false); fdBv[i] = ctx.alloc((uint64_t)4800 * 128 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false); }
        for (int i = 0; i < 2; ++i) { fdRk[i] = ctx.alloc((uint64_t)4 * 4800 * 128 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false); fdRv[i] = ctx.alloc((uint64_t)4 * 4800 * 128 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false); }

        rec_pool = ctx.make_cmd_pool();
        const char* names[] = {
            "m_i8_gemm","m_f16_gemm","m_attn2_d128","m_attn2_d64","aux_ln_mod","aux_rms","aux_elem","aux_patchify","aux_dit_q_prep",
            "aux_commit_dit","aux_dit_unpatch","aux_conv1_im2col","aux_conv2_im2col","aux_conv_norm_silu","aux_fd_latent_prep","aux_fd_stem_input",
            "aux_fd_early_pack","aux_fd_kv_norm","aux_fd_q_rope","aux_fd_context","aux_fd_commit","aux_fd_tp_add","aux_fd_pixels","aux_dit_context"
        };
        for (const char* n : names) pipes[n] = ctx.make_pipeline(spv_dir + "/" + n + ".spv");
    }

    void load_all_pipelines_only() { alloc_runtime_and_meta(); }

    static std::pair<int, int> endpoints(int seen, int chunk_len, int stride) {
        int next = ((seen + stride - 1) / stride) * stride, last = ((seen + chunk_len - 1) / stride) * stride;
        return {next, last};
    }

    void record_lq_step(VkCommandBuffer cb, int step, int& lq_s1, int& conv1_seen, int& lq_out_rows) {
        int span = 1200, rgb_len = (step == 0) ? 21 : 8;
        auto e1 = endpoints(lq_s1, rgb_len, 2);
        int base_e1 = e1.first, num1 = (e1.second - e1.first) / 2 + 1, m1 = num1 * 4800;
        for (int m0 = 0; m0 < m1; m0 += 1024) {
            int mc = std::min(1024, m1 - m0);
            run_cb(cb, "aux_conv1_im2col", {{1, hIm2col}, {8, bLq}}, {(uint32_t)m0, (uint32_t)mc, 61, 960, 1280, (uint32_t)base_e1}, (uint32_t)((mc * 27648 + 255) / 256));
            gemm_i8(cb, hIm2col, 0, i8Lq, (uint32_t)lqI8Off.at("lq1.w"), (uint32_t)scaleOffHalf.at("lq1.w.sc"), hQkv, 0, mc, 2048, 27648, (uint32_t)fOff.at("lq1.b"), true, 0);
            run_cb(cb, "aux_conv_norm_silu", {{0, hQkv}, {1, bConv1}, {6, bF32}}, {(uint32_t)mc, 2048, (uint32_t)((base_e1 / 2) * 4800 + m0), 16, (uint32_t)fOff.at("lq1.norm"), 0, 0}, (uint32_t)mc);
        }
        lq_s1 += rgb_len;
        auto e2 = endpoints(conv1_seen, num1, 2);
        int base_e2 = e2.first, num2 = (e2.second - e2.first) / 2 + 1;
        int expected_qt = (step == 0) ? 6 : 2; if (num2 != expected_qt) throw std::runtime_error("LQ frame mismatch");
        int m2 = num2 * span;
        for (int m0 = 0; m0 < m2; m0 += 1024) {
            int mc = std::min(1024, m2 - m0);
            run_cb(cb, "aux_conv2_im2col", {{0, bConv1}, {1, hIm2col}}, {(uint32_t)m0, (uint32_t)mc, (uint32_t)base_e2, 16}, (uint32_t)((mc * 73728 + 255) / 256));
            gemm_i8(cb, hIm2col, 0, i8Lq, (uint32_t)lqI8Off.at("lq2.w"), (uint32_t)scaleOffHalf.at("lq2.w.sc"), hQkv, 0, mc, 3072, 73728, (uint32_t)fOff.at("lq2.b"), true, 0);
            run_cb(cb, "aux_conv_norm_silu", {{0, hQkv}, {1, hNorm}, {6, bF32}}, {(uint32_t)mc, 3072, (uint32_t)m0, 0, (uint32_t)fOff.at("lq2.norm"), 0, 0}, (uint32_t)mc);
        }
        conv1_seen += num1;
        gemm_i8(cb, hNorm, 0, i8Lq, (uint32_t)lqI8Off.at("lqout.w"), (uint32_t)scaleOffHalf.at("lqout.w.sc"), hLqOut, 0, m2, 3072, 3072, (uint32_t)fOff.at("lqout.b"), true, 0);
        lq_out_rows = m2;
    }

    void record_dit_step(int step, int& lq_s1, int& conv1_seen, int& latent_offset) {
        int qt = (step == 0) ? 6 : 2, span = 1200, n_tok = qt * span;
        uint32_t noise_noff[6] = {0}; for (int i = 1; i < 6; ++i) noise_noff[i] = noise_noff[i - 1] + (i == 1 ? 48u * 6u * 60u * 80u : 48u * 2u * 60u * 80u);
        // Front command buffer: LQ + initial patch/SR/adds.
        {
            VkCommandBuffer cb = ctx.alloc_cmd(rec_pool, true);
            int lq_rows = 0; record_lq_step(cb, step, lq_s1, conv1_seen, lq_rows);
            uint32_t noff_val = noise_noff[step] + (uint32_t)fOff.at("__noise");
            run_cb(cb, "aux_patchify", {{1, hPatchA}, {6, bF32}}, {(uint32_t)qt, 0, (uint32_t)qt, 60, 80, 0, noff_val, 0}, (uint32_t)((n_tok * 192 + 255) / 256));
            gemm_f16(cb, hPatchA, 0, "patch.w", hHidden, 0, n_tok, 3072, 192, "patch.b", 0);
            uint32_t t_off = (step == 0) ? 0 : (uint32_t)(latent_offset - 2), mode = (step == 0) ? 2u : 1u;
            run_cb(cb, "aux_patchify", {{0, hLatents}, {1, hPatchA}}, {(uint32_t)qt, t_off, 16, 60, 80, mode, 0, 0}, (uint32_t)((n_tok * 192 + 255) / 256));
            gemm_f16(cb, hPatchA, 0, "patch.w", hQrot, 0, n_tok, 3072, 192, "patch.b", 0);
            gemm_f16(cb, hQrot, 0, "sr.w", hAttn, 0, n_tok, 3072, 3072, "sr.b", 0);
            elem_add(cb, hHidden, 0, hLqOut, 0, hNorm, 0, (uint64_t)n_tok * 3072);
            elem_add(cb, hNorm, 0, hAttn, 0, hHidden, 0, (uint64_t)n_tok * 3072);
            ctx.end_cmd(cb); cb_lq_front[step] = cb;
        }
        // Layer pairs: 2 layers per command buffer (small, TDR-safe).
        for (int l0 = 0; l0 < 30; l0 += 1) {
            VkCommandBuffer cb = ctx.alloc_cmd(rec_pool, true);
            int l1 = std::min(30, l0 + 1);
            for (int li = l0; li < l1; ++li) {
                LayerStep st = ls_info[step][li];
                uint32_t mb = (uint32_t)((step * 30 + li) * 64);
                std::string p = "b" + std::to_string(li) + ".";
                uint32_t mo = (uint32_t)fOff.at(p + "mod");
                ln_mod(cb, hHidden, hNorm, n_tok, 2, 0, 0, mo + 0, mo + 3072);
                bool from_slot = false; MBuf lwb = layer_slot_copy(cb, li, from_slot);
                gemm_i8(cb, hNorm, 0, lwb, (uint32_t)(from_slot ? layer_rel_off[0] : layerI8ByteOff[li][0]), (uint32_t)scaleOffHalf.at(p + "qkv.w.sc"), hQkv, 0, n_tok, 9216, 3072, (uint32_t)fOff.at(p + "qkv.b"), true, 0);
                uint32_t nq_o = (uint32_t)fOff.at(p + "nq"), nk_o = (uint32_t)fOff.at(p + "nk"), spc = (uint32_t)fOff.at("spatial.cos"), sps = (uint32_t)fOff.at("spatial.sin"), tmc = (uint32_t)fOff.at("temporal.cos"), tms = (uint32_t)fOff.at("temporal.sin");
                run_cb(cb, "aux_dit_q_prep", {{0, hQkv}, {1, hQrot}, {2, hKsp}, {6, bF32}, {8, bMeta}}, {(uint32_t)n_tok, (uint32_t)span, nq_o, nk_o, spc, sps, tmc, tms, mb}, (uint32_t)n_tok);
                MBuf pk = hasCap[li] ? kvK[li] : ctx.dummy, pv = hasCap[li] ? kvV[li] : ctx.dummy;
                run_cb(cb, "aux_dit_context", {{0, pk}, {1, pv}, {2, hKsp}, {3, hQkv}, {4, hDiTCtx}, {5, hDiTCtx}, {6, bF32}, {8, bMeta}},
                       {(uint32_t)st.ppast, 30, 40, 40, mb + 8, tmc, tms, 0, CTX_V_HALF_OFF, (uint32_t)span}, (uint32_t)(st.num_planes * 30 * 40));
                uint32_t ap[24] = {0}; ap[0] = 1; ap[1] = qt; ap[2] = 30; ap[3] = 40; ap[4] = 40; ap[5] = (uint32_t)st.num_planes; ap[6] = 24; ap[7] = 22; ap[8] = 40;
                ap[10] = 3072; ap[11] = 3072; ap[16] = 0; ap[17] = CTX_V_HALF_OFF; ap[18] = 3072; ap[19] = 0;
                run_cb(cb, "m_attn2_d128", {{0, hQrot}, {1, hDiTCtx}, {2, hDiTCtx}, {5, hAttn}}, std::vector<uint32_t>(ap, ap + 24), (uint32_t)((n_tok + 15) / 16), 24);
                if (st.sel_size > 0 && hasCap[li]) {
                    run_cb(cb, "aux_commit_dit", {{0, kvK[li]}, {1, kvV[li]}, {2, hKsp}, {3, hQkv}, {4, hDiTCtx}, {5, hDiTCtx}, {8, bMeta}},
                           {(uint32_t)st.sel_size, (uint32_t)span, mb + 24, 0u, (uint32_t)(6u * 1200u * 3072u)}, (uint32_t)(st.sel_size * span));
                    uint64_t cb_bytes = (uint64_t)st.sel_size * span * 3072 * 2ULL;
                    copy_dev(cb, hDiTCtx, 0, kvK[li], 0, cb_bytes);
                    copy_dev(cb, hDiTCtx, (uint64_t)6u * 1200u * 3072u * 2ULL, kvV[li], 0, cb_bytes);
                }
                gemm_i8(cb, hAttn, 0, lwb, (uint32_t)(from_slot ? layer_rel_off[1] : layerI8ByteOff[li][1]), (uint32_t)scaleOffHalf.at(p + "selfout.w.sc"), hLqOut, 0, n_tok, 3072, 3072, (uint32_t)fOff.at(p + "selfout.b"), true, 0);
                elem_gate(cb, hHidden, 0, hLqOut, 0, hHidden, 0, mo + 2 * 3072, n_tok, 3072);
                ln_mod(cb, hHidden, hNorm, n_tok, 1, (uint32_t)fOff.at(p + "ln2w"), (uint32_t)fOff.at(p + "ln2b"));
                gemm_i8(cb, hNorm, 0, lwb, (uint32_t)(from_slot ? layer_rel_off[2] : layerI8ByteOff[li][2]), (uint32_t)scaleOffHalf.at(p + "cq.w.sc"), hQrot, 0, n_tok, 3072, 3072, (uint32_t)fOff.at(p + "cq.b"), true, 0);
                rms(cb, hQrot, hNorm, n_tok, 3072, 3072, 3072, 1e-6f, (uint32_t)fOff.at(p + "cnq"));
                uint32_t cp[24] = {0}; cp[0] = 0; cp[1] = qt; cp[2] = 30; cp[3] = 40; cp[4] = 40; cp[5] = 1; cp[6] = 24; cp[7] = 22; cp[8] = 40; cp[9] = 512;
                cp[10] = 3072; cp[11] = 3072; cp[15] = 0; cp[16] = (uint32_t)w16OffHalf.at(p + "crossk"); cp[17] = (uint32_t)w16OffHalf.at(p + "crossv"); cp[18] = 3072; cp[19] = 0;
                run_cb(cb, "m_attn2_d128", {{0, hNorm}, {1, bW16}, {2, bW16}, {5, hAttn}}, std::vector<uint32_t>(cp, cp + 24), (uint32_t)((n_tok + 15) / 16), 24);
                gemm_i8(cb, hAttn, 0, lwb, (uint32_t)(from_slot ? layer_rel_off[3] : layerI8ByteOff[li][3]), (uint32_t)scaleOffHalf.at(p + "crossout.w.sc"), hLqOut, 0, n_tok, 3072, 3072, (uint32_t)fOff.at(p + "crossout.b"), true, 0);
                elem_add(cb, hHidden, 0, hLqOut, 0, hHidden, 0, (uint64_t)n_tok * 3072);
                ln_mod(cb, hHidden, hNorm, n_tok, 2, 0, 0, mo + 3 * 3072, mo + 4 * 3072);
                gemm_i8(cb, hNorm, 0, lwb, (uint32_t)(from_slot ? layer_rel_off[4] : layerI8ByteOff[li][4]), (uint32_t)scaleOffHalf.at(p + "ff1.w.sc"), hQkv, 0, n_tok, 14336, 3072, (uint32_t)fOff.at(p + "ff1.b"), true, 1);
                gemm_i8(cb, hQkv, 0, lwb, (uint32_t)(from_slot ? layer_rel_off[5] : layerI8ByteOff[li][5]), (uint32_t)scaleOffHalf.at(p + "ff2.w.sc"), hLqOut, 0, n_tok, 3072, 14336, (uint32_t)fOff.at(p + "ff2.b"), true, 0);
                elem_gate(cb, hHidden, 0, hLqOut, 0, hHidden, 0, mo + 5 * 3072, n_tok, 3072);
            }
            ctx.end_cmd(cb); cb_dit_layers[step].push_back(cb);
        }
        // Tail command buffer: output norm, projout, unpatch.
        {
            VkCommandBuffer cb = ctx.alloc_cmd(rec_pool, true);
            ln_mod(cb, hHidden, hNorm, n_tok, 2, 0, 0, (uint32_t)fOff.at("out.shift"), (uint32_t)fOff.at("out.scale"));
            gemm_f16(cb, hNorm, 0, "projout.w", hLqOut, 0, n_tok, 192, 3072, "projout.b", 0);
            run_cb(cb, "aux_dit_unpatch", {{0, hLqOut}, {1, hLatents}, {6, bF32}}, {(uint32_t)qt, (uint32_t)latent_offset, 4800, 60, 80, noise_noff[step] + (uint32_t)fOff.at("__noise")}, (uint32_t)((48 * qt * 4800 + 255) / 256));
            ctx.end_cmd(cb); cb_tail[step] = cb;
        }
        latent_offset += qt;
    }

    void fd_block(VkCommandBuffer cb, bool backbone, int layer_idx, MBuf hbuf, int QT, int Pprev) {
        int cur_planes = backbone ? 1 : 4, rows = QT * fspan_, cur_tokens = cur_planes * fspan_;
        std::string p = std::string(backbone ? "fdb." : "fdr.") + std::to_string(layer_idx) + ".";
        MBuf ck = backbone ? fdBk[layer_idx] : fdRk[layer_idx], cv = backbone ? fdBv[layer_idx] : fdRv[layer_idx];
        rms(cb, hbuf, hNorm, rows, 512, 512, 512, 1e-5f, (uint32_t)fOff.at(p + "anorm"));
        gemm_f16(cb, hNorm, 0, p + "qkv.w", hQkv, 0, rows, 768, 512, p + "qkv.b", 0);
        run_cb(cb, "aux_fd_kv_norm", {{0, hQkv}, {1, hQkv}, {6, bF32}}, {(uint32_t)rows, fbits(1e-5f), (uint32_t)fOff.at(p + "kn"), (uint32_t)fOff.at(p + "vn")}, (uint32_t)rows);
        run_cb(cb, "aux_fd_q_rope", {{0, hQkv}, {1, hQrot}, {6, bF32}}, {(uint32_t)rows, fspan_, (uint32_t)Pprev, (uint32_t)fOff.at("fd.rope.cos"), (uint32_t)fOff.at("fd.rope.sin"), 0, 0}, (uint32_t)rows);
        run_cb(cb, "aux_fd_context", {{0, ck}, {1, cv}, {2, hQkv}, {3, hDiTCtx}, {4, hDiTCtx}, {6, bF32}},
               {(uint32_t)Pprev, 60, 80, 96, (uint32_t)fOff.at("fd.rope.cos"), (uint32_t)fOff.at("fd.rope.sin"), 0, (uint32_t)(8 * 60 * 96 * 128)}, (uint32_t)((Pprev + cur_planes) * 60 * 96));
        // FD self attention mode 2 on hDiTCtx: ctxK at half offset 0, ctxV at half offset 8*60*96*128? Keep both in separate small region of hDiTCtx with explicit offsets:
        // hDiTCtx ctxK written via p6 offset=0, ctxV via p7 offset (above passed 8*60*96*128).
        uint32_t fp[24] = {0}; fp[0] = 2; fp[1] = QT; fp[2] = 60; fp[3] = 80; fp[4] = 96; fp[5] = (uint32_t)(Pprev + cur_planes); fp[6] = 8; fp[7] = 24; fp[8] = 24;
        fp[10] = 512; fp[11] = 512; fp[16] = 0; fp[17] = (uint32_t)(8 * 60 * 96 * 128); fp[18] = 128; fp[19] = 0;
        run_cb(cb, "m_attn2_d64", {{0, hQrot}, {1, hDiTCtx}, {2, hDiTCtx}, {5, hAttn}}, std::vector<uint32_t>(fp, fp + 24), (uint32_t)((QT * 4800 + 15) / 16), 8);
        gemm_f16(cb, hAttn, 0, p + "ao.w", hLqOut, 0, rows, 512, 512, p + "ao.b", 0); // proj aliases hLqOut in FD
        elem_add(cb, hbuf, 0, hLqOut, 0, hbuf, 0, (uint64_t)rows * 512);
        rms(cb, hbuf, hNorm, rows, 512, 512, 512, 1e-5f, (uint32_t)fOff.at(p + "fnorm"));
        gemm_f16(cb, hNorm, 0, p + "gu.w", bConv1, 0, rows, 4096, 512, p + "gu.b", 0); // gu temp in bConv1
        run_cb(cb, "aux_elem", {{0, bConv1}, {2, hIm2col}}, {2, (uint32_t)rows, 2048, 0, 0, 0, 0}, (uint32_t)((rows * 2048 + 255) / 256)); // swiglu into hIm2col (ff1)
        gemm_f16(cb, hIm2col, 0, p + "down.w", hLqOut, 0, rows, 512, 2048, p + "down.b", 0);
        elem_add(cb, hbuf, 0, hLqOut, 0, hbuf, 0, (uint64_t)rows * 512);
        run_cb(cb, "aux_fd_commit", {{0, hQkv}, {1, ck}, {2, cv}}, {(uint32_t)cur_tokens, 0, 0, 0}, (uint32_t)((cur_tokens * 128 + 255) / 256));
    }

    static constexpr int fspan_ = 4800;
    void record_fd_step(int t) {
        const uint32_t early_off = FD_EARLY * (uint32_t)MH, late_off = FD_LATE * (uint32_t)MH, stem_feat_off = FD_STEM_FEAT * (uint32_t)MH;
        const uint32_t early_in_off = FD_EARLY_IN * (uint32_t)MH, lat_off = FD_LAT * (uint32_t)MH, stem_in_off = FD_STEM_IN * (uint32_t)MH, tp_off = FD_TP * (uint32_t)MH;
        int pp_b = (t == 0) ? 0 : 1, pp_r = (t == 0) ? 0 : 4;
        cb_fd_parts[t].resize(4, VK_NULL_HANDLE);
        for (int part = 0; part < 4; ++part) {
            VkCommandBuffer cb = ctx.alloc_cmd(rec_pool, true);
            if (part == 0) {
                run_cb(cb, "aux_fd_latent_prep", {{0, hLatents}, {1, fdSmall}, {6, bF32}}, {(uint32_t)t, 60, 80, (uint32_t)fOff.at("fd.mean"), (uint32_t)fOff.at("fd.std"), 0, lat_off}, (uint32_t)((4800 * 48 + 255) / 256));
                run_cb(cb, "aux_fd_stem_input", {{1, fdSmall}, {8, bLq}}, {(uint32_t)t, 60, 80, 0, stem_in_off}, (uint32_t)((4 * 4800 * 768 + 255) / 256));
                gemm_f16(cb, fdSmall, stem_in_off, "fd.lr_stem.w", fdSmall, stem_feat_off, 4 * 4800, 48, 768, "fd.lr_stem.b", 0);
                run_cb(cb, "aux_fd_early_pack", {{0, fdSmall}, {1, fdSmall}}, {4800, stem_feat_off, early_in_off}, (uint32_t)((4800 * 192 + 255) / 256));
                gemm_f16(cb, fdSmall, early_in_off, "fd.lr_early.w", fdSmall, early_off, 4800, 512, 192, "", 0);
                gemm_f16(cb, fdSmall, stem_feat_off, "fd.lr_late.w", fdSmall, late_off, 4 * 4800, 512, 48, "", 0);
                gemm_f16(cb, fdSmall, lat_off, "fd.latent_proj.w", hAttn, 0, 4800, 512, 48, "fd.latent_proj.b", 0);
                elem_add(cb, hAttn, 0, fdSmall, early_off, hHidden, 0, (uint64_t)4800 * 512);
            } else if (part == 1) { for (int i = 0; i < 6; ++i) fd_block(cb, true, i, hHidden, 1, pp_b); }
            else if (part == 2) { for (int i = 6; i < 12; ++i) fd_block(cb, true, i, hHidden, 1, pp_b); }
            else {
                gemm_f16(cb, hHidden, 0, "fd.tp.w", fdSmall, tp_off, 4800, 2048, 512, "fd.tp.b", 0);
                run_cb(cb, "aux_fd_tp_add", {{0, fdSmall}, {1, fdSmall}, {2, hHidden}}, {4800, tp_off, late_off, 0}, (uint32_t)((4 * 4800 * 512 + 255) / 256));
                for (int i = 0; i < 2; ++i) fd_block(cb, false, i, hHidden, 4, pp_r);
                gemm_f16(cb, hHidden, 0, "fd.sp0.w", bConv1, 0, 4 * 4800, 2048, 512, "fd.sp0.b", 2);
                gemm_f16(cb, bConv1, 0, "fd.sp2.w", hQkv, 0, 4 * 4800, 768, 2048, "fd.sp2.b", 0);
                run_cb(cb, "aux_fd_pixels", {{0, hQkv}, {8, bOutU8}}, {(uint32_t)t, 60, 80, 1280, (uint32_t)(t == 0 ? 0 : (4 * t - 3) * (60 * 16 * 1280 * 3) / 4)}, (uint32_t)((((t == 0) ? 1 : 4) * 60 * 16 * 1280 * 3 / 4 + 255) / 256));
            }
            ctx.end_cmd(cb); cb_fd_parts[t][part] = cb;
        }
    }

    void record_model() {
        int lq_s1 = 0, conv1_seen = 0, latent_offset = 0;
        for (int step = 0; step < 6; ++step) record_dit_step(step, lq_s1, conv1_seen, latent_offset);
        for (int t = 0; t < 16; ++t) record_fd_step(t);

        // Timestamp command buffers.
        ts_begin = ctx.alloc_cmd(rec_pool, false);
        vkCmdWriteTimestamp(ts_begin, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
        ctx.end_cmd(ts_begin);
        ts_end = ctx.alloc_cmd(rec_pool, false);
        vkCmdWriteTimestamp(ts_end, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
        ctx.end_cmd(ts_end);
    }

    void record_copy_cb(int idx) {
        VkCommandBuffer cb = ctx.alloc_cmd(rec_pool, true);
        MVContext::barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferCopy bc{0, 0, (VkDeviceSize)h_out_bytes}; vkCmdCopyBuffer(cb, bOutU8.b, host_out[idx].b, 1, &bc);
        MVContext::barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
        ctx.end_cmd(cb); cb_d2h[idx] = cb;
    }

    std::vector<VkCommandBuffer> model_cmd_list() const {
        std::vector<VkCommandBuffer> v;
        for (int st = 0; st < 6; ++st) { v.push_back(cb_lq_front[st]); for (auto c : cb_dit_layers[st]) v.push_back(c); v.push_back(cb_tail[st]); }
        for (int t = 0; t < 16; ++t) for (auto c : cb_fd_parts[t]) v.push_back(c);
        return v;
    }
};

int main(int argc, char** argv) {
    try {
        std::string spv_dir = "spv", model_dir = ".", pack_dir = ".", out_dir = "vk_out", scales32_dir = "", weights_bin = "vk_b1_weights_g128_lqi8.bin";
        int warmups = 2, runs = 5, budget_mib = 8192, host_stream_layers = 20, sync_batch = 8; bool debug_latents = false, probe_stages = false, probe_l0 = false; int probe_li = 29; bool probe_fd = false; bool dump_lq = false; bool dump_l0 = false; int dump_li_vk = 0; std::string fd_only_f16;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i]; auto nx = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
            if (a == "--spv-dir") spv_dir = nx(); else if (a == "--model-dir") model_dir = nx(); else if (a == "--pack-dir") pack_dir = nx();
            else if (a == "--out-dir") out_dir = nx(); else if (a == "--warmups") warmups = std::stoi(nx()); else if (a == "--runs") runs = std::stoi(nx());
            else if (a == "--budget-mib") budget_mib = std::stoi(nx()); else if (a == "--scales32-dir") scales32_dir = nx(); else if (a == "--weights-bin") weights_bin = nx(); else if (a == "--debug-latents") debug_latents = true; else if (a == "--host-stream-layers") host_stream_layers = std::stoi(nx()); else if (a == "--sync-batch") sync_batch = std::stoi(nx()); else if (a == "--probe-stages") probe_stages = true; else if (a == "--probe-layer0") probe_l0 = true; else if (a == "--probe-layer-idx") { probe_l0 = true; probe_li = std::stoi(nx()); } else if (a == "--probe-fd") probe_fd = true; else if (a == "--dump-lq-vk") dump_lq = true; else if (a == "--dump-layer0-vk") dump_l0 = true; else if (a == "--dump-li-vk") { dump_l0 = true; dump_li_vk = std::stoi(nx()); } else if (a == "--fd-only-f16") fd_only_f16 = nx();
            else { fprintf(stderr, "Unknown arg %s\n", a.c_str()); return 2; }
        }
        double t_start = mv_now_s();
        B1Engine e; e.spv_dir = spv_dir; e.model_dir = model_dir; e.pack_dir = pack_dir; e.out_dir = out_dir;
        e.ctx.init(""); e.host_stream_layers = host_stream_layers; e.sync_batch = sync_batch; e.scales32_dir = scales32_dir; e.weights_bin_name = weights_bin;
        e.load_manifest_and_weights();
        e.load_all_pipelines_only();
        double t_loaded = mv_now_s();
        fprintf(stderr, "[vk] loaded weights and allocated buffers in %.2fs device-local cur=%.3f GiB peak=%.3f GiB\n", t_loaded - t_start, e.ctx.dev_bytes_cur / 1073741824.0, e.ctx.dev_bytes_peak / 1073741824.0);

        VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 2;
        MVK(vkCreateQueryPool(e.ctx.dev, &qpi, nullptr, &e.qpool));

        if (debug_latents) {
            // Preallocate host destination and command pool before any model execution (avoid vkAllocateMemory during run).
            MBuf dbgH = e.ctx.alloc(std::max<uint64_t>(e.h_out_bytes, 48ULL * 16ULL * 60ULL * 80ULL * 2ULL), VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
            VkCommandPool cp = e.ctx.make_cmd_pool();
            auto dl_pre = [&](MBuf& src, uint64_t bytes, const std::string& fn) {
                VkCommandBuffer cb = e.ctx.alloc_cmd(cp, true);
                MVContext::barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                VkBufferCopy bc{0, 0, (VkDeviceSize)bytes}; vkCmdCopyBuffer(cb, src.b, dbgH.b, 1, &bc);
                e.ctx.end_cmd(cb);
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
                MVK(vkQueueSubmit(e.ctx.queue, 1, &si, VK_NULL_HANDLE)); MVK(vkQueueWaitIdle(e.ctx.queue));
                VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; mr.memory = dbgH.m; mr.size = VK_WHOLE_SIZE; vkInvalidateMappedMemoryRanges(e.ctx.dev, 1, &mr);
                std::ofstream f(fn, std::ios::binary); f.write((const char*)dbgH.mapped, (std::streamsize)bytes);
                vkFreeCommandBuffers(e.ctx.dev, cp, 1, &cb);
            };
            e.record_model();
            auto run_in_batches = [&](std::vector<VkCommandBuffer> lst, int batch) {
                for (size_t i = 0; i < lst.size(); i += batch) {
                    size_t n = std::min<size_t>(batch, lst.size() - i);
                    std::vector<VkCommandBuffer> sub(lst.begin() + i, lst.begin() + i + n);
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = (uint32_t)sub.size(); si.pCommandBuffers = sub.data();
                    MVK(vkQueueSubmit(e.ctx.queue, 1, &si, VK_NULL_HANDLE)); MVK(vkQueueWaitIdle(e.ctx.queue));
                }
            };
            for (int st = 0; st < 6; ++st) {
                std::vector<VkCommandBuffer> l; l.push_back(e.cb_lq_front[st]); for (auto c : e.cb_dit_layers[st]) l.push_back(c); l.push_back(e.cb_tail[st]);
                double t0 = mv_now_s(); run_in_batches(l, 2);
                fprintf(stderr, "[vk] step %d wall=%.3fs\n", st, mv_now_s() - t0);
                dl_pre(e.hLatents, 48ULL * 16ULL * 60ULL * 80ULL * 2ULL, out_dir + "/latents_after_step" + std::to_string(st) + ".f16");
            }
            double td0 = mv_now_s();
            std::vector<VkCommandBuffer> fl; for (int t = 0; t < 16; ++t) for (auto c : e.cb_fd_parts[t]) fl.push_back(c);
            run_in_batches(fl, 2);
            fprintf(stderr, "[vk] FD all steps wall=%.3fs\n", mv_now_s() - td0);
            dl_pre(e.bOutU8, e.h_out_bytes, out_dir + "/debug_out0.u8");
            fprintf(stderr, "[vk] debug done\n");
            return 0;
        }

        if (probe_stages) {
            MBuf dbgH = e.ctx.alloc(256ULL * 1024 * 1024, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
            VkCommandPool cp = e.ctx.make_cmd_pool();
            auto dump_stats = [&](MBuf& b, uint64_t elems, const char* label, uint64_t elem_off) {
                uint64_t bytes = std::min<uint64_t>(elems * 2, 256ULL * 1024 * 1024);
                VkCommandBuffer cb = e.ctx.alloc_cmd(cp, true);
                VkBufferCopy bc{elem_off * 2, 0, (VkDeviceSize)bytes}; vkCmdCopyBuffer(cb, b.b, dbgH.b, 1, &bc);
                e.ctx.end_cmd(cb); e.ctx.submit_wait(cb);
                VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; mr.memory = dbgH.m; mr.size = VK_WHOLE_SIZE; vkInvalidateMappedMemoryRanges(e.ctx.dev, 1, &mr);
                const uint16_t* u = (const uint16_t*)dbgH.mapped; uint64_t nvals = bytes / 2;
                uint64_t nonfin = 0; double suma = 0.0, mn = 1e30, mx = -1e30;
                for (uint64_t i = 0; i < nvals; ++i) {
uint16_t hh=u[i]; uint32_t sgn=(uint32_t)(hh&0x8000u)<<16, ee=(hh>>10)&0x1fu, mm=hh&0x3ffu, ff=0; float v=0.0f;
                    if(ee==0u){ v=(float)mm*5.9604644775390625e-8f; if(sgn) v=-v; } else { ff=sgn|((ee+112u)<<23)|(mm<<13); memcpy(&v,&ff,4); }
                    if (!std::isfinite(v)) { ++nonfin; continue; }
                    double av = std::fabs((double)v); suma += av; if (v < mn) mn = v; if (v > mx) mx = v;
                }
                fprintf(stderr, "[stat] %-22s n=%llu nonfin=%llu mean_abs=%.5f min=%.4f max=%.4f\n", label, (unsigned long long)nvals, (unsigned long long)nonfin, suma / (double)nvals, mn, mx);
            };
            e.record_model(); // records cb_lq_front, per-layer-pair cbs, cb_tail, fd parts (uses own rec_pool)
            auto submit_one = [&](VkCommandBuffer cb) {
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
                MVK(vkQueueSubmit(e.ctx.queue, 1, &si, VK_NULL_HANDLE)); MVK(vkQueueWaitIdle(e.ctx.queue));
            };
            submit_one(e.cb_lq_front[0]);
            dump_stats(e.hLqOut, 7200ULL * 3072ULL, "step0 lq_out", 0);
            dump_stats(e.hHidden, 7200ULL * 3072ULL, "step0 front hidden", 0);
            // cb_dit_layers[0] are pairs of 2 layers -> run layer pairs and dump after each pair (and locate layer0 hidden by running pair0 once)
            for (int pi = 0; pi < 30; ++pi) {
                submit_one(e.cb_dit_layers[0][pi]);
                std::string lab = "after layer " + std::to_string(pi);
                dump_stats(e.hHidden, 7200ULL * 3072ULL, lab.c_str(), 0);
                uint64_t nb = 256ULL * 3072ULL * 2ULL;
                VkCommandBuffer c2 = e.ctx.alloc_cmd(cp, true); VkBufferCopy b2{0, 0, (VkDeviceSize)nb}; vkCmdCopyBuffer(c2, e.hHidden.b, dbgH.b, 1, &b2); e.ctx.end_cmd(c2); e.ctx.submit_wait(c2);
                VkMappedMemoryRange mr2{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; mr2.memory = dbgH.m; mr2.size = VK_WHOLE_SIZE; vkInvalidateMappedMemoryRanges(e.ctx.dev, 1, &mr2);
                char fn[512]; snprintf(fn, sizeof(fn), "%s/h_%02d.f16", out_dir.c_str(), pi); FILE* ff = fopen(fn, "wb"); if (ff) { fwrite(dbgH.mapped, 1, nb, ff); fclose(ff); }
            }
            submit_one(e.cb_tail[0]);
            dump_stats(e.hLatents, 48ULL * 16ULL * 60ULL * 80ULL, "after unpatch latents", 0);
            // Also FD part 0 of t=0 then FD part 1 (first 6 backbone blocks)
            submit_one(e.cb_fd_parts[0][0]);
            dump_stats(e.fdSmall, 1024ULL * 512ULL, "fd early fdSmall", 0);
            dump_stats(e.hHidden, 4800ULL * 512ULL, "fd init hidden", 0);
            submit_one(e.cb_fd_parts[0][1]);
            dump_stats(e.hHidden, 4800ULL * 512ULL, "fd after bb0-5 hidden", 0);
            return 0;
        }

        if (probe_l0) {
            MBuf dbgH = e.ctx.alloc(256ULL * 1024 * 1024, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
            VkCommandPool cp = e.ctx.make_cmd_pool();
            auto dump_stats = [&](MBuf& b, uint64_t elems, const char* label, uint64_t elem_off = 0, bool is_float = false) {
                uint64_t bytes = std::min<uint64_t>(elems * (is_float ? 4 : 2), 256ULL * 1024 * 1024);
                VkCommandBuffer cb = e.ctx.alloc_cmd(cp, true);
                VkBufferCopy bc{elem_off * (is_float ? 4 : 2), 0, (VkDeviceSize)bytes}; vkCmdCopyBuffer(cb, b.b, dbgH.b, 1, &bc);
                e.ctx.end_cmd(cb); e.ctx.submit_wait(cb);
                VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; mr.memory = dbgH.m; mr.size = VK_WHOLE_SIZE; vkInvalidateMappedMemoryRanges(e.ctx.dev, 1, &mr);
                uint64_t nvals = bytes / (is_float ? 4 : 2), nonfin = 0; double suma = 0.0, mn = 1e30, mx = -1e30;
                for (uint64_t i = 0; i < nvals; ++i) {
                    float v; if (is_float) { memcpy(&v, (const uint8_t*)dbgH.mapped + i * 4, 4); } else {
                        uint16_t hh=((const uint16_t*)dbgH.mapped)[i]; uint32_t sgn=(uint32_t)(hh&0x8000u)<<16, ee=(hh>>10)&0x1fu, mm=hh&0x3ffu, ff=0;
                        if(ee==0u){ v=(float)mm*5.9604644775390625e-8f; if(sgn) v=-v; } else { ff=sgn|((ee+112u)<<23)|(mm<<13); memcpy(&v,&ff,4); }
                    }
                    if (!std::isfinite(v)) { ++nonfin; continue; }
                    double av = std::fabs((double)v); suma += av; if (v < mn) mn = v; if (v > mx) mx = v;
                }
                fprintf(stderr, "[stat] %-22s nonfin=%llu mean_abs=%.5f min=%.5f max=%.5f\n", label, (unsigned long long)nonfin, suma / (double)nvals, mn, mx);
                if (!is_float) { std::string fn = std::string(out_dir) + "/st_" + label; for (auto& ch : fn) if (ch == ' ') ch = '_'; std::ofstream of(fn + ".f16", std::ios::binary); of.write((const char*)dbgH.mapped, (std::streamsize)bytes); }
            };
            auto submit_cb = [&](VkCommandBuffer cb) { e.ctx.end_cmd(cb); e.ctx.submit_wait(cb); vkFreeCommandBuffers(e.ctx.dev, cp, 1, &cb); };
            auto run_done = [&](VkCommandBuffer cb) { e.ctx.submit_wait(cb); };
            // Dump FP32 scale and mod stats
            dump_stats(e.bScale, 20000, "qkv scales", e.scaleOffHalf.at("b" + std::to_string(probe_li) + ".qkv.w.sc"), false);
            dump_stats(e.bF32, 3072, "b mod row0 shift", e.fOff.at("b" + std::to_string(probe_li) + ".mod"), true);
            dump_stats(e.bF32, 3072, "b ln2w", e.fOff.at("b" + std::to_string(probe_li) + ".ln2w"), true);
            int lq_s1 = 0, conv1_seen = 0, latent_offset = 0;
            // Record front only by calling record_dit_step and using cb_lq_front[0] after recording all step0 (metadata static fine)
            e.record_dit_step(0, lq_s1, conv1_seen, latent_offset);
            run_done(e.cb_lq_front[0]);
            dump_stats(e.hLqOut, 7200ULL * 3072ULL, "LQ out", 0);
            dump_stats(e.hHidden, 7200ULL * 3072ULL, "front hidden", 0);
            int li = probe_li, n_tok = 7200, qt = 6, span = 1200; bool from_slot = (li < e.host_stream_layers); MBuf lwb = from_slot ? e.i8StreamSlot : e.i8Layer[li];
            if (from_slot) { VkCommandBuffer slcb = e.ctx.alloc_cmd(cp, true); VkBufferCopy bc{(VkDeviceSize)(li * e.layer_i8_stride), 0, (VkDeviceSize)e.layer_i8_stride}; vkCmdCopyBuffer(slcb, e.bHostStreamW.b, e.i8StreamSlot.b, 1, &bc); e.ctx.end_cmd(slcb); e.ctx.submit_wait(slcb); }
            std::string p = "b" + std::to_string(li) + "."; uint32_t mb_l = (uint32_t)(li * 64);
            uint32_t mo = (uint32_t)e.fOff.at(p + "mod");
            VkCommandBuffer cb = e.ctx.alloc_cmd(cp, true);
            e.ln_mod(cb, e.hHidden, e.hNorm, n_tok, 2, 0, 0, mo, mo + 3072); submit_cb(cb);
            dump_stats(e.hNorm, n_tok * 3072, "ln1 norm");
            cb = e.ctx.alloc_cmd(cp, true);
            e.gemm_i8(cb, e.hNorm, 0, lwb, (uint32_t)(from_slot ? e.layer_rel_off[0] : e.layerI8ByteOff[li][0]), (uint32_t)e.scaleOffHalf.at(p + "qkv.w.sc"), e.hQkv, 0, n_tok, 9216, 3072, (uint32_t)e.fOff.at(p + "qkv.b"), true, 0); submit_cb(cb);
            dump_stats(e.hQkv, n_tok * 9216, "qkv out");
            uint32_t nq_o = (uint32_t)e.fOff.at(p + "nq"), nk_o = (uint32_t)e.fOff.at(p + "nk"), spc = (uint32_t)e.fOff.at("spatial.cos"), sps = (uint32_t)e.fOff.at("spatial.sin"), tmc = (uint32_t)e.fOff.at("temporal.cos"), tms = (uint32_t)e.fOff.at("temporal.sin");
            cb = e.ctx.alloc_cmd(cp, true);
            e.run_cb(cb, "aux_dit_q_prep", {{0, e.hQkv}, {1, e.hQrot}, {2, e.hKsp}, {6, e.bF32}, {8, e.bMeta}}, {(uint32_t)n_tok, (uint32_t)span, nq_o, nk_o, spc, sps, tmc, tms, mb_l}, (uint32_t)n_tok); submit_cb(cb);
            dump_stats(e.hQrot, n_tok * 3072, "q_rot after prep");
            dump_stats(e.hKsp, n_tok * 3072, "k_sp after prep");
            cb = e.ctx.alloc_cmd(cp, true);
            e.run_cb(cb, "aux_dit_context", {{0, e.ctx.dummy}, {1, e.ctx.dummy}, {2, e.hKsp}, {3, e.hQkv}, {4, e.hDiTCtx}, {5, e.hDiTCtx}, {6, e.bF32}, {8, e.bMeta}},
                     {(uint32_t)e.ls_info[0][li].ppast, 30, 40, 40, mb_l + 8, tmc, tms, 0, B1Engine::CTX_V_HALF_OFF, (uint32_t)span}, (uint32_t)(e.ls_info[0][li].num_planes * 30 * 40)); submit_cb(cb);
            dump_stats(e.hDiTCtx, (uint64_t)e.ls_info[0][li].num_planes * span * 3072, "ctxK");
            dump_stats(e.hDiTCtx, (uint64_t)e.ls_info[0][li].num_planes * span * 3072, "ctxV", B1Engine::CTX_V_HALF_OFF);
            cb = e.ctx.alloc_cmd(cp, true);
            uint32_t ap[24] = {0}; ap[0] = 1; ap[1] = qt; ap[2] = 30; ap[3] = 40; ap[4] = 40; ap[5] = (uint32_t)e.ls_info[0][li].num_planes; ap[6] = 24; ap[7] = 22; ap[8] = 40; ap[10] = 3072; ap[11] = 3072; ap[17] = B1Engine::CTX_V_HALF_OFF; ap[18] = 3072;
            e.run_cb(cb, "m_attn2_d128", {{0, e.hQrot}, {1, e.hDiTCtx}, {2, e.hDiTCtx}, {5, e.hAttn}}, std::vector<uint32_t>(ap, ap + 24), (uint32_t)((n_tok + 15) / 16), 24); submit_cb(cb);
            dump_stats(e.hAttn, n_tok * 3072, "self attn out");
            cb = e.ctx.alloc_cmd(cp, true);
            e.gemm_i8(cb, e.hAttn, 0, lwb, (uint32_t)(from_slot ? e.layer_rel_off[1] : e.layerI8ByteOff[li][1]), (uint32_t)e.scaleOffHalf.at(p + "selfout.w.sc"), e.hLqOut, 0, n_tok, 3072, 3072, (uint32_t)e.fOff.at(p + "selfout.b"), true, 0); submit_cb(cb);
            dump_stats(e.hLqOut, n_tok * 3072, "selfout proj");
            cb = e.ctx.alloc_cmd(cp, true);
            e.elem_gate(cb, e.hHidden, 0, e.hLqOut, 0, e.hHidden, 0, mo + 2 * 3072, n_tok, 3072);
            e.ln_mod(cb, e.hHidden, e.hNorm, n_tok, 1, (uint32_t)e.fOff.at(p + "ln2w"), (uint32_t)e.fOff.at(p + "ln2b")); submit_cb(cb);
            dump_stats(e.hHidden, n_tok * 3072, "after self gate");
            cb = e.ctx.alloc_cmd(cp, true);
            e.gemm_i8(cb, e.hNorm, 0, lwb, (uint32_t)(from_slot ? e.layer_rel_off[2] : e.layerI8ByteOff[li][2]), (uint32_t)e.scaleOffHalf.at(p + "cq.w.sc"), e.hQrot, 0, n_tok, 3072, 3072, (uint32_t)e.fOff.at(p + "cq.b"), true, 0);
            e.rms(cb, e.hQrot, e.hNorm, n_tok, 3072, 3072, 3072, 1e-6f, (uint32_t)e.fOff.at(p + "cnq")); submit_cb(cb);
            dump_stats(e.hNorm, n_tok * 3072, "cross q rms");
            cb = e.ctx.alloc_cmd(cp, true);
            uint32_t cpv[24] = {0}; cpv[0] = 0; cpv[1] = qt; cpv[2] = 30; cpv[3] = 40; cpv[4] = 40; cpv[5] = 1; cpv[6] = 24; cpv[7] = 22; cpv[8] = 40; cpv[9] = 512; cpv[10] = 3072; cpv[11] = 3072; cpv[16] = (uint32_t)e.w16OffHalf.at(p + "crossk"); cpv[17] = (uint32_t)e.w16OffHalf.at(p + "crossv"); cpv[18] = 3072;
            e.run_cb(cb, "m_attn2_d128", {{0, e.hNorm}, {1, e.bW16}, {2, e.bW16}, {5, e.hAttn}}, std::vector<uint32_t>(cpv, cpv + 24), (uint32_t)((n_tok + 15) / 16), 24); submit_cb(cb);
            dump_stats(e.hAttn, n_tok * 3072, "cross attn out");
            cb = e.ctx.alloc_cmd(cp, true);
            e.gemm_i8(cb, e.hAttn, 0, lwb, (uint32_t)(from_slot ? e.layer_rel_off[3] : e.layerI8ByteOff[li][3]), (uint32_t)e.scaleOffHalf.at(p + "crossout.w.sc"), e.hLqOut, 0, n_tok, 3072, 3072, (uint32_t)e.fOff.at(p + "crossout.b"), true, 0);
            e.elem_add(cb, e.hHidden, 0, e.hLqOut, 0, e.hHidden, 0, (uint64_t)n_tok * 3072); submit_cb(cb);
            dump_stats(e.hHidden, n_tok * 3072, "after crossout");
            cb = e.ctx.alloc_cmd(cp, true);
            e.ln_mod(cb, e.hHidden, e.hNorm, n_tok, 2, 0, 0, mo + 3 * 3072, mo + 4 * 3072);
            e.gemm_i8(cb, e.hNorm, 0, lwb, (uint32_t)(from_slot ? e.layer_rel_off[4] : e.layerI8ByteOff[li][4]), (uint32_t)e.scaleOffHalf.at(p + "ff1.w.sc"), e.hQkv, 0, n_tok, 14336, 3072, (uint32_t)e.fOff.at(p + "ff1.b"), true, 1);
            submit_cb(cb);
            dump_stats(e.hQkv, (uint64_t)n_tok * 14336, "ff1 after gelu");
            cb = e.ctx.alloc_cmd(cp, true);
            e.gemm_i8(cb, e.hQkv, 0, lwb, (uint32_t)(from_slot ? e.layer_rel_off[5] : e.layerI8ByteOff[li][5]), (uint32_t)e.scaleOffHalf.at(p + "ff2.w.sc"), e.hLqOut, 0, n_tok, 3072, 14336, (uint32_t)e.fOff.at(p + "ff2.b"), true, 0);
            e.elem_gate(cb, e.hHidden, 0, e.hLqOut, 0, e.hHidden, 0, mo + 5 * 3072, n_tok, 3072); submit_cb(cb);
            dump_stats(e.hHidden, n_tok * 3072, "after layer0 ffn");
            return 0;
            return 0;
        }


        if (probe_fd) {
            e.record_model();
            MBuf dbgH = e.ctx.alloc(64ULL * 1024 * 1024, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
            VkCommandPool cp = e.ctx.make_cmd_pool();
            auto dump_stats = [&](MBuf& b, uint64_t elems, const char* label, uint64_t elem_off) {
                uint64_t bytes = std::min<uint64_t>(elems * 2, 64ULL * 1024 * 1024);
                VkCommandBuffer cb = e.ctx.alloc_cmd(cp, true);
                VkBufferCopy bc{elem_off * 2, 0, (VkDeviceSize)bytes}; vkCmdCopyBuffer(cb, b.b, dbgH.b, 1, &bc);
                e.ctx.end_cmd(cb); e.ctx.submit_wait(cb);
                VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; mr.memory = dbgH.m; mr.size = VK_WHOLE_SIZE; vkInvalidateMappedMemoryRanges(e.ctx.dev, 1, &mr);
                const uint16_t* u = (const uint16_t*)dbgH.mapped; uint64_t nvals = bytes / 2, nonfin = 0; double suma = 0, mn = 1e30, mx = -1e30;
                for (uint64_t i = 0; i < nvals; ++i) {
                    uint16_t hh=u[i]; uint32_t sgn=(uint32_t)(hh&0x8000u)<<16, ee=(hh>>10)&0x1fu, mm=hh&0x3ffu, ff=0; float v=0.0f;
                    if(ee==0u){ v=(float)mm*5.9604644775390625e-8f; if(sgn) v=-v; } else { ff=sgn|((ee+112u)<<23)|(mm<<13); memcpy(&v,&ff,4); }
                    if(!std::isfinite(v)){ ++nonfin; continue; } double av=std::fabs((double)v); suma+=av; if(v<mn)mn=v; if(v>mx)mx=v;
                }
                fprintf(stderr, "[stat] %-24s nonfin=%llu mean_abs=%.5f min=%.4f max=%.4f\n", label, (unsigned long long)nonfin, suma/(double)nvals, mn, mx);
            };
            auto submit_done = [&](VkCommandBuffer cb) { VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb; MVK(vkQueueSubmit(e.ctx.queue,1,&si,VK_NULL_HANDLE)); MVK(vkQueueWaitIdle(e.ctx.queue)); };
            for (int st = 0; st < 6; ++st) {
                submit_done(e.cb_lq_front[st]); submit_done(e.cb_tail[st]); // wrong order if tail before layers -> run in order below
            }
            // Redo DiT in correct order cleanly (overwrites latents):
            for (int st = 0; st < 6; ++st) {
                submit_done(e.cb_lq_front[st]); for (auto c : e.cb_dit_layers[st]) submit_done(c); submit_done(e.cb_tail[st]);
            }
            dump_stats(e.hLatents, 48ULL*16ULL*60ULL*80ULL, "latents after DiT", 0);
            // Run FD part 0 then part1 one block at a time is bundled: record individual blocks for t=0 via fd_block helper.
            auto byte_mean_frame = [&](int gf) {
                uint64_t off = (uint64_t)gf * 960ULL * 1280ULL * 3ULL, n = 960ULL * 1280ULL * 3ULL;
                VkCommandBuffer cb = e.ctx.alloc_cmd(cp, true); VkBufferCopy bc{off, 0, (VkDeviceSize)n}; vkCmdCopyBuffer(cb, e.bOutU8.b, dbgH.b, 1, &bc); e.ctx.end_cmd(cb); e.ctx.submit_wait(cb);
                VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; mr.memory = dbgH.m; mr.size = VK_WHOLE_SIZE; vkInvalidateMappedMemoryRanges(e.ctx.dev, 1, &mr);
                const uint8_t* p = (const uint8_t*)dbgH.mapped; double s = 0; for (uint64_t i = 0; i < n; ++i) s += p[i];
                return s / (double)n;
            };
            for (int t = 0; t < 16; ++t) {
                for (int part = 0; part < 4; ++part) submit_done(e.cb_fd_parts[t][part]);
                std::string lab = "sp2 t=" + std::to_string(t); dump_stats(e.hQkv, (uint64_t)(4 * 4800 * 768), lab.c_str(), 0);
                if (t == 0) fprintf(stderr, "[pix] t=0 frame0 mean=%.2f\n", byte_mean_frame(0));
                else fprintf(stderr, "[pix] t=%d frames %d..%d means=%.2f,%.2f,%.2f,%.2f\n", t, 4*t-3, 4*t, byte_mean_frame(4*t-3), byte_mean_frame(4*t-2), byte_mean_frame(4*t-1), byte_mean_frame(4*t));
            }
            return 0;
        }


        if (dump_l0) {
            int a = 0, b = 0, c = 0; e.record_dit_step(0, a, b, c);
            VkSubmitInfo si1{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si1.commandBufferCount = 1; si1.pCommandBuffers = &e.cb_lq_front[0]; MVK(vkQueueSubmit(e.ctx.queue,1,&si1,VK_NULL_HANDLE)); MVK(vkQueueWaitIdle(e.ctx.queue));
            for (int li = 0; li <= dump_li_vk; ++li) { VkSubmitInfo si2{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si2.commandBufferCount = 1; si2.pCommandBuffers = &e.cb_dit_layers[0][li]; MVK(vkQueueSubmit(e.ctx.queue,1,&si2,VK_NULL_HANDLE)); MVK(vkQueueWaitIdle(e.ctx.queue)); }
            uint64_t nb = 7200ULL * 3072ULL * 2ULL;
            MBuf h = e.ctx.alloc(nb, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
            VkCommandPool cp = e.ctx.make_cmd_pool(); VkCommandBuffer cb = e.ctx.alloc_cmd(cp, false);
            VkBufferCopy bc{0,0,(VkDeviceSize)nb}; vkCmdCopyBuffer(cb, e.hHidden.b, h.b, 1, &bc); e.ctx.end_cmd(cb); e.ctx.submit_wait(cb);
            std::ofstream f(out_dir + "/l" + std::to_string(dump_li_vk) + "_vk.f16", std::ios::binary); f.write((const char*)h.mapped, (std::streamsize)nb);
            fprintf(stderr, "[vk] wrote l0_vk.f16\n");
            return 0;
        }

        if (dump_lq) {
            int a = 0, b = 0, c = 0; e.record_dit_step(0, a, b, c);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &e.cb_lq_front[0]; MVK(vkQueueSubmit(e.ctx.queue,1,&si,VK_NULL_HANDLE)); MVK(vkQueueWaitIdle(e.ctx.queue));
            uint64_t nb = 7200ULL * 3072ULL * 2ULL;
            MBuf h = e.ctx.alloc(nb, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
            VkCommandPool cp = e.ctx.make_cmd_pool(); VkCommandBuffer cb = e.ctx.alloc_cmd(cp, false);
            VkBufferCopy bc{0,0,(VkDeviceSize)nb}; vkCmdCopyBuffer(cb, e.hLqOut.b, h.b, 1, &bc); e.ctx.end_cmd(cb); e.ctx.submit_wait(cb);
            std::ofstream f(out_dir + "/lq_vk_step0.f16", std::ios::binary); f.write((const char*)h.mapped, (std::streamsize)nb);
            fprintf(stderr, "[vk] wrote lq_vk_step0.f16\n");
            return 0;
        }

        if (!fd_only_f16.empty()) {
            auto raw = mv_read_file(fd_only_f16); ctx_upload: e.ctx.upload(e.hLatents, raw.data(), raw.size());
            e.record_model();
            for (int t = 0; t < 16; ++t) for (int part = 0; part < 4; ++part) { VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &e.cb_fd_parts[t][part]; MVK(vkQueueSubmit(e.ctx.queue,1,&si,VK_NULL_HANDLE)); MVK(vkQueueWaitIdle(e.ctx.queue)); }
            MBuf h = e.ctx.alloc(e.h_out_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
            VkCommandPool cp = e.ctx.make_cmd_pool(); VkCommandBuffer cb = e.ctx.alloc_cmd(cp, false); VkBufferCopy bc{0,0,(VkDeviceSize)e.h_out_bytes}; vkCmdCopyBuffer(cb, e.bOutU8.b, h.b, 1, &bc); e.ctx.end_cmd(cb); e.ctx.submit_wait(cb);
            std::ofstream f(out_dir + "/out_fd_only.u8", std::ios::binary); f.write((const char*)h.mapped, (std::streamsize)e.h_out_bytes);
            fprintf(stderr, "[vk] wrote out_fd_only.u8\n"); return 0;
        }

        // Allocate per-steady-run host output slots and record copy command buffers.
        for (int i = 0; i < runs; ++i) {
            e.host_out.push_back(e.ctx.alloc(e.h_out_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true));
            e.cb_d2h.push_back(VK_NULL_HANDLE);
        }
        e.record_model();
        for (int i = 0; i < runs; ++i) e.record_copy_cb(i);

        std::vector<VkCommandBuffer> mc = e.model_cmd_list();
        auto submit_list = [&](std::vector<VkCommandBuffer>& v) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = (uint32_t)v.size(); si.pCommandBuffers = v.data();
            MVK(vkQueueSubmit(e.ctx.queue, 1, &si, VK_NULL_HANDLE));
        };
        std::vector<double> warm_s, wall_s;
        auto run_model_batches = [&]() {
            for (size_t i = 0; i < mc.size(); i += (size_t)sync_batch) {
                size_t n = std::min<size_t>((size_t)sync_batch, mc.size() - i); std::vector<VkCommandBuffer> sub(mc.begin() + i, mc.begin() + i + n);
                submit_list(sub); MVK(vkQueueWaitIdle(e.ctx.queue));
            }
        };
        for (int w = 0; w < warmups; ++w) {
            MVK(vkQueueWaitIdle(e.ctx.queue)); double t0 = mv_now_s();
            run_model_batches();
            double dt = mv_now_s() - t0;
            warm_s.push_back(dt); fprintf(stderr, "[vk] warmup %d wall=%.4fs\n", w, dt);
        }
        for (int r = 0; r < runs; ++r) {
            MVK(vkQueueWaitIdle(e.ctx.queue)); double t0 = mv_now_s();
            run_model_batches();
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &e.cb_d2h[r];
            MVK(vkQueueSubmit(e.ctx.queue, 1, &si, VK_NULL_HANDLE)); MVK(vkQueueWaitIdle(e.ctx.queue));
            double dt = mv_now_s() - t0;
            wall_s.push_back(dt);
            fprintf(stderr, "[vk] steady %d wall_loop=%.4fs\n", r, dt);
        }

        for (int i = 0; i < runs; ++i) {
            VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; mr.memory = e.host_out[i].m; mr.size = VK_WHOLE_SIZE; vkInvalidateMappedMemoryRanges(e.ctx.dev, 1, &mr);
            std::string fn = out_dir + "/out.steady_" + std::to_string(i) + ".u8";
            std::ofstream f(fn, std::ios::binary); f.write((const char*)e.host_out[i].mapped, (std::streamsize)e.h_out_bytes);
        }
        double dl_cur = e.ctx.dev_bytes_cur, dl_peak = e.ctx.dev_bytes_peak;
        uint64_t dl_heap_size = 0; for (uint32_t h = 0; h < e.ctx.mem.memoryHeapCount; ++h) if (e.ctx.mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) dl_heap_size += e.ctx.mem.memoryHeaps[h].size;
        auto median_of = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        double medw = median_of(wall_s);
        bool budget_ok = (dl_peak <= (uint64_t)budget_mib * 1048576ULL);
        std::ofstream j(out_dir + "/vk_report.json"); j.precision(8);
        j << "{\"mode\":\"vulkan_full_b1_model\",\"device\":\"" << e.ctx.props.deviceName << "\",\"driver_version\":" << e.ctx.props.driverVersion
          << ",\"timing_method\":\"wall_clock_per_loop_with_batch2_sync_and_d2h\",\"group\":128,\"lq_int8\":true,\"f32_scales\":true,\"host_stream_layers\":" << e.host_stream_layers << ",\"load_seconds\":" << (t_loaded - t_start)
          << ",\"device_local_allocated_bytes\":" << (uint64_t)dl_cur << ",\"device_local_peak_allocated_bytes\":" << (uint64_t)dl_peak
          << ",\"device_local_gib\":" << (dl_cur / 1073741824.0) << ",\"device_local_peak_gib\":" << (dl_peak / 1073741824.0)
          << ",\"device_local_heap_size_bytes\":" << dl_heap_size << ",\"host_visible_persistent_bytes\":" << (uint64_t)e.ctx.host_bytes_cur
          << ",\"budget_mib\":" << budget_mib << ",\"budget_ok\":" << (budget_ok ? "true" : "false")
          << ",\"steady_loop_wall_s\":{\"median\":" << medw << ",\"min\":" << *std::min_element(wall_s.begin(), wall_s.end()) << ",\"max\":" << *std::max_element(wall_s.begin(), wall_s.end()) << ",\"values\":[" ;
        for (size_t i = 0; i < wall_s.size(); ++i) { if (i) j << ","; j << wall_s[i]; }
        j << "]},\"fps_from_wall_median\":" << (61.0 / medw) << "\n}\n";
        printf("Vulkan B1 loop wall median %.4fs, device-local %.3f GiB, budget_ok=%d\n", medw, dl_cur / 1073741824.0, budget_ok ? 1 : 0);
        return 0;
    } catch (const std::exception& ex) {
        fprintf(stderr, "FATAL: %s\n", ex.what()); return 1;
    }
}
