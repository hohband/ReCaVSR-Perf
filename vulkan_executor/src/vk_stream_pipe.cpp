// Six-step DiT linear schedule benchmark with async H2D layer streaming on an independent queue,
// timeline semaphores, multi-slot ring buffers and partial layer residency.
// Includes Bench from vk_gemm_bench.cpp (no ORT/TRT/PyTorch; only vulkan-1 loader via LoadLibrary).
#define main vk_gemm_bench_entry_unused
#include "vk_gemm_bench.cpp"
#undef main

static uint64_t dl_heap_total_size(const Bench& b) { uint64_t s = 0; for (uint32_t h = 0; h < b.mem.memoryHeapCount; ++h) if (b.mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) s += b.mem.memoryHeaps[h].size; return s; }
struct LayerInfo { long long file_off = 0, bytes = 0; std::vector<OpMeta> ops; };

static std::vector<std::string> split_args(int argc, char** argv) {
    std::vector<std::string> v; for (int i = 0; i < argc; ++i) v.emplace_back(argv[i]); return v;
}

int main(int argc, char** argv) {
    try {
        std::string spv = "gemm_fp16_256pipe16.spv", weight_file = "dit_linear_fp16_bt.bin", manifest_path = "vk_weights_manifest.txt", json_out = "vk_stream_pipe.json";
        std::string match = "discrete";
        int R = 0, S = 4, warmups = 2, runs = 5, tile_m = 256, tile_n = 256, active_layers = 30; std::string sem_mode = "binary"; std::string stream_q = "xqueue";
        long long budget_bytes = 8589934592LL;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto nx = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing arg value for " + a); return argv[++i]; };
            if (a == "--spv") spv = nx(); else if (a == "--weight-file") weight_file = nx(); else if (a == "--manifest") manifest_path = nx();
            else if (a == "--json") json_out = nx(); else if (a == "--device-match") match = nx();
            else if (a == "--resident-layers") R = std::stoi(nx()); else if (a == "--stream-slots") S = std::stoi(nx());
            else if (a == "--warmups") warmups = std::stoi(nx()); else if (a == "--runs") runs = std::stoi(nx());
            else if (a == "--tile-m") tile_m = std::stoi(nx()); else if (a == "--tile-n") tile_n = std::stoi(nx());
            else if (a == "--active-layers") active_layers = std::stoi(nx());
            else if (a == "--budget-bytes") budget_bytes = std::stoll(nx()); else if (a == "--sem-mode") sem_mode = nx(); else if (a == "--stream-queue") stream_q = nx();
            else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
        }

        PFN_vkCreateFence _f1; (void)_f1;
        Bench b; b.tile_m = (uint32_t)tile_m; b.tile_n = (uint32_t)tile_n;
        b.init(match, -1);
        if (b.subgroup_size != 64 && tile_m == 256) throw std::runtime_error("256x256 shaders require wave64 subgroup size");
        b.make_pipeline(spv);
        if (b.xfamily == b.qfamily) throw std::runtime_error("No independent queue family with transfer for async streaming");

        std::ifstream mf(manifest_path); std::string magic; int nl = 0; mf >> magic >> nl;
        if (magic != "VKDIT1" || nl <= 0) throw std::runtime_error("Bad manifest");
        std::vector<LayerInfo> layers(nl);
        char kind; while (mf >> kind) {
            if (kind == 'L') { int i; long long o, by; mf >> i >> o >> by; layers[i].file_off = o; layers[i].bytes = by; }
            else if (kind == 'O') { int li; OpMeta o; mf >> li >> o.slot >> o.N >> o.K >> o.rel >> o.bytes; layers[li].ops.push_back(o); }
        }
        long long stride = 0;
        for (int i = 0; i < nl; ++i) { if (layers[i].ops.size() != 6) throw std::runtime_error("Layer op count != 6"); std::sort(layers[i].ops.begin(), layers[i].ops.end(), [](const OpMeta& a, const OpMeta& b){ return a.slot < b.slot; }); stride = std::max(stride, layers[i].bytes); }
        if (R < 0 || R > active_layers - 2 || S < 2 || S > 16) throw std::runtime_error("Bad resident layer / stream slot config");

        // Host-visible source buffers for unique source layers in manifest.
        std::vector<Buf> hsrc(nl);
        FILE* wf = fopen(weight_file.c_str(), "rb"); if (!wf) throw std::runtime_error("Cannot open weight file");
        for (int i = 0; i < nl; ++i) {
            hsrc[i] = b.alloc((VkDeviceSize)layers[i].bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
            _fseeki64(wf, (__int64)layers[i].file_off, SEEK_SET);
            if (fread(hsrc[i].mapped, 1, (size_t)layers[i].bytes, wf) != (size_t)layers[i].bytes) throw std::runtime_error("Weight read failed");
            VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; mr.memory = hsrc[i].m; mr.size = VK_WHOLE_SIZE; vkFlushMappedMemoryRanges(b.dev, 1, &mr);
        }
        fclose(wf);

        VkBufferUsageFlags use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        Buf dres = b.alloc((VkDeviceSize)(R > 0 ? R : 1) * stride, use, false);
        std::vector<Buf> slots(S);
        for (int s = 0; s < S; ++s) slots[s] = b.alloc((VkDeviceSize)stride, use, false);

        // Pre-upload resident layer weights before timing (from host source layers l % nl).
        {
            VkCommandBuffer c = b.begin();
            for (int li = 0; li < R; ++li) { VkBufferCopy bc{0, (VkDeviceSize)li * stride, (VkDeviceSize)layers[li % nl].bytes}; vkCmdCopyBuffer(c, hsrc[li % nl].b, dres.b, 1, &bc); }
            Bench::barrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            b.submit_wait(c); vkFreeCommandBuffers(b.dev, b.cmdpool, 1, &c);
        }
        // Also preload slot buffers once for compute-only baseline runs (not timed here).
        for (int s = 0; s < S; ++s) {
            Buf st; // use direct copy from hsrc via b.upload is fine
            (void)st;
            VkCommandBuffer c = b.begin(); VkBufferCopy bc{0, 0, (VkDeviceSize)stride};
            vkCmdCopyBuffer(c, hsrc[s % nl].b, slots[s].b, 1, &bc);
            Bench::barrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            b.submit_wait(c); vkFreeCommandBuffers(b.dev, b.cmdpool, 1, &c);
        }

        uint64_t maxAB = 0, total_flops = 0, total_dma_bytes = 0;
        long long c_off[6] = {0}; uint64_t acc_c_floats = 0;
        for (int j = 0; j < 6; ++j) { c_off[j] = (long long)acc_c_floats; auto& o = layers[0].ops[j]; acc_c_floats += (uint64_t)7200 * o.N; maxAB = std::max<uint64_t>(maxAB, (uint64_t)7200 * o.K * 2); }
        for (int st = 0; st < 6; ++st) for (int l = 0; l < active_layers; ++l) for (auto& o : layers[l % nl].ops) {
            maxAB = std::max<uint64_t>(maxAB, (uint64_t)(st == 0 ? 7200 : 2400) * o.K * 2);
            total_flops += 2.0 * (st == 0 ? 7200 : 2400) * o.N * o.K;
            total_dma_bytes += (l >= R) ? o.bytes : 0;
        }
        Buf dA = b.alloc(maxAB, use, false), dC = b.alloc((VkDeviceSize)acc_c_floats * 4, use, false);
        {
            std::vector<uint16_t> rnd(maxAB / 2); uint32_t seed = 12345;
            for (auto& x : rnd) { seed = seed * 1664525u + 1013904223u; uint32_t mant = (seed >> 8) & 1023u, ex = 1u + (seed % 14u); x = (uint16_t)((ex << 10) | mant); }
            b.upload(dA, rnd.data(), rnd.size() * 2);
        }

        // Custom descriptor pool: R resident weight buffers + S streaming slot buffers.
        uint32_t nds = (uint32_t)(R + S);
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nds * 3};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = nds; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        VkDescriptorPool dpool{}; VKC(vkCreateDescriptorPool(b.dev, &dpi, nullptr, &dpool));
        std::vector<VkDescriptorSet> dsets(nds);
        std::vector<VkDescriptorSetLayout> dsls(nds, b.dsl);
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dai.descriptorPool = dpool; dai.descriptorSetCount = nds; dai.pSetLayouts = dsls.data();
        VKC(vkAllocateDescriptorSets(b.dev, &dai, dsets.data()));
        for (uint32_t wi = 0; wi < nds; ++wi) {
            VkBuffer wb = (wi < (uint32_t)R) ? dres.b : slots[wi - R].b;
            VkBuffer arr[3] = {dA.b, wb, dC.b}; VkDescriptorBufferInfo bi[3]; VkWriteDescriptorSet w[3]{};
            for (int k = 0; k < 3; ++k) { bi[k] = {arr[k], 0, VK_WHOLE_SIZE}; w[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w[k].dstSet = dsets[wi]; w[k].dstBinding = k; w[k].descriptorCount = 1; w[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[k].pBufferInfo = &bi[k]; }
            vkUpdateDescriptorSets(b.dev, 3, w, 0, nullptr);
        }

        // Pre-record compute command buffers: [step][weight descriptor index].
        std::vector<VkCommandBuffer> comp(6 * nds);
        for (int step = 0; step < 6; ++step) {
            uint32_t M = (step == 0) ? 7200u : 2400u;
            for (uint32_t wi = 0; wi < nds; ++wi) {
                VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ai.commandPool = b.cmdpool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
                VkCommandBuffer cb{}; VKC(vkAllocateCommandBuffers(b.dev, &ai, &cb));
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
                VKC(vkBeginCommandBuffer(cb, &bi));
                Bench::barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, b.pipe);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, b.pl, 0, 1, &dsets[wi], 0, nullptr);
                for (int j = 0; j < 6; ++j) {
                    auto& o = layers[0].ops[j];
                    PC pc{M, (uint32_t)o.N, (uint32_t)o.K, b.sg_per_wg, 0u, (uint32_t)(o.rel / 2), (uint32_t)c_off[j]};
                    vkCmdPushConstants(cb, b.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
                    vkCmdDispatch(cb, (uint32_t(o.N) + b.tile_n - 1) / b.tile_n, (M + b.tile_m - 1) / b.tile_m, 1);
                }
                VKC(vkEndCommandBuffer(cb)); comp[step * nds + wi] = cb;
            }
        }

        // Timeline semaphores and pre-recorded DMA command buffers per streaming layer index si.
        int n_stream = active_layers - R;
        std::vector<VkSemaphore> ready(S), free_sem(S);
                    if (sem_mode == "binary") {
                for (int s = 0; s < S; ++s) { VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO}; VKC(vkCreateSemaphore(b.dev, &sci, nullptr, &ready[s])); VKC(vkCreateSemaphore(b.dev, &sci, nullptr, &free_sem[s])); }
            } else {
                for (int s = 0; s < S; ++s) { ready[s] = b.make_timeline_semaphore(0); free_sem[s] = b.make_timeline_semaphore(0); }
            }
        VkCommandPool dma_pool{};
        { VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; pci.queueFamilyIndex = b.xfamily; VKC(vkCreateCommandPool(b.dev, &pci, nullptr, &dma_pool)); }
        std::vector<VkCommandBuffer> dma_cbs(n_stream);
        for (int si = 0; si < n_stream; ++si) {
            int l = R + si; int s = si % S;
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ai.commandPool = dma_pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
            VkCommandBuffer cb{}; VKC(vkAllocateCommandBuffers(b.dev, &ai, &cb));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
            VKC(vkBeginCommandBuffer(cb, &bi));
            VkBufferCopy bc{0, 0, (VkDeviceSize)stride}; vkCmdCopyBuffer(cb, hsrc[l % nl].b, slots[s].b, 1, &bc);
            VKC(vkEndCommandBuffer(cb)); dma_cbs[si] = cb;
        }

        auto submit_bin = [](VkQueue q, VkCommandBuffer cb, VkSemaphore ws, VkSemaphore ss, VkFence fence, VkPipelineStageFlags wstage) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            if (ws) { si.waitSemaphoreCount = 1; si.pWaitSemaphores = &ws; si.pWaitDstStageMask = &wstage; }
            if (ss) { si.signalSemaphoreCount = 1; si.pSignalSemaphores = &ss; }
            si.commandBufferCount = 1; si.pCommandBuffers = &cb;
            VKC(vkQueueSubmit(q, 1, &si, fence));
        };
        std::vector<VkFence> slot_fence(S, VK_NULL_HANDLE);
        for (int s = 0; s < S; ++s) { VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VKC(vkCreateFence(b.dev, &fi, nullptr, &slot_fence[s])); }
        if (sem_mode == "binary") {
            // Pre-signal free_sem[s] once via empty submission so every slot starts free.
            for (int s = 0; s < S; ++s) { VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.signalSemaphoreCount = 1; si.pSignalSemaphores = &free_sem[s]; VKC(vkQueueSubmit(b.xqueue, 1, &si, VK_NULL_HANDLE)); }
            vkQueueWaitIdle(b.xqueue);
        }

        auto submit_one = [](VkQueue q, VkCommandBuffer cb, VkSemaphore ws, uint64_t wv, VkSemaphore ss, uint64_t sv, VkPipelineStageFlags wstage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) {
            VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
            uint64_t wval = wv, sval = sv;
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            if (ws) { tsi.waitSemaphoreValueCount = 1; tsi.pWaitSemaphoreValues = &wval; si.pNext = &tsi; si.waitSemaphoreCount = 1; si.pWaitSemaphores = &ws; si.pWaitDstStageMask = &wstage; }
            if (ss) {
                // Chain a second timeline struct is not allowed via pNext chain with one tsi holding both:
                // combine both into same tsi when both present (handled below by dedicated submission code).
            }
            if (ws && ss) { tsi.signalSemaphoreValueCount = 1; tsi.pSignalSemaphoreValues = &sval; si.signalSemaphoreCount = 1; si.pSignalSemaphores = &ss; }
            else if (ss) { tsi.signalSemaphoreValueCount = 1; tsi.pSignalSemaphoreValues = &sval; si.pNext = &tsi; si.signalSemaphoreCount = 1; si.pSignalSemaphores = &ss; }
            si.commandBufferCount = 1; si.pCommandBuffers = &cb;
            VKC(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
        };

        // Single-queue stage-overlapped ring command buffers: resident layers first, then stream layers with per-iteration barriers.
        std::vector<VkCommandBuffer> ring_cb(2, VK_NULL_HANDLE);
        auto record_ring_step = [&](VkCommandBuffer cb, uint32_t M, bool initial_preload) {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
            VKC(vkBeginCommandBuffer(cb, &bi));
            // Make slot writes from prior submissions visible to compute.
            Bench::barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            // Resident layers at the start.
            for (int li = 0; li < R; ++li) {
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, b.pipe);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, b.pl, 0, 1, &dsets[li], 0, nullptr);
                for (int j = 0; j < 6; ++j) {
                    auto& o = layers[0].ops[j];
                    PC pc{M, (uint32_t)o.N, (uint32_t)o.K, b.sg_per_wg, 0u, (uint32_t)(o.rel / 2), (uint32_t)c_off[j]};
                    vkCmdPushConstants(cb, b.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
                    vkCmdDispatch(cb, (uint32_t(o.N) + b.tile_n - 1) / b.tile_n, (M + b.tile_m - 1) / b.tile_m, 1);
                }
                Bench::barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            }
            if (initial_preload) {
                for (int s = 0; s < std::min(S, n_stream); ++s) {
                    VkBufferCopy bc{0, 0, (VkDeviceSize)stride}; vkCmdCopyBuffer(cb, hsrc[(R + s) % nl].b, slots[s].b, 1, &bc);
                }
                Bench::barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            }
            for (int si_i = 0; si_i < n_stream; ++si_i) {
                int s = si_i % S;
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, b.pipe);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, b.pl, 0, 1, &dsets[R + s], 0, nullptr);
                for (int j = 0; j < 6; ++j) {
                    auto& o = layers[0].ops[j];
                    PC pc{M, (uint32_t)o.N, (uint32_t)o.K, b.sg_per_wg, 0u, (uint32_t)(o.rel / 2), (uint32_t)c_off[j]};
                    vkCmdPushConstants(cb, b.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
                    vkCmdDispatch(cb, (uint32_t(o.N) + b.tile_n - 1) / b.tile_n, (M + b.tile_m - 1) / b.tile_m, 1);
                }
                if (si_i + S < n_stream) {
                    // Ensure prior DMAs visible for subsequent compute, then protect slot s before overwriting it.
                    Bench::barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
                    Bench::barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                    int nsi = si_i + S; int ss = nsi % S; int logical_l = R + nsi;
                    VkBufferCopy bc{0, 0, (VkDeviceSize)stride}; vkCmdCopyBuffer(cb, hsrc[logical_l % nl].b, slots[ss].b, 1, &bc);
                }
            }
            Bench::barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            VKC(vkEndCommandBuffer(cb));
        };
        for (int i = 0; i < 2; ++i) {
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ai.commandPool = b.cmdpool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
            VKC(vkAllocateCommandBuffers(b.dev, &ai, &ring_cb[i]));
        }
        record_ring_step(ring_cb[0], 7200u, true);
        record_ring_step(ring_cb[1], 2400u, true);

        // Compute-only baseline (weights in resident + slot buffers reused cyclically, no DMA).
        std::vector<double> comp_ms;
        for (int it = 0; it < warmups + runs; ++it) {
            vkQueueWaitIdle(b.queue); double t0 = now_s();
            for (int step = 0; step < 6; ++step) {
                for (int li = 0; li < active_layers; ++li) {
                    uint32_t wi = (li < R) ? (uint32_t)li : (uint32_t)(R + ((li - R) % S));
                    VkCommandBuffer cb = comp[step * nds + wi];
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
                    VKC(vkQueueSubmit(b.queue, 1, &si, VK_NULL_HANDLE));
                }
            }
            vkQueueWaitIdle(b.queue); double ms = (now_s() - t0) * 1000.0;
            if (it >= warmups) comp_ms.push_back(ms);
        }

        // Async streamed runs with persistent monotonic slot sequence numbers.
        std::vector<uint64_t> slot_seq(S, 0);
        std::vector<double> stream_ms; double last_submit_cpu_s = 0;
        for (int it = 0; it < warmups + runs; ++it) {
            vkQueueWaitIdle(b.queue); vkQueueWaitIdle(b.xqueue);
            double t0 = now_s(), submit_cpu = 0;
            if (sem_mode == "binary") for (int s = 0; s < S; ++s) { vkWaitForFences(b.dev, 1, &slot_fence[s], VK_TRUE, UINT64_MAX); vkResetFences(b.dev, 1, &slot_fence[s]); }
            for (int step = 0; step < 6; ++step) {
                for (int li = 0; li < active_layers; ++li) {
                    double ts0 = now_s();
                    if (li < R) {
                        VkCommandBuffer cb = comp[step * nds + li];
                        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
                        VKC(vkQueueSubmit(b.queue, 1, &si, VK_NULL_HANDLE));
                    } else if (sem_mode == "binary") {
                        int si_idx = li - R; int s = si_idx % S;
                        uint64_t wf[] = {0}; (void)wf;
                        // Host-side ring pacing: wait for compute on slot s to finish before DMA reuses it; semaphore free_sem chains DMA to compute cleanly on GPU without host wait when pipelined.
                        submit_bin(b.xqueue, dma_cbs[si_idx], free_sem[s], ready[s], VK_NULL_HANDLE, VK_PIPELINE_STAGE_TRANSFER_BIT);
                        submit_bin(b.queue, comp[step * nds + (R + s)], ready[s], free_sem[s], VK_NULL_HANDLE, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    } else {
                        int si_idx = li - R; int s = si_idx % S; uint64_t u = slot_seq[s]++, rv = u + 1;
                        submit_one(b.xqueue, dma_cbs[si_idx], free_sem[s], u, ready[s], rv, VK_PIPELINE_STAGE_TRANSFER_BIT);
                        submit_one(b.queue, comp[step * nds + (R + s)], ready[s], rv, free_sem[s], rv);
                    }
                    submit_cpu += now_s() - ts0;
                }
            }
            vkQueueWaitIdle(b.queue); vkQueueWaitIdle(b.xqueue);
            double ms = (now_s() - t0) * 1000.0;
            if (it == warmups) last_submit_cpu_s = submit_cpu;
            if (it >= warmups) stream_ms.push_back(ms);
        }

        // Separate pure DMA stream loop (no compute) to measure achievable H2D bandwidth under same slot protocol.
        double dma_pure_ms = 0;
        {
            vkQueueWaitIdle(b.xqueue); double t0 = now_s();
            for (int st = 0; st < 6; ++st) for (int si_idx = 0; si_idx < n_stream; ++si_idx) {
                VkCommandBuffer cb = dma_cbs[si_idx]; VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
                VKC(vkQueueSubmit(b.xqueue, 1, &si, VK_NULL_HANDLE));
            }
            vkQueueWaitIdle(b.xqueue); dma_pure_ms = (now_s() - t0) * 1000.0;
        }

        // Overlap capability probe: run pure compute and pure DMA concurrently on independent queues/resources.
        double overlap_compute_ms = 0, overlap_dma_ms = 0, overlap_total_ms = 0;
        {
            VkCommandPool dma_pool2{}; VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; pci.queueFamilyIndex = b.xfamily; VKC(vkCreateCommandPool(b.dev, &pci, nullptr, &dma_pool2));
            VkCommandBuffer dcb{}; VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ai.commandPool = dma_pool2; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1; VKC(vkAllocateCommandBuffers(b.dev, &ai, &dcb));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT; VKC(vkBeginCommandBuffer(dcb, &bi));
            for (int k = 0; k < 12; ++k) { VkBufferCopy bc{0, 0, (VkDeviceSize)stride}; vkCmdCopyBuffer(dcb, hsrc[k % nl].b, slots[k % S].b, 1, &bc); }
            VKC(vkEndCommandBuffer(dcb));
            VkCommandBuffer ccb = comp[0 * nds + 0]; // layer step0 using resident/slot descriptor 0 (may overlap writes with DMA but read/write different bindings not measured for correctness)
            VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fc{}, fd{}; VKC(vkCreateFence(b.dev, &fi, nullptr, &fc)); VKC(vkCreateFence(b.dev, &fi, nullptr, &fd));
            // Create separate compute cb reading dres/slots; measure wall completion of compute fence and dma fence concurrently.
            for (int rep = 0; rep < 2; ++rep) {
                double t0 = now_s();
                for (int k = 0; k < 4; ++k) { VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &ccb; VKC(vkQueueSubmit(b.queue, 1, &si, k == 3 ? fc : VK_NULL_HANDLE)); }
                for (int k = 0; k < 4; ++k) { VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &dcb; VKC(vkQueueSubmit(b.xqueue, 1, &si, k == 3 ? fd : VK_NULL_HANDLE)); }
                double t_sub = now_s();
                // Poll both fences
                VkResult rcf = VK_NOT_READY, rdf = VK_NOT_READY; double tc_done = 0, td_done = 0;
                while (rcf != VK_SUCCESS || rdf != VK_SUCCESS) {
                    if (rcf != VK_SUCCESS) { rcf = vkGetFenceStatus(b.dev, fc); if (rcf == VK_SUCCESS && tc_done == 0) tc_done = now_s(); }
                    if (rdf != VK_SUCCESS) { rdf = vkGetFenceStatus(b.dev, fd); if (rdf == VK_SUCCESS && td_done == 0) td_done = now_s(); }
                    Sleep(1);
                }
                if (rep == 1) { overlap_compute_ms = (tc_done - t0)*1000.0; overlap_dma_ms = (td_done - t0)*1000.0; overlap_total_ms = (now_s() - t0)*1000.0; }
                vkQueueWaitIdle(b.queue); vkQueueWaitIdle(b.xqueue);
                (void)0;
                // recreate fences to reset without extra DADDR
                vkDestroyFence(b.dev, fc, nullptr); vkDestroyFence(b.dev, fd, nullptr); VKC(vkCreateFence(b.dev, &fi, nullptr, &fc)); VKC(vkCreateFence(b.dev, &fi, nullptr, &fd));
            }
            vkDestroyFence(b.dev, fc, nullptr); vkDestroyFence(b.dev, fd, nullptr);
        }

        uint64_t dl_cur = b.device_local_current_bytes(), dl_peak = b.device_local_peak_bytes();
        double cmed = median(comp_ms), smed = median(stream_ms);
        std::ofstream o(json_out); o.precision(8);
        o << "{\n  \"mode\":\"dit_linear_6step_async_stream\",\"device\":\"" << b.props.deviceName << "\",\"spv\":\"" << spv
          << "\",\"tile_m\":" << tile_m << ",\"tile_n\":" << tile_n
          << ",\"resident_layers\":" << R << ",\"stream_slots\":" << S << ",\"active_logical_layers\":" << active_layers
          << ",\"unique_source_layers\":" << nl << ",\"compute_queue_family\":" << b.qfamily << ",\"dma_queue_family\":" << b.xfamily
          << ",\"layer_stride_bytes\":" << stride
          << ",\"streamed_bytes_per_loop\":" << (uint64_t)(stride * (uint64_t)n_stream * 6ULL)
          << ",\"compute_only_6step_ms\":{\"median\":" << cmed << ",\"values\":[" ;
        for (size_t i = 0; i < comp_ms.size(); ++i) { if (i) o << ","; o << comp_ms[i]; }
        o << "]},\"streamed_6step_ms\":{\"median\":" << smed << ",\"values\":[";
        for (size_t i = 0; i < stream_ms.size(); ++i) { if (i) o << ","; o << stream_ms[i]; }
        double stream_gb = (double)stride * (double)n_stream * 6.0 / 1e9;
        o << "]},\"pure_dma_6step_ms\":" << dma_pure_ms << ",\"pure_dma_gbps\":" << ((double)stride * n_stream * 6.0 / 1e9) / (dma_pure_ms / 1000.0)
          << ",\"streamed_dma_gib_per_loop\":" << stream_gb * 0.9313225746
          << ",\"linear_flops_per_loop\":" << total_flops
          << ",\"compute_only_linear_tflops_from_median\":" << (total_flops / (cmed / 1000.0) / 1e12)
          << ",\"streamed_linear_tflops_from_median\":" << (total_flops / (smed / 1000.0) / 1e12)
          << ",\"device_local_current_bytes\":" << dl_cur << ",\"device_local_peak_bytes\":" << dl_peak
          << ",\"device_local_heap_budget_bytes\":" << dl_heap_total_size(b)
          << ",\"budget_bytes\":" << budget_bytes << ",\"budget_ok\":" << (dl_peak <= (uint64_t)budget_bytes ? "true" : "false")
          << ",\"submit_cpu_s_per_stream_run\":" << last_submit_cpu_s << ",\"concurrent_probe\":{\"compute_4x_step0_ms\":" << overlap_compute_ms << ",\"dma_4x12layers_ms\":" << overlap_dma_ms << ",\"total_ms\":" << overlap_total_ms << "}\n}\n";
        printf("resident=%d slots=%d compute-only=%.2f ms streamed=%.2f ms pure-dma=%.2f ms device-local peak=%.2f GiB\n", R, S, cmed, smed, dma_pure_ms, dl_peak / 1073741824.0);
        vkDeviceWaitIdle(b.dev);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "FATAL: %s\n", e.what()); return 1;
    }
}
