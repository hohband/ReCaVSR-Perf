#include "vk_model_common.hpp"

int main(int argc, char** argv) {
    try {
        std::string spv, out_path; int out_slot = 2, out_bytes = 2; long long out_elems = 0;
        int gx = 1, gy = 1, warmups = 3, runs = 7;
        std::string bfiles[10]; std::string pfile, dump_b0;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i]; auto nx = [&]() { return std::string(argv[++i]); };
            if (a == "--spv") spv = nx(); else if (a == "--out") out_path = nx(); else if (a == "--out-slot") out_slot = std::stoi(nx());
            else if (a == "--out-bytes") out_bytes = std::stoi(nx()); else if (a == "--out-elems") out_elems = std::stoll(nx());
            else if (a == "--gx") gx = std::stoi(nx()); else if (a == "--gy") gy = std::stoi(nx());
            else if (a == "--warmups") warmups = std::stoi(nx()); else if (a == "--runs") runs = std::stoi(nx());
            else if (a == "--pfile") pfile = nx(); else if (a == "--dump-b0") dump_b0 = nx();
            else if (a.size() == 4 && a.rfind("--b") == 0) { int idx = std::stoi(a.substr(3)); if (idx >= 0 && idx < 10) bfiles[idx] = nx(); }
        }
        MVContext ctx; ctx.init();
        MBuf bufs[10];
        // Fill non-output slots from files if given.
        for (int i = 0; i < 10; ++i) {
            if (!bfiles[i].empty()) { auto raw = mv_read_file(bfiles[i]); bufs[i] = ctx.alloc(std::max<size_t>(raw.size(), 16), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false); if (!raw.empty()) ctx.upload(bufs[i], raw.data(), raw.size()); }
            else if (i != out_slot) bufs[i] = ctx.alloc(256ULL*1024*1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        }
        if (bufs[out_slot].b == VK_NULL_HANDLE || bufs[out_slot].b == ctx.dummy.b || !bfiles[out_slot].empty()) {
            // Allocate output buffer large enough for max(existing content, requested output bytes).
            size_t need = (size_t)(out_elems * out_bytes);
            bufs[out_slot] = ctx.alloc(std::max<size_t>(need, 64), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        }
        if (!dump_b0.empty()) {
            std::vector<uint8_t> inb = mv_read_file(bfiles[0]);
            std::vector<uint8_t> got(inb.size()); ctx.download(bufs[0], got.data(), got.size());
            std::ofstream f(dump_b0, std::ios::binary); f.write((const char*)got.data(), got.size());
        }
        uint32_t pcv[24] = {0};
        if (!pfile.empty()) {
            auto raw = mv_read_file(pfile); std::string s(raw.begin(), raw.end());
            uint32_t idx = 0; size_t pos = 0;
            while (idx < 24 && pos < s.size()) { while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t')) ++pos; if (pos >= s.size()) break; char* endp = nullptr; unsigned long v = strtoul(s.c_str() + pos, &endp, 10); pcv[idx++] = (uint32_t)v; pos = (size_t)(endp - s.c_str()); }
        }
        VkPipeline pipe = ctx.make_pipeline(spv);
        VkQueryPool qp{}; VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 2; MVK(vkCreateQueryPool(ctx.dev, &qpi, nullptr, &qp));
        // Rebuild command buffer cleanly with timestamps:
        VkCommandPool cp2 = ctx.make_cmd_pool(); VkCommandBuffer cb2 = ctx.alloc_cmd(cp2, true);
        vkCmdResetQueryPool(cb2, qp, 0, 2);
        vkCmdWriteTimestamp(cb2, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        ctx.rec_dispatch(cb2, pipe, bufs, pcv, (uint32_t)gx, (uint32_t)gy, 1);
        vkCmdWriteTimestamp(cb2, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        ctx.end_cmd(cb2);

        std::vector<double> ms;
        for (int it = 0; it < warmups + runs; ++it) {
            ctx.submit_wait(cb2);
            uint64_t vals[2] = {0, 0};
            MVK(vkGetQueryPoolResults(ctx.dev, qp, 0, 2, sizeof(vals), vals, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT));
            double gpu_ms = (double)(vals[1] - vals[0]) * (double)ctx.props.limits.timestampPeriod / 1e6;
            if (it >= warmups) ms.push_back(gpu_ms);
        }
        std::sort(ms.begin(), ms.end()); double med = ms[ms.size() / 2];
        if (!out_path.empty() && out_elems > 0) {
            size_t bytes = (size_t)out_elems * (size_t)out_bytes;
            std::vector<uint8_t> out(bytes); ctx.download(bufs[out_slot], out.data(), bytes);
            std::ofstream f(out_path, std::ios::binary); f.write((const char*)out.data(), (std::streamsize)bytes);
        }
        printf("{\"median_ms\":%.6f,\"runs\":[%s]}\n", med, "");
        return 0;
    } catch (const std::exception& e) { fprintf(stderr, "FATAL: %s\n", e.what()); return 1; }
}
