// ReCaVSR native CUDA executor (B1 geometry). Driver-only at run time: static CUDA runtime,
// no cuBLAS/cuDNN/TensorRT/ORT/PyTorch.
#include <atomic>
#include <windows.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "recavsr_model_impl.cuh"

// ---------------------------------------------------------------- SHA-256
struct Sha256 {
    uint32_t h[8];
    uint64_t len = 0;
    uint8_t buf[64];
    size_t buflen = 0;
    Sha256() {
        static const uint32_t iv[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                       0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
        memcpy(h, iv, sizeof(h));
    }
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t* p) {
        static const uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = (p[4 * i] << 24) | (p[4 * i + 1] << 16) | (p[4 * i + 2] << 8) | p[4 * i + 3];
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    void update(const void* data, size_t n) {
        const uint8_t* p = (const uint8_t*)data;
        len += n;
        while (n) {
            size_t take = std::min(n, 64 - buflen);
            memcpy(buf + buflen, p, take);
            buflen += take; p += take; n -= take;
            if (buflen == 64) { block(buf); buflen = 0; }
        }
    }
    std::string hex() {
        uint64_t bits = len * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t z = 0;
        while (buflen != 56) update(&z, 1);
        uint8_t l[8];
        for (int i = 0; i < 8; i++) l[i] = (uint8_t)(bits >> (56 - 8 * i));
        update(l, 8);
        char out[65];
        for (int i = 0; i < 8; i++) sprintf(out + 2 * i, "%08x", h[i]);
        return out;
    }
};

struct MemSampler {
    std::atomic<bool> stop{false};
    std::atomic<size_t> min_free{(size_t)-1};
    std::atomic<size_t> total{0};
    std::thread th;
    void start() {
        th = std::thread([this]() {
            while (!stop.load()) {
                size_t free, tot;
                if (cudaMemGetInfo(&free, &tot) == cudaSuccess) {
                    total = tot;
                    size_t cur = min_free.load();
                    while (free < cur && !min_free.compare_exchange_weak(cur, free)) {}
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        });
    }
    void finish() {
        stop = true;
        if (th.joinable()) th.join();
        size_t free, tot;
        cudaMemGetInfo(&free, &tot);
        size_t cur = min_free.load();
        while (free < cur && !min_free.compare_exchange_weak(cur, free)) {}
    }
};

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    std::string pkg_dir, input_path, output_path, json_path, validate_dir, config = "fastest";
    int resident_layers = -1;  // -1: from --config (fastest = all resident, balanced = 12, lowmem = 0)
    int runs = 3, warmups = 1;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--pkg") pkg_dir = next();
        else if (a == "--input") input_path = next();
        else if (a == "--output") output_path = next();
        else if (a == "--json") json_path = next();
        else if (a == "--validate") validate_dir = next();
        else if (a == "--runs") runs = atoi(next().c_str());
        else if (a == "--warmup") warmups = atoi(next().c_str());
        else if (a == "--config") config = next();
        else if (a == "--resident-layers") resident_layers = atoi(next().c_str());
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    double t_start = now_s();
    int dev = 0;
    CK_CUDA(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CK_CUDA(cudaGetDeviceProperties(&prop, dev));
    int driver = 0, rt = 0;
    cudaDriverGetVersion(&driver);
    cudaRuntimeGetVersion(&rt);
    fprintf(stderr, "[native] GPU=%s CC=%d.%d SMs=%d driver_api=%d runtime=%d\n", prop.name,
            prop.major, prop.minor, prop.multiProcessorCount, driver, rt);

    cudaStream_t stream;
    CK_CUDA(cudaStreamCreate(&stream));
    if (resident_layers < 0) resident_layers = config == "lowmem" ? 0 : config == "balanced" ? 12 : 30;
    // DiT layer weights of layers >= resident_layers are streamed from pinned host memory; modulation and
    // cross-attention K/V stay resident (read by init_ops / every step).
    Package pkg;
    pkg.resident_layers = resident_layers;
    auto skip = [resident_layers](const std::string& n) {
        if (n.rfind("blocks.", 0) != 0) return false;
        size_t dot = n.find('.', 7);
        if (dot == std::string::npos) return false;
        int layer = atoi(n.substr(7, dot - 7).c_str());
        if (layer < resident_layers) return false;
        std::string tail = n.substr(dot + 1);
        return !(tail == "modulation" || tail == "cross_k" || tail == "cross_v");
    };
    pkg = Package::load(pkg_dir, stream, skip);
    pkg.resident_layers = resident_layers;
    fprintf(stderr, "[native] package loaded (%.2fs, %.2f GiB blob; resident %.2f GiB, streamed (pinned host) %.2f GiB, config %s, resident layers %d)\n",
            pkg.load_seconds, pkg.blob_bytes / 1073741824.0, pkg.device_bytes / 1073741824.0, pkg.host_bytes / 1073741824.0, config.c_str(), resident_layers);
    RecavsrModel model;
    Dumper dumper;
    if (!validate_dir.empty()) {
        dumper.enabled = true;
        dumper.dir = validate_dir;
    }
    model.init(&pkg, stream, &dumper);
    CK_CUDA(cudaStreamSynchronize(stream));
    size_t free0, total0;
    cudaMemGetInfo(&free0, &total0);
    fprintf(stderr, "[native] weights %.2f GiB, arena %.2f GiB, free %.2f GiB\n",
            model.device_bytes_weights / 1073741824.0, model.device_bytes_arena / 1073741824.0,
            free0 / 1073741824.0);

    // input: 6 blocks [3][T][960][1280] f32 (21,8,8,8,8,8 frames), pinned
    const int rgb_per_step[6] = {21, 8, 8, 8, 8, 8};
    const int lat_per_step[6] = {6, 2, 2, 2, 2, 2};
    const size_t FRAME_F32 = 3L * 960 * 1280;
    std::vector<long> block_off(6);
    long total_vals = 0;
    for (int s = 0; s < 6; s++) { block_off[s] = total_vals; total_vals += rgb_per_step[s] * FRAME_F32; }
    float* lq_pinned;
    CK_CUDA(cudaMallocHost(&lq_pinned, total_vals * 4));
    {
        FILE* f = fopen(input_path.c_str(), "rb");
        if (!f) { fprintf(stderr, "cannot open input\n"); return 1; }
        size_t got = fread(lq_pinned, 4, total_vals, f);
        fclose(f);
        if (got != (size_t)total_vals) { fprintf(stderr, "input size mismatch %zu vs %ld\n", got, total_vals); return 1; }
    }
    const int OUT_FRAMES = 61;
    const size_t OUT_FRAME = 960L * 1280 * 3;
    uint8_t* out_pinned;
    CK_CUDA(cudaMallocHost(&out_pinned, OUT_FRAMES * OUT_FRAME));


    PhaseTimer pt_dit, pt_dec;
    pt_dit.init();
    pt_dec.init();

    int run_once_calls = 0;
    auto run_once = [&](bool validate) {
        dumper.enabled = validate;
        if (getenv("NATIVE_VALIDATE_ALL") && !validate_dir.empty()) {
            // optional: dump every run (cold / warmup / steady) into its own sub-folder (NATIVE_VALIDATE_ALL=1)
            dumper.enabled = true;
            std::string sub = validate_dir + "/r" + std::to_string(run_once_calls);
            CreateDirectoryA(sub.c_str(), nullptr);
            dumper.dir = sub;
        }
        run_once_calls++;
        // reset streaming state
        CK_CUDA(cudaMemsetAsync(model.recycle, 0, 48L * 2 * 4800 * 2, stream));
        int out_frame = 0, dec_step = 0;
        pt_dit.n = 0;
        pt_dec.n = 0;
        double t0 = now_s();
        pt_dit.mark(stream);
        pt_dec.mark(stream);
        for (int s = 0; s < 6; s++) {
            const int hist1 = std::min(3, s == 0 ? 0 : 21 + 8 * (s - 1));
            model.dit_step(s, lq_pinned + block_off[s], rgb_per_step[s], pt_dit);
            pt_dec.mark(stream);
            int lr_off = 0;
            for (int lat = 0; lat < lat_per_step[s]; lat++) {
                int take = dec_step == 0 ? 1 : 4;
                int frames_out = dec_step == 0 ? 1 : 4;
                model.decode_step(dec_step, lat_per_step[s], lat, hist1 + lr_off, frames_out, out_pinned + out_frame * OUT_FRAME);
                out_frame += frames_out;
                lr_off += take;
                dec_step++;
                pt_dec.mark(stream);
            }
            pt_dit.mark(stream);
        }
        CK_CUDA(cudaStreamSynchronize(stream));
        double t1 = now_s();
        if (out_frame != OUT_FRAMES) { fprintf(stderr, "frame count %d\n", out_frame); exit(3); }
        return t1 - t0;
    };

    // first use (cold): includes JIT-free module load but first-touch of kernels
    double first_use = run_once(false);
    fprintf(stderr, "[native] first use (cold) loop %.3fs\n", first_use);
    std::vector<double> warm, steady;
    std::vector<std::string> hashes;
    std::string first_hash;
    {
        Sha256 sha;
        sha.update(out_pinned, OUT_FRAMES * OUT_FRAME);
        first_hash = sha.hex();
    }
    for (int i = 0; i < warmups; i++) {
        double t = run_once(false);
        warm.push_back(t);
        fprintf(stderr, "[native] warmup %d: %.3fs\n", i, t);
    }
    MemSampler sampler;
    sampler.start();
    std::vector<std::vector<float>> dit_phases, dec_steps_ms;
    for (int i = 0; i < runs; i++) {
        bool val = !validate_dir.empty() && i == 0;
        double t = run_once(val);
        steady.push_back(t);
        pt_dit.collect();
        pt_dec.collect();
        std::vector<float> ph;
        for (int k = 0; k < pt_dit.n - 1; k++) ph.push_back(pt_dit.ms[k]);
        dit_phases.push_back(ph);
        std::vector<float> ds;
        for (int k = 0; k < pt_dec.n - 1; k++) ds.push_back(pt_dec.ms[k]);
        dec_steps_ms.push_back(ds);
        Sha256 sha;
        sha.update(out_pinned, OUT_FRAMES * OUT_FRAME);
        hashes.push_back(sha.hex());
        fprintf(stderr, "[native] run %d: loop %.3fs sha256=%s\n", i, t, hashes.back().c_str());
    }
    sampler.finish();
    if (!output_path.empty()) {
        FILE* f = fopen(output_path.c_str(), "wb");
        fwrite(out_pinned, 1, OUT_FRAMES * OUT_FRAME, f);
        fclose(f);
    }
    // ---- JSON report -------------------------------------------------------
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    auto phase_sum = [&](int idx0, int idx1) {
        // dit phase indices per step: 0 lq_proj, 1 embeddings, 2 blocks, 3 output
        std::vector<double> per_run;
        for (size_t r = 0; r < dit_phases.size(); r++) {
            double s = 0;
            for (int st = 0; st < 6; st++)
                for (int k = idx0; k <= idx1; k++) s += dit_phases[r][st * 5 + k];
            per_run.push_back(s / 1000.0);
        }
        return per_run;
    };
    std::vector<double> prefix_dit, body_dit, dit_total, dec_total, prefix_step, body_step;
    for (size_t r = 0; r < dit_phases.size(); r++) {
        double p = 0, b = 0, dpre = 0, dbody = 0;
        for (int st = 0; st < 6; st++) {
            double dit = 0;
            for (int k = 0; k < 4; k++) dit += dit_phases[r][st * 5 + k];
            (st == 0 ? p : b) += dit;
            (st == 0 ? dpre : dbody) += dit_phases[r][st * 5 + 4];
        }
        prefix_dit.push_back(p / 1000.0);
        body_dit.push_back(b / 1000.0);
        dit_total.push_back((p + b) / 1000.0);
        dec_total.push_back((dpre + dbody) / 1000.0);
        prefix_step.push_back((p + dpre) / 1000.0);
        body_step.push_back((b + dbody) / 1000.0);
    }
    auto dump_vec = [](FILE* f, const char* name, std::vector<double> v, bool last = false) {
        fprintf(f, "  \"%s\": [", name);
        for (size_t i = 0; i < v.size(); i++) fprintf(f, "%s%.6f", i ? ", " : "", v[i]);
        fprintf(f, "],\n");
        (void)last;
    };
    FILE* j = fopen(json_path.c_str(), "w");
    fprintf(j, "{\n");
    fprintf(j, "  \"backend\": \"native-cuda\",\n  \"config\": \"%s\",\n  \"resident_layers\": %d,\n  \"host_pinned_weights_bytes\": %zu,\n", config.c_str(), resident_layers, model.host_pinned_weights_bytes);
    fprintf(j, "  \"gpu\": \"%s\",\n  \"cc\": \"%d.%d\",\n  \"sms\": %d,\n  \"driver_api_version\": %d,\n  \"runtime_version\": %d,\n",
            prop.name, prop.major, prop.minor, prop.multiProcessorCount, driver, rt);
    fprintf(j, "  \"weights_gib\": %.3f,\n  \"arena_gib\": %.3f,\n  \"free_after_init_gib\": %.3f,\n",
            model.device_bytes_weights / 1073741824.0, model.device_bytes_arena / 1073741824.0,
            free0 / 1073741824.0);
    fprintf(j, "  \"device_total_mib\": %.1f,\n  \"device_min_free_mib_during_runs\": %.1f,\n",
            sampler.total.load() / 1048576.0, sampler.min_free.load() / 1048576.0);
    fprintf(j, "  \"load_package_s\": %.3f,\n  \"first_use_loop_s\": %.3f,\n", pkg.load_seconds, first_use);
    dump_vec(j, "warmup_loop_s", warm);
    dump_vec(j, "steady_loop_s", steady);
    fprintf(j, "  \"steady_loop_median_s\": %.6f,\n  \"fps\": %.4f,\n", med(steady), 61.0 / med(steady));
    dump_vec(j, "dit_prefix_s", prefix_dit);
    dump_vec(j, "dit_body5_s", body_dit);
    dump_vec(j, "dit_total_s", dit_total);
    dump_vec(j, "decoder_total_s", dec_total);
    dump_vec(j, "prefix_step_s", prefix_step);
    dump_vec(j, "body_decoder5_s", body_step);
    dump_vec(j, "lq_proj_total_s", phase_sum(0, 0));
    dump_vec(j, "patch_embed_total_s", phase_sum(1, 1));
    dump_vec(j, "dit_blocks_total_s", phase_sum(2, 2));
    dump_vec(j, "dit_out_total_s", phase_sum(3, 3));
    fprintf(j, "  \"output_sha256_per_run\": [");
    for (size_t i = 0; i < hashes.size(); i++) fprintf(j, "%s\"%s\"", i ? ", " : "", hashes[i].c_str());
    fprintf(j, "],\n");
    bool det = true;
    for (auto& h : hashes) det = det && (h == hashes[0]);
    fprintf(j, "  \"deterministic_across_runs\": %s,\n", det ? "true" : "false");
    fprintf(j, "  \"first_use_output_sha256\": \"%s\",\n", first_hash.c_str());
    fprintf(j, "  \"decoder_step_ms_per_run\": [\n");
    for (size_t r = 0; r < dec_steps_ms.size(); r++) {
        fprintf(j, "    [");
        int idx = 0, cnt = 0;
        for (int st = 0; st < 6; st++) {
            idx++;  // DiT interval
            for (int lat = 0; lat < lat_per_step[st]; lat++) {
                fprintf(j, "%s%.3f", cnt ? ", " : "", dec_steps_ms[r][idx++]);
                cnt++;
            }
        }
        fprintf(j, "]%s\n", r + 1 < dec_steps_ms.size() ? "," : "");
    }
    fprintf(j, "  ],\n");
    fprintf(j, "  \"dit_phase_ms_per_run\": [\n");
    for (size_t r = 0; r < dit_phases.size(); r++) {
        fprintf(j, "    [");
        for (size_t k = 0; k < dit_phases[r].size(); k++) fprintf(j, "%s%.3f", k ? ", " : "", dit_phases[r][k]);
        fprintf(j, "]%s\n", r + 1 < dit_phases.size() ? "," : "");
    }
    fprintf(j, "  ],\n");
    fprintf(j, "  \"wall_total_s\": %.3f\n", now_s() - t_start);
    fprintf(j, "}\n");
    fclose(j);
    return 0;
}
