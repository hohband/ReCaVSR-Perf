// Native NVIDIA CUDA executor for ReCaVSR B1 (RTX 5060 Ti, sm_120).
#include "native_common.cuh"
#include "kernels.cuh"
#include "cutlass_ops.cuh"
#include "attn.cuh"
#include "dit.cuh"
#include "flash.cuh"
#include <chrono>
#include <thread>
#include <atomic>
#include <filesystem>

static uint64_t fnv1a64(const uint8_t* data, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= data[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct MemSampler {
    std::atomic<bool> stop{false};
    std::thread th;
    size_t total = 0;
    size_t start_used = 0;
    size_t max_used = 0;
    size_t min_free = (size_t)-1;
    int samples = 0;
    void sample() {
        size_t freeb = 0, totalb = 0;
        cudaMemGetInfo(&freeb, &totalb);
        size_t used = totalb - freeb;
        if (samples == 0) { total = totalb; start_used = used; }
        if (used > max_used) max_used = used;
        if (freeb < min_free) min_free = freeb;
        samples++;
    }
    void start() {
        sample();
        stop = false;
        th = std::thread([this]() {
            while (!stop.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                sample();
            }
        });
    }
    void finish() {
        stop = true;
        if (th.joinable()) th.join();
        sample();
    }
};

static void load_noise(const std::string& work_dir, int step, float*& out) {
    std::vector<uint8_t> bytes = read_file_bytes(work_dir + "/noise/noise_" + (step < 10 ? "0" : "") + std::to_string(step) + ".bin");
    out = gpu_alloc<float>(bytes.size() / 4);
    CUDA_CHECK(cudaMemcpy(out, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
}

int main(int argc, char** argv) {
    std::string model_dir = "checkpoints";
    std::string work_dir = "benchmarks/native_cuda/work";
    std::string out_frames_path = "benchmarks/native_cuda/work/out_frames.bin";
    std::string out_json_path = "benchmarks/native_cuda/work/report.json";
    int warmups = 2, runs = 3;
    bool dump = false;
    std::string dump_dir;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing arg for " + a); return argv[++i]; };
        if (a == "--model-dir") model_dir = next();
        else if (a == "--work-dir") work_dir = next();
        else if (a == "--out-frames") out_frames_path = next();
        else if (a == "--out-json") out_json_path = next();
        else if (a == "--warmups") warmups = atoi(next().c_str());
        else if (a == "--runs") runs = atoi(next().c_str());
        else if (a == "--dump-dir") { dump = true; dump_dir = next(); }
        else if (a == "--help") { printf("usage: --model-dir DIR --work-dir DIR --out-frames FILE --out-json FILE [--warmups N --runs N]\n"); return 0; }
    }
    if (dump) {
        std::filesystem::create_directories(dump_dir);
        g_dump_dir = dump_dir;
    }
    auto t_start = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaSetDevice(0));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("[native] GPU %s sm_%d%d mem %.2f GiB\n", prop.name, prop.major, prop.minor, prop.totalGlobalMem / 1073741824.0);

    MemSampler sampler;
    sampler.start();

    // ---- Load inputs ----
    std::string meta_path = work_dir + "/assets_meta.json";
    std::vector<uint8_t> raw_host = read_file_bytes(work_dir + "/frames_b1.bin");
    if (raw_host.size() != (size_t)TOTAL_RGB * IN_H * IN_W * 3)
        throw std::runtime_error("unexpected frames_b1.bin size");
    uint8_t* raw_gpu = nullptr;
    CUDA_CHECK(cudaMalloc(&raw_gpu, raw_host.size()));
    CUDA_CHECK(cudaMemcpy(raw_gpu, raw_host.data(), raw_host.size(), cudaMemcpyHostToDevice));
    float* noise_gpu[6];
    for (int s = 0; s < 6; ++s) load_noise(work_dir, s, noise_gpu[s]);

    DitModelWeights dm;
    FlashModelWeights fm;
    LqRunner lq;
    DitWorkspace dw;
    FlashWorkspace fw;

    auto t_load0 = std::chrono::steady_clock::now();
    dit_load(dm, model_dir, stream);
    // prompt
    {
        SafeTensors pst;
        pst.open(model_dir + "/prompt.safetensors");
        dm.prompt = upload_bf16(pst, "positive", (size_t)512 * 4096);
    }
    load_dit_rope(dm, work_dir + "/rope_dit.bin");
    dit_init_conditioning(dm, model_dir, stream);
    flash_load(fm, model_dir, stream);
    lq.init();
    dw.init();
    fw.init();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    size_t free_after_load = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after_load, &total_mem));
    printf("[native] loaded weights/workspaces in %.2f s, gpu allocated %.2f GiB, free %.2f GiB\n",
           load_s, g_gpu_peak / 1073741824.0, free_after_load / 1073741824.0);

    size_t frame_bytes = (size_t)3 * OUT_H * OUT_W;
    size_t out_bytes = (size_t)TOTAL_RGB * frame_bytes;
    uint8_t* host_out = nullptr;
    CUDA_CHECK(cudaHostAlloc((void**)&host_out, out_bytes, cudaHostAllocDefault));

    auto reset_state = [&]() {
        for (int i = 0; i < DIT_LAYERS; ++i) {
            for (int f = 0; f < 64; ++f) dm.layers[i].frame_to_slot[f] = -1;
            dm.layers[i].next_frame = 0;
        }
    };

    struct RunResult {
        double wall_s = 0;
        double gpu_ms = 0;
        double dit_ms = 0;
        double dec_ms = 0;
        uint64_t hash = 0;
        int frames = 0;
    };

    auto run_once = [&](bool save_output) -> RunResult {
        reset_state();
        DitSession sess;
        int decoder_frame = 0;
        int global_frame = 0;
        double dit_ms = 0, dec_ms = 0;
        cudaEvent_t ev_start, ev_end;
        CUDA_CHECK(cudaEventCreate(&ev_start));
        CUDA_CHECK(cudaEventCreate(&ev_end));
        std::vector<cudaEvent_t> evs;
        for (int b = 0; b < 6; ++b) for (int k = 0; k < 3; ++k) {
            cudaEvent_t e; CUDA_CHECK(cudaEventCreate(&e)); evs.push_back(e);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        for (int b = 0; b < 6; ++b) {
            int block_start = (b == 0) ? 0 : (PREFIX_RGB + (b - 1) * BODY_RGB);
            int block_frames = (b == 0) ? PREFIX_RGB : BODY_RGB;
            int T = (b == 0) ? PREFIX_LATENT : BODY_LATENT;
            cudaEvent_t e0 = evs[b * 3 + 0], e1 = evs[b * 3 + 1], e2 = evs[b * 3 + 2];
            CUDA_CHECK(cudaEventRecord(e0, stream));
            lq.forward(dm, raw_gpu, block_start, block_frames, block_frames, b == 0, stream);
            const bf16* recycle = (b == 0) ? dw.recycle_zero : dw.recycle_out;
            dit_step(dm, dw, lq, sess, noise_gpu[b], recycle, T, stream);
            CUDA_CHECK(cudaEventRecord(e1, stream));
            int lr_off = 0;
            int lr_base = (b == 0) ? 0 : 2; // body lr_buf slots 0,1 hold conv1 history
            for (int i = 0; i < T; ++i) {
                int n_lr = (decoder_frame == 0) ? 1 : 4;
                const bf16* lrf = lq.lr_buf + (size_t)(lr_base + lr_off) * LAT_SPAN * 768;
                const float* latf = dw.result + (size_t)i * 48 * LAT_SPAN;
                int emitted = flash_step(fm, fw, decoder_frame, latf, lrf, n_lr,
                                         host_out, global_frame, stream);
                global_frame += emitted;
                lr_off += n_lr;
                decoder_frame++;
            }
            CUDA_CHECK(cudaEventRecord(e2, stream));
        }
        CUDA_CHECK(cudaEventRecord(ev_end, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        float total_ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev_start, ev_end));
        for (int b = 0; b < 6; ++b) {
            float a = 0, bb = 0, c = 0;
            CUDA_CHECK(cudaEventElapsedTime(&a, evs[b * 3 + 0], evs[b * 3 + 1]));
            CUDA_CHECK(cudaEventElapsedTime(&bb, evs[b * 3 + 1], evs[b * 3 + 2]));
            dit_ms += a; dec_ms += bb; (void)c;
        }
        for (auto e : evs) cudaEventDestroy(e);
        cudaEventDestroy(ev_start); cudaEventDestroy(ev_end);
        RunResult r;
        r.wall_s = wall_s;
        r.gpu_ms = total_ms;
        r.dit_ms = dit_ms;
        r.dec_ms = dec_ms;
        r.frames = global_frame;
        r.hash = fnv1a64(host_out, out_bytes);
        if (save_output) {
            std::ofstream f(out_frames_path, std::ios::binary);
            if (!f) throw std::runtime_error("cannot write " + out_frames_path);
            f.write((const char*)host_out, (std::streamsize)out_bytes);
        }
        return r;
    };

    std::vector<RunResult> warm, steady;
    for (int i = 0; i < warmups; ++i) {
        RunResult r = run_once(false);
        printf("[native] warmup %d: wall=%.3fs gpu=%.3fs dit=%.3fs dec=%.3fs frames=%d\n",
               i + 1, r.wall_s, r.gpu_ms / 1000, r.dit_ms / 1000, r.dec_ms / 1000, r.frames);
        warm.push_back(r);
    }
    for (int i = 0; i < runs; ++i) {
        RunResult r = run_once(i == runs - 1);
        printf("[native] run %d: wall=%.3fs gpu=%.3fs dit=%.3fs dec=%.3fs frames=%d hash=%016llx\n",
               i + 1, r.wall_s, r.gpu_ms / 1000, r.dit_ms / 1000, r.dec_ms / 1000, r.frames,
               (unsigned long long)r.hash);
        steady.push_back(r);
    }
    sampler.finish();
    double wall_median = 0;
    {
        std::vector<double> vals;
        for (auto& r : steady) vals.push_back(r.wall_s);
        std::sort(vals.begin(), vals.end());
        wall_median = vals[vals.size() / 2];
    }
    printf("[native] steady median wall=%.3fs (%.3f fps) peak external used=%.1f MiB min_free=%.1f MiB gpu_peak_alloc=%.2f GiB\n",
           wall_median, TOTAL_RGB / wall_median, sampler.max_used / 1048576.0,
           sampler.min_free / 1048576.0, g_gpu_peak / 1073741824.0);

    // Minimal JSON report
    {
        std::ofstream j(out_json_path);
        j << "{\n";
        j << "  \"backend\": \"native_cuda\",\n";
        j << "  \"gpu\": \"" << prop.name << "\",\n";
        j << "  \"cc\": \"" << prop.major << "." << prop.minor << "\",\n";
        j << "  \"load_s\": " << load_s << ",\n";
        j << "  \"warmups\": " << warmups << ",\n";
        j << "  \"runs\": " << runs << ",\n";
        j << "  \"frames\": " << TOTAL_RGB << ",\n";
        j << "  \"steady_wall_s\": [";
        for (size_t i = 0; i < steady.size(); ++i) j << (i ? ", " : "") << steady[i].wall_s;
        j << "],\n";
        j << "  \"steady_gpu_ms\": [";
        for (size_t i = 0; i < steady.size(); ++i) j << (i ? ", " : "") << steady[i].gpu_ms;
        j << "],\n";
        j << "  \"steady_dit_ms\": [";
        for (size_t i = 0; i < steady.size(); ++i) j << (i ? ", " : "") << steady[i].dit_ms;
        j << "],\n";
        j << "  \"steady_dec_ms\": [";
        for (size_t i = 0; i < steady.size(); ++i) j << (i ? ", " : "") << steady[i].dec_ms;
        j << "],\n";
        j << "  \"hashes\": [";
        for (size_t i = 0; i < steady.size(); ++i) j << (i ? ", " : "") << "\"" << std::hex << steady[i].hash << std::dec << "\"";
        j << "],\n";
        j << "  \"steady_median_wall_s\": " << wall_median << ",\n";
        j << "  \"fps\": " << (TOTAL_RGB / wall_median) << ",\n";
        j << "  \"gpu_peak_alloc_gib\": " << (g_gpu_peak / 1073741824.0) << ",\n";
        j << "  \"external_peak_used_mib\": " << (sampler.max_used / 1048576.0) << ",\n";
        j << "  \"external_min_free_mib\": " << (sampler.min_free / 1048576.0) << "\n";
        j << "}\n";
    }
    return 0;
}
