// Stage implementations included by vk_executor.cpp.
#include <cmath>

static inline float bf16_to_f(uint16_t h) {
  uint32_t x = (uint32_t)h << 16;
  float f; memcpy(&f, &x, 4); return f;
}
static inline uint16_t f_to_bf16(float f) {
  uint32_t x; memcpy(&x, &f, 4);
  uint32_t lsb = (x >> 16) & 1u;
  x += 0x7fffu + lsb;
  return (uint16_t)(x >> 16);
}

static const int kActionsCaps[30] = {0,0,1,0,2,0,2,4,0,4,4,6,2,6,2,6,2,6,4,4,2,0,4,2,0,2,0,1,0,0};
static const char* kActions[30] = {
  "none","none","recent_1","none","recent_2","none","recent_2","recent_4","none","recent_2_anchor",
  "recent_4","recent_4_anchor","recent_2","recent_4_anchor","anchor","recent_4_anchor","recent_2",
  "recent_4_anchor","recent_2_anchor","recent_4","recent_2","none","recent_2_anchor","recent_2","none",
  "recent_2","none","recent_1","none","none"};

static void upload_sync(Executor& ex, VkBuffer dst, uint64_t dstOff, const void* data, uint64_t bytes) {
  if (!bytes) return;
  Buffer st = ex.vk.make_buffer(align_up(bytes, 16), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, true);
  memcpy(st.mapped, data, (size_t)bytes);
  ex.vk.record_begin();
  ex.vk.copy_buf(st.buf, dst, 0, dstOff, bytes);
  ex.vk.barrier_all();
  ex.vk.record_end_submit();
  ex.vk.destroy_buffer(st);
}

static std::vector<uint8_t> read_weight_file_bytes(Executor& ex, const std::string& name) {
  auto it = ex.tref.find(name);
  if (it == ex.tref.end()) { fprintf(stderr, "missing weight %s\n", name.c_str()); exit(1); }
  auto& t = it->second;
  auto git = ex.groups.find(t.group);
  uint64_t off = git->second.info.file_offset + t.offset;
  uint64_t bytes = 0;
  if (t.dtype == "bf16") bytes = t.numel * 2; else if (t.dtype == "f32") bytes = t.numel * 4; else bytes = t.numel;
  std::string path = (fs::path(ex.data_dir) / (git->second.info.file.empty() ? ex.weights_file : git->second.info.file)).string();
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) { fprintf(stderr, "cannot open weights.bin\n"); exit(1); }
  _fseeki64(f, (int64_t)off, SEEK_SET);
  std::vector<uint8_t> out(bytes);
  if (fread(out.data(), 1, bytes, f) != bytes) { fprintf(stderr, "short weight read %s\n", name.c_str()); exit(1); }
  fclose(f);
  return out;
}

static void compute_timestep_embedding(float timestep, std::vector<uint16_t>& out) {
  // diffusers get_timestep_embedding(256, flip_sin_to_cos=True, downscale_freq_shift=0)
  const int half = 128;
  out.assign(256, 0);
  for (int i = 0; i < half; ++i) {
    float exponent = -std::log(10000.0f) * (float)i / (float)half;
    float emb = std::exp(exponent);
    float ang = timestep * emb;
    float s = std::sin(ang), c = std::cos(ang);
    out[i] = f_to_bf16(c);
    out[i + half] = f_to_bf16(s);
  }
}

static void stage_conditioning(Executor& ex) {
  double t0 = now_s();
  uint32_t Mpad256 = 96;
  // upload padded timestep embedding vector [96,256] to arena
  uint64_t teBytes = (uint64_t)Mpad256 * 256 * 2;
  uint64_t teOff = ex.arena.alloc(teBytes, "teA");
  std::vector<uint16_t> te((size_t)Mpad256 * 256, 0);
  std::vector<uint16_t> te1;
  compute_timestep_embedding(1000.0f, te1);
  memcpy(te.data(), te1.data(), 256 * 2);
  upload_sync(ex, ex.arena.buf, teOff, te.data(), teBytes);

  uint64_t t1Off = ex.arena.alloc(96ull * 3072 * 2, "cond_t1");
  uint64_t t2Off = ex.arena.alloc(96ull * 3072 * 2, "cond_t2");
  uint64_t tprojOff = ex.arena.alloc(96ull * 18432 * 2, "cond_tproj");
  uint64_t encAOff = ex.arena.alloc(576ull * 4096 * 2, "cond_encA");
  uint64_t enc1Off = ex.arena.alloc(576ull * 3072 * 2, "cond_enc1");
  uint64_t encHOff = ex.arena.alloc(576ull * 3072 * 2, "cond_encH");
  uint64_t tembSaveOff = ex.arena.alloc(3072ull * 2, "cond_temb");

  ex.vk.record_begin();
  // copy prompt rows 0..511 into encA (padded rows zero thanks to arena zero-init)
  {
    auto& pa = ex.aref["prompt"];
    uint64_t bytes = 512ull * 4096ull * 2ull;
    ex.vk.copy_buf(ex.const_dev.buf, ex.arena.buf, pa.offset, encAOff, bytes);
    ex.vk.barrier_all();
  }
  // time_embedder linear1: [96,256] x [256,3072]
  ex.gemm(ex.arena.buf, teOff, 256, ex.getT("condition_embedder.time_embedder.linear_1.weight"),
          &ex.getT("condition_embedder.time_embedder.linear_1.bias"), ex.arena.buf, t1Off, 3072, 96, 3072, 256);
  {
    uint32_t nw = 96u * 3072u / 2u;
    struct PC{uint32_t nWords;} pc{nw};
    ex.dispatch("bf16_silu", (nw + 255u) / 256u, 1, 1, &pc, sizeof(pc), {ex.descA(t1Off), ex.descA(t1Off)});
  }
  ex.gemm(ex.arena.buf, t1Off, 3072, ex.getT("condition_embedder.time_embedder.linear_2.weight"),
          &ex.getT("condition_embedder.time_embedder.linear_2.bias"), ex.arena.buf, t2Off, 3072, 96, 3072, 3072);
  // save temb row0 (un-silu'd) then silu t2 in place
  ex.vk.barrier_all();
  ex.vk.copy_buf(ex.arena.buf, ex.arena.buf, t2Off, tembSaveOff, 3072 * 2);
  {
    uint32_t nw = 96u * 3072u / 2u;
    struct PC{uint32_t nWords;} pc{nw};
    ex.dispatch("bf16_silu", (nw + 255u) / 256u, 1, 1, &pc, sizeof(pc), {ex.descA(t2Off), ex.descA(t2Off)});
  }
  ex.gemm(ex.arena.buf, t2Off, 3072, ex.getT("condition_embedder.time_proj.weight"),
          &ex.getT("condition_embedder.time_proj.bias"), ex.arena.buf, tprojOff, 18432, 96, 18432, 3072);
  // text_embedder linear1 + gelu + linear2
  ex.gemm(ex.arena.buf, encAOff, 4096, ex.getT("condition_embedder.text_embedder.linear_1.weight"),
          &ex.getT("condition_embedder.text_embedder.linear_1.bias"), ex.arena.buf, enc1Off, 3072, 576, 3072, 4096);
  {
    uint32_t nw = 576u * 3072u / 2u;
    struct PC{uint32_t nWords;} pc{nw};
    ex.dispatch("bf16_gelu_tanh", (nw + 255u) / 256u, 1, 1, &pc, sizeof(pc), {ex.descA(enc1Off), ex.descA(enc1Off)});
  }
  ex.gemm(ex.arena.buf, enc1Off, 3072, ex.getT("condition_embedder.text_embedder.linear_2.weight"),
          &ex.getT("condition_embedder.text_embedder.linear_2.bias"), ex.arena.buf, encHOff, 3072, 576, 3072, 3072);
  ex.vk.record_end_submit();
  double tcondgpu = now_s();

  // host-side modulation table + normout shift/scale computation
  std::vector<uint8_t> tembBytes = ex.read_device(ex.arena.buf, tembSaveOff, 3072 * 2);
  std::vector<uint8_t> tprojBytes = ex.read_device(ex.arena.buf, tprojOff, 18432 * 2);
  const uint16_t* temb = (const uint16_t*)tembBytes.data();
  const uint16_t* tproj = (const uint16_t*)tprojBytes.data();
  std::vector<float> modTable(30ull * 6 * 3072);
  for (int b = 0; b < 30; ++b) {
    std::string name = "blocks." + std::to_string(b) + ".scale_shift_table";
    auto bytes = read_weight_file_bytes(ex, name);
    const uint16_t* tab = (const uint16_t*)bytes.data(); // [6,3072] bf16
    for (int s = 0; s < 6; ++s)
      for (int d = 0; d < 3072; ++d)
        modTable[((size_t)b * 6 + s) * 3072 + d] = bf16_to_f(tab[s * 3072 + d]) + bf16_to_f(tproj[s * 3072 + d]);
  }
  upload_sync(ex, ex.mod_table.buf, 0, modTable.data(), modTable.size() * 4);
  {
    auto bytes = read_weight_file_bytes(ex, "scale_shift_table"); // misc [2,3072] bf16
    const uint16_t* tab = (const uint16_t*)bytes.data();
    std::vector<uint16_t> nm(2 * 3072);
    for (int s = 0; s < 2; ++s)
      for (int d = 0; d < 3072; ++d)
        nm[s * 3072 + d] = f_to_bf16(bf16_to_f(tab[s * 3072 + d]) + bf16_to_f(temb[d]));
    upload_sync(ex, ex.normout_mod.buf, 0, nm.data(), nm.size() * 2);
    if (ex.want_dump) ex.write_dump("normout_mod", nm.data(), nm.size() * 2);
  }
  if (ex.want_dump) {
    ex.write_dump("temb", tembBytes.data(), tembBytes.size());
    ex.write_dump("timestep_proj", tprojBytes.data(), tprojBytes.size());
    ex.write_dump("modulation0", modTable.data(), 6ull * 3072 * 4);
    ex.write_dump("modulation29", modTable.data() + 29ull * 6 * 3072, 6ull * 3072 * 4);
  }

  // Cross-attention K/V precompute for all 30 layers
  uint64_t ckOff = ex.arena.alloc(576ull * 3072 * 2, "ckTmp");
  uint64_t cvOff = ex.arena.alloc(576ull * 3072 * 2, "cvTmp");
  uint64_t layerBytes = 512ull * 3072 * 2;
  ex.vk.record_begin();
  for (int l = 0; l < 30; ++l) {
    ex.load_block(l);
    std::string pfx = "blocks." + std::to_string(l) + ".attn2.";
    ex.gemm(ex.arena.buf, encHOff, 3072, ex.getT(pfx + "to_k.weight"), &ex.getT(pfx + "to_k.bias"),
            ex.arena.buf, ckOff, 3072, 576, 3072, 3072, false);
    {
      struct PC { uint32_t nVec, dim; float eps; } pc{512, 3072, 1e-6f};
      std::vector<VkRuntime::Desc> ds = {ex.descA(ckOff), ex.desc(ex.getT(pfx + "norm_k.weight")), {ex.cross_k, (uint64_t)l * layerBytes, VK_WHOLE_SIZE}};
      ex.dispatch("rmsnorm_general", 512, 1, 1, &pc, sizeof(pc), ds);
    }
    ex.gemm(ex.arena.buf, encHOff, 3072, ex.getT(pfx + "to_v.weight"), &ex.getT(pfx + "to_v.bias"),
            ex.arena.buf, cvOff, 3072, 576, 3072, 3072, false);
    ex.vk.barrier_all();
    ex.vk.copy_buf(ex.arena.buf, ex.cross_v, cvOff, (uint64_t)l * layerBytes, layerBytes);
    ex.vk.barrier_all();
  }
  ex.vk.record_end_submit();
  if (ex.want_dump) {
    ex.dump_device("encoder_hidden_states", ex.arena.buf, encHOff, 512ull * 3072 * 2);
    ex.dump_device("cross_k0", ex.cross_k, 0, layerBytes);
    ex.dump_device("cross_v0", ex.cross_v, 0, layerBytes);
  }
  double t1 = now_s();
  printf("[cond] gpu_submit1=%.2fs total=%.2fs\n", tcondgpu - t0, t1 - t0);
  ex.arena.reset();
}

struct Conv3dPC { uint32_t nSegs, taps, Cin, Np, HpadIn, WpadIn, Hout, Wbuf, nSegX, strideS, strideT, hasBias, GM, GN, CinPad, Ldb; };

static int conv2_pad() {
  static int pad = -1;
  if (pad < 0) { const char* e = getenv("VK_CONV2_PAD"); pad = e ? atoi(e) : 48; }
  return pad;
}
static int conv1_pad() {
  static int pad = -1;
  if (pad < 0) { const char* e = getenv("VK_CONV1_PAD"); pad = e ? atoi(e) : 64; }
  return pad;
}

static void conv3d_dispatch(Executor& ex, VkBuffer aBuf, uint64_t aOff,
                            const std::string& wName, const std::string& bName,
                            VkBuffer cBuf, uint64_t cOff,
                            uint32_t nSegs, uint32_t taps, uint32_t Cin, uint32_t Np,
                            uint32_t HpadIn, uint32_t WpadIn, uint32_t Hout, uint32_t Wbuf,
                            uint32_t nSegX, uint32_t strideS, uint32_t strideT) {
  TLoc B = ex.getT(wName), bias = ex.getT(bName);
  uint32_t GM = (Np >= 3072u) ? 16u : 32u;
  uint32_t GN = (Np >= 3072u) ? 24u : 8u;
  static int gmEnv = -1, gnEnv = -1;
  if (gmEnv < 0) {
    const char* gm = getenv("VK_CONV_GM");
    const char* gn = getenv("VK_CONV_GN");
    gmEnv = gm ? atoi(gm) : 0; gnEnv = gn ? atoi(gn) : 0;
  }
  if (gmEnv > 0) GM = (uint32_t)gmEnv;
  if (gnEnv > 0) GN = (uint32_t)gnEnv;
  static int en192 = -1;
  if (en192 < 0) { const char* e = getenv("VK_CONV_192"); en192 = e ? atoi(e) : 1; }
  bool use192 = en192 != 0;
  uint32_t cinPad = Cin + (strideS == 2u ? (uint32_t)conv2_pad() : (uint32_t)conv1_pad());
  uint32_t ldb = (uint32_t)B.cols;
  if (ldb < Np) ldb = Np;
  Conv3dPC pc{nSegs, taps, Cin, Np, HpadIn, WpadIn, Hout, Wbuf, nSegX, strideS, strideT, 1, GM, GN, cinPad, ldb};
  uint32_t gridSeg = use192 ? (nSegs + 11u) / 12u : (nSegs + 5u) / 6u;
  uint32_t gridN = Np / 128u;
  uint32_t mg = (gridSeg + GM - 1u) / GM, ng = (gridN + GN - 1u) / GN;
  uint32_t wgs = mg * ng * GM * GN;
  std::vector<VkRuntime::Desc> ds = {{aBuf, aOff, VK_WHOLE_SIZE},
                                     {B.buf, B.offset, VK_WHOLE_SIZE},
                                     {cBuf, cOff, VK_WHOLE_SIZE},
                                     {bias.buf, bias.offset, VK_WHOLE_SIZE}};
  if (ex.profile) ex.profLabel = "conv3d Cin=" + std::to_string(Cin) + " N=" + std::to_string(Np);
  ex.dispatch(use192 ? "conv3d_bf16_192" : "conv3d_bf16", wgs, 1, 1, &pc, sizeof(pc), ds);
  ex.profLabel.clear();
}

static void action_params(const char* a, int& recent, bool& anchor) {
  if (!strcmp(a, "recent_1")) { recent = 1; anchor = false; }
  else if (!strcmp(a, "recent_2")) { recent = 2; anchor = false; }
  else if (!strcmp(a, "recent_4")) { recent = 4; anchor = false; }
  else if (!strcmp(a, "anchor")) { recent = 0; anchor = true; }
  else if (!strcmp(a, "recent_2_anchor")) { recent = 2; anchor = true; }
  else if (!strcmp(a, "recent_4_anchor")) { recent = 4; anchor = true; }
  else { recent = 0; anchor = false; }
}


static void router_history(Executor& ex, int l, std::map<int, int>& slotsMap,
                           int start, int frames, uint32_t slots[8], uint32_t pos[8], uint32_t& nPast) {
  int origin = std::max(0, start + frames - 22);
  nPast = 0;
  for (auto& kv : slotsMap) {
    int frame = kv.first, slot = kv.second;
    int mapped = frame - origin;
    if (mapped < 0 || mapped >= 22) { fprintf(stderr, "router history position invalid l=%d frame=%d origin=%d\n", l, frame, origin); exit(1); }
    if (nPast >= 8) { fprintf(stderr, "router history overflow l=%d\n", l); exit(1); }
    slots[nPast] = (uint32_t)slot;
    pos[nPast] = (uint32_t)mapped;
    nPast++;
  }
}

static void router_commit(Executor& ex, int l, std::map<int, int>& slotsMap, int cap,
                          int start, int frames,
                          uint32_t srcFrame[6], uint32_t dstSlot[6], uint32_t& nCopy) {
  int recent = 0; bool anchor = false;
  action_params(kActions[l], recent, anchor);
  std::vector<int> cand;
  for (auto& kv : slotsMap) cand.push_back(kv.first);
  for (int f = 0; f < frames; ++f) cand.push_back(start + f);
  std::set<int> keep;
  if (recent > 0) {
    int n = (int)cand.size();
    for (int i = std::max(0, n - recent); i < n; ++i) keep.insert(cand[i]);
  }
  if (anchor) {
    std::vector<int> anchors;
    for (int c : cand) if (c >= 5 && ((c - 5) % 6) == 0) anchors.push_back(c);
    int n = (int)anchors.size();
    for (int i = std::max(0, n - 2); i < n; ++i) keep.insert(anchors[i]);
  }
  std::vector<int> selected;
  for (int c : cand) if (keep.count(c)) selected.push_back(c);
  std::map<int, int> newMap;
  for (auto& kv : slotsMap) if (keep.count(kv.first)) newMap[kv.first] = kv.second;
  std::set<int> used;
  for (auto& kv : newMap) used.insert(kv.second);
  std::vector<int> freeSlots;
  for (int s = 0; s < cap; ++s) if (!used.count(s)) freeSlots.push_back(s);
  nCopy = 0;
  for (int f : selected) {
    if (newMap.count(f)) continue;
    if (freeSlots.empty()) { fprintf(stderr, "router no free slot l=%d\n", l); exit(1); }
    if (f < start || f >= start + frames) { fprintf(stderr, "router selected old absent frame l=%d f=%d start=%d\n", l, f, start); exit(1); }
    int slot = freeSlots.front();
    freeSlots.erase(freeSlots.begin());
    newMap[f] = slot;
    if (nCopy >= 6) { fprintf(stderr, "router too many copies l=%d\n", l); exit(1); }
    srcFrame[nCopy] = (uint32_t)(f - start);
    dstSlot[nCopy] = (uint32_t)slot;
    nCopy++;
  }
  slotsMap = newMap;
}

#include "vk_decoder.inc"

static void stage_dit(Executor& ex) {
  ex.free_condition_embedder();
  ex.setup_pinned();
  ex.log_budget("after-pinned");
  const uint32_t blockWords = 3072u;
  auto assetOff = [&](const char* n) -> uint64_t {
    auto it = ex.aref.find(n);
    if (it == ex.aref.end()) { fprintf(stderr, "missing asset %s\n", n); exit(1); }
    return it->second.offset;
  };
  uint64_t spCosOff = assetOff("dit_spatial_cos"), spSinOff = assetOff("dit_spatial_sin");
  uint64_t tpCosOff = assetOff("dit_temporal_cos"), tpSinOff = assetOff("dit_temporal_sin");

  struct StepInfo { int startLat, frames, rgbStart, rgbFrames, leftPad, noiseIdx, t1out, nChunks; const char* noiseName; };
  StepInfo steps[6] = {
    {0, 6, 0, 21, 3, 0, 11, 3, "noise_00"},
    {6, 2, 21, 10, 0, 1, 4, 1, "noise_01"},
    {8, 2, 29, 10, 0, 2, 4, 1, "noise_02"},
    {10, 2, 37, 10, 0, 3, 4, 1, "noise_03"},
    {12, 2, 45, 10, 0, 4, 4, 1, "noise_04"},
    {14, 2, 53, 10, 0, 5, 4, 1, "noise_05"},
  };
  int nSteps = std::min(std::max(ex.max_dit_steps, 1), 6);
  std::map<int, int> layerSlots[30];
  uint64_t lastResultOff = 0, lastResultBytes = 0;
  double bench_dit_sum = 0, bench_dec_sum = 0, t_loop0 = now_s();

  for (int si = 0; si < nSteps; ++si) {
    StepInfo& st = steps[si];
    double t_step0 = now_s();
    ex.vk.record_begin();
    ex.arena.reset();
    uint32_t M = (uint32_t)st.frames * 1200u;

    // ---------------- LQ4xProj (RGB frames -> condition tokens) ----------------
    {
      uint64_t rawStart = (st.leftPad > 0) ? (uint64_t)st.rgbStart : (uint64_t)(st.rgbStart - 2);
      uint64_t rawBytes = (uint64_t)st.rgbFrames * 3686400ull;
      Executor::Alloc raw = ex.aalloc(rawBytes, "lq_raw");
      ex.vk.barrier_all();
      ex.vk.copy_buf(ex.assets_host.buf, ex.arena.buf, ex.assets_frames_off + rawStart * 3686400ull, raw.off, rawBytes);
      ex.vk.barrier_all();

      uint32_t Tpad1 = (uint32_t)st.rgbFrames + (uint32_t)st.leftPad;
      uint32_t c1PadWords = (768u + (uint32_t)conv1_pad()) / 2u;
      uint32_t c1Pix = Tpad1 * 62u * 82u;
      uint64_t pack1Words = (uint64_t)c1Pix * c1PadWords;
      Executor::Alloc c1in = ex.aalloc(pack1Words * 4ull, "lq_c1in");
      {
        struct PC { uint32_t totalPix, cinPadWords, Tpad, Hpad, Wpad, leftPad; } pc{c1Pix, c1PadWords, Tpad1, 62, 82, (uint32_t)st.leftPad};
        std::vector<VkRuntime::Desc> ds = {ex.descA(raw.off), ex.descA(c1in.off)};
        ex.dispatch("pack_conv1_input", c1Pix, 1, 1, &pc, sizeof(pc), ds);
      }
      ex.afree(raw);

      uint32_t T1out = (uint32_t)st.t1out;
      uint64_t c1outBytes = (uint64_t)T1out * 60ull * 80ull * 2048ull * 2ull;
      Executor::Alloc c1out = ex.aalloc(c1outBytes, "lq_c1out");
      conv3d_dispatch(ex, ex.arena.buf, c1in.off, "lq_proj.conv1.weight", "lq_proj.conv1.bias",
                      ex.arena.buf, c1out.off,
                      T1out * 60u * 5u, 36u, 768u, 2048u, 62u, 82u, 60u, 80u, 5u, 1u, 2u);
      ex.afree(c1in);
      {
        struct PC { uint32_t nPix, C; float eps; } pc{T1out * 60u * 80u, 2048u, 1e-6f};
        std::vector<VkRuntime::Desc> ds = {ex.descA(c1out.off), ex.desc(ex.getT("lq_proj.norm1.weight"))};
        ex.dispatch("channel_rmsnorm_silu_inplace", T1out * 60u * 80u, 1, 1, &pc, sizeof(pc), ds);
      }

      uint64_t lqCondBytes = (uint64_t)M * 3072ull * 2ull;
      Executor::Alloc lqCond = ex.aalloc(lqCondBytes, "lq_cond");
      for (int ch = 0; ch < st.nChunks; ++ch) {
        uint32_t cinPadWords = (2048u + (uint32_t)conv2_pad()) / 2u;
        uint32_t totalPix = 6u * 62u * 98u;
        uint64_t c2inWords = (uint64_t)totalPix * cinPadWords;
        Executor::Alloc c2in = ex.aalloc(c2inWords * 4ull, "lq_c2in");
        {
          struct PC { uint32_t totalPix, cinPadWords; int srcIdx[6]; } pc{totalPix, cinPadWords, {0,0,0,0,0,0}};
          if (st.leftPad > 0) {
            if (ch == 0) { int v[6] = {0,0,0,0,1,2}; memcpy(pc.srcIdx, v, sizeof(v)); }
            else if (ch == 1) { int v[6] = {1,2,3,4,5,6}; memcpy(pc.srcIdx, v, sizeof(v)); }
            else { int v[6] = {5,6,7,8,9,10}; memcpy(pc.srcIdx, v, sizeof(v)); }
          } else {
            int v[6] = {-1,-2,0,1,2,3}; memcpy(pc.srcIdx, v, sizeof(v));
          }
          std::vector<VkRuntime::Desc> ds = {ex.desc(ex.lq_hist), ex.descA(c1out.off), ex.descA(c2in.off)};
          ex.dispatch("pack_conv2_input", totalPix, 1, 1, &pc, sizeof(pc), ds);
        }
        uint64_t c2rawBytes = 2ull * 30ull * 48ull * 3072ull * 2ull;
        Executor::Alloc c2raw = ex.aalloc(c2rawBytes, "lq_c2raw");
        conv3d_dispatch(ex, ex.arena.buf, c2in.off, "lq_proj.conv2.weight", "lq_proj.conv2.bias",
                        ex.arena.buf, c2raw.off,
                        2u * 30u * 3u, 36u, 2048u, 3072u, 62u, 98u, 30u, 48u, 3u, 2u, 2u);
        ex.afree(c2in);
        uint64_t tokBytes = 2400ull * 3072ull * 2ull;
        Executor::Alloc tok = ex.aalloc(tokBytes, "lq_tok");
        {
          struct PC { uint32_t nTokens; float eps; } pc{2400u, 1e-6f};
          std::vector<VkRuntime::Desc> ds = {ex.descA(c2raw.off), ex.desc(ex.getT("lq_proj.norm2.weight")), ex.descA(tok.off)};
          ex.dispatch("conv2_post_compact", 2400u, 1, 1, &pc, sizeof(pc), ds);
        }
        ex.afree(c2raw);
        {
          TLoc B = ex.getT("lq_proj.out_proj.weight");
          TLoc bias = ex.getT("lq_proj.out_proj.bias");
          ex.gemm(ex.arena.buf, tok.off, 3072, B, &bias, ex.arena.buf, lqCond.off + (uint64_t)ch * 2400ull * 3072ull * 2ull,
                  3072, 2400, 3072, 3072, false);
        }
        ex.afree(tok);
      }
      // update conv1 activation history (last 2 frames) for next body step
      {
        uint64_t frameStride = 60ull * 80ull * 2048ull * 2ull;
        ex.vk.barrier_all();
        ex.vk.copy_buf(ex.arena.buf, ex.lq_hist.buf, c1out.off + (uint64_t)(T1out - 2u) * frameStride, 0, 2ull * frameStride);
        ex.vk.barrier_all();
      }
      ex.afree(c1out);
      if (ex.want_dump) {
        ex.record_dump("lqcond_s" + std::to_string(si), ex.arena.buf, lqCond.off, lqCondBytes);
      }

      // ---------------- DiT step: patch embed + lq/sr conditions ----------------
      uint32_t Mpad128 = (M + 191u) / 192u * 192u;
      uint64_t patchABytes = (uint64_t)Mpad128 * 192ull * 2ull;
      uint64_t hiddenBytes = (uint64_t)Mpad128 * 3072ull * 2ull;
      Executor::Alloc patchA = ex.aalloc(patchABytes, "patchA");
      {
        uint32_t nWords = M * 96u;
        struct PC { uint32_t nWords, mode, srcT; } pc{nWords, 0u, (uint32_t)st.frames};
        std::vector<VkRuntime::Desc> ds = {ex.desc(ex.const_dev, assetOff(st.noiseName)),
                                           ex.desc(ex.recycle_buf), ex.descA(patchA.off)};
        ex.dispatch("pack_patch_input", (nWords + 255u) / 256u, 1, 1, &pc, sizeof(pc), ds);
      }
      Executor::Alloc patchH = ex.aalloc(hiddenBytes, "patchH");
      ex.gemm(ex.arena.buf, patchA.off, 192, ex.getT("patch_embedding.weight"), &ex.getT("patch_embedding.bias"),
              ex.arena.buf, patchH.off, 3072, M, 3072, 192);
      ex.afree(patchA);

      Executor::Alloc patchR = ex.aalloc(patchABytes, "patchR");
      {
        uint32_t nWords = M * 96u;
        struct PC { uint32_t nWords, mode, srcT; } pc{nWords, si == 0 ? 2u : 1u, (uint32_t)st.frames};
        std::vector<VkRuntime::Desc> ds = {ex.desc(ex.const_dev, assetOff(st.noiseName)),
                                           ex.desc(ex.recycle_buf), ex.descA(patchR.off)};
        ex.dispatch("pack_patch_input", (nWords + 255u) / 256u, 1, 1, &pc, sizeof(pc), ds);
      }
      Executor::Alloc recH = ex.aalloc(hiddenBytes, "recH");
      ex.gemm(ex.arena.buf, patchR.off, 192, ex.getT("patch_embedding.weight"), &ex.getT("patch_embedding.bias"),
              ex.arena.buf, recH.off, 3072, M, 3072, 192);
      ex.afree(patchR);
      Executor::Alloc srH = ex.aalloc(hiddenBytes, "srH");
      ex.gemm(ex.arena.buf, recH.off, 3072, ex.getT("sr_proj.weight"), &ex.getT("sr_proj.bias"),
              ex.arena.buf, srH.off, 3072, M, 3072, 3072);
      ex.afree(recH);

      Executor::Alloc hcur = ex.aalloc(hiddenBytes, "hcur");
      Executor::Alloc hother = ex.aalloc(hiddenBytes, "hother");
      ex.protected_ranges.push_back({hcur.off, hcur.off + hcur.bytes});
      ex.protected_ranges.push_back({hother.off, hother.off + hother.bytes});
      ex.bf16_add(patchH, lqCond, hcur, M * blockWords);
      ex.bf16_add(hcur, srH, hother, M * blockWords);
      std::swap(hcur, hother);
      if (ex.want_dump) ex.record_dump("hinit_s" + std::to_string(si), ex.arena.buf, hcur.off, 65536);
      ex.afree(patchH);
      ex.afree(srH);
      ex.afree(lqCond);

      // ---------------- 30 DiT blocks ----------------
      uint16_t startLat = (uint16_t)st.startLat;
      uint32_t origin = (uint32_t)std::max(0, st.startLat + st.frames - 22);
      uint32_t qpos[6] = {0,0,0,0,0,0};
      for (int f = 0; f < st.frames; ++f) qpos[f] = (uint32_t)(st.startLat - (int)origin + f);

      uint64_t kvFrameBytes = 1200ull * 3072ull * 2ull;
      uint64_t crossLayerBytes = 512ull * 3072ull * 2ull;

  int nBlocksRun = std::min(30, std::max(0, ex.max_blocks));
  bool async_stream = ex.sync_blocks && ex.vk.has_xfer_queue && ex.cache_blocks > 0;
  for (int l = 0; l < nBlocksRun; ++l) {
    if (async_stream) {
      if (l >= ex.cache_blocks) {
        int cslot = (l - ex.cache_blocks + 1) & 1;
        ex.vk.begin_slot(cslot, false);
        ex.cur_block_buf = ex.stream_bufs[l & 1].buf;
        ex.cur_block_id = l;
      } else {
        ex.cur_block_buf = ex.groups[l].info.dev_buf;
        ex.cur_block_id = l;
        if (l == 0 && ex.cache_blocks < nBlocksRun) ex.stream_async_block(ex.cache_blocks, ex.cache_blocks & 1);
      }
    } else {
      ex.load_block(l);
    }
    std::string pfx = "blocks." + std::to_string(l) + ".";
        uint64_t modBase = (uint64_t)l * 6ull * 3072ull * 4ull;

        // --- self attention ---
        Executor::Alloc norm1 = ex.aalloc(hiddenBytes, "norm1");
        {
          struct PC { uint32_t nTokens, dim; float eps; uint32_t shiftOff, scaleOff; } pc{M, 3072u, 1e-6f, 0u, 3072u};
          std::vector<VkRuntime::Desc> ds = {ex.descA(hcur.off), ex.descA(norm1.off), {ex.mod_table.buf, modBase, VK_WHOLE_SIZE}};
          ex.dispatch("dit_ln_mod", M, 1, 1, &pc, sizeof(pc), ds);
        }
        if (ex.want_dump && l == 0) ex.record_dump("norm1_b0_s" + std::to_string(si), ex.arena.buf, norm1.off, 65536);
        if (ex.want_dump && l == 16 && si == 0) ex.record_dump("dbg16_norm1", ex.arena.buf, norm1.off, 1024);
        Executor::Alloc q = ex.aalloc(hiddenBytes, "q"), k = ex.aalloc(hiddenBytes, "k"), v = ex.aalloc(hiddenBytes, "v");
        ex.gemm(ex.arena.buf, norm1.off, 3072, ex.getT(pfx + "attn1.to_q.weight"), &ex.getT(pfx + "attn1.to_q.bias"), ex.arena.buf, q.off, 3072, M, 3072, 3072);
        ex.gemm(ex.arena.buf, norm1.off, 3072, ex.getT(pfx + "attn1.to_k.weight"), &ex.getT(pfx + "attn1.to_k.bias"), ex.arena.buf, k.off, 3072, M, 3072, 3072);
        ex.gemm(ex.arena.buf, norm1.off, 3072, ex.getT(pfx + "attn1.to_v.weight"), &ex.getT(pfx + "attn1.to_v.bias"), ex.arena.buf, v.off, 3072, M, 3072, 3072);
        if (ex.want_dump && l == 0 && si == 0) ex.record_dump("dbg_q", ex.arena.buf, q.off, 65536);
        if (ex.want_dump && l == 16 && si == 0) ex.record_dump("dbg16_q", ex.arena.buf, q.off, 1024);
        ex.afree(norm1);

        Executor::Alloc qrot = ex.aalloc(hiddenBytes, "qrot"), ksp = ex.aalloc(hiddenBytes, "kspatial");
        {
          struct PC { uint32_t nTokens; uint32_t qpos[6]; float eps; } pc{M, {qpos[0],qpos[1],qpos[2],qpos[3],qpos[4],qpos[5]}, 1e-6f};
          std::vector<VkRuntime::Desc> ds = {ex.descA(q.off), ex.descA(k.off), ex.descA(qrot.off), ex.descA(ksp.off),
                                             ex.desc(ex.getT(pfx + "attn1.norm_q.weight")), ex.desc(ex.getT(pfx + "attn1.norm_k.weight")),
                                             ex.desc(ex.const_dev, spCosOff), ex.desc(ex.const_dev, spSinOff),
                                             ex.desc(ex.const_dev, tpCosOff), ex.desc(ex.const_dev, tpSinOff)};
          ex.dispatch("dit_qk_norm_rope", M, 1, 1, &pc, sizeof(pc), ds);
        }
        if (ex.want_dump && l == 0 && si == 0) ex.record_dump("dbg_qrot", ex.arena.buf, qrot.off, 65536);
        ex.afree(q); ex.afree(k);

        uint32_t slots[8] = {0}, positions[8] = {0}, nPast = 0;
        router_history(ex, l, layerSlots[l], st.startLat, st.frames, slots, positions, nPast);
        uint32_t nPlanes = nPast + (uint32_t)st.frames;
        uint64_t visBytes = (uint64_t)nPlanes * 1200ull * 3072ull * 2ull;
        Executor::Alloc kvis = ex.aalloc(visBytes, "kvis"), vvis = ex.aalloc(visBytes, "vvis");
        {
          struct PC { uint32_t nPast, nCur; uint32_t slots[8]; uint32_t positions[8]; uint32_t qpos[6]; } pc{};
          pc.nPast = nPast; pc.nCur = (uint32_t)st.frames;
          memcpy(pc.slots, slots, sizeof(slots)); memcpy(pc.positions, positions, sizeof(positions)); memcpy(pc.qpos, qpos, sizeof(qpos));
          uint64_t kOff = ex.kv_layers[l].kOff, vOff = ex.kv_layers[l].vOff;
          std::vector<VkRuntime::Desc> ds = {ex.descA(ksp.off), ex.descA(v.off),
                                             {ex.kv_cache, kOff, VK_WHOLE_SIZE}, {ex.kv_cache, vOff, VK_WHOLE_SIZE},
                                             ex.descA(kvis.off), ex.descA(vvis.off),
                                             ex.desc(ex.const_dev, tpCosOff), ex.desc(ex.const_dev, tpSinOff)};
          ex.dispatch("dit_temporal_kv_prep", nPlanes * 1200u, 1, 1, &pc, sizeof(pc), ds);
        }
        Executor::Alloc attn1out = ex.aalloc(hiddenBytes, "attn1out");
        {
          static int attn32 = -1;
          if (attn32 < 0) { const char* e = getenv("VK_ATTN32"); attn32 = e ? atoi(e) : 1; }
          uint32_t nBlocks = attn32 ? (M / 32u) : (M / 16u);
          uint32_t bg = (nBlocks + 3u) / 4u;
          struct PC { uint32_t nBlocks, nPlanes; } pc{nBlocks, nPlanes};
          std::vector<VkRuntime::Desc> ds = {ex.descA(qrot.off), ex.descA(kvis.off), ex.descA(vvis.off), ex.descA(attn1out.off)};
          ex.dispatch(attn32 ? "dit_self_attn32" : "dit_self_attn", 24u * bg, 1, 1, &pc, sizeof(pc), ds);
        }
        if (ex.want_dump && l == 0 && si == 0) ex.record_dump("dbg_attn1out", ex.arena.buf, attn1out.off, 65536);
        if (ex.want_dump && l == 16 && si == 0) ex.record_dump("dbg16_attn1out", ex.arena.buf, attn1out.off, 1024);
        ex.afree(qrot); ex.afree(kvis); ex.afree(vvis);
        // commit cache slots
        {
          uint32_t srcFrame[6] = {0}, dstSlot[6] = {0}, nCopy = 0;
          router_commit(ex, l, layerSlots[l], ex.kv_layers[l].cap, st.startLat, st.frames, srcFrame, dstSlot, nCopy);
          struct PC { uint32_t nCopy; uint32_t srcFrame[6]; uint32_t dstSlot[6]; } pc{};
          pc.nCopy = nCopy; memcpy(pc.srcFrame, srcFrame, sizeof(srcFrame)); memcpy(pc.dstSlot, dstSlot, sizeof(dstSlot));
          uint64_t kOff = ex.kv_layers[l].kOff, vOff = ex.kv_layers[l].vOff;
          std::vector<VkRuntime::Desc> ds = {ex.descA(ksp.off), ex.descA(v.off),
                                             {ex.kv_cache, kOff, VK_WHOLE_SIZE}, {ex.kv_cache, vOff, VK_WHOLE_SIZE}};
          if (nCopy > 0) ex.dispatch("dit_cache_commit", nCopy * 1200u, 1, 1, &pc, sizeof(pc), ds);
        }
        ex.afree(ksp); ex.afree(v);

        Executor::Alloc o1 = ex.aalloc(hiddenBytes, "o1");
        ex.gemm(ex.arena.buf, attn1out.off, 3072, ex.getT(pfx + "attn1.to_out.0.weight"), &ex.getT(pfx + "attn1.to_out.0.bias"),
                ex.arena.buf, o1.off, 3072, M, 3072, 3072);
        ex.afree(attn1out);
        ex.residual_gate(hcur, o1, modBase + 2ull * 3072ull * 4ull, hother, M * blockWords, 3072u);
        ex.afree(o1);
        std::swap(hcur, hother);
        if (ex.want_dump && l == 0 && si == 0) ex.record_dump("dbg_after_attn1", ex.arena.buf, hcur.off, 65536);
        if (ex.want_dump && l == 16 && si == 0) ex.record_dump("dbg16_after_attn1", ex.arena.buf, hcur.off, 1024);

        // --- cross attention (fixed 512 keys) ---
        Executor::Alloc norm2 = ex.aalloc(hiddenBytes, "norm2");
        {
          struct PC { uint32_t nTokens, dim; float eps; } pc{M, 3072u, 1e-6f};
          std::vector<VkRuntime::Desc> ds = {ex.descA(hcur.off), ex.desc(ex.getT(pfx + "norm2.weight")), ex.desc(ex.getT(pfx + "norm2.bias")), ex.descA(norm2.off)};
          ex.dispatch("dit_ln_affine", M, 1, 1, &pc, sizeof(pc), ds);
        }
        Executor::Alloc q2 = ex.aalloc(hiddenBytes, "q2");
        ex.gemm(ex.arena.buf, norm2.off, 3072, ex.getT(pfx + "attn2.to_q.weight"), &ex.getT(pfx + "attn2.to_q.bias"), ex.arena.buf, q2.off, 3072, M, 3072, 3072);
        ex.afree(norm2);
        Executor::Alloc qcross = ex.aalloc(hiddenBytes, "qcross");
        {
          struct PC { uint32_t nVec, dim; float eps; } pc{M, 3072u, 1e-6f};
          std::vector<VkRuntime::Desc> ds = {ex.descA(q2.off), ex.desc(ex.getT(pfx + "attn2.norm_q.weight")), ex.descA(qcross.off)};
          ex.dispatch("rmsnorm_general", M, 1, 1, &pc, sizeof(pc), ds);
        }
        ex.afree(q2);
        Executor::Alloc attn2out = ex.aalloc(hiddenBytes, "attn2out");
        {
          uint32_t nBlocks = M / 16u;
          struct PC { uint32_t nBlocks; } pc{nBlocks};
          std::vector<VkRuntime::Desc> ds = {ex.descA(qcross.off), {ex.cross_k, (uint64_t)l * crossLayerBytes, VK_WHOLE_SIZE},
                                             {ex.cross_v, (uint64_t)l * crossLayerBytes, VK_WHOLE_SIZE}, ex.descA(attn2out.off)};
          ex.dispatch("dit_cross_attn", 24u * ((nBlocks + 3u) / 4u), 1, 1, &pc, sizeof(pc), ds);
        }
        ex.afree(qcross);
        Executor::Alloc o2 = ex.aalloc(hiddenBytes, "o2");
        ex.gemm(ex.arena.buf, attn2out.off, 3072, ex.getT(pfx + "attn2.to_out.0.weight"), &ex.getT(pfx + "attn2.to_out.0.bias"), ex.arena.buf, o2.off, 3072, M, 3072, 3072);
        ex.afree(attn2out);
        ex.bf16_add(hcur, o2, hother, M * blockWords);
        ex.afree(o2);
        std::swap(hcur, hother);

        // --- FFN ---
        Executor::Alloc norm3 = ex.aalloc(hiddenBytes, "norm3");
        {
          struct PC { uint32_t nTokens, dim; float eps; uint32_t shiftOff, scaleOff; } pc{M, 3072u, 1e-6f, 3u * 3072u, 4u * 3072u};
          std::vector<VkRuntime::Desc> ds = {ex.descA(hcur.off), ex.descA(norm3.off), {ex.mod_table.buf, modBase, VK_WHOLE_SIZE}};
          ex.dispatch("dit_ln_mod", M, 1, 1, &pc, sizeof(pc), ds);
        }
        const uint32_t kFfnLd = 14384u; // 14336 + 48 elements padding to avoid cache-set thrash
        uint64_t ffnUpBytes = (uint64_t)Mpad128 * kFfnLd * 2ull;
        Executor::Alloc ffnUp = ex.aalloc(ffnUpBytes, "ffnUp");
        ex.gemm(ex.arena.buf, norm3.off, 3072, ex.getT(pfx + "ffn.net.0.proj.weight"), &ex.getT(pfx + "ffn.net.0.proj.bias"),
                ex.arena.buf, ffnUp.off, kFfnLd, M, 14336, 3072, true, true);
        ex.afree(norm3);
        Executor::Alloc ffnDown = ex.aalloc(hiddenBytes, "ffnDown");
        ex.gemm(ex.arena.buf, ffnUp.off, kFfnLd, ex.getT(pfx + "ffn.net.2.weight"), &ex.getT(pfx + "ffn.net.2.bias"),
                ex.arena.buf, ffnDown.off, 3072, M, 3072, 14336);
        ex.afree(ffnUp);
        ex.residual_gate(hcur, ffnDown, modBase + 5ull * 3072ull * 4ull, hother, M * blockWords, 3072u);
        ex.afree(ffnDown);
        std::swap(hcur, hother);
        if (ex.want_dump && l == 0 && si == 0) ex.record_dump("dbg_after_ffn", ex.arena.buf, hcur.off, 65536);
        if (ex.want_dump && l == 16 && si == 0) ex.record_dump("dbg16_after_ffn", ex.arena.buf, hcur.off, 1024);
        if (ex.want_dump && si == 0) ex.record_dump("dbg_hb" + std::to_string(l), ex.arena.buf, hcur.off, 1024);
        if (async_stream) {
          if (l >= ex.cache_blocks) {
            ex.vk.xfer_wait();
            if (l + 1 < nBlocksRun) {
              ex.vk.end_submit_async();
              if (l > ex.cache_blocks) ex.vk.wait_slot(1 - ex.vk.cur_slot);
              ex.stream_async_block(l + 1, (l + 1) & 1);
            }
          } else if (l + 1 == ex.cache_blocks && l + 1 < nBlocksRun) {
            ex.vk.end_submit_async();
          }
        } else if (ex.sync_blocks && l + 1 < nBlocksRun && (l + 1) >= ex.cache_blocks) {
          ex.vk.record_end_submit();
          ex.vk.record_begin();
        }
      }

      // ---------------- norm_out + proj_out + scatter ----------------
      Executor::Alloc normout = ex.aalloc(hiddenBytes, "normout");
      {
        struct PC { uint32_t nTokens, dim; float eps; } pc{M, 3072u, 1e-6f};
        std::vector<VkRuntime::Desc> ds = {ex.descA(hcur.off), ex.descA(normout.off), ex.desc(ex.normout_mod)};
        ex.dispatch("dit_norm_out_mod", M, 1, 1, &pc, sizeof(pc), ds);
      }
      if (ex.want_dump) ex.record_dump("hfinal_s" + std::to_string(si), ex.arena.buf, hcur.off, 65536);
      ex.protected_ranges.clear();
      ex.afree(hcur); ex.afree(hother);
      uint64_t predBytes = (uint64_t)Mpad128 * 256ull * 2ull;
      if (ex.want_dump) ex.record_dump("normout_s" + std::to_string(si), ex.arena.buf, normout.off, 65536);
      Executor::Alloc pred = ex.aalloc(predBytes, "pred");
      ex.gemm(ex.arena.buf, normout.off, 3072, ex.getT("proj_out.weight"), &ex.getT("proj_out.bias"),
              ex.arena.buf, pred.off, 256, M, 192, 3072);
      if (ex.want_dump) ex.record_dump("pred_s" + std::to_string(si), ex.arena.buf, pred.off, predBytes);
      ex.afree(normout);
      uint64_t resBytes = (uint64_t)st.frames * 60ull * 80ull * 48ull * 4ull;
      Executor::Alloc result = ex.aalloc(resBytes, "latent_result");
      {
        uint32_t nWords = (uint32_t)st.frames * 60u * 80u * 24u;
        struct PC { uint32_t nWords, nFrames; } pc{nWords, (uint32_t)st.frames};
        std::vector<VkRuntime::Desc> ds = {ex.descA(pred.off), ex.desc(ex.const_dev, assetOff(st.noiseName)),
                                           ex.descA(result.off), ex.desc(ex.recycle_buf)};
        ex.dispatch("proj_out_scatter", (nWords + 255u) / 256u, 1, 1, &pc, sizeof(pc), ds);
      }
      ex.afree(pred);
      if (ex.want_dump) {
        ex.record_dump("latent_s" + std::to_string(si), ex.arena.buf, result.off, resBytes);
      }
      lastResultOff = result.off; lastResultBytes = resBytes;
      (void)startLat;
    }
    ex.vk.record_end_submit();
    ex.vk.wait_all_slots();
    ex.flush_dumps();
    double t_after_dit = now_s();
    if (ex.decode_inline) {
      uint64_t frameBytes = 60ull * 80ull * 48ull * 4ull;
      for (int i = 0; i < st.frames; ++i) {
        int gf = st.startLat + i;
        decode_one_frame(ex, ex.arena.buf, lastResultOff + (uint64_t)i * frameBytes, gf);
      }
    }
    double t_step1 = now_s();
    bench_dit_sum += t_after_dit - t_step0;
    bench_dec_sum += t_step1 - t_after_dit;
    printf("[bench] step=%d frames=%d dit=%.3fs dec=%.3fs total=%.3fs\n", si, st.frames,
           t_after_dit - t_step0, t_step1 - t_after_dit, t_step1 - t_step0);
  }
  {
    double total = now_s() - t_loop0;
    printf("[bench] model_loop=%.3fs dit=%.3fs dec=%.3fs frames=%d fps=%.2f\n", total, bench_dit_sum,
           bench_dec_sum, ex.out_frames_written ? ex.out_frames_written : 61,
           (ex.out_frames_written ? ex.out_frames_written : 61) / (total > 0 ? total : 1.0));
  }
  if (lastResultBytes) {
    auto rb = ex.read_device(ex.arena.buf, lastResultOff, lastResultBytes);
    const float* fp = (const float*)rb.data();
    size_t n = rb.size() / 4, nz = 0; float mn = 1e30f, mx = -1e30f;
    for (size_t i = 0; i < n; ++i) { if (fp[i] != 0.0f) nz++; if (fp[i] < mn) mn = fp[i]; if (fp[i] > mx) mx = fp[i]; }
    printf("[dit] readback latent n=%zu nz=%zu min=%g max=%g\n", n, nz, mn, mx);
  }
  ex.arena.reset();
  printf("[dit] steps=%d done\n", nSteps);
}

