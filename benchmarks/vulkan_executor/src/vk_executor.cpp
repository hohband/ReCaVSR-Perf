// ReCaVSR native Vulkan executor (RX 9060 XT / RDNA4). No torch/ORT/TRT/DirectML.
#include "vk_common.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <functional>
#include <set>
#include <unordered_set>

namespace fs = std::filesystem;

static double now_s() {
  static auto t0 = std::chrono::steady_clock::now();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

struct TensorRef {
  std::string name;
  int group;
  uint64_t offset;
  uint64_t numel;
  std::string dtype;
  uint64_t rows, cols;
};
struct AssetRef {
  std::string name;
  uint64_t offset, nbytes;
  std::string dtype;
  uint64_t rows, cols;
};
struct GroupState {
  GroupInfo info;
  bool resident = false;
  bool streamed = false;
};

struct Arena {
  VkRuntime* vk = nullptr;
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  uint64_t size = 0;
  struct Blk { uint64_t off, sz; bool free; };
  std::vector<Blk> blocks;
  uint64_t high_water = 0;
  uint64_t live = 0, peak = 0;
  void reset() { blocks = {{0, size, true}}; live = 0; peak = 0; }
  void init(VkRuntime& r, uint64_t nbytes) {
    vk = &r; size = nbytes;
    Buffer b = r.make_buffer(nbytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);
    buf = b.buf; mem = b.mem;
    blocks = {{0, nbytes, true}};
    live = 0; peak = 0;
  }
  uint64_t alloc(uint64_t n, const char* what = "") {
    n = align_up(n, 256);
    for (size_t i = 0; i < blocks.size(); ++i) {
      if (blocks[i].free && blocks[i].sz >= n) {
        uint64_t off = blocks[i].off;
        if (blocks[i].sz == n) {
          blocks[i].free = false;
        } else {
          Blk rem{off + n, blocks[i].sz - n, true};
          blocks[i].sz = n; blocks[i].free = false;
          blocks.insert(blocks.begin() + i + 1, rem);
        }
        if (off + n > high_water) high_water = off + n;
        live += n;
        if (live > peak) peak = live;
        return off;
      }
    }
    fprintf(stderr, "ARENA OOM request=%llu (%s) high=%llu size=%llu\n", (unsigned long long)n, what,
            (unsigned long long)high_water, (unsigned long long)size);
    exit(1);
  }
  void free(uint64_t off) {
    for (size_t i = 0; i < blocks.size(); ++i) {
      if (blocks[i].off == off) {
        live -= blocks[i].sz;
        blocks[i].free = true;
        if (i + 1 < blocks.size() && blocks[i + 1].free) {
          blocks[i].sz += blocks[i + 1].sz;
          blocks.erase(blocks.begin() + i + 1);
        }
        if (i > 0 && blocks[i - 1].free) {
          blocks[i - 1].sz += blocks[i].sz;
          blocks.erase(blocks.begin() + i);
        }
        return;
      }
    }
    fprintf(stderr, "arena free unknown %llu\n", (unsigned long long)off);
    exit(1);
  }
};

struct TLoc {
  VkBuffer buf = VK_NULL_HANDLE;
  uint64_t offset = 0;
  uint64_t rows = 0, cols = 0, numel = 0;
  bool i8 = false;
  VkBuffer qsBuf = VK_NULL_HANDLE;
  uint64_t qsOff = 0, qsRows = 0, qsCols = 0;
  bool valid() const { return buf != VK_NULL_HANDLE; }
};

struct Executor {
  VkRuntime vk;
  std::string data_dir, spv_dir, dump_dir;
  std::unordered_map<std::string, TensorRef> tref;
  std::unordered_map<std::string, AssetRef> aref;
  std::unordered_map<int, GroupState> groups;
  std::string weights_file = "weights_q8.bin";
  std::string manifest_file = "weights_q8d_manifest.txt";
  std::string qmode = "none";
  uint32_t qgroup = 128;
  Buffer deq_buf;
  Buffer stream_bufs[2];
  int n_stream_bufs = 1;
  Buffer pinned_buf;
  struct PinSpan { uint64_t src, dst, len; };
  std::vector<PinSpan> pin_spans[30];
  int pin_count = 0;
  Buffer const_dev;
  Buffer assets_host;
  VkBuffer kv_cache = VK_NULL_HANDLE;
  VkDeviceMemory kv_cache_mem = VK_NULL_HANDLE;
  struct LayerKV { uint64_t kOff, vOff; int cap; };
  std::vector<LayerKV> kv_layers;
  VkBuffer cross_k = VK_NULL_HANDLE, cross_v = VK_NULL_HANDLE;
  VkDeviceMemory cross_k_mem = VK_NULL_HANDLE, cross_v_mem = VK_NULL_HANDLE;
  Buffer lq_hist;
  Buffer flash_prev_k, flash_prev_v, flash_new_k, flash_new_v;
  size_t flash_backbone_k_base[12], flash_refine_k_base[2];
  Buffer mod_table, normout_mod;
  Buffer out_frames_host;           // host-visible 61-frame direct RGB output (default)
  Buffer out_stage;                 // optional 4-frame staging ring (--out-staging / VK_OUT_STAGING=1)
  std::vector<uint8_t> out_frames_cpu;
  bool out_staging = false;
  Buffer recycle_buf;
  Arena arena;
  uint64_t dec_ws_peak = 0;
  int cache_blocks = 1;
  uint64_t assets_frames_off = 0;
  uint64_t const_dev_bytes = 0;

  // options
  std::string stage = "full";
  int max_dit_steps = 6;
  int max_blocks = 30;
  bool sync_blocks = true;
  bool decode_inline = false;
  bool debug_dumps = false;
  bool want_dump = false;
  bool profile = false;
  std::string profLabel;
  std::unordered_map<std::string, std::pair<double, int>> prof;
  std::vector<std::string> gpu_labels;
  std::string out_frames_file;
  int out_frames_written = 0;

  // current block buffer resolution
  VkBuffer cur_block_buf = VK_NULL_HANDLE;
  int cur_block_id = -1;

  void log_budget(const char* tag) {
    MemBudget b = vk.query_budget();
    for (uint32_t i = 0; i < b.heap_count; ++i) {
      if (vk.memProps.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
        printf("[budget %s] heap%u size=%llu budget=%llu usage=%llu free_budget=%lld\n", tag, i,
               (unsigned long long)vk.memProps.memoryHeaps[i].size,
               (unsigned long long)b.heap_budget[i], (unsigned long long)b.heap_usage[i],
               (long long)b.heap_budget[i] - (long long)b.heap_usage[i]);
      }
    }
  }

  void parse_manifests() {
    {
      std::ifstream f(fs::path(data_dir) / manifest_file);
      if (!f) { fprintf(stderr, "cannot open weights_manifest.txt\n"); exit(1); }
      std::string tag; int ng = 0;
      f >> tag >> ng;
      for (int i = 0; i < ng; ++i) {
        std::string G; int id; std::string name; uint64_t off, sz;
        f >> G >> id >> name >> off >> sz;
        GroupState gs;
        gs.info.id = id; gs.info.name = name; gs.info.file_offset = off; gs.info.size = sz;
        groups[id] = gs;
      }
      std::string ttag; int nt = 0;
      f >> ttag;
      while (ttag == "F") {
        int id = 0; std::string fname;
        f >> id >> fname;
        auto git = groups.find(id);
        if (git == groups.end()) { fprintf(stderr, "F line for unknown group %d\n", id); exit(1); }
        git->second.info.file = fname;
        f >> ttag;
      }
      if (ttag != "TENSORS") { fprintf(stderr, "bad manifest tag %s\n", ttag.c_str()); exit(1); }
      f >> nt;
      for (int i = 0; i < nt; ++i) {
        TensorRef t;
        std::string T;
        f >> T >> t.name >> t.group >> t.offset >> t.numel >> t.dtype >> t.rows >> t.cols;
        tref[t.name] = t;
      }
      std::string qtag;
      while (f >> qtag) {
        if (qtag == "QMODE") f >> qmode;
        else if (qtag == "QGROUP") f >> qgroup;
      }
    }
    {
      std::ifstream f(fs::path(data_dir) / "assets_manifest.txt");
      if (!f) { fprintf(stderr, "cannot open assets_manifest.txt\n"); exit(1); }
      std::string line;
      while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string A; AssetRef a;
        ss >> A >> a.name >> a.offset >> a.nbytes >> a.dtype >> a.rows >> a.cols;
        aref[a.name] = a;
        if (a.name == "frames_u8") assets_frames_off = a.offset;
      }
    }
  }

  void load_weights_and_assets() {
    // resident groups: blocks < cache_blocks, lq_proj, flashdecoder, condition_embedder, misc
    std::unordered_map<std::string, FILE*> wfiles;
    auto get_wfile = [&](const std::string& fname) -> FILE* {
      auto it = wfiles.find(fname);
      if (it != wfiles.end()) return it->second;
      std::string p = (fs::path(data_dir) / fname).string();
      FILE* f = fopen(p.c_str(), "rb");
      if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
      wfiles[fname] = f;
      return f;
    };
    uint64_t max_stream_size = 0;
    for (auto& [id, gs] : groups) {
      auto& gi = gs.info;
      FILE* fw = get_wfile(gi.file.empty() ? weights_file : gi.file);
      bool is_block = gi.name.rfind("block", 0) == 0;
      int block_id = is_block ? atoi(gi.name.c_str() + 5) : -1;
      gs.resident = !is_block || block_id < cache_blocks;
      gs.streamed = is_block && block_id >= cache_blocks;
      if (gs.streamed && gi.size > max_stream_size) max_stream_size = gi.size;
      if (gi.name == "lq_proj") {
        static int wpad = -1;
        if (wpad < 0) { const char* e = getenv("VK_CONV_WPAD"); wpad = e ? atoi(e) : 64; }
        if (wpad > 0) {
          struct Ent { std::string name; TensorRef* tr; uint64_t oldoff, oldbytes, newoff, newcols; bool pad; };
          std::vector<Ent> ents;
          for (auto& kv : tref) {
            if (kv.second.group != id) continue;
            auto& tr = kv.second;
            uint64_t ob = (tr.dtype == "bf16") ? tr.numel * 2ull : (tr.dtype == "f32" ? tr.numel * 4ull : tr.numel);
            bool p = (kv.first == "lq_proj.conv1.weight" || kv.first == "lq_proj.conv2.weight");
            ents.push_back({kv.first, &tr, tr.offset, ob, 0, tr.cols, p});
          }
          std::sort(ents.begin(), ents.end(), [](const Ent& a, const Ent& b) { return a.oldoff < b.oldoff; });
          uint64_t cur = 0;
          for (auto& e : ents) {
            cur = align_up(cur, 256);
            e.newoff = cur;
            if (e.pad) e.newcols = e.tr->cols + (uint64_t)wpad;
            cur += e.pad ? e.tr->rows * e.newcols * 2ull : e.oldbytes;
          }
          uint64_t newsize = align_up(cur, 1024);
          Buffer hb = vk.make_buffer(newsize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, true);
          for (auto& e : ents) {
            std::vector<uint8_t> tmp((size_t)e.oldbytes);
            if (_fseeki64(fw, (int64_t)(gi.file_offset + e.oldoff), SEEK_SET) != 0) { fprintf(stderr, "seek fail tensor %s\n", e.name.c_str()); exit(1); }
            if (fread(tmp.data(), 1, (size_t)e.oldbytes, fw) != (size_t)e.oldbytes) { fprintf(stderr, "short read tensor %s\n", e.name.c_str()); exit(1); }
            uint8_t* dst = (uint8_t*)hb.mapped + e.newoff;
            if (e.pad) {
              size_t oldRow = (size_t)e.tr->cols * 2, newRow = (size_t)e.newcols * 2;
              for (uint64_t r = 0; r < e.tr->rows; ++r)
                memcpy(dst + r * newRow, tmp.data() + r * oldRow, oldRow);
              e.tr->cols = e.newcols;
              e.tr->numel = e.tr->rows * e.newcols;
            } else {
              memcpy(dst, tmp.data(), (size_t)e.oldbytes);
            }
            e.tr->offset = e.newoff;
          }
          Buffer db = vk.make_buffer(newsize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
          gi.dev_buf = db.buf; gi.dev_mem = db.mem; gi.size = newsize;
          gi.host_buf = hb.buf; gi.host_mem = hb.mem; gi.host_ptr = hb.mapped; gi.host_loaded = true;
          vk.record_begin();
          vk.copy_buf(gi.host_buf, gi.dev_buf, 0, 0, newsize);
          vk.barrier_all();
          vk.record_end_submit();
          vk.destroy_buffer(hb);
          gi.host_buf = VK_NULL_HANDLE; gi.host_mem = VK_NULL_HANDLE; gi.host_ptr = nullptr; gi.host_loaded = false;
          continue;
        }
      }
      // host-visible weight source buffer
      Buffer hb = vk.make_buffer(gi.size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, true);
      if (_fseeki64(fw, (int64_t)gi.file_offset, SEEK_SET) != 0) { fprintf(stderr, "seek fail group %d\n", id); exit(1); }
      size_t got = fread(hb.mapped, 1, (size_t)gi.size, fw);
      if (got != gi.size) { fprintf(stderr, "short read group %d got=%zu want=%llu\n", id, got, (unsigned long long)gi.size); exit(1); }
      gi.host_buf = hb.buf; gi.host_mem = hb.mem; gi.host_ptr = hb.mapped; gi.host_loaded = true;
      if (gs.resident) {
        Buffer db = vk.make_buffer(gi.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
        gi.dev_buf = db.buf; gi.dev_mem = db.mem;
        vk.record_begin();
        vk.copy_buf(gi.host_buf, gi.dev_buf, 0, 0, gi.size);
        vk.barrier_all();
        vk.record_end_submit();
        // free host buffer
        vk.destroy_buffer(hb);
        gi.host_buf = VK_NULL_HANDLE; gi.host_mem = VK_NULL_HANDLE; gi.host_ptr = nullptr; gi.host_loaded = false;
      }
    }
    for (auto& kv : wfiles) fclose(kv.second);
    if (max_stream_size == 0) max_stream_size = groups[30].info.size;
    // INT8 weight dequant scratch (largest quantized B tensor in BF16)
    uint64_t max_deq = 0;
    for (auto& kv : tref) {
      if (kv.second.dtype == "i8") {
        uint64_t b = kv.second.rows * kv.second.cols * 2ull;
        if (b > max_deq) max_deq = b;
      }
    }
    if (max_deq > 0) {
      deq_buf = vk.make_buffer(max_deq, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
      fprintf(stderr, "[quant] mode=%s group=%u deq_scratch=%llu\n", qmode.c_str(), qgroup, (unsigned long long)max_deq);
    }
    n_stream_bufs = (vk.has_xfer_queue && sync_blocks) ? 2 : 1;
    for (int i = 0; i < n_stream_bufs; ++i)
      stream_bufs[i] = vk.make_buffer(max_stream_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);

    // assets
    std::string apath = (fs::path(data_dir) / "assets.bin").string();
    uint64_t asize = (uint64_t)fs::file_size(apath);
    assets_host = vk.make_buffer(asize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, true);
    FILE* fa = fopen(apath.c_str(), "rb");
    if (!fa) { fprintf(stderr, "cannot open %s\n", apath.c_str()); exit(1); }
    size_t got = fread(assets_host.mapped, 1, (size_t)asize, fa);
    fclose(fa);
    if (got != asize) { fprintf(stderr, "short read assets\n"); exit(1); }
    // const_dev = bytes up to frames_u8 offset
    const_dev_bytes = align_up(assets_frames_off, 256);
    const_dev = vk.make_buffer(const_dev_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    vk.record_begin();
    vk.copy_buf(assets_host.buf, const_dev.buf, 0, 0, const_dev_bytes);
    vk.barrier_all();
    vk.record_end_submit();
  }

  TLoc resolve_ref(const TensorRef& t) {
    auto git = groups.find(t.group);
    if (git == groups.end()) { fprintf(stderr, "missing group %d\n", t.group); exit(1); }
    GroupState& gs = git->second;
    TLoc l;
    l.offset = t.offset; l.rows = t.rows; l.cols = t.cols; l.numel = t.numel;
    if (gs.streamed) {
      bool pinned = false;
      for (auto& sp : pin_spans[t.group]) {
        if (t.offset == sp.src) { l.buf = pinned_buf.buf; l.offset = sp.dst; pinned = true; break; }
      }
      if (!pinned) {
        if (cur_block_buf == VK_NULL_HANDLE) { fprintf(stderr, "streamed tensor %s accessed without loaded block\n", t.name.c_str()); exit(1); }
        l.buf = cur_block_buf;
      }
    } else {
      l.buf = gs.info.dev_buf;
    }
    return l;
  }
  // find tensor descriptor (requires block loaded if in streamed block)
  TLoc getT(const std::string& name) {
    auto it = tref.find(name);
    if (it == tref.end()) { fprintf(stderr, "missing tensor %s\n", name.c_str()); exit(1); }
    auto& t = it->second;
    TLoc l = resolve_ref(t);
    if (t.dtype == "i8") {
      auto sit = tref.find(name + ".qscale");
      if (sit == tref.end()) { fprintf(stderr, "missing qscale for %s\n", name.c_str()); exit(1); }
      TLoc s = resolve_ref(sit->second);
      l.i8 = true;
      l.qsBuf = s.buf; l.qsOff = s.offset; l.qsRows = s.rows; l.qsCols = s.cols;
    }
    return l;
  }
  void free_condition_embedder() {
    bool did = false;
    for (auto& kv : groups) {
      GroupState& gs = kv.second;
      if (gs.info.name == "condition_embedder" && gs.info.dev_buf) {
        vk.vkDeviceWaitIdle(vk.dev);
        Buffer b; b.buf = gs.info.dev_buf; b.mem = gs.info.dev_mem; b.size = gs.info.size;
        vk.destroy_buffer(b);
        gs.info.dev_buf = VK_NULL_HANDLE; gs.info.dev_mem = VK_NULL_HANDLE;
        gs.resident = false;
        did = true;
      }
    }
    if (did) fprintf(stderr, "[pin] freed condition_embedder device buffer\n");
  }
  // Reserve spare VRAM for copies of hot tensors of streamed blocks so the
  // per-step PCIe stream transfers fewer bytes (see docs/Vulkan优化-20261218.md).
  void setup_pinned() {
    if (pin_count > 0) return;
    const char* env = getenv("VK_PIN");
    if (env && atoi(env) == 0) return;
    std::string list = (env && *env) ? env : (qmode != "none" ? "" : "attn1.to_q.weight,attn2.to_q.weight");
    if (list.empty()) return;
    std::vector<std::string> suffixes;
    {
      size_t p = 0;
      while (p <= list.size()) {
        size_t q = list.find(',', p);
        if (q == std::string::npos) q = list.size();
        if (q > p) suffixes.push_back(list.substr(p, q - p));
        if (q == list.size()) break;
        p = q + 1;
      }
    }
    MemBudget mb = vk.query_budget();
    uint64_t free0 = 0;
    for (uint32_t i = 0; i < mb.heap_count; ++i)
      if (vk.memProps.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
        free0 = mb.heap_budget[i] > mb.heap_usage[i] ? mb.heap_budget[i] - mb.heap_usage[i] : 0;
        break;
      }
    uint64_t reserve = 32ull * 1024 * 1024;
    uint64_t avail = free0 > reserve ? free0 - reserve : 0;
    struct Cand { int bid; uint64_t off, bytes; std::string suffix; };
    std::vector<Cand> cand;
    uint64_t total = 0;
    for (auto& suffix : suffixes) {
      for (int l = cache_blocks; l < 30; ++l) {
        auto git = groups.find(l);
        if (git == groups.end()) continue;
        GroupState& gs = git->second;
        if (!gs.streamed || !gs.info.host_buf) continue;
        std::string nm = "blocks." + std::to_string(l) + "." + suffix;
        auto it = tref.find(nm);
        if (it == tref.end()) continue;
        auto& t = it->second;
        uint64_t b = (t.dtype == "bf16") ? t.numel * 2ull : (t.dtype == "f32" ? t.numel * 4ull : t.numel);
        if (b == 0 || b > avail) continue;
        avail -= b;
        total += b;
        cand.push_back({l, t.offset, b, suffix});
      }
    }
    if (cand.empty() || total == 0) return;
    pinned_buf = vk.make_buffer((VkDeviceSize)total,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    vk.record_begin();
    uint64_t dst = 0;
    for (auto& c : cand) {
      auto& gs = groups[c.bid];
      vk.copy_buf(gs.info.host_buf, pinned_buf.buf, c.off, dst, c.bytes);
      pin_spans[c.bid].push_back({c.off, dst, c.bytes});
      dst += c.bytes;
    }
    vk.barrier_all();
    vk.record_end_submit();
    for (int l = 0; l < 30; ++l)
      std::sort(pin_spans[l].begin(), pin_spans[l].end(), [](const PinSpan& a, const PinSpan& b) { return a.src < b.src; });
    pin_count = (int)cand.size();
    fprintf(stderr, "[pin] tensors=%s spans=%d total=%llu\n", list.c_str(), pin_count, (unsigned long long)total);
  }
  VkBuffer getGroupResidentBuf(int group_id) { return groups[group_id].info.dev_buf; }
  void load_block(int bid) {
    if (bid < cache_blocks) { cur_block_buf = groups[bid].info.dev_buf; cur_block_id = bid; return; }
    auto& gs = groups[bid];
    if (!gs.streamed || !gs.info.host_buf) { fprintf(stderr, "block %d not streamable\n", bid); exit(1); }
    vk.barrier_all();
    vk.copy_buf(gs.info.host_buf, stream_bufs[0].buf, 0, 0, gs.info.size);
    cur_block_buf = stream_bufs[0].buf;
    cur_block_id = bid;
  }
  void stream_async_block(int bid, int slot) {
    auto& gs = groups[bid];
    if (!gs.streamed || !gs.info.host_buf) { fprintf(stderr, "block %d not streamable\n", bid); exit(1); }
    static int noxfer = -1;
    if (noxfer < 0) { const char* e = getenv("VK_NO_XFER"); noxfer = e ? atoi(e) : 0; }
    if (noxfer) return;
    vk.xfer_wait();
    auto& sps = pin_spans[bid];
    if (!sps.empty()) {
      uint64_t ho[16], hl[16];
      uint32_t n = 0;
      for (auto& sp : sps) { if (n < 16) { ho[n] = sp.src; hl[n] = sp.len; n++; } }
      vk.xfer_submit_copy_holes(gs.info.host_buf, stream_bufs[slot & 1].buf, gs.info.size, ho, hl, n);
    } else {
      vk.xfer_submit_copy(gs.info.host_buf, stream_bufs[slot & 1].buf, gs.info.size);
    }
  }

  // ------------------------- dispatch helpers ------------------------------
  struct D { TLoc t; };
  std::vector<VkRuntime::Desc> descs_from(std::initializer_list<std::pair<VkBuffer,uint64_t>> v) {
    std::vector<VkRuntime::Desc> d;
    for (auto& p : v) d.push_back({p.first, p.second, VK_WHOLE_SIZE});
    return d;
  }
  VkRuntime::Desc desc(TLoc l) { return {l.buf, l.offset, VK_WHOLE_SIZE}; }
  VkRuntime::Desc desc(const Buffer& b, uint64_t off = 0) { return {b.buf, off, VK_WHOLE_SIZE}; }
  VkRuntime::Desc desc(const Buffer& b, const char* /*host*/) { return {b.buf, 0, VK_WHOLE_SIZE}; }
  VkRuntime::Desc descA(uint64_t arenaOff) { return {arena.buf, arenaOff, VK_WHOLE_SIZE}; }
  void dispatch(const char* name, uint32_t gx, uint32_t gy, uint32_t gz,
                const void* pc, uint32_t pcsz, const std::vector<VkRuntime::Desc>& ds) {
    if (vk.gpu_qpool) gpu_labels.push_back(profLabel.empty() ? std::string(name) : profLabel);
    if (!profile) { vk.dispatch(name, gx, gy, gz, pc, pcsz, ds, true); return; }
    double t0 = now_s();
    vk.dispatch(name, gx, gy, gz, pc, pcsz, ds, true);
    vk.record_end_submit();
    double t1 = now_s();
    vk.record_begin();
    auto& e = prof[profLabel.empty() ? std::string(name) : profLabel];
    e.first += t1 - t0; e.second++;
  }

  // arena-allocated temporary helper
  struct Alloc { uint64_t off = 0, bytes = 0; };
  std::vector<std::pair<uint64_t,uint64_t>> protected_ranges;
  Alloc aalloc(uint64_t bytes, const char* what = "") {
    Alloc a; a.bytes = align_up(bytes, 256); a.off = arena.alloc(a.bytes, what);
    if (getenv("VK_LOG_ALLOC")) fprintf(stderr, "A %s off=%llu sz=%llu\n", what, (unsigned long long)a.off, (unsigned long long)a.bytes);
    for (auto& pr : protected_ranges) {
      if (a.off < pr.second && a.off + a.bytes > pr.first) {
        fprintf(stderr, "ARENA OVERLAP protected [%llu,%llu) with alloc %s [%llu,%llu)\n",
                (unsigned long long)pr.first, (unsigned long long)pr.second, what,
                (unsigned long long)a.off, (unsigned long long)(a.off + a.bytes));
        exit(1);
      }
    }
    return a;
  }
  void afree(Alloc& a) { if (a.off || a.bytes) { if (getenv("VK_LOG_ALLOC")) fprintf(stderr, "F off=%llu sz=%llu\n", (unsigned long long)a.off, (unsigned long long)a.bytes); arena.free(a.off); a.off = 0; a.bytes = 0; } }
  VkRuntime::Desc desc(Alloc a) { return {arena.buf, a.off, VK_WHOLE_SIZE}; }

  // GEMM wrapper: A [Mpad, lda] bf16, B_T tensor [K, Npad], bias optional, C [Mpad, ldc] bf16.
  // epiMode: 0 plain, 1 SwiGLU mul with extra (gate) at same index, 2 residual add with extra.
  void gemm(VkBuffer aBuf, uint64_t aOff, uint32_t lda, const TLoc& B, const TLoc* bias,
            VkBuffer cBuf, uint64_t cOff, uint32_t ldc, uint32_t M, uint32_t N, uint32_t K,
            bool allow192 = true, bool applyGelu = false,
            uint32_t epiMode = 0, VkBuffer extraBuf = VK_NULL_HANDLE, uint64_t extraOff = 0) {
    static int en192 = -1, en128 = -1, enPipe = -1;
    if (en192 < 0) {
      const char* e0 = getenv("VK_GEMM_192"); en192 = e0 ? atoi(e0) : 1;
      const char* e1 = getenv("VK_GEMM_128"); en128 = e1 ? atoi(e1) : 1;
      const char* e2 = getenv("VK_GEMM_PIPE"); enPipe = e2 ? atoi(e2) : 1;
    }
    bool use192 = en192 && allow192 && M >= 192u;
    bool use128 = !use192 && en128 && (K > 4096u && M >= 1024u);
    bool usePipe = !use192 && !use128 && enPipe && (K <= 1024u && (K & 15u) == 0u);
    uint32_t tileM = use192 ? 192u : (use128 ? 128u : 96u);
    uint32_t Mpad = (M + tileM - 1u) / tileM * tileM;
    uint32_t Npad = (N + 127u) / 128u * 128u;
    // B descriptor offset: tensor pack rows=K, cols=Npad
    if (B.cols != Npad) { fprintf(stderr, "gemm B cols %llu != Npad %u\n", (unsigned long long)B.cols, Npad); exit(1); }
    VkBuffer bBuf = B.buf;
    uint64_t bOff = B.offset;
    uint32_t gridM = Mpad / tileM, gridN = Npad / 128u;
    uint32_t G = 8u;
    if (K > 4096u) G = (gridM <= 16u) ? 1u : 2u;
    else if (K <= 1024u) G = (gridN <= 1u || M <= 4800u) ? 1u : 2u;
    else if (gridM >= 24u && gridN >= 64u) G = 16u;
    static int gOverride = -1;
    if (gOverride < 0) { const char* e = getenv("VK_GEMM_G"); gOverride = e ? atoi(e) : 0; }
    if (gOverride > 0) G = (uint32_t)gOverride;
    if (B.i8) {
      static int qgemm = -1;
      if (qgemm < 0) {
        const char* e = getenv("VK_QGEMM");
        qgemm = (e && !strcmp(e, "inkernel")) ? 1 : 0;
      }
      if (qgemm == 1) {
        if (!use192) { fprintf(stderr, "quant inkernel gemm requires 192 tile (M=%u)\n", M); exit(1); }
        struct QPC { uint32_t M, N, K, lda, ldb, ldc, biasBase, hasBias, G, qGroup; } qpc{Mpad, Npad, K, lda, Npad, ldc, 0, bias ? 1u : 0u, G, qgroup};
        uint32_t mGroups = (gridM + G - 1u) / G, nGroups = (gridN + G - 1u) / G;
        uint32_t wgs = mGroups * nGroups * G * G;
        std::vector<VkRuntime::Desc> ds;
        ds.push_back({aBuf, aOff, VK_WHOLE_SIZE});
        ds.push_back({B.buf, B.offset, VK_WHOLE_SIZE});
        ds.push_back({cBuf, cOff, VK_WHOLE_SIZE});
        ds.push_back(bias ? VkRuntime::Desc{bias->buf, bias->offset, VK_WHOLE_SIZE} : VkRuntime::Desc{vk.dummy_buf, 0, VK_WHOLE_SIZE});
        ds.push_back({B.qsBuf, B.qsOff, VK_WHOLE_SIZE});
        if (profile || vk.gpu_qpool) profLabel = "gemm " + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
        dispatch(applyGelu ? "gemm_i8w_192x128_gelu" : "gemm_i8w_192x128", wgs, 1, 1, &qpc, sizeof(qpc), ds);
        profLabel.clear();
        return;
      }
      // Dequantize B into BF16 scratch, then run the normal BF16 kernel.
      uint32_t nBlocks = (uint32_t)((uint64_t)K * (Npad >> 3u));
      struct DPC { uint32_t K, ldb, qGroup, nBlocks; } dpc{K, Npad, qgroup, nBlocks};
      if (profile) profLabel = "dequant_i8";
      dispatch("dequant_i8_bf16", (nBlocks + 255u) / 256u, 1, 1, &dpc, sizeof(dpc),
               {desc(B), {B.qsBuf, B.qsOff, VK_WHOLE_SIZE}, {deq_buf.buf, 0, VK_WHOLE_SIZE}});
      profLabel.clear();
      bBuf = deq_buf.buf;
      bOff = 0;
    }
    uint32_t mGroups = (gridM + G - 1u) / G, nGroups = (gridN + G - 1u) / G;
    uint32_t wgs = mGroups * nGroups * G * G;
    std::vector<VkRuntime::Desc> ds;
    ds.push_back({aBuf, aOff, VK_WHOLE_SIZE});
    ds.push_back({bBuf, bOff, VK_WHOLE_SIZE});
    ds.push_back({cBuf, cOff, VK_WHOLE_SIZE});
    ds.push_back(bias ? VkRuntime::Desc{bias->buf, bias->offset, VK_WHOLE_SIZE} : VkRuntime::Desc{vk.dummy_buf, 0, VK_WHOLE_SIZE});
    if (epiMode != 0u) {
      if (!use192) { fprintf(stderr, "epilogue gemm requires 192 tile (M=%u)\n", M); exit(1); }
      ds.push_back(extraBuf ? VkRuntime::Desc{extraBuf, extraOff, VK_WHOLE_SIZE} : VkRuntime::Desc{vk.dummy_buf, 0, VK_WHOLE_SIZE});
      struct EPC { uint32_t M, N, K, lda, ldb, ldc, biasBase, hasBias, G, epiMode; }
          epc{Mpad, Npad, K, lda, Npad, ldc, 0, bias ? 1u : 0u, G, epiMode};
      if (profile || vk.gpu_qpool) profLabel = "gemm_epi " + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
      dispatch("gemm_bf16_192x128_epi", wgs, 1, 1, &epc, sizeof(epc), ds);
      profLabel.clear();
      return;
    }
    struct PC { uint32_t M, N, K, lda, ldb, ldc, biasBase, hasBias, G; } pc{Mpad, Npad, K, lda, Npad, ldc, 0, bias ? 1u : 0u, G};
    const char* pname = use192 ? (applyGelu ? "gemm_bf16_192x128_gelu" : "gemm_bf16_192x128") : (use128 ? "gemm_bf16_128x128" : (usePipe ? "gemm_bf16_96x128_pipe" : "gemm_bf16_96x128"));
    if (profile || vk.gpu_qpool) profLabel = "gemm " + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
    dispatch(pname, wgs, 1, 1, &pc, sizeof(pc), ds);
    profLabel.clear();
  }
  void gemm(const Alloc& A, uint32_t lda, const std::string& Bname, const std::string* biasName,
            const Alloc& C, uint32_t ldc, uint32_t M, uint32_t N, uint32_t K, bool allow192 = true, bool applyGelu = false,
            uint32_t epiMode = 0, uint64_t extraOff = 0) {
    TLoc B = getT(Bname);
    TLoc bias; TLoc* bp = nullptr;
    if (biasName) { bias = getT(*biasName); bp = &bias; }
    gemm(arena.buf, A.off, lda, B, bp, arena.buf, C.off, ldc, M, N, K, allow192, applyGelu, epiMode, arena.buf, extraOff);
  }

  // elementwise helpers
  void bf16_add(const Alloc& a, const Alloc& b, const Alloc& o, uint32_t numel) {
    uint32_t nw = numel / 2u;
    struct PC { uint32_t nWords; } pc{nw};
    std::vector<VkRuntime::Desc> ds = {descA(a.off), descA(b.off), descA(o.off)};
    dispatch("bf16_add", (nw + 255u) / 256u, 1, 1, &pc, sizeof(pc), ds);
  }
  void bf16_copy_buf(VkBuffer src, uint64_t srcOff, VkBuffer dst, uint64_t dstOff, uint64_t bytes) {
    vk.copy_buf(src, dst, srcOff, dstOff, bytes);
  }
  void bf16_silu(const Alloc& a, const Alloc& o, uint32_t numel) {
    uint32_t nw = numel / 2u; struct PC{uint32_t nWords;} pc{nw};
    dispatch("bf16_silu", (nw + 255u) / 256u, 1, 1, &pc, sizeof(pc), {descA(a.off), descA(o.off)});
  }
  void bf16_gelu(const Alloc& a, const Alloc& o, uint32_t numel) {
    uint32_t nw = numel / 2u; struct PC{uint32_t nWords;} pc{nw};
    dispatch("bf16_gelu_tanh", (nw + 255u) / 256u, 1, 1, &pc, sizeof(pc), {descA(a.off), descA(o.off)});
  }
  void silu_mul(const Alloc& g, const Alloc& u, const Alloc& o, uint32_t numel) {
    uint32_t nw = numel / 2u; struct PC{uint32_t nWords;} pc{nw};
    dispatch("silu_mul", (nw + 255u) / 256u, 1, 1, &pc, sizeof(pc), {descA(g.off), descA(u.off), descA(o.off)});
  }
  void residual_gate(const Alloc& hidden, const Alloc& out, uint64_t gateByteOff, const Alloc& dst, uint32_t numel, uint32_t dim) {
    uint32_t nw = numel / 2u;
    struct PC { uint32_t nWords; uint32_t dim; } pc{nw, dim};
    std::vector<VkRuntime::Desc> ds = {descA(hidden.off), descA(out.off), {mod_table.buf, gateByteOff, VK_WHOLE_SIZE}, descA(dst.off)};
    dispatch("residual_gate", (nw + 255u) / 256u, 1, 1, &pc, sizeof(pc), ds);
  }
  void residual_gate_buf(const Alloc& hidden, const Alloc& out, VkBuffer gateBuf, uint64_t gateByteOff, const Alloc& dst, uint32_t numel, uint32_t dim) {
    uint32_t nw = numel / 2u;
    struct PC { uint32_t nWords; uint32_t dim; } pc{nw, dim};
    std::vector<VkRuntime::Desc> ds = {descA(hidden.off), descA(out.off), {gateBuf, gateByteOff, VK_WHOLE_SIZE}, descA(dst.off)};
    dispatch("residual_gate", (nw + 255u) / 256u, 1, 1, &pc, sizeof(pc), ds);
  }
  struct PendingDump { std::string tag; Buffer host; uint64_t bytes; };
  std::vector<PendingDump> pending_dumps;
  void record_dump(const std::string& tag, VkBuffer src, uint64_t off, uint64_t bytes) {
    if (!want_dump) return;
    Buffer h = vk.make_buffer(align_up(bytes, 16), VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, true);
    vk.barrier_all();
    vk.copy_buf(src, h.buf, off, 0, bytes);
    pending_dumps.push_back({tag, h, bytes});
  }
  void flush_dumps() {
    for (auto& p : pending_dumps) {
      write_dump(p.tag, p.host.mapped, p.bytes);
      vk.destroy_buffer(p.host);
    }
    pending_dumps.clear();
  }
  std::vector<uint8_t> read_device(VkBuffer src, uint64_t off, uint64_t bytes) {
    uint64_t asz = align_up(bytes, 16);
    Buffer st = vk.make_buffer(asz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, true);
    vk.record_begin();
    vk.copy_buf(src, st.buf, off, 0, bytes);
    vk.barrier_all();
    vk.record_end_submit();
    std::vector<uint8_t> out(bytes);
    memcpy(out.data(), st.mapped, bytes);
    vk.destroy_buffer(st);
    return out;
  }
  void write_dump(const std::string& tag, const void* data, size_t bytes) {
    if (!want_dump) return;
    fs::create_directories(dump_dir);
    std::string path = (fs::path(dump_dir) / (tag + ".bin")).string();
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); return; }
    fwrite(data, 1, bytes, f); fclose(f);
  }
  void dump_device(const std::string& tag, VkBuffer src, uint64_t off, uint64_t bytes) {
    if (!want_dump) return;
    auto v = read_device(src, off, bytes);
    write_dump(tag, v.data(), v.size());
  }
};

// Stage implementations (file-scope functions)
#include "vk_stages.inc"

int main(int argc, char** argv) {
  Executor ex;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--data-dir" && i + 1 < argc) ex.data_dir = argv[++i];
    else if (a == "--spv-dir" && i + 1 < argc) ex.spv_dir = argv[++i];
    else if (a == "--stage" && i + 1 < argc) ex.stage = argv[++i];
    else if (a == "--max-dit-steps" && i + 1 < argc) ex.max_dit_steps = atoi(argv[++i]);
    else if (a == "--max-blocks" && i + 1 < argc) ex.max_blocks = atoi(argv[++i]);
    else if (a == "--sync-blocks") ex.sync_blocks = true;
    else if (a == "--no-sync-blocks") ex.sync_blocks = false;
    else if (a == "--debug-dump") { ex.debug_dumps = true; ex.want_dump = true; }
    else if (a == "--out-frames" && i + 1 < argc) { ex.out_frames_file = argv[++i]; ex.decode_inline = true; }
    else if (a == "--cache-blocks" && i + 1 < argc) ex.cache_blocks = atoi(argv[++i]);
    else if (a == "--dump-dir" && i + 1 < argc) { ex.dump_dir = argv[++i]; ex.want_dump = true; }
    else if (a == "--weights-file" && i + 1 < argc) ex.weights_file = argv[++i];
    else if (a == "--manifest-file" && i + 1 < argc) ex.manifest_file = argv[++i];
    else if (a == "--out-staging") ex.out_staging = true;
    else if (a == "--arena-mb" && i + 1 < argc) { /* handled after init via global */ }
  }
  if (const char* e = getenv("VK_OUT_STAGING")) ex.out_staging = atoi(e) != 0;
  ex.profile = getenv("VK_PROFILE") != nullptr;
  if (ex.data_dir.empty()) ex.data_dir = "C:/recavsr_vk_exec/data";
  if (ex.spv_dir.empty()) ex.spv_dir = "C:/recavsr_vk_exec/spv";
  // Defaults: INT8 weight-only quantized data (weights_q8.bin) with lowest-memory async
  // streaming profile (cache_blocks=1). Override --weights-file/--manifest-file/--cache-blocks.
  double tinit0 = now_s();
  ex.vk.init(ex.spv_dir.c_str());
  // parse arena size from args separately (default 768 MiB)
  int arena_mb = 477;
  for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--arena-mb" && i + 1 < argc) arena_mb = atoi(argv[i + 1]);
  ex.log_budget("after-vk-init");
  ex.parse_manifests();
  double tload0 = now_s();
  ex.load_weights_and_assets();
  double tload1 = now_s();
  printf("[timing] vk_init=%.2fs load_weights=%.2fs\n", tload0 - tinit0, tload1 - tload0);
  ex.log_budget("after-load-weights");

  // persistent state allocations
  // router capacities
  const int actions_caps[30] = {0,0,1,0,2,0,2,4,0,4,4,6,2,6,2,6,2,6,4,4,2,0,4,2,0,2,0,1,0,0};
  uint64_t kv_frame_bytes = 1200ull * 3072ull * 2ull;
  uint64_t kv_total = 0;
  for (int l = 0; l < 30; ++l) { ex.kv_layers.push_back({kv_total, kv_total + actions_caps[l] * kv_frame_bytes, actions_caps[l]}); kv_total += 2 * actions_caps[l] * kv_frame_bytes; }
  {
    Buffer b = ex.vk.make_buffer(kv_total, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    ex.kv_cache = b.buf; ex.kv_cache_mem = b.mem;
  }
  {
    uint64_t cbytes = 30ull * 512ull * 3072ull * 2ull;
    Buffer bk = ex.vk.make_buffer(cbytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    ex.cross_k = bk.buf; ex.cross_k_mem = bk.mem;
    Buffer bv = ex.vk.make_buffer(cbytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    ex.cross_v = bv.buf; ex.cross_v_mem = bv.mem;
  }
  ex.lq_hist = ex.vk.make_buffer(2ull * 60 * 80 * 2048 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
  // flash prev/new KV
  {
    uint64_t perK_back = 2ull * 4800 * 64 * 2;
    uint64_t perK_ref = 2ull * 4 * 4800 * 64 * 2;
    uint64_t totalK = 12 * perK_back + 2 * perK_ref;
    for (int l = 0; l < 12; ++l) ex.flash_backbone_k_base[l] = l * perK_back;
    for (int l = 0; l < 2; ++l) ex.flash_refine_k_base[l] = 12 * perK_back + l * perK_ref;
    ex.flash_prev_k = ex.vk.make_buffer(totalK, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);
    ex.flash_prev_v = ex.vk.make_buffer(totalK, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);
    ex.flash_new_k = ex.vk.make_buffer(perK_ref, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);
    ex.flash_new_v = ex.vk.make_buffer(perK_ref, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);
  }
  ex.mod_table = ex.vk.make_buffer(30ull * 6 * 3072 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
  ex.normout_mod = ex.vk.make_buffer(2ull * 3072 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
  if (ex.out_staging) {
    ex.out_stage = ex.vk.make_buffer(4ull * 960 * 1280 * 3, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, true);
    ex.out_frames_cpu.assign(61ull * 960 * 1280 * 3, 0);
  } else {
    ex.out_frames_host = ex.vk.make_buffer(61ull * 960 * 1280 * 3, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, true);
  }
  ex.recycle_buf = ex.vk.make_buffer(2ull * 60 * 80 * 48 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
  ex.arena.init(ex.vk, (uint64_t)arena_mb * 1024 * 1024);
  ex.vk.record_begin();
  ex.vk.vkCmdFillBuffer(ex.vk.cmd, ex.arena.buf, 0, ex.arena.size, 0);
  ex.vk.barrier_all();
  ex.vk.record_end_submit();
  ex.log_budget("after-persistent-alloc");

  // stages
  if (ex.stage == "cond") {
    stage_conditioning(ex);
  } else if (ex.stage == "dit") {
    stage_conditioning(ex);
    stage_dit(ex);
  } else if (ex.stage == "dec") {
    ex.decode_inline = true;
    stage_conditioning(ex);
    stage_dit(ex);
  } else {
    ex.decode_inline = true;
    double tc0 = now_s();
    stage_conditioning(ex);
    double tc1 = now_s();
    stage_dit(ex);
    double tc2 = now_s();
    printf("[bench] conditioning=%.3fs total_after_load=%.3fs\n", tc1 - tc0, tc2 - tc0);
  }
  if (!ex.out_frames_file.empty()) {
    const uint8_t* src = nullptr;
    if (ex.out_staging && !ex.out_frames_cpu.empty()) src = ex.out_frames_cpu.data();
    else if (ex.out_frames_host.mapped) src = (const uint8_t*)ex.out_frames_host.mapped;
    if (src) {
      size_t nbytes = (size_t)ex.out_frames_written * 3686400ull;
      FILE* fo = fopen(ex.out_frames_file.c_str(), "wb");
      if (!fo) { fprintf(stderr, "cannot open out-frames %s\n", ex.out_frames_file.c_str()); exit(1); }
      size_t wr = fwrite(src, 1, nbytes, fo);
      fclose(fo);
      printf("[out] wrote %zu bytes (%d frames) to %s\n", wr, ex.out_frames_written, ex.out_frames_file.c_str());
    }
  }
  if (ex.vk.gpu_qpool) {
    ex.vk.vkDeviceWaitIdle(ex.vk.dev);
    uint32_t nq = ex.vk.gpu_qcount <= VkRuntime::GPU_QMAX ? ex.vk.gpu_qcount : VkRuntime::GPU_QMAX;
    std::vector<uint64_t> q(nq, 0);
    if (nq > 0) {
      VkResult r = ex.vk.vkGetQueryPoolResults(ex.vk.dev, ex.vk.gpu_qpool, 0, nq,
          (size_t)nq * sizeof(uint64_t), q.data(), sizeof(uint64_t),
          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      if (r != VK_SUCCESS) fprintf(stderr, "[gputime] query read failed %d\n", (int)r);
    }
    std::unordered_map<std::string, std::pair<double, int>> gp;
    uint64_t tfirst = 0, tlast = 0;
    double total = 0.0;
    uint32_t nd = std::min<uint32_t>((uint32_t)ex.gpu_labels.size(), nq / 2u);
    for (uint32_t i = 0; i < nd; ++i) {
      uint64_t t0 = q[2 * i], t1 = q[2 * i + 1];
      if (!tfirst) tfirst = t0;
      if (t1 > tlast) tlast = t1;
      double dt = (t1 >= t0) ? double(t1 - t0) * ex.vk.timestampPeriod * 1e-9 : 0.0;
      auto& e = gp[ex.gpu_labels[i]];
      e.first += dt; e.second++;
      total += dt;
    }
    std::vector<std::pair<std::string, std::pair<double, int>>> gv(gp.begin(), gp.end());
    std::sort(gv.begin(), gv.end(), [](auto& a, auto& b) { return a.second.first > b.second.first; });
    printf("[gputime] sum=%.3fs span=%.3fs dispatches=%u\n", total,
           (tlast > tfirst) ? double(tlast - tfirst) * ex.vk.timestampPeriod * 1e-9 : 0.0, nd);
    for (auto& [n, v] : gv)
      printf("[gputime] %-28s calls=%5d wall=%.3fs avg_ms=%.3f\n", n.c_str(), v.second,
             v.first, 1000.0 * v.first / std::max(1, v.second));
  }
  if (ex.profile) {
    std::vector<std::pair<std::string, std::pair<double, int>>> pv(ex.prof.begin(), ex.prof.end());
    std::sort(pv.begin(), pv.end(), [](auto& a, auto& b) { return a.second.first > b.second.first; });
    double sum = 0;
    for (auto& [n, v] : pv) sum += v.first;
    printf("[prof] total=%.3fs dispatches=%zu\n", sum, pv.size());
    for (auto& [n, v] : pv)
      printf("[prof] %-28s calls=%5d wall=%.3fs avg_ms=%.3f\n", n.c_str(), v.second,
             v.first, 1000.0 * v.first / std::max(1, v.second));
  }
  ex.log_budget("end");
  printf("[arena] high_water=%llu / %llu bytes (%.1f%%)\n",
         (unsigned long long)ex.arena.high_water, (unsigned long long)ex.arena.size,
         100.0 * ex.arena.high_water / ex.arena.size);
  printf("[arena] decoder_workspace_peak=%llu bytes\n", (unsigned long long)ex.dec_ws_peak);
  return 0;
}
