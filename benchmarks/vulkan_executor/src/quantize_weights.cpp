// Offline INT8 weight quantizer for ReCaVSR Vulkan executor.
// Reads packed BF16 weights.bin + weights_manifest.txt and writes a quantized
// weights file (block linear weights -> symmetric INT8 with per-group per-column
// f32 scales) plus updated manifest. Non-quantized tensors are copied byte-exact.
// Usage: quantize_weights <in_dir> <out_dir> <group> <out_weights> <out_manifest>
#define _CRT_SECURE_NO_WARNINGS
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct Tensor {
  std::string name;
  int group;
  uint64_t offset, numel, rows, cols;
  std::string dtype;
};
struct Group {
  int id;
  std::string name;
  uint64_t file_offset, size;
};
static uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }
static size_t dtype_size(const std::string& d) {
  if (d == "bf16") return 2;
  if (d == "f32") return 4;
  return 1;
}
static float bf16_to_f(uint16_t h) {
  uint32_t x = (uint32_t)h << 16;
  float f;
  memcpy(&f, &x, 4);
  return f;
}
static void copy_bytes(FILE* fi, uint64_t in_off, FILE* fo, uint64_t bytes) {
  std::vector<uint8_t> buf(1u << 20);
  if (_fseeki64(fi, (int64_t)in_off, SEEK_SET) != 0) { fprintf(stderr, "seek in fail\n"); exit(1); }
  while (bytes) {
    size_t n = (size_t)std::min<uint64_t>(bytes, buf.size());
    if (fread(buf.data(), 1, n, fi) != n) { fprintf(stderr, "read fail\n"); exit(1); }
    if (fwrite(buf.data(), 1, n, fo) != n) { fprintf(stderr, "write fail\n"); exit(1); }
    bytes -= n;
  }
}

int main(int argc, char** argv) {
  if (argc < 6) {
    fprintf(stderr, "usage: quantize_weights <in_dir> <out_dir> <group> <out_weights> <out_manifest> [keep_bf16_blocks]\n");
    return 2;
  }
  std::string in_dir = argv[1], out_dir = argv[2];
  int G = atoi(argv[3]);
  std::string out_w = argv[4], out_m = argv[5];
  int keepB = (argc > 6) ? atoi(argv[6]) : 0;
  if (G <= 0) G = 128;

  std::vector<Group> groups;
  std::vector<Tensor> tensors;
  // Robust parse
  groups.clear();
  tensors.clear();
  {
    std::string mp = in_dir + "/weights_manifest.txt";
    FILE* f = fopen(mp.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open manifest\n"); return 1; }
    char line[512];
    int nt = 0;
    std::string name_buf;
    while (fgets(line, sizeof(line), f)) {
      if (strncmp(line, "GROUPS", 6) == 0) continue;
      if (strncmp(line, "TENSORS", 7) == 0) { sscanf(line, "TENSORS %d", &nt); continue; }
      if (line[0] == 'G' && line[1] == ' ') {
        Group g{};
        char nm[256];
        if (sscanf(line, "G %d %255s %llu %llu", &g.id, nm, (unsigned long long*)&g.file_offset,
                   (unsigned long long*)&g.size) == 4) {
          g.name = nm;
          groups.push_back(g);
        }
      } else if (line[0] == 'T' && line[1] == ' ') {
        Tensor t{};
        char nm[256], dt[32];
        if (sscanf(line, "T %255s %d %llu %llu %31s %llu %llu", nm, &t.group,
                   (unsigned long long*)&t.offset, (unsigned long long*)&t.numel, dt,
                   (unsigned long long*)&t.rows, (unsigned long long*)&t.cols) == 7) {
          t.name = nm;
          t.dtype = dt;
          tensors.push_back(t);
        }
      } else if (line[0] == 'Q' && line[1] == 'M') {
        // ignore old quantum mode lines
      }
    }
    fclose(f);
  }
  std::sort(groups.begin(), groups.end(), [](const Group& a, const Group& b) { return a.id < b.id; });
  std::sort(tensors.begin(), tensors.end(), [](const Tensor& a, const Tensor& b) {
    if (a.group != b.group) return a.group < b.group;
    return a.offset < b.offset;
  });

  std::string in_w = in_dir + "/weights.bin";
  std::string out_wp = out_dir + "/" + out_w;
  std::string out_mp = out_dir + "/" + out_m;
  FILE* fi = fopen(in_w.c_str(), "rb");
  if (!fi) { fprintf(stderr, "cannot open %s\n", in_w.c_str()); return 1; }
  FILE* fo = fopen(out_wp.c_str(), "wb");
  if (!fo) { fprintf(stderr, "cannot open %s\n", out_wp.c_str()); return 1; }

  struct OGroup { Group g; uint64_t new_off, new_size; };
  std::vector<OGroup> ogroups;
  struct OTensor { std::string name; int group; uint64_t offset, numel, rows, cols; std::string dtype; };
  std::vector<OTensor> otensors;
  std::vector<uint8_t> quant_tmp;
  uint64_t total_qbytes = 0, total_sbytes = 0;
  int nquant = 0;

  for (auto& grp : groups) {
    uint64_t gstart = align_up((uint64_t)_ftelli64(fo), 1024);
    uint64_t cur = (uint64_t)_ftelli64(fo);
    if (gstart > cur) {
      std::vector<uint8_t> z(gstart - cur, 0);
      fwrite(z.data(), 1, z.size(), fo);
    }
    uint64_t rel = 0;
    for (auto& t : tensors) {
      if (t.group != grp.id) continue;
      bool is_block = (grp.id < 30);
      bool quant = is_block && grp.id >= keepB && t.dtype == "bf16" && t.rows * t.cols == t.numel &&
                   t.numel >= 1000000ull && t.name.size() > 7 &&
                   t.name.compare(t.name.size() - 7, 7, ".weight") == 0;
      uint64_t k = t.rows, n = t.cols;
      uint64_t ng = quant ? ((k + (uint64_t)G - 1) / (uint64_t)G) : 0;
      // align tensor
      uint64_t aligned = align_up(rel, 256);
      if (aligned > rel) {
        std::vector<uint8_t> z(aligned - rel, 0);
        fwrite(z.data(), 1, z.size(), fo);
      }
      rel = aligned;
      if (!quant) {
        uint64_t bytes = t.numel * dtype_size(t.dtype);
        copy_bytes(fi, grp.file_offset + t.offset, fo, bytes);
        otensors.push_back({t.name, t.group, rel, t.numel, t.rows, t.cols, t.dtype});
        rel += bytes;
      } else {
        // load BF16 [K, N] tensor from input file
        std::vector<uint16_t> src((size_t)(k * n));
        if (_fseeki64(fi, (int64_t)(grp.file_offset + t.offset), SEEK_SET) != 0) { fprintf(stderr, "seek fail\n"); return 1; }
        if (fread(src.data(), 2, src.size(), fi) != src.size()) { fprintf(stderr, "short read weight %s\n", t.name.c_str()); return 1; }
        // weight int8 [K, N]
        uint64_t w_off = rel;
        std::vector<int8_t> qi8((size_t)n);
        std::vector<float> amax((size_t)n), scale((size_t)n), scale_all((size_t)(ng * n));
        for (uint64_t g = 0; g < ng; ++g) {
          uint64_t k0 = g * (uint64_t)G, k1 = std::min<uint64_t>(k, k0 + (uint64_t)G);
          std::fill(amax.begin(), amax.end(), 0.0f);
          for (uint64_t r = k0; r < k1; ++r) {
            const uint16_t* row = &src[(size_t)(r * n)];
            for (uint64_t c = 0; c < n; ++c) {
              float v = fabsf(bf16_to_f(row[c]));
              if (v > amax[c]) amax[c] = v;
            }
          }
          for (uint64_t c = 0; c < n; ++c) {
            float s = amax[c] / 127.0f;
            if (s < 1e-12f) s = 1e-12f;
            scale[c] = s;
            scale_all[(size_t)(g * n + c)] = s;
          }
          for (uint64_t r = k0; r < k1; ++r) {
            const uint16_t* row = &src[(size_t)(r * n)];
            for (uint64_t c = 0; c < n; ++c) {
              float v = bf16_to_f(row[c]) / scale[c];
              long q = lrintf(v);
              if (q > 127) q = 127;
              if (q < -127) q = -127;
              qi8[(size_t)c] = (int8_t)q;
            }
            if (fwrite(qi8.data(), 1, qi8.size(), fo) != qi8.size()) { fprintf(stderr, "write q fail\n"); return 1; }
          }
        }
        uint64_t w_bytes = k * n;
        otensors.push_back({t.name, t.group, w_off, w_bytes, k, n, "i8"});
        rel += w_bytes;
        total_qbytes += w_bytes;
        total_sbytes += ng * n * 4ull;
        nquant++;
        // scales f32 [ng, N]
        uint64_t sal = align_up(rel, 256);
        if (sal > rel) {
          std::vector<uint8_t> z(sal - rel, 0);
          fwrite(z.data(), 1, z.size(), fo);
        }
        rel = sal;
        if (fwrite(scale_all.data(), 4, scale_all.size(), fo) != scale_all.size()) { fprintf(stderr, "write scale fail\n"); return 1; }
        otensors.push_back({t.name + ".qscale", t.group, rel, ng * n, ng, n, "f32"});
        rel += ng * n * 4ull;
      }
    }
    uint64_t gend = align_up(rel, 1024);
    if (gend > rel) {
      std::vector<uint8_t> z(gend - rel, 0);
      fwrite(z.data(), 1, z.size(), fo);
    }
    ogroups.push_back({grp, gstart, gend});
    if (grp.id != 30 && grp.id != 33) {
      fprintf(stderr, "group %d %s -> rel=%llu\n", grp.id, grp.name.c_str(), (unsigned long long)gend);
    }
  }
  fclose(fi);
  fclose(fo);

  FILE* fm = fopen(out_mp.c_str(), "wb");
  if (!fm) { fprintf(stderr, "cannot open %s\n", out_mp.c_str()); return 1; }
  fprintf(fm, "GROUPS %zu\n", ogroups.size());
  for (auto& og : ogroups)
    fprintf(fm, "G %d %s %llu %llu\n", og.g.id, og.g.name.c_str(), (unsigned long long)og.new_off,
            (unsigned long long)og.new_size);
  fprintf(fm, "TENSORS %zu\n", otensors.size());
  for (auto& t : otensors)
    fprintf(fm, "T %s %d %llu %llu %s %llu %llu\n", t.name.c_str(), t.group, (unsigned long long)t.offset,
            (unsigned long long)t.numel, t.dtype.c_str(), (unsigned long long)t.rows, (unsigned long long)t.cols);
  fprintf(fm, "QMODE w8a16\nQGROUP %d\n", G);
  fclose(fm);
  printf("quantized tensors=%d qbytes=%llu sbytes=%llu\n", nquant, (unsigned long long)total_qbytes,
         (unsigned long long)total_sbytes);
  return 0;
}
