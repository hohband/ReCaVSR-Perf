// Shared (CUDA/Vulkan) host-side pieces: package manifest parser and the static KV router schedule.
// No GPU dependencies.
#pragma once
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <unordered_map>
#include <sstream>
#include <string>
#include <vector>

struct TensorInfo {
    std::string name, dtype;
    std::vector<long> shape;
    long long offset, size;
    long numel() const {
        long n = 1;
        for (auto s : shape) n *= s;
        return n;
    }
};

struct Manifest {
    std::vector<TensorInfo> entries;
    std::unordered_map<std::string, int> index;
    std::unordered_map<std::string, std::string> meta;

    static Manifest parse(const std::string& path) {
        Manifest p;
        std::ifstream mf(path);
        if (!mf) { fprintf(stderr, "cannot open manifest %s\n", path.c_str()); exit(2); }
        std::string line;
        while (std::getline(mf, line)) {
            std::istringstream ss(line);
            std::string tag;
            ss >> tag;
            if (tag == "meta") {
                std::string k, v;
                ss >> k >> v;
                p.meta[k] = v;
            } else if (tag == "T") {
                TensorInfo t;
                ss >> t.name >> t.dtype;
                std::vector<std::string> toks;
                std::string tok;
                while (ss >> tok) toks.push_back(tok);
                int nd = (int)toks.size() - 2;
                for (int i = 0; i < nd; i++) t.shape.push_back(std::stol(toks[i]));
                t.offset = std::stoll(toks[nd]);
                t.size = std::stoll(toks[nd + 1]);
                p.index[t.name] = (int)p.entries.size();
                p.entries.push_back(t);
            } else if (tag == "END") break;
        }
        return p;
    }
    const TensorInfo& info(const std::string& n) const { auto it = index.find(n); if (it == index.end()) { fprintf(stderr, "[pkg] missing tensor \"%s\"\n", n.c_str()); exit(2); } return entries[it->second]; }
    bool has(const std::string& n) const { return index.count(n) > 0; }
    std::string meta_s(const std::string& k) const { return meta.at(k); }
    int meta_i(const std::string& k) const { return std::stoi(meta.at(k)); }
};

// Static KV router (port of recavsr_infer.runtime.cache)
struct Router {
    std::vector<int> recent;
    std::vector<bool> anchor;
    std::vector<int> capacity;
    int initial = 5, stride = 6, anchors = 2;

    static void action(const std::string& s, int& r, bool& a) {
        r = 0; a = false;
        if (s == "none") return;
        if (s == "recent_1") { r = 1; return; }
        if (s == "recent_2") { r = 2; return; }
        if (s == "recent_4") { r = 4; return; }
        if (s == "anchor") { a = true; return; }
        if (s == "recent_2_anchor") { r = 2; a = true; return; }
        if (s == "recent_4_anchor") { r = 4; a = true; return; }
        fprintf(stderr, "bad router action %s\n", s.c_str());
        exit(2);
    }
    void parse(const std::string& csv) {
        std::stringstream ss(csv);
        std::string item;
        while (std::getline(ss, item, ',')) {
            int r;
            bool a;
            action(item, r, a);
            recent.push_back(r);
            anchor.push_back(a);
            capacity.push_back(r + (a ? anchors : 0));
        }
    }
    std::vector<int> retained(std::vector<int> indices, int layer) const {
        std::vector<int> keep;
        int r = recent[layer];
        if (r) {
            int start = std::max(0, (int)indices.size() - r);
            for (int i = start; i < (int)indices.size(); i++) keep.push_back(indices[i]);
        }
        if (anchor[layer]) {
            std::vector<int> anc;
            for (int i : indices)
                if (i >= initial && (i - initial) % stride == 0) anc.push_back(i);
            int st = std::max(0, (int)anc.size() - anchors);
            for (int i = st; i < (int)anc.size(); i++) keep.push_back(anc[i]);
        }
        std::sort(keep.begin(), keep.end());
        keep.erase(std::unique(keep.begin(), keep.end()), keep.end());
        std::vector<int> out;
        for (int i : indices)
            if (std::binary_search(keep.begin(), keep.end(), i)) out.push_back(i);
        return out;
    }
};

struct HostCache {
    std::vector<std::pair<int, int>> frame_slot;  // sorted by frame
    int next_frame = 0;
};
struct PlaneRef {
    long k_off, v_off;  // element offsets into the layer's cache / current buffers
    int tpos;
    bool cur;  // current-step plane vs cache slot
};
struct LayerSchedule {
    std::vector<std::vector<std::vector<PlaneRef>>> planes;                       // [step][layer][]
    std::vector<std::vector<std::vector<std::pair<int, int>>>> commits;           // [step][layer][] (cur plane, slot)
};

inline LayerSchedule build_schedule(const Router& router) {
    const int lf[6] = {6, 2, 2, 2, 2, 2};
    const int layers = (int)router.capacity.size();
    std::vector<HostCache> hc(layers);
    LayerSchedule sched;
    sched.planes.clear();
    sched.commits.clear();
    int start = 0;
    for (int s = 0; s < 6; s++) {
        int frames = lf[s];
        int origin = std::max(0, start + frames - 22);
        std::vector<std::vector<PlaneRef>> pl(layers);
        std::vector<std::vector<std::pair<int, int>>> cm(layers);
        for (int l = 0; l < layers; l++) {
            for (auto& fs : hc[l].frame_slot)
                pl[l].push_back({(long)fs.second * 1200 * 3072, (long)fs.second * 1200 * 3072, fs.first - origin, false});
            for (int j = 0; j < frames; j++)
                pl[l].push_back({(long)j * 1200 * 3072, (long)j * 1200 * 3072, start + j - origin, true});
            std::vector<int> cands;
            for (auto& fs : hc[l].frame_slot) cands.push_back(fs.first);
            for (int j = 0; j < frames; j++) cands.push_back(start + j);
            auto selected = router.retained(cands, l);
            std::map<int, int> newmap;
            for (auto& fs : hc[l].frame_slot)
                if (std::binary_search(selected.begin(), selected.end(), fs.first)) newmap[fs.first] = fs.second;
            std::vector<int> used;
            for (auto& kv : newmap) used.push_back(kv.second);
            std::vector<int> free_slots;
            for (int sl = 0; sl < router.capacity[l]; sl++)
                if (std::find(used.begin(), used.end(), sl) == used.end()) free_slots.push_back(sl);
            int fi = 0;
            for (int fr : selected) {
                if (newmap.count(fr)) continue;
                int slot = free_slots[fi++];
                newmap[fr] = slot;
                cm[l].push_back({fr - start, slot});
            }
            hc[l].frame_slot.clear();
            for (auto& kv : newmap) hc[l].frame_slot.push_back({kv.first, kv.second});
            hc[l].next_frame += frames;
        }
        sched.planes.push_back(pl);
        sched.commits.push_back(cm);
        start += frames;
    }
    return sched;
}
