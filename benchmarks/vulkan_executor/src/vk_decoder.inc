// FlashDecoder streaming decode stage (included by vk_stages.inc after Executor helpers).
// Records one latent-frame decode (backbone 12 + refinement 2 blocks) into Vulkan command
// buffers. Commands are submitted per transformer block to avoid long single submissions
// (Windows TDR) on the RX 9060 XT target.

static void decode_one_frame(Executor& ex, VkBuffer latentBuf, uint64_t latentOff, int globalFrame) {
  const uint32_t H = 60, W = 80;
  const uint32_t curB = 4800u, curR = 19200u;
  const bool first = (globalFrame == 0);
  const int take = first ? 1 : 4;
  const int lrStart = first ? 0 : 4 * globalFrame - 3;
  const uint64_t perFrameKV = 2ull * 4800ull * 64ull * 2ull; // 1,228,800 bytes
  const uint64_t baseKBack[12] = {ex.flash_backbone_k_base[0], ex.flash_backbone_k_base[1], ex.flash_backbone_k_base[2], ex.flash_backbone_k_base[3], ex.flash_backbone_k_base[4], ex.flash_backbone_k_base[5], ex.flash_backbone_k_base[6], ex.flash_backbone_k_base[7], ex.flash_backbone_k_base[8], ex.flash_backbone_k_base[9], ex.flash_backbone_k_base[10], ex.flash_backbone_k_base[11]};
  const uint64_t baseKRef[2] = {ex.flash_refine_k_base[0], ex.flash_refine_k_base[1]};
  const uint64_t fcosOff = ex.aref.at("flash_rope_cos").offset;
  const uint64_t fsinOff = ex.aref.at("flash_rope_sin").offset;
  const uint64_t meanOff = ex.aref.at("vae_mean_bf16").offset;
  const uint64_t stdOff = ex.aref.at("vae_std_bf16").offset;

  auto arenaCp = ex.arena.blocks;
  ex.vk.record_begin();

  auto aalloc = [&](uint64_t bytes, const char* n) { return ex.aalloc(bytes, n); };

  auto gemmW = [&](uint64_t aOff, uint32_t lda, const std::string& wn, const std::string* bn,
                   uint64_t cOff, uint32_t ldc, uint32_t M, uint32_t N, uint32_t K) {
    TLoc B = ex.getT(wn);
    TLoc bias;
    const TLoc* bp = nullptr;
    if (bn) { bias = ex.getT(*bn); bp = &bias; }
    ex.gemm(ex.arena.buf, aOff, lda, B, bp, ex.arena.buf, cOff, ldc, M, N, K);
  };
  auto rmsF = [&](uint64_t inOff, const std::string& wn, uint64_t outOff, uint32_t nVec) {
    struct PC { uint32_t nVec, dim; float eps; } pc{nVec, 512u, 1e-5f};
    std::vector<VkRuntime::Desc> ds = {ex.descA(inOff), ex.desc(ex.getT(wn)), ex.descA(outOff)};
    ex.dispatch("rmsnorm_fp32w", nVec, 1, 1, &pc, sizeof(pc), ds);
  };
  auto bfaddA = [&](uint64_t aOff, uint64_t bOff, uint64_t oOff, uint32_t numel) {
    uint32_t nw = numel / 2u;
    struct PC { uint32_t nWords; } pc{nw};
    std::vector<VkRuntime::Desc> ds = {ex.descA(aOff), ex.descA(bOff), ex.descA(oOff)};
    ex.dispatch("bf16_add", (nw + 255u) / 256u, 1, 1, &pc, sizeof(pc), ds);
  };

  // Runs one streaming transformer block on hidden[*,512] in place, updating persistent cache.
  auto runLayer = [&](const std::string& pfx, uint32_t curTokens, uint32_t curFrames,
                      uint32_t prevFrames, uint32_t prevCapFrames,
                      uint64_t cacheBase, uint64_t cacheCopyBytes,
                      Executor::Alloc& hidden) {
    const uint64_t hiddenBytes = (uint64_t)curTokens * 512ull * 2ull;

    Executor::Alloc norm = aalloc(hiddenBytes, "t_norm");
    rmsF(hidden.off, pfx + "attention_norm.weight", norm.off, curTokens);

    Executor::Alloc q = aalloc(hiddenBytes, "t_q");
    {
      std::string w = pfx + "attention.query.weight", b = pfx + "attention.query.bias";
      gemmW(norm.off, 512, w, &b, q.off, 512, curTokens, 512, 512);
    }
    Executor::Alloc k = aalloc((uint64_t)curTokens * 128ull * 2ull, "t_k");
    {
      std::string w = pfx + "attention.key.weight", b = pfx + "attention.key.bias";
      gemmW(norm.off, 512, w, &b, k.off, 128, curTokens, 128, 512);
    }
    Executor::Alloc v = aalloc((uint64_t)curTokens * 128ull * 2ull, "t_v");
    {
      std::string w = pfx + "attention.value.weight", b = pfx + "attention.value.bias";
      gemmW(norm.off, 512, w, &b, v.off, 128, curTokens, 128, 512);
    }
    ex.afree(norm);

    Executor::Alloc qrot = aalloc(hiddenBytes, "t_qrot");
    {
      struct PC { uint32_t totalWords, curTokens, qFrameBase; } pc{curTokens * 256u, curTokens, prevFrames};
      std::vector<VkRuntime::Desc> ds = {ex.descA(q.off), ex.descA(qrot.off),
                                         ex.desc(ex.const_dev, fcosOff), ex.desc(ex.const_dev, fsinOff)};
      ex.dispatch("flash_rope_q", (pc.totalWords + 255u) / 256u, 1, 1, &pc, sizeof(pc), ds);
    }
    ex.afree(q);

    {
      struct PC { uint32_t totalVecs, curTokens; float eps; } pc{4u * curTokens, curTokens, 1e-5f};
      std::vector<VkRuntime::Desc> ds = {ex.descA(k.off), ex.descA(v.off),
                                         ex.desc(ex.getT(pfx + "attention.key_norm.weight")),
                                         ex.desc(ex.getT(pfx + "attention.value_norm.weight")),
                                         ex.desc(ex.flash_new_k), ex.desc(ex.flash_new_v)};
      ex.dispatch("flash_kv_norm", (pc.totalVecs + 3u) / 4u, 1, 1, &pc, sizeof(pc), ds);
    }
    ex.afree(k); ex.afree(v);

    uint32_t nPlanes = prevFrames + curFrames;
    uint64_t visBytes = (uint64_t)nPlanes * perFrameKV;
    Executor::Alloc kvis = aalloc(visBytes, "t_kvis");
    Executor::Alloc vvis = aalloc(visBytes, "t_vvis");
    {
      uint32_t totalWords = nPlanes * 307200u;
      struct PC { uint32_t totalWords, prevFrames, curFrames, prevCapFrames; } pc{totalWords, prevFrames, curFrames, prevCapFrames};
      std::vector<VkRuntime::Desc> ds = {{ex.flash_prev_k.buf, cacheBase, VK_WHOLE_SIZE},
                                         ex.desc(ex.flash_new_k),
                                         {ex.flash_prev_v.buf, cacheBase, VK_WHOLE_SIZE},
                                         ex.desc(ex.flash_new_v),
                                         ex.descA(kvis.off), ex.descA(vvis.off),
                                         ex.desc(ex.const_dev, fcosOff), ex.desc(ex.const_dev, fsinOff)};
      ex.dispatch("flash_rope_kv_vis", (totalWords + 255u) / 256u, 1, 1, &pc, sizeof(pc), ds);
    }
    // Persist compact current-frame K/V cache for the next decoder step.
    ex.vk.barrier_all();
    ex.vk.copy_buf(ex.flash_new_k.buf, ex.flash_prev_k.buf, 0, cacheBase, cacheCopyBytes);
    ex.vk.copy_buf(ex.flash_new_v.buf, ex.flash_prev_v.buf, 0, cacheBase, cacheCopyBytes);

    Executor::Alloc attn = aalloc(hiddenBytes, "t_attn");
    {
      uint32_t nBlocks = curFrames * 300u;
      uint32_t bg = (nBlocks + 3u) / 4u;
      struct PC { uint32_t nBlocks, curTokens, nPlanes; } pc{nBlocks, curTokens, nPlanes};
      std::vector<VkRuntime::Desc> ds = {ex.descA(qrot.off), ex.descA(kvis.off), ex.descA(vvis.off), ex.descA(attn.off)};
      ex.dispatch("flash_attn", 8u * bg, 1, 1, &pc, sizeof(pc), ds);
    }
    ex.afree(qrot); ex.afree(kvis); ex.afree(vvis);

    Executor::Alloc aproj = aalloc(hiddenBytes, "t_aproj");
    {
      std::string w = pfx + "attention.output.weight", b = pfx + "attention.output.bias";
      gemmW(attn.off, 512, w, &b, aproj.off, 512, curTokens, 512, 512);
    }
    ex.afree(attn);
    bfaddA(hidden.off, aproj.off, hidden.off, curTokens * 512u);
    ex.afree(aproj);

    Executor::Alloc fnorm = aalloc(hiddenBytes, "t_fnorm");
    rmsF(hidden.off, pfx + "feed_forward_norm.weight", fnorm.off, curTokens);

    uint32_t ffHidden = 2048u;
    uint64_t ffBytes = (uint64_t)curTokens * ffHidden * 2ull;
    Executor::Alloc gate = aalloc(ffBytes, "t_gate");
    {
      std::string w = pfx + "feed_forward.gate.weight", b = pfx + "feed_forward.gate.bias";
      gemmW(fnorm.off, 512, w, &b, gate.off, ffHidden, curTokens, ffHidden, 512);
    }
    Executor::Alloc up = aalloc(ffBytes, "t_up");
    {
      std::string w = pfx + "feed_forward.up.weight", b = pfx + "feed_forward.up.bias";
      gemmW(fnorm.off, 512, w, &b, up.off, ffHidden, curTokens, ffHidden, 512);
    }
    ex.afree(fnorm);
    {
      uint32_t nWords = curTokens * (ffHidden / 2u);
      struct PC { uint32_t nWords; } pc{nWords};
      std::vector<VkRuntime::Desc> ds = {ex.descA(gate.off), ex.descA(up.off), ex.descA(gate.off)};
      ex.dispatch("silu_mul", (nWords + 255u) / 256u, 1, 1, &pc, sizeof(pc), ds);
    }
    ex.afree(up);
    Executor::Alloc down = aalloc(hiddenBytes, "t_down");
    {
      std::string w = pfx + "feed_forward.down.weight", b = pfx + "feed_forward.down.bias";
      gemmW(gate.off, ffHidden, w, &b, down.off, 512, curTokens, 512, ffHidden);
    }
    ex.afree(gate);
    bfaddA(hidden.off, down.off, hidden.off, curTokens * 512u);
    ex.afree(down);

    if (ex.sync_blocks) {
      ex.vk.record_end_submit();
      ex.vk.record_begin();
    }
  };

  // ---------------- latent normalization ----------------
  Executor::Alloc rawNorm = aalloc(curB * 48ull * 2ull, "dec_raw");
  {
    uint32_t totalWords = curB * 24u;
    struct PC { uint32_t totalWords; } pc{totalWords};
    VkRuntime::Desc res{latentBuf, latentOff, VK_WHOLE_SIZE};
    std::vector<VkRuntime::Desc> ds = {res,
                                       ex.desc(ex.const_dev, meanOff),
                                       ex.desc(ex.const_dev, stdOff),
                                       ex.descA(rawNorm.off)};
    ex.dispatch("flash_latent_norm", (totalWords + 255u) / 256u, 1, 1, &pc, sizeof(pc), ds);
  }

  // ---------------- LR stem / projections ----------------
  uint32_t lrTokens = (uint32_t)take * curB;
  uint64_t lrWords = (uint64_t)lrTokens * 384ull;
  Executor::Alloc lrPack = aalloc(lrWords * 4ull, "dec_lrpack");
  {
    struct PC { uint32_t totalWords, nFrames; } pc{(uint32_t)lrWords, (uint32_t)take};
    VkRuntime::Desc raw{ex.assets_host.buf, ex.assets_frames_off + (uint64_t)lrStart * 3686400ull, VK_WHOLE_SIZE};
    std::vector<VkRuntime::Desc> ds = {raw, ex.descA(lrPack.off)};
    ex.dispatch("flash_pack_lr", ((uint32_t)lrWords + 255u) / 256u, 1, 1, &pc, sizeof(pc), ds);
  }
  Executor::Alloc lrStem = aalloc((uint64_t)lrTokens * 128ull * 2ull, "dec_lrstem");
  {
    std::string w = "lr_stem.weight", b = "lr_stem.bias";
    gemmW(lrPack.off, 768, w, &b, lrStem.off, 128, lrTokens, 48, 768);
  }
  ex.afree(lrPack);

  Executor::Alloc lrGrouped = aalloc(curB * 192ull * 2ull, "dec_lrgrouped");
  {
    struct PC { uint32_t nWords, repeatFirst; } pc{curB * 96u, first ? 1u : 0u};
    std::vector<VkRuntime::Desc> ds = {ex.descA(lrStem.off), ex.descA(lrGrouped.off)};
    ex.dispatch("flash_group_early", (pc.nWords + 255u) / 256u, 1, 1, &pc, sizeof(pc), ds);
  }
  Executor::Alloc lrEarly = aalloc(curB * 512ull * 2ull, "dec_lrearly");
  {
    std::string w = "lr_early_projection.weight";
    gemmW(lrGrouped.off, 192, w, nullptr, lrEarly.off, 512, curB, 512, 192);
  }
  ex.afree(lrGrouped);

  uint32_t lateTokens = first ? curB : lrTokens;
  Executor::Alloc lrLate = aalloc((uint64_t)lateTokens * 512ull * 2ull, "dec_lrlate");
  {
    std::string w = "lr_late_projection.weight";
    gemmW(lrStem.off, 128, w, nullptr, lrLate.off, 512, lateTokens, 512, 48);
  }
  ex.afree(lrStem);

  // ---------------- latent projection + early LR add ----------------
  Executor::Alloc latProj = aalloc(curB * 512ull * 2ull, "dec_latproj");
  {
    std::string w = "latent_projection.weight", b = "latent_projection.bias";
    gemmW(rawNorm.off, 48, w, &b, latProj.off, 512, curB, 512, 48);
  }
  ex.afree(rawNorm);
  Executor::Alloc hiddenB = aalloc(curB * 512ull * 2ull, "dec_hiddenB");
  bfaddA(latProj.off, lrEarly.off, hiddenB.off, curB * 512u);
  ex.afree(latProj);
  ex.afree(lrEarly);

  // ---------------- backbone (12 blocks, current_frames=1, max_frames=2) ----------------
  uint32_t backPrevFrames = first ? 0u : 1u;
  for (int l = 0; l < 12; ++l) {
    std::string pfx = "backbone.blocks." + std::to_string(l) + ".";
    runLayer(pfx, curB, 1u, backPrevFrames, 1u, baseKBack[l], perFrameKV, hiddenB);
  }

  // ---------------- temporal projection + permute + late LR add ----------------
  Executor::Alloc tproj = aalloc(curB * 2048ull * 2ull, "dec_tproj");
  {
    std::string w = "temporal_projection.weight", b = "temporal_projection.bias";
    gemmW(hiddenB.off, 512, w, &b, tproj.off, 2048, curB, 2048, 512);
  }
  ex.afree(hiddenB);

  Executor::Alloc refineIn = aalloc(curR * 512ull * 2ull, "dec_refineIn");
  {
    uint32_t nWords = curR * 256u;
    struct PC { uint32_t nWords; } pc{nWords};
    std::vector<VkRuntime::Desc> ds = {ex.descA(tproj.off), ex.descA(refineIn.off)};
    ex.dispatch("flash_temporal_perm", (nWords + 255u) / 256u, 1, 1, &pc, sizeof(pc), ds);
  }
  ex.afree(tproj);
  if (first) {
    for (int t = 0; t < 4; ++t) {
      uint64_t rowBytes = 4800ull * 512ull * 2ull;
      bfaddA(refineIn.off + (uint64_t)t * rowBytes, lrLate.off, refineIn.off + (uint64_t)t * rowBytes, 4800u * 512u);
    }
  } else {
    bfaddA(refineIn.off, lrLate.off, refineIn.off, curR * 512u);
  }
  ex.afree(lrLate);

  // ---------------- temporal refinement (2 blocks, current_frames=4, max_frames=8) ----------------
  uint32_t refPrevFrames = first ? 0u : 4u;
  for (int r = 0; r < 2; ++r) {
    std::string pfx = "temporal_refinement.blocks." + std::to_string(r) + ".";
    runLayer(pfx, curR, 4u, refPrevFrames, 4u, baseKRef[r], 4ull * perFrameKV, refineIn);
  }

  // ---------------- spatial projection + pixel shuffle to RGB u8 ----------------
  Executor::Alloc sp0 = aalloc(curR * 2048ull * 2ull, "dec_sp0");
  {
    std::string w = "spatial_projection.0.weight", b = "spatial_projection.0.bias";
    gemmW(refineIn.off, 512, w, &b, sp0.off, 2048, curR, 2048, 512);
  }
  ex.afree(refineIn);
  {
    uint32_t nWords = curR * 1024u;
    struct PC { uint32_t nWords; } pc{nWords};
    std::vector<VkRuntime::Desc> ds = {ex.descA(sp0.off), ex.descA(sp0.off)};
    ex.dispatch("bf16_silu", (nWords + 255u) / 256u, 1, 1, &pc, sizeof(pc), ds);
  }
  Executor::Alloc sp2 = aalloc(curR * 768ull * 2ull, "dec_sp2");
  {
    std::string w = "spatial_projection.2.weight", b = "spatial_projection.2.bias";
    gemmW(sp0.off, 2048, w, &b, sp2.off, 768, curR, 768, 2048);
  }
  ex.afree(sp0);
  {
    uint32_t emitStart = first ? 3u : 0u;
    uint32_t nFramesEmit = first ? 1u : 4u;
    uint32_t outStart = first ? 0u : (uint32_t)(4 * globalFrame - 3);
    uint32_t nPixels = nFramesEmit * 960u * 1280u;
    struct PC { uint32_t nPixels, emitStart, outFrameStart; } pc{nPixels, emitStart, outStart};
    std::vector<VkRuntime::Desc> ds = {ex.descA(sp2.off), {ex.out_frames_host.buf, 0, VK_WHOLE_SIZE}};
    ex.dispatch("flash_pixel_shuffle_u8", (nPixels + 255u) / 256u, 1, 1, &pc, sizeof(pc), ds);
  }
  ex.afree(sp2);

  ex.vk.record_end_submit();
  ex.flush_dumps();
  ex.arena.blocks = arenaCp;
  int endFrame = first ? 1 : (4 * globalFrame + 1);
  if (endFrame > ex.out_frames_written) ex.out_frames_written = endFrame;
}
