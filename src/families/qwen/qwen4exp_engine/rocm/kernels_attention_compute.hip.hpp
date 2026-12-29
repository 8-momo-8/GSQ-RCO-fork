#pragma once

/// grid (heads, queries), block 256 = head dim. Keys stream in tiles of 256
/// positions: lane j scores key j of the tile, then lane d accumulates
/// value column d with online softmax rescaling. In the sparse window the
/// tiles are gathered from the query's selected blocks (compacted through
/// LDS in windows of 1024 blocks, tiles cut across windows), so the key
/// work costs the budget rather than the context.
/// grid.z splits the key tiles round-robin across `gridDim.z` blocks; with
/// more than one split each block writes (max, sum, unnormalized acc) to
/// `partials[(t * heads + h) * splits + z]` and AttentionMergeKernel
/// combines them, otherwise the normalized row goes straight to `out`.
/// With `lists`/`counts` (CompactSelectionKernel's output, ratio 4 only) the
/// selected blocks are read from the ready-made list instead of being
/// compacted from the mask. The tiles are the same 64-block tiles dealt to the
/// splits in the same order, so the output is bitwise identical.
/// A row seeing at most `dense_extent` keys (a query before the token
/// budget) sweeps them densely even with a mask: the sparse walk attends the
/// incomplete tail block in a tile of its own, so the same position would
/// round differently alone and in a chain that crosses the budget.
template<std::uint32_t kGroup, bool kRows = false, bool kDirectGate = false,
         KvFormat kKv = KvFormat::kF16>
__global__ void AttentionKernel(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    float* partials, const std::uint32_t* start_pos, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
    const std::uint32_t* lists, const std::uint32_t* counts,
    std::uint32_t capacity, std::uint32_t dense_extent,
    [[maybe_unused]] AttentionBatchTable table, const float* gate,
    void* gated_q8, KvSideCache side, std::uint32_t window,
    std::uint32_t ring_mask) {
  constexpr std::uint32_t kTile = 256;
  constexpr std::uint32_t kWindow = 1024;  // blocks compacted per pass
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t splits = gridDim.z;
  __shared__ float qs[kGroup][256];
  __shared__ float p[kGroup][kTile];
  __shared__ float shared[kGroup][8];
  __shared__ std::uint32_t keys[kTile];
  // Room for one carried partial tile at the model's ratio of 4 (under a
  // tile's worth of blocks). A whole tile of keys would push the kernel past
  // 16 KiB of LDS and cost a resident block per CU on multi-row calls; below
  // ratio 4 a partial tile too big to carry is attended in its window.
  constexpr std::uint32_t kCarry = kTile / 4;
  __shared__ std::uint32_t list[kWindow + kCarry];
  __shared__ std::uint32_t wave_total[8];
  // A block serves kGroup query heads of one KV head: every K and V row it
  // loads feeds each head's unchanged arithmetic.
  const std::uint32_t h0 = blockIdx.x * kGroup;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t pos = BatchPosition<kRows>(table, start_pos, t);
  if constexpr (kRows) {
    const AttentionBatchSession& session =
        table.sessions[table.rows[t].session];
    if (session.native_side) {
      k_cache = reinterpret_cast<const __half*>(session.side.k);
      v_cache = reinterpret_cast<const __half*>(session.side.v);
      side = KvSideCache{};
    } else {
      k_cache = session.k_cache;
      v_cache = session.v_cache;
      side = session.side;
    }
  }
  const std::uint32_t kvh = h0 / (heads / kv_heads);
  const std::uint32_t n_kv = pos + 1;
  // A replay can straddle the first tile boundary. Only split zero
  // produces these dense rows; the merge skips the same device positions.
  const bool direct = kDirectGate && n_kv <= kTile;
  if (direct && split != 0)
    return;
  const std::uint32_t tail_start = (n_kv / ratio) * ratio;
  const std::uint32_t* words =
      mask == nullptr || n_kv <= dense_extent
          ? nullptr
          : mask + static_cast<std::size_t>(t) * mask_words;
  const float scale = rsqrtf(static_cast<float>(d));
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5u;
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    qs[g][i] = i < d ? q[(static_cast<std::size_t>(t) * heads + h0 + g) * d + i]
                     : 0.0f;
  }
  __syncthreads();
  float m[kGroup];
  float l[kGroup];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0f;
  }
  // Every wave accumulates its own 32 keys of each tile into a partial
  // context row (eight dims per lane); the partials are summed at the end.
  float acc[kGroup][8] = {};
  const std::size_t kv_stride = static_cast<std::size_t>(kv_heads) * d;
  const std::size_t i8_stride = KvI8RowBytes(kv_heads, d);
  const std::uint32_t i8_blocks = KvI8Blocks(d);
  const std::size_t i2_stride = KvI2RowBytes(kv_heads, d);
  const std::uint32_t i2_blocks = KvI2Blocks(d);
  const std::uint32_t i2_data = KvI2DataBytes(kv_heads, d);
  const std::uint32_t i2_head_bytes = d / 4u;
  const auto* k_bytes = reinterpret_cast<const std::uint8_t*>(k_cache);
  const auto* v_bytes = reinterpret_cast<const std::uint8_t*>(v_cache);
  const __half* k_head = k_cache + kvh * d;
  const __half* v_head = v_cache + kvh * d;

  // Rows are read eight contiguous halves per lane, one 16-byte load, so a
  // wave reads a whole 256-wide row at once. A wave issues the rows of
  // `kBatch` consecutive keys of its 32 before using any, so their loads
  // overlap instead of each waiting out its own latency. Empty lanes read
  // the last key's row and are never used; a batch with no key at all is
  // skipped (returns false).
  constexpr std::uint32_t kBatch = 8;
  using KvLoad = std::conditional_t<
      kKv == KvFormat::kInt2, std::uint16_t,
      std::conditional_t<kKv == KvFormat::kInt8, uint2, uint4>>;
  const auto load_batch = [&](const __half* head, const std::uint8_t* bytes,
                              const __half* side_rows, std::uint32_t base,
                              KvLoad* rows, __half* scales, __half* mins,
                              std::uint16_t* i2_headers, uint4* side_data,
                              std::uint8_t* side_used) {
    bool any = false;
#pragma unroll
    for (std::uint32_t b = 0; b < kBatch; ++b) {
      any = any || keys[base + b] < n_kv;
    }
    if (!any) {
      return false;
    }
#pragma unroll
    for (std::uint32_t b = 0; b < kBatch; ++b) {
      const std::uint32_t j = min(keys[base + b], n_kv - 1);
      const std::uint32_t row_index = ring_mask ? (j & ring_mask) : j;
      if constexpr (kKv == KvFormat::kInt2) {
        side_used[b] = 0;
        std::uint32_t slot = 0;
        if (KvSideLookup(side, keys[base + b], &slot)) {
          side_used[b] = 1;
          side_data[b] = *reinterpret_cast<const uint4*>(
              side_rows + static_cast<std::size_t>(slot) * kv_stride +
              kvh * d + lane * 8);
        } else {
          const auto* row =
              bytes + static_cast<std::size_t>(row_index) * i2_stride;
          rows[b] = *reinterpret_cast<const std::uint16_t*>(
              row + kvh * i2_head_bytes + lane * 2);
          const std::uint32_t off =
              i2_data + (kvh * i2_blocks + (lane * 8u) / KvInt2BlockSize) * 2u;
          i2_headers[b] = *reinterpret_cast<const std::uint16_t*>(row + off);
        }
      } else if constexpr (kKv == KvFormat::kInt8) {
        const auto* row =
            bytes + static_cast<std::size_t>(row_index) * i8_stride;
        rows[b] = *reinterpret_cast<const uint2*>(row + kvh * d + lane * 8);
        scales[b] = *reinterpret_cast<const __half*>(
            row + kv_stride + (kvh * i8_blocks + (lane >> 3)) * 2);
      } else {
        rows[b] = *reinterpret_cast<const uint4*>(
            head + (static_cast<std::size_t>(row_index) * kv_stride) +
            (lane * 8));
      }
    }
    return true;
  };
  const auto unpack8 = [](const uint4& packed, float* out8) {
    const auto* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h2[j]);
      out8[2 * j] = f.x;
      out8[2 * j + 1] = f.y;
    }
  };

  // One tile: lane i holds key position keys[i] (n_kv marks an empty lane).
  // Scores: wave w takes keys 32w..32w+31, a wave-wide dot product per key.
  // Values: the same split, eight dims per lane.
  // The block reductions of every head in one pass: each head keeps
  // BlockMax/BlockSum's order (lane tree, then waves in order).
  const auto group_max = [&](float* v) {
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v[g] = fmaxf(v[g], XorLane(v[g], offset));
      }
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g)
        shared[g][wave] = v[g];
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      float total = -INFINITY;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total = fmaxf(total, shared[g][w]);
      }
      v[g] = total;
    }
  };
  const auto group_sum = [&](float* v) {
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v[g] += XorLane(v[g], offset);
      }
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g)
        shared[g][wave] = v[g];
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      float total = 0.0f;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total += shared[g][w];
      }
      v[g] = total;
    }
  };

  // One tile: lane i holds key position keys[i] (n_kv marks an empty lane).
  // Scores: wave w takes keys 32w..32w+31, a wave-wide dot product per key.
  // Values: the same split, eight dims per lane.
  const auto tile_step = [&]() {
    float qv[kGroup][8];
    float qsq[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      float ss = 0.0f;
#pragma unroll
      for (std::uint32_t j = 0; j < 8; ++j) {
        qv[g][j] = qs[g][(lane * 8) + j];
        ss = fmaf(qv[g][j], qv[g][j], ss);
      }
      qsq[g] = ss;
    }
    float s_mine[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g)
      s_mine[g] = -INFINITY;
    for (std::uint32_t k0 = 0; k0 < 32; k0 += kBatch) {
      KvLoad rows[kBatch];
      __half scales[kBatch];
      __half mins[kBatch];
      std::uint16_t i2_headers[kBatch];
      uint4 side_data[kKv == KvFormat::kInt2 ? kBatch : 1];
      std::uint8_t side_used[kKv == KvFormat::kInt2 ? kBatch : 1];
      if (!load_batch(k_head, k_bytes, static_cast<const __half*>(side.k),
                      (wave * 32) + k0, rows, scales, mins, i2_headers,
                      side_data, side_used)) {
        continue;
      }
#pragma unroll
      for (std::uint32_t b = 0; b < kBatch; ++b) {
        const std::uint32_t j = keys[(wave * 32) + k0 + b];
        float kv[8];
        if constexpr (kKv == KvFormat::kInt2) {
          if (side_used[b])
            unpack8(side_data[b], kv);
          else
            KvI2Unpack8Key(rows[b], i2_headers[b], kv);
        } else if constexpr (kKv == KvFormat::kInt8)
          KvI8Unpack8(rows[b], scales[b], kv);
        else
          unpack8(rows[b], kv);
        // KvI8Unpack8 already applies the K head's stored scale.
        const float key_scale = scale;
        float key_sigma2 = 0.0f;
        if constexpr (kKv == KvFormat::kInt2) {
          if (!side_used[b]) {
            const float sig = KvI2HeaderSigma(i2_headers[b]);
            key_sigma2 = sig * sig;
          }
        }
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
          // The lane's eight products in the order fast-math has always
          // summed them, spelled out so the scores stay bitwise.
          float dot = qv[g][7] * kv[7];
          dot = fmaf(qv[g][3], kv[3], dot);
          dot = fmaf(qv[g][5], kv[5], dot);
          dot = fmaf(qv[g][1], kv[1], dot);
          dot = fmaf(qv[g][6], kv[6], dot);
          dot = fmaf(qv[g][2], kv[2], dot);
          dot = fmaf(qv[g][4], kv[4], dot);
          dot = fmaf(qv[g][0], kv[0], dot);
          if constexpr (kKv == KvFormat::kInt2) {
            if (key_sigma2 != 0.0f) {
              // Bias-matched decoding: subtract the expected logit variance
              // of the de-shrunk packed key residual. side_used keys are
              // exact F16 and carry no penalty.
              dot = fmaf(-0.5f * KvI2BmdGamma() * scale * key_sigma2,
                         qsq[g], dot);
            }
          }
          dot = WaveSum(dot);
          if (lane == k0 + b) {
            s_mine[g] = j < n_kv ? dot * key_scale : -INFINITY;
          }
        }
      }
    }
    float tile_max[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g)
      tile_max[g] = s_mine[g];
    group_max(tile_max);
    float rescale[kGroup];
    float tile_sum[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      const float m_new = fmaxf(m[g], tile_max[g]);
      rescale[g] = m[g] == -INFINITY ? 0.0f : __expf(m[g] - m_new);
      const float pj =
          s_mine[g] == -INFINITY ? 0.0f : __expf(s_mine[g] - m_new);
      p[g][i] = pj;
      tile_sum[g] = pj;
      m[g] = m_new;
    }
    group_sum(tile_sum);
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      l[g] = l[g] * rescale[g] + tile_sum[g];
#pragma unroll
      for (std::uint32_t x = 0; x < 8; ++x) {
        acc[g][x] *= rescale[g];
      }
    }
    __syncthreads();
    for (std::uint32_t k0 = 0; k0 < 32; k0 += kBatch) {
      KvLoad rows[kBatch];
      __half scales[kBatch];
      __half mins[kBatch];
      std::uint16_t i2_headers[kBatch];
      uint4 side_data[kKv == KvFormat::kInt2 ? kBatch : 1];
      std::uint8_t side_used[kKv == KvFormat::kInt2 ? kBatch : 1];
      if (!load_batch(v_head, v_bytes, static_cast<const __half*>(side.v),
                      (wave * 32) + k0, rows, scales, mins, i2_headers,
                      side_data, side_used)) {
        continue;
      }
#pragma unroll
      for (std::uint32_t b = 0; b < kBatch; ++b) {
        float vv[8];
        if constexpr (kKv == KvFormat::kInt2) {
          if (side_used[b])
            unpack8(side_data[b], vv);
          else
            KvI2Unpack8Key(rows[b], i2_headers[b], vv);
        } else if constexpr (kKv == KvFormat::kInt8)
          KvI8Unpack8(rows[b], scales[b], vv);
        else
          unpack8(rows[b], vv);
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
          const float w = p[g][(wave * 32) + k0 + b];
          if (w != 0.0f) {
#pragma unroll
            for (std::uint32_t x = 0; x < 8; ++x) {
              acc[g][x] = fmaf(w, vv[x], acc[g][x]);
            }
          }
        }
      }
    }
    __syncthreads();
  };

  if (words == nullptr) {
    const std::uint32_t first_key = window != 0 && n_kv > window
                                        ? n_kv - window
                                        : 0u;
    const std::uint32_t first_tile = first_key / kTile;
    const std::uint32_t n_tiles = (n_kv + kTile - 1) / kTile;
    const std::uint32_t first_split_tile =
        first_tile + ((split + splits - (first_tile % splits)) % splits);
    for (std::uint32_t tile_no = first_split_tile; tile_no < n_tiles;
         tile_no += splits) {
      const std::uint32_t j = tile_no * kTile + i;
      keys[i] = j < n_kv && j >= first_key ? j : n_kv;
      __syncthreads();
      tile_step();
    }
  } else {
    const std::uint32_t n_complete = tail_start / ratio;
    const std::uint32_t lane = i & 31u;
    const std::uint32_t wave = i >> 5u;
    // Tiles are cut from the running compacted list, not per window: the
    // budget's ~512 selected blocks make the same eight full tiles at any
    // depth, dealt round-robin over the splits. Cut per window, a deep
    // context scattered them into dozens of mostly empty tiles, and every
    // window holding fewer than one tile's blocks landed on split 0 alone,
    // so decode attention grew with the context instead of the budget.
    const std::uint32_t per_tile = kTile / ratio;
    std::uint32_t carry = 0;    // compacted blocks not yet cut into a tile
    std::uint32_t tile_no = 0;  // tiles cut so far (the same in every split)
    if (lists != nullptr) {
      // The whole row's list is ready (ratio 4: a tile is 64 blocks, exactly
      // the carry room, so the window loop below never attends a partial tile
      // in its window; it cuts full tiles and leaves one trailing partial
      // tile, which is the last tile here).
      const std::uint32_t n = counts[t];
      const std::uint32_t* row = lists + static_cast<std::size_t>(t) * capacity;
      const std::uint32_t entry = i / ratio;   // this thread's block in a tile
      const std::uint32_t offset = i % ratio;  // and its key within the block
      for (std::uint32_t t0 = 0; t0 < n; t0 += per_tile, ++tile_no) {
        if (tile_no % splits != split) {
          continue;
        }
        const std::uint32_t len = min(per_tile, n - t0);
        keys[i] = entry < len ? (row[t0 + entry] * ratio) + offset : n_kv;
        __syncthreads();
        tile_step();
      }
    }
    for (std::uint32_t w0 = 0; lists == nullptr && w0 < n_complete;
         w0 += kWindow) {
      // Thread i owns blocks w0 + 4i .. +3 of the window: flag the selected
      // ones and compact their indices with a block-wide exclusive scan,
      // appending after the carried-over blocks.
      // The four blocks share one mask word: read it once.
      std::uint32_t flags = 0;
      std::uint32_t count = 0;
      const std::uint32_t b0 = w0 + (i * 4);
      // Blocks past the mask row are unselected (see CompactSelectionKernel).
      const std::uint32_t word =
          b0 < n_complete && b0 / 32 < mask_words ? words[b0 / 32] : 0u;
      for (std::uint32_t k = 0; k < 4; ++k) {
        const std::uint32_t b = b0 + k;
        const bool set = b < n_complete && ((word >> (b % 32)) & 1u);
        flags |= (set ? 1u : 0u) << k;
        count += set ? 1u : 0u;
      }
      std::uint32_t incl = count;
      for (std::uint32_t off = 1; off < 32; off <<= 1) {
        const std::uint32_t v = __shfl_up(incl, off);
        incl += lane >= off ? v : 0u;
      }
      if (lane == 31) {
        wave_total[wave] = incl;
      }
      __syncthreads();
      std::uint32_t base = 0;
      for (std::uint32_t w = 0; w < wave; ++w) {
        base += wave_total[w];
      }
      std::uint32_t total = 0;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total += wave_total[w];
      }
      std::uint32_t slot = carry + base + incl - count;
      for (std::uint32_t k = 0; k < 4; ++k) {
        if ((flags >> k) & 1u) {
          list[slot++] = w0 + (i * 4) + k;
        }
      }
      __syncthreads();
      const std::uint32_t n = carry + total;
      std::uint32_t t0 = 0;
      for (; t0 < n; t0 += per_tile, ++tile_no) {
        const std::uint32_t len = min(per_tile, n - t0);
        if (len < per_tile && len <= kCarry) {
          break;  // carried into the next window
        }
        if (tile_no % splits != split) {
          continue;
        }
        const std::uint32_t entry = i / ratio;
        keys[i] = entry < len ? (list[t0 + entry] * ratio) + (i % ratio) : n_kv;
        __syncthreads();
        tile_step();
      }
      // Move the partial tile's blocks to the front for the next window.
      carry = t0 < n ? n - t0 : 0;
      if (t0 > 0) {
        const std::uint32_t moved = i < carry ? list[t0 + i] : 0u;
        __syncthreads();
        if (i < carry) {
          list[i] = moved;
        }
      }
      __syncthreads();
    }
    if (carry > 0 && tile_no % splits == split) {
      const std::uint32_t entry = i / ratio;
      keys[i] = entry < carry ? (list[entry] * ratio) + (i % ratio) : n_kv;
      __syncthreads();
      tile_step();
    }
    // The incomplete tail block is always visible.
    if (tail_start < n_kv && split == 0) {
      keys[i] = tail_start + i < n_kv ? tail_start + i : n_kv;
      __syncthreads();
      tile_step();
    }
  }
  // Sum the eight wave partials: wave w's lane holds dims 8*lane..+7.
  __shared__ float red[8][256];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    const std::uint32_t h = h0 + g;
#pragma unroll
    for (std::uint32_t x = 0; x < 8; ++x) {
      red[wave][(lane * 8) + x] = acc[g][x];
    }
    __syncthreads();
    float total = 0.0f;
    for (std::uint32_t w = 0; w < 8; ++w) {
      total += red[w][i];
    }
    if constexpr (kKv == KvFormat::kInt2) {
      if (direct || splits == 1) {
        __syncthreads();
        if (i < d)
          red[0][i] = total;
        __syncthreads();
        if (wave < d / 128u)
          Hadamard128Shared(&red[0][wave * 128u], lane);
        __syncthreads();
        total = i < d ? red[0][i] : total;
      }
    }
    if (direct) {
      // Preserve the single live partial's rounding and log-sum-exp
      // scaling before applying the gate. All other partials add zero.
      const auto at = (static_cast<std::size_t>(t) * heads + h) * d + i;
      const float scale =
          m[g] == -INFINITY ? 0.0f : __expf(m[g] - fmaxf(-INFINITY, m[g]));
      const float sum = __builtin_fmaf(Materialize(total), scale, 0.0f);
      const float weight = __builtin_fmaf(Materialize(l[g]), scale, 0.0f);
      const float v = Materialize(sum / weight) * SigmoidF(gate[at]);
      out[at] = v;
      QuantizeQ8_1Lane(v, gated_q8, at);
    } else if (splits == 1) {
      if (i < d) {
        out[(static_cast<std::size_t>(t) * heads + h) * d + i] = total / l[g];
      }
    } else {
      float* part =
          partials +
          ((static_cast<std::size_t>(t) * heads + h) * splits + split) *
              (d + 2);
      if (i < d) {
        part[2 + i] = total;
      }
      if (i == 0) {
        part[0] = m[g];
        part[1] = l[g];
      }
    }
    __syncthreads();  // red is rewritten by the next head
  }
}

// Masked prefill attention on the WMMA matrix cores, ported from the Qwen
// 27B route (src/families/qwen/kernels/attention_wmma.hip) to this
// model's 24 x 256 query heads over two KV heads. Wave32 fragment layout: A
// holds row L%16 and 16 contiguous k, B holds column L%16 and 16 contiguous
// k, and C element i is row 2i + L/16, column L%16. Every block owns 32
// queries x 2 heads = 64 rows against one 16-key tile at a time; eight waves
// split as four S tiles x two halves of the head dimension, and the next
// tile's K/V is prefetched into registers behind the current tile's S,
// softmax and PV phases. V reaches LDS transposed with one key per lane so
// the writes stay conflict-free. The optional block mask follows the model's
// sparse selection: keys at or past the query's incomplete tail block are
// always visible, earlier blocks only when their bit is set.
constexpr std::uint32_t kWmmaHeadDim = 256;

constexpr std::uint32_t kWmmaKvHeads = 2;

constexpr std::uint32_t kWmmaHeads = 2;  // query heads per block, divides GQA

// Sixteen queries keep the causal-tail accumulator in registers.
constexpr std::uint32_t kWmmaQueryRows = 16;

constexpr std::uint32_t kWmmaKeys = 16;

constexpr std::uint32_t kWmmaRatio = 4;

constexpr std::uint32_t kWmmaKSteps = kWmmaHeadDim / 16;

// Row padding keeps a 16-byte-per-lane fragment read off a single bank group.
constexpr std::uint32_t kWmmaKStride = kWmmaHeadDim + 8;

// The sparse window builds its union mask in passes of 256 threads x eight
// words (one bit per 4-token block, 262,144 visible tokens per pass), so the
// live extent is not bounded by the pass. Key positions stay in 32 bits up to
// 2^28 blocks.
constexpr std::uint32_t kWmmaPassWords = 256 * 8;

constexpr std::uint32_t kWmmaBlockBits = 28;

/// Two row layouts share the kernel. The dense window packs 16 queries x 2
/// heads (a row block is 16 queries of one head, grid.y over head pairs).
/// The sparse window packs four queries x twelve heads into three row
/// blocks without padding, with adjacent blocks covering both KV heads: the key
/// tiles are gathered from the union of the block's query selections and
/// four selections overlap far less than 32 (measured at 16k depth: 846
/// versus 2,478 selected blocks against 512 per query).
template<std::uint32_t kQueryRows, std::uint32_t kKeys, bool kPackHeads,
         std::uint32_t kQueryHeads, std::uint32_t kKvHeads = kWmmaKvHeads,
         bool kPackedDense = false, KvFormat kKv = KvFormat::kF16>
__launch_bounds__(256, 2) __global__ void WmmaCausalAttentionKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const std::uint32_t* __restrict__ mask, std::uint32_t mask_words,
    float* __restrict__ out, std::uint32_t start_pos, std::uint32_t n_tokens,
    std::uint32_t first_query_group, KvSideCache side, std::uint32_t window,
    std::uint32_t ring_mask) {
  // The launcher accepts only four-token selection blocks. Keep that
  // geometry constant throughout the key sweep.
  constexpr std::uint32_t ratio = kWmmaRatio;
  // Query heads per KV head (of the whole model).
  constexpr std::uint32_t kWmmaGqa = kQueryHeads / kWmmaKvHeads;
  constexpr std::uint32_t kHeadDim = kWmmaHeadDim;
  // A TP rank holds whole query groups of fewer KV heads; each head's work is
  // unchanged, only the row widths follow the heads present.
  constexpr std::uint32_t kAttnWidth = kKvHeads * kWmmaGqa * kWmmaHeadDim;
  constexpr std::uint32_t kKvWidth = kKvHeads * kWmmaHeadDim;
  constexpr std::uint32_t kRowBlocks = kPackHeads
                                           ? (kQueryRows * kWmmaGqa + 15) / 16
                                           : (kQueryRows / 16) * kWmmaHeads;
  static_assert(!kPackHeads || (kQueryRows * kWmmaGqa) % 16 == 0,
                "packed queries x heads fill whole 16-row tiles");
  constexpr std::uint32_t kKeyBlocks = kKeys / 16;
  constexpr std::uint32_t kSTiles = kRowBlocks * kKeyBlocks;
  constexpr std::uint32_t kKStepsPerWave = kWmmaKSteps / 2;
  constexpr std::uint32_t kRows = kRowBlocks * 16;
  constexpr std::uint32_t kOTilesPerWave = (kRowBlocks * kWmmaKSteps) / 8;
  constexpr std::uint32_t kSoftmaxLanes = 4;
  // V^T rows of 16 keys fill eight LDS banks; eight halves of padding after
  // every fourth row put any eight neighbouring rows on 32 different banks.
  constexpr auto vt_row = [](std::uint32_t dim) {
    return (dim * kKeys) + ((dim / 4) * 8);
  };
  static_assert(2 * kSTiles <= 8, "two waves per S tile");
  static_assert(kOTilesPerWave == 2 * kRowBlocks, "O tiles per wave");
  static_assert(kKeyBlocks == 1, "one key fragment per tile");
  static_assert(kKeys % 16 == 0 && (kPackHeads || kQueryRows % 16 == 0),
                "16-row WMMA tiles");
  static_assert(kKStepsPerWave * 2 == kWmmaKSteps, "k split");
  static_assert(kWmmaKStride % 8 == 0,
                "fragment rows must start on a 16-byte boundary");
  static_assert(kSoftmaxLanes * (kKeys / kSoftmaxLanes) == kKeys, "softmax");

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;

  // Keep the two KV heads of nearby queries together in the launch order.
  // This improves cache reuse without changing any query's key sweep.
  const std::uint32_t linear = blockIdx.y * gridDim.x + blockIdx.x;
  const std::uint32_t query_group =
      first_query_group + (kPackHeads ? linear / kKvHeads : blockIdx.x);
  const std::uint32_t query_start = query_group * kQueryRows;
  const std::uint32_t kv_head =
      kPackHeads ? linear % kKvHeads : blockIdx.y / (kWmmaGqa / kWmmaHeads);
  const std::uint32_t first_query_head =
      kPackHeads ? kv_head * kWmmaGqa
                 : (kv_head * kWmmaGqa) +
                       ((blockIdx.y % (kWmmaGqa / kWmmaHeads)) * kWmmaHeads);
  constexpr float attention_scale = 1.0F / 16.0F;

  // Row (row block rb, row r) -> (local query, query head, live).
  const auto row_query = [&](std::uint32_t rb, std::uint32_t r) {
    return kPackHeads ? query_start + (rb * 16 + r) / kWmmaGqa
                      : query_start + ((rb / kWmmaHeads) * 16) + r;
  };
  const auto row_head = [&](std::uint32_t rb, std::uint32_t r) {
    return kPackHeads ? first_query_head + (rb * 16 + r) % kWmmaGqa
                      : first_query_head + (rb % kWmmaHeads);
  };
  const auto row_live = [&](std::uint32_t rb, std::uint32_t r) {
    return row_query(rb, r) < n_tokens &&
           (!kPackHeads || rb * 16 + r < kQueryRows * kWmmaGqa);
  };

  // K and V^T have their own buffers so the next tile's S overlaps this
  // tile's PV (see the key sweep below).
  __shared__ __half k_lds[kKeys * kWmmaKStride];
  __shared__ __attribute__((aligned(16))) __half v_lds[vt_row(kHeadDim)];
  // Pad score rows for the four-lane softmax reads and probability rows
  // for the WMMA fragments. Both transposes otherwise repeat LDS banks.
  // Dense score rows are padded to 20 floats: the WMMA scatter stays nearly
  // conflict-free and each softmax lane reads its four scores as a float4.
  // The sparse window keeps 17-float rows and scalar reads (faster there).
  constexpr bool kVectorSoftmax = !kPackHeads;
  constexpr std::uint32_t kScoreStride = kVectorSoftmax ? 20 : 17;
  static_assert(kKeys / kSoftmaxLanes == 4, "one float4 of scores per lane");
  __shared__
      __attribute__((aligned(16))) float s_lds[2][kSTiles][16][kScoreStride];
  __shared__ __attribute__((aligned(16))) __half p_lds[kRows][kKeys + 8];
  __shared__ float row_sum[kRows];
  // Rescale factors grouped as [row block][row parity][row / 2]: a lane of
  // the PV phase needs the eight rows of its parity, read as two float4.
  __shared__ __attribute__((aligned(16))) float row_scale[kRows];
  // The last sweep step in which a row of each row block got a new maximum.
  // Maxima settle early, and the factors of every other tile are exactly 1.
  __shared__ std::uint32_t rescaled_at[kRowBlocks];
  // BMD state for int2: per query row, squared 128-wide query block norms;
  // per key of the active tile, the packed key's stored sigma^2 (0 for
  // exact side-cache or uncompressed rows).
  __shared__ float i2_qnorm[kKv == KvFormat::kInt2 ? kRows : 1]
                           [kKv == KvFormat::kInt2 ? 2 : 1];
  __shared__ float i2_ksigma2[kKv == KvFormat::kInt2 ? kKeys : 1]
                             [kKv == KvFormat::kInt2 ? 2 : 1];

  const std::uint32_t s_tile = wave % kSTiles;
  const std::uint32_t s_kh = wave / kSTiles;
  const std::uint32_t s_rb = s_tile % kRowBlocks;
  const std::uint32_t s_kb = s_tile / kRowBlocks;

  v16h q_frag[kKStepsPerWave];
  if (wave < 2 * kSTiles) {
    const std::uint32_t local_query = row_query(s_rb, sub);
    const bool live = row_live(s_rb, sub);
    const float* q_row =
        q + (static_cast<std::size_t>(live ? local_query : 0) * kAttnWidth) +
        (static_cast<std::size_t>(live ? row_head(s_rb, sub) : 0) * kHeadDim);
#pragma unroll
    for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
      const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
      const auto* qp = reinterpret_cast<const float4*>(q_row + d0);
#pragma unroll
      for (std::uint32_t v = 0; v < 4; ++v) {
        const float4 f = live ? qp[v] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        q_frag[ks][(v * 4) + 0] = static_cast<_Float16>(f.x * attention_scale);
        q_frag[ks][(v * 4) + 1] = static_cast<_Float16>(f.y * attention_scale);
        q_frag[ks][(v * 4) + 2] = static_cast<_Float16>(f.z * attention_scale);
        q_frag[ks][(v * 4) + 3] = static_cast<_Float16>(f.w * attention_scale);
      }
    }
  }

  // This wave owns dim tiles `wave` and `wave + 8` for every row block.
  v8f o_acc[kRowBlocks][2] = {};
  // The same four threads own each softmax row throughout the key sweep.
  // Keep its running statistics in registers; only the final denominator
  // and each tile's rescale factor need to cross waves.
  float running_max = -INFINITY;
  float running_sum = 0.0F;
  if constexpr (kKv == KvFormat::kInt2) {
    for (std::uint32_t r = wave; r < kRows; r += 8) {
      const std::uint32_t rb = r / 16;
      const std::uint32_t row = r % 16;
      const bool live = row_live(rb, row);
      const std::uint32_t local_query = row_query(rb, row);
      const std::uint32_t head = row_head(rb, row);
      const float* q_row =
          q + (static_cast<std::size_t>(live ? local_query : 0) * kAttnWidth) +
          (static_cast<std::size_t>(live ? head : 0) * kHeadDim);
      float s0 = 0.0F, s1 = 0.0F;
      for (std::uint32_t d = lane; d < kHeadDim; d += 32) {
        const float v = live ? q_row[d] : 0.0F;
        if (d < 128u)
          s0 = fmaf(v, v, s0);
        else
          s1 = fmaf(v, v, s1);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        s0 += XorLane(s0, off);
        s1 += XorLane(s1, off);
      }
      if (lane == 0) {
        i2_qnorm[r][0] = s0;
        i2_qnorm[r][1] = s1;
      }
    }
  }

  const std::uint32_t context_end = start_pos + n_tokens;
  // A packed dense eight-query group covers the same legacy 16-query tile
  // extent (aligned on 16) so every row's tile sequence, including the
  // all-invisible tiles after its own position, stays byte-identical.
  const std::uint32_t visible_rows =
      kPackedDense ? (kWmmaQueryRows - (query_start % kWmmaQueryRows))
                   : kQueryRows;
  const std::uint32_t max_visible =
      min(context_end, start_pos + query_start + visible_rows);

  // Key tiles are gathered from `kBlocksPerTile` selection blocks (ratio
  // keys each). In the sparse window the blocks come from the union of this
  // block's query masks (every row still applies its own mask below), then
  // every block from the earliest row's tail on; the dense window walks the
  // blocks in order. The sweep therefore costs the union of the selected
  // windows, not the context.
  constexpr std::uint32_t kBlocksPerTile = kKeys / 4;
  static_assert(kBlocksPerTile == 4, "a tile is four selection blocks");
  const std::uint32_t n_blocks = (max_visible + ratio - 1) / ratio;
  const std::uint32_t tail_block =
      ((start_pos + query_start + 1) / ratio);  // first always-visible block
  // Optional sliding window (MTP fast mode): every row sees its own last
  // `window` tokens; the dense sweep starts at the first tile that can hold
  // any of them.
  const std::uint32_t first_window_query = start_pos + query_start;
  const std::uint32_t window_min_key =
      window != 0 && first_window_query + 1 > window
          ? first_window_query + 1 - window
          : 0u;
  constexpr bool sparse = kPackHeads && !kPackedDense;
  // A compact entry also carries which of the packed queries selected the
  // block, so the softmax reads its mask bits from the tile, not global.
  constexpr unsigned kMaskRows = kPackHeads ? kQueryRows : 1;
  // Every row's full selection and the always-visible tail, at most two blocks
  // for four queries (rounded up to whole tiles): a model's union always fits.
  // Wider selections of operator callers keep the union's words in the same
  // LDS while those fit.
  static_assert(kWmmaRatio == Config::kCompressRatio);
  // An entry keeps the low bits of its block; a page's first entry index gives
  // the rest, so four selections fit half the LDS and leave room for a fourth
  // block per WGP. Eight-query sparse groups carry eight membership bits, so
  // they keep the 32-bit entry layout (24 block bits) instead.
  constexpr unsigned kPageBits = 12;
  constexpr unsigned kListPages = 64;  // 1M tokens; wider extents use words
  constexpr bool kEntry16 = kPageBits + kMaskRows <= 16;
  constexpr unsigned kMemberShift =
      kWmmaBlockBits < 32 - kMaskRows ? kWmmaBlockBits : 32 - kMaskRows;
  static_assert(kEntry16 || kMaskRows <= 32 - kMemberShift,
                "membership bits fit");
  constexpr unsigned kListCapacity =
      kEntry16 ? kMaskRows * Config::kSelectedBlocks + 4 : 4 * 512 + 4;
  // Packed dense passes never build a union list; one word keeps their LDS
  // footprint as it was before the page list.
  constexpr unsigned kWordCapacity =
      kPackedDense ? 1u : (kEntry16 ? kListCapacity / 2u : kListCapacity);
  union UnionList {
    std::uint16_t entries[kPackedDense ? 2u
                                       : (kEntry16 ? kListCapacity : 2u)];
    unsigned words[kWordCapacity];
  };
  __shared__ UnionList union_list;
  auto& union_entries = union_list.entries;
  auto& union_words = union_list.words;
  __shared__ std::uint16_t
      page_first[kPackedDense || !kEntry16 ? 1u : kListPages];
  __shared__ unsigned wave_counts[8];
  bool compact = false;
  unsigned selected = 0;
  const unsigned word_count = (n_blocks + 31) / 32;
  // A non-compact union keeps its words in LDS while they fit; past that the
  // walk recomputes each word from the rows' masks.
  const bool words_in_lds =
      kEntry16 ? word_count <= kWordCapacity : word_count <= kListCapacity;
  const unsigned page_count = (word_count + 127) / 128;
  const unsigned live_rows = min(kQueryRows, n_tokens - query_start);
  // Union word `w` once the always-visible tail and the live extent apply.
  const auto clip_word = [&](unsigned w, unsigned bits) {
    if (w * 32 >= tail_block)
      bits = ~0u;
    else if ((w + 1) * 32 > tail_block)
      bits |= ~0u << (tail_block % 32);
    if ((w + 1) * 32 > n_blocks)
      bits &= (1u << (n_blocks % 32)) - 1u;
    return bits;
  };
  if (sparse) {
    // Consecutive word ranges per thread make the prefix scan preserve
    // increasing block order, including ties and the always-visible tail.
    // A pass covers 256 x 8 words; wider extents take several in block order.
    unsigned local_words[8];
    unsigned row_words[8][kMaskRows];
    unsigned pass_first = 0;
    unsigned pass_words = 0;
    unsigned words_per_thread = 0;
    const auto load_pass = [&](unsigned first_word) {
      pass_first = first_word;
      pass_words = min(word_count - first_word, kWmmaPassWords);
      words_per_thread = (pass_words + 255) / 256;
      unsigned count = 0;
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) {
        const unsigned offset = tid * words_per_thread + j;
        const unsigned w = first_word + offset;
        unsigned bits = 0;
#pragma unroll
        for (unsigned r = 0; r < kMaskRows; ++r)
          row_words[j][r] = 0;
        if (j < words_per_thread && offset < pass_words) {
#pragma unroll
          for (unsigned r = 0; r < kMaskRows; ++r) {
            if (r < live_rows) {
              row_words[j][r] = mask[size_t(query_start + r) * mask_words + w];
              bits |= row_words[j][r];
            }
          }
          bits = clip_word(w, bits);
        }
        local_words[j] = bits;
        count += __popc(bits);
      }
      return count;
    };
    // Block-wide exclusive prefix of `count` in thread order, and the total.
    const auto scan_counts = [&](unsigned count, unsigned* prefix) {
      unsigned scan = count;
#pragma unroll
      for (unsigned offset = 1; offset < 32; offset *= 2) {
        unsigned before = __shfl_up(scan, offset, 32);
        if (lane >= offset)
          scan += before;
      }
      if (lane == 31)
        wave_counts[wave] = scan;
      __syncthreads();
      unsigned before = scan - count;
      unsigned total = 0;
#pragma unroll
      for (unsigned w = 0; w < 8; ++w) {
        if (w < wave)
          before += wave_counts[w];
        total += wave_counts[w];
      }
      *prefix = before;
      return total;
    };
    // This thread's list entries of the loaded pass from `index` on; a
    // bounded emission drops the entries past the list capacity.
    const auto emit_entries = [&](unsigned index, bool bounded) {
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) {
        const unsigned word = pass_first + tid * words_per_thread + j;
        unsigned bits = local_words[j];
        if constexpr (kEntry16) {
          if (word % 128 == 0 && word < word_count && j < words_per_thread)
            page_first[word / 128] =
                static_cast<std::uint16_t>(min(index, kListCapacity));
        }
        while (bits) {
          unsigned bit = __builtin_ctz(bits);
          unsigned members = 0;
#pragma unroll
          for (unsigned r = 0; r < kMaskRows; ++r)
            members |= ((row_words[j][r] >> bit) & 1u) << r;
          if (!bounded || index < kListCapacity) {
            if constexpr (kEntry16) {
              union_entries[index] = static_cast<std::uint16_t>(
                  ((word % 128) * 32 + bit) | (members << kPageBits));
            } else {
              union_words[index] = (word * 32 + bit) | (members << kMemberShift);
            }
          }
          ++index;
          bits &= bits - 1;
        }
      }
    };
    const auto store_words = [&] {
#ifdef GUFO_CHECK_KERNEL_BOUNDS
      // An overrun lands in arrays that are filled later: no result shows it.
      if (pass_first + pass_words > kWordCapacity)
        __builtin_trap();
#endif
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) {
        const unsigned offset = tid * words_per_thread + j;
        if (j < words_per_thread && offset < pass_words)
          union_words[pass_first + offset] = local_words[j];
      }
    };
    if (word_count <= kWmmaPassWords) {
      unsigned prefix = 0;
      selected = scan_counts(load_pass(0), &prefix);
      compact = selected <= kListCapacity;  // one pass is under 64 pages
      if (compact)
        emit_entries(prefix, false);
      else if (words_in_lds)
        store_words();
    } else {
      // Count and emit in one read of the masks. Entries keep block order
      // across passes, so the first kListCapacity are exact; the words of
      // such an extent never fit LDS.
      static_assert(!kEntry16 || kWordCapacity <= kWmmaPassWords);
      for (unsigned first = 0; first < word_count; first += kWmmaPassWords) {
        if (first != 0)
          __syncthreads();  // every wave has read wave_counts
        unsigned prefix = 0;
        const unsigned total = scan_counts(load_pass(first), &prefix);
        if constexpr (kEntry16) {
          if (page_count <= kListPages)
            emit_entries(selected + prefix, true);
        } else {
          emit_entries(selected + prefix, true);
        }
        selected += total;
      }
      if constexpr (kEntry16) {
        compact = selected <= kListCapacity && page_count <= kListPages;
      } else {
        compact = selected <= kListCapacity;
        if (!compact && words_in_lds) {
          __syncthreads();  // the dropped list is overwritten
          for (unsigned first = 0; first < word_count;
               first += kWmmaPassWords) {
            load_pass(first);
            store_words();
          }
        }
      }
    }
    __syncthreads();
  }
  // Word `w` of the non-compact union.
  const auto union_word = [&](std::uint32_t w) -> std::uint32_t {
    if (words_in_lds)
      return union_words[w];
    unsigned bits = 0;
#pragma unroll
    for (unsigned r = 0; r < kMaskRows; ++r) {
      if (r < live_rows)
        bits |= mask[size_t(query_start + r) * mask_words + w];
    }
    return clip_word(w, bits);
  };
  // First visible block at or after `b` (n_blocks when none). Uniform across
  // the block: every thread walks the same words.
  const auto next_block = [&](std::uint32_t b) -> std::uint32_t {
    if (!sparse) {
      return b;
    }
    while (b < tail_block && b < n_blocks) {
      const std::uint32_t bits = union_word(b / 32) >> (b % 32);
      // Never jump past the tail: from tail_block on every block is visible.
      if (bits != 0) {
        return min(b + static_cast<std::uint32_t>(__builtin_ctz(bits)),
                   tail_block);
      }
      b = min(((b / 32) + 1) * 32u, tail_block);
    }
    return b;
  };
  struct Tile {
    std::uint32_t block[kBlocksPerTile];
    std::uint32_t count;
    std::uint32_t members;  // kMaskRows bits per block, compact lists only
  };
  // Gathers the next tile starting the search at block `b`; returns the
  // block to continue from.
  const auto page_start = [&](unsigned p) -> unsigned {
    if (p >= page_count)
      return selected;
    return __builtin_amdgcn_readfirstlane(static_cast<unsigned>(page_first[p]));
  };
  unsigned page = 0;
  unsigned page_end = 0;
  if constexpr (kEntry16) {
    if (compact)
      page_end = page_start(1);  // first entry past `page`
  }
  const auto gather_tile = [&](std::uint32_t b, Tile& tile) {
    if constexpr (!sparse) {
      // The dense window's tiles are four consecutive blocks.
      tile.count = min(kBlocksPerTile, n_blocks - min(b, n_blocks));
      tile.members = 0;
#pragma unroll
      for (std::uint32_t i = 0; i < kBlocksPerTile; ++i)
        tile.block[i] = b + i < n_blocks ? b + i : n_blocks;
      return b + tile.count;
    }
    if (compact) {
      tile.count = min(kBlocksPerTile, selected - min(b, selected));
      tile.members = 0;
#pragma unroll
      for (unsigned i = 0; i < kBlocksPerTile; ++i) {
        if constexpr (kEntry16) {
          tile.block[i] = n_blocks;
          if (b + i < selected) {
            while (b + i >= page_end)
              page_end = page_start(++page + 1);
            const unsigned entry = __builtin_amdgcn_readfirstlane(
                static_cast<unsigned>(union_entries[b + i]));
            tile.block[i] =
                (page << kPageBits) | (entry & ((1u << kPageBits) - 1u));
            tile.members |= (entry >> kPageBits) << (i * kMaskRows);
          }
        } else {
          const unsigned entry = b + i < selected ? union_words[b + i] : 0u;
          tile.block[i] = b + i < selected
                              ? entry & ((1u << kMemberShift) - 1u)
                              : n_blocks;
          tile.members |= (entry >> kMemberShift) << (i * kMaskRows);
        }
      }
      return b + tile.count;
    }
    tile.count = 0;
    tile.members = 0;
#pragma unroll
    for (std::uint32_t i = 0; i < kBlocksPerTile; ++i) {
      b = next_block(b);
      const bool have = b < n_blocks;
      tile.block[i] = have ? b : n_blocks;
      tile.count += have ? 1u : 0u;
      b = have ? b + 1 : b;
    }
    return b;
  };
  // Key position of tile row `r` (0..15), or context_end past the tile.
  const auto tile_key = [&](const Tile& tile, std::uint32_t r) {
    if constexpr (!sparse) {
      const std::uint32_t blk = tile.block[0] + (r / ratio);
      const std::uint32_t key =
          blk < n_blocks ? (blk * ratio) + (r % ratio) : context_end;
      return window != 0 && key < window_min_key ? context_end : key;
    }
    const std::uint32_t i = r / ratio;
    std::uint32_t blk = n_blocks;
#pragma unroll
    for (std::uint32_t j = 0; j < kBlocksPerTile; ++j) {
      if (i == j) {
        blk = tile.block[j];
      }
    }
    return blk < n_blocks ? (blk * ratio) + (r % ratio) : context_end;
  };

  // One key per lane for V, a 16-dim slice per thread: a strided global read
  // in exchange for conflict-free transpose writes.
  constexpr std::uint32_t kVRegs = (kKeys * kHeadDim) / (256 * 8);
  constexpr std::uint32_t kKRegs = (kKeys * (kHeadDim / 8)) / 256;
  static_assert(kKRegs * 256 == kKeys * (kHeadDim / 8), "K stages evenly");
  const std::uint32_t v_key = lane % kKeys;
  const std::uint32_t v_slice = (tid / kKeys) * (kVRegs * 8);
  const auto* v_base =
      v_cache + (static_cast<std::size_t>(kv_head) * kHeadDim) + v_slice;
  const auto* k_base = k_cache + (static_cast<std::size_t>(kv_head) * kHeadDim);
  const std::size_t i8_row = KvI8RowBytes(kKvHeads, kHeadDim);
  constexpr std::uint32_t i8_blocks = KvI8Blocks(kHeadDim);
  const std::size_t i2_row = KvI2RowBytes(kKvHeads, kHeadDim);
  constexpr std::uint32_t i2_blocks = KvI2Blocks(kHeadDim);
  constexpr std::uint32_t i2_data = KvI2DataBytes(kKvHeads, kHeadDim);
  constexpr std::uint32_t i2_head_bytes = kHeadDim / 4u;
  const auto* v_bytes = reinterpret_cast<const std::uint8_t*>(v_cache);
  const auto* k_bytes = reinterpret_cast<const std::uint8_t*>(k_cache);

  const auto load_v = [&](const Tile& tile, uint4* dst) {
    const std::uint32_t key_position = tile_key(tile, v_key);
    const bool live = key_position < context_end;
    if constexpr (kKv == KvFormat::kInt2) {
      if (!live) {
#pragma unroll
        for (std::uint32_t j = 0; j < kVRegs; ++j)
          dst[j] = make_uint4(0u, 0u, 0u, 0u);
        return;
      }
      std::uint32_t side_slot = 0;
      if (KvSideLookup(side, key_position, &side_slot)) {
        const __half* src =
            reinterpret_cast<const __half*>(side.v) +
            (static_cast<std::size_t>(side_slot) * kKvWidth) +
            (static_cast<std::size_t>(kv_head) * kHeadDim) + v_slice;
#pragma unroll
        for (std::uint32_t j = 0; j < kVRegs; ++j)
          dst[j] = *reinterpret_cast<const uint4*>(src + j * 8);
        return;
      }
      const std::uint32_t key_row =
          ring_mask ? (key_position & ring_mask) : key_position;
      const auto* row =
          v_bytes + static_cast<std::size_t>(key_row) * i2_row;
      const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(
          row + static_cast<std::size_t>(kv_head) * i2_head_bytes +
          v_slice / 4u);
      const std::uint32_t off =
          i2_data +
          (kv_head * i2_blocks + v_slice / KvInt2BlockSize) * 2u;
      const std::uint16_t header =
          *reinterpret_cast<const std::uint16_t*>(row + off);
      dst[0] = KvI2ToHalf8Key(static_cast<std::uint16_t>(packed & 0xFFFFu),
                              header);
      dst[1] = KvI2ToHalf8Key(static_cast<std::uint16_t>(packed >> 16),
                              header);
      return;
    }
    if constexpr (kKv == KvFormat::kInt8) {
      if (!live) {
#pragma unroll
        for (std::uint32_t j = 0; j < kVRegs; ++j)
          dst[j] = make_uint4(0u, 0u, 0u, 0u);
        return;
      }
      const std::uint32_t key_row =
          ring_mask ? (key_position & ring_mask) : key_position;
      const auto* row =
          v_bytes + static_cast<std::size_t>(key_row) * i8_row;
      const uint4 packed = *reinterpret_cast<const uint4*>(
          row + static_cast<std::size_t>(kv_head) * kHeadDim + v_slice);
      const __half scale = *reinterpret_cast<const __half*>(
          row + kKvWidth +
          (kv_head * i8_blocks + v_slice / KvInt8BlockSize) * 2);
      dst[0] = KvI8ToHalf8(make_uint2(packed.x, packed.y), scale);
      dst[1] = KvI8ToHalf8(make_uint2(packed.z, packed.w), scale);
      return;
    }
    const std::uint32_t key_row =
        ring_mask ? (key_position & ring_mask) : key_position;
    const auto* src =
        v_base + (static_cast<std::size_t>(live ? key_row : 0) * kKvWidth);
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      dst[j] = live ? *reinterpret_cast<const uint4*>(src + (j * 8))
                    : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  // Coalesced: a wave reads one key row's 512 contiguous bytes.
  const auto load_k = [&](const Tile& tile, uint4* dst) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_position = tile_key(tile, idx / (kHeadDim / 8));
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      const bool live = key_position < context_end;
      if constexpr (kKv == KvFormat::kInt2) {
        if (!live) {
          dst[n] = make_uint4(0u, 0u, 0u, 0u);
          continue;
        }
        std::uint32_t side_slot = 0;
        if (KvSideLookup(side, key_position, &side_slot)) {
          dst[n] = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const __half*>(side.k) +
              (static_cast<std::size_t>(side_slot) * kKvWidth) +
              (static_cast<std::size_t>(kv_head) * kHeadDim) + d8);
          continue;
        }
        const std::uint32_t key_row =
            ring_mask ? (key_position & ring_mask) : key_position;
        const auto* row =
            k_bytes + static_cast<std::size_t>(key_row) * i2_row;
        const std::uint16_t packed = *reinterpret_cast<const std::uint16_t*>(
            row + static_cast<std::size_t>(kv_head) * i2_head_bytes + d8 / 4u);
        const std::uint32_t off =
            i2_data + (kv_head * i2_blocks + d8 / KvInt2BlockSize) * 2u;
        dst[n] = KvI2ToHalf8Key(
            packed, *reinterpret_cast<const std::uint16_t*>(row + off));
      } else if constexpr (kKv == KvFormat::kInt8) {
        if (!live) {
          dst[n] = make_uint4(0u, 0u, 0u, 0u);
          continue;
        }
        const std::uint32_t key_row =
            ring_mask ? (key_position & ring_mask) : key_position;
        const auto* row =
            k_bytes + static_cast<std::size_t>(key_row) * i8_row;
        const uint2 packed = *reinterpret_cast<const uint2*>(
            row + static_cast<std::size_t>(kv_head) * kHeadDim + d8);
        const __half scale = *reinterpret_cast<const __half*>(
            row + kKvWidth +
            (kv_head * i8_blocks + d8 / KvInt8BlockSize) * 2);
        dst[n] = KvI8ToHalf8(packed, scale);
      } else {
        const std::uint32_t key_row =
            ring_mask ? (key_position & ring_mask) : key_position;
        dst[n] =
            live ? *reinterpret_cast<const uint4*>(
                       k_base +
                       (static_cast<std::size_t>(key_row) * kKvWidth) + d8)
                 : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  const auto stage_k = [&](const uint4* regs, const Tile& tile) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_row = idx / (kHeadDim / 8);
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      *reinterpret_cast<uint4*>(&k_lds[(key_row * kWmmaKStride) + d8]) =
          regs[n];
    }
    if constexpr (kKv == KvFormat::kInt2) {
      if (tid < kKeys * 2) {
        const std::uint32_t key_row = tid / 2;
        const std::uint32_t block = tid % 2;
        const std::uint32_t key_position = tile_key(tile, key_row);
        float sigma2 = 0.0F;
        std::uint32_t side_slot = 0;
        if (key_position < context_end &&
            !KvSideLookup(side, key_position, &side_slot)) {
          const std::uint32_t key_row =
              ring_mask ? (key_position & ring_mask) : key_position;
          const auto* row =
              k_bytes + static_cast<std::size_t>(key_row) * i2_row;
          const std::uint16_t header = *reinterpret_cast<const std::uint16_t*>(
              row + i2_data + (kv_head * i2_blocks + block) * 2u);
          const float sigma = KvI2HeaderSigma(header);
          sigma2 = sigma * sigma;
        }
        i2_ksigma2[key_row][block] = sigma2;
      }
    }
  };
  const auto stage_v = [&](const uint4* regs) {
    // Neighbouring lanes hold neighbouring keys of the same dims. Swapping
    // one half with the partner lets each lane store a key pair of one dim
    // as a word: the even lane the even dim, the odd lane the odd dim.
    const bool odd = (v_key & 1u) != 0u;
    // A slice starts on a multiple of 16 dims, so its rows keep their padding
    // at constant distances from one base.
    const std::uint32_t slot =
        vt_row(v_slice) + (odd ? kKeys : 0u) + (v_key & ~1u);
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      const std::uint32_t words[4] = {regs[j].x, regs[j].y, regs[j].z,
                                      regs[j].w};
#pragma unroll
      for (std::uint32_t w = 0; w < 4; ++w) {
        const std::uint32_t own = words[w];
        const auto partner =
            static_cast<std::uint32_t>(__builtin_amdgcn_mov_dpp(
                static_cast<int>(own), 0xB1, 0xF, 0xF, false));
        const std::uint32_t pair =
            odd ? __builtin_amdgcn_perm(partner, own, 0x03020706U)
                : __builtin_amdgcn_perm(partner, own, 0x05040100U);
        *reinterpret_cast<std::uint32_t*>(
            &v_lds[slot + vt_row((j * 8) + (2 * w))]) = pair;
      }
    }
  };

  // --- S = Q K^T of the tile in k_lds. Each half writes its own slot; the
  // reader sums them.
  const auto scores = [&] {
    if (wave < 2 * kSTiles) {
      v8f s_acc = {};
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
        const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
        const v16h k_frag =
            LoadFrag(&k_lds[(((s_kb * 16) + sub) * kWmmaKStride) + d0]);
        s_acc = Wmma(q_frag[ks], k_frag, s_acc);
        // Bound temporary K fragments without changing the dot-product
        // sequence. Hoisting all eight LDS fragments raises register use.
        if ((ks + 1) % 2 == 0)
          __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        s_lds[s_kh][s_tile][(2 * i) + half_id][sub] = s_acc[i];
      }
    }
  };

  // --- online softmax of the scores in s_lds: kSoftmaxLanes threads per
  // query row ---
  const auto softmax = [&](const Tile& tile, std::uint32_t step) {
    const std::uint32_t rg = tid / kSoftmaxLanes;
    if (rg < kRows) {
      const std::uint32_t seg = tid % kSoftmaxLanes;
      constexpr std::uint32_t kPerLane = kKeys / kSoftmaxLanes;
      const std::uint32_t rb = rg / 16;
      const std::uint32_t row = rg % 16;
      const std::uint32_t local_query = row_query(rb, row);
      const bool live_row = row_live(rb, row);
      const std::uint32_t absolute_query = start_pos + local_query;
      // Keys in the query's own incomplete block are always visible; earlier
      // blocks follow the selection mask.
      const std::uint32_t tail_start = ((absolute_query + 1) / ratio) * ratio;
      // The dense window runs without a selection mask.
      const std::uint32_t* words =
          !sparse || mask == nullptr || !live_row
              ? nullptr
              : mask + static_cast<std::size_t>(local_query) * mask_words;
      float part_max = -INFINITY;
      float vals[kPerLane];
      float s0v[kPerLane];
      float s1v[kPerLane];
      // A lane's four keys form one selection block, so the sparse window
      // decides its mask bit once per lane instead of once per key.
      static_assert(kPerLane == ratio, "one selection block per lane");
      bool block_selected = true;
      std::uint32_t blk = 0;
      if constexpr (sparse) {
        blk = n_blocks;
#pragma unroll
        for (std::uint32_t j = 0; j < kBlocksPerTile; ++j) {
          if (seg == j) {
            blk = tile.block[j];
          }
        }
        if (words != nullptr && blk < n_blocks && blk * ratio < tail_start) {
          const std::uint32_t member =
              (seg * kMaskRows) + (local_query - query_start);
          block_selected = compact
                               ? ((tile.members >> member) & 1u) != 0u
                               : ((words[blk / 32] >> (blk % 32)) & 1u) != 0u;
        }
      }
      if constexpr (kVectorSoftmax) {
        const float4 s0 = *reinterpret_cast<const float4*>(
            &s_lds[0][rb][row][seg * kPerLane]);
        const float4 s1 = *reinterpret_cast<const float4*>(
            &s_lds[1][rb][row][seg * kPerLane]);
        s0v[0] = s0.x, s0v[1] = s0.y, s0v[2] = s0.z, s0v[3] = s0.w;
        s1v[0] = s1.x, s1v[1] = s1.y, s1v[2] = s1.z, s1v[3] = s1.w;
      } else {
        // Only lanes with a visible block read their scores, which saves
        // LDS bandwidth, but under one condition so the reads share a wait.
#pragma unroll
        for (std::uint32_t m = 0; m < kPerLane; ++m)
          s0v[m] = s1v[m] = 0.0F;
        if (live_row && block_selected && blk < n_blocks) {
#pragma unroll
          for (std::uint32_t m = 0; m < kPerLane; ++m) {
            const std::uint32_t col = (seg * kPerLane) + m;
            const std::uint32_t s_index = ((col / 16) * kRowBlocks) + rb;
            s0v[m] = s_lds[0][s_index][row][col % 16];
            s1v[m] = s_lds[1][s_index][row][col % 16];
          }
        }
      }
      const float bmd_penalty_scale =
          kKv == KvFormat::kInt2
              ? 0.5F * KvI2BmdGamma() * attention_scale * attention_scale
              : 0.0F;
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const std::uint32_t col = (seg * kPerLane) + m;
        const std::uint32_t key_position = tile_key(tile, col);
        const bool valid = live_row && key_position <= absolute_query &&
                           (window == 0 ||
                            key_position + window > absolute_query) &&
                           key_position < context_end && block_selected;
        float score = s0v[m] + s1v[m];
        if constexpr (kKv == KvFormat::kInt2) {
          if (valid) {
            score -= bmd_penalty_scale *
                     (i2_ksigma2[col][0] * i2_qnorm[rg][0] +
                      i2_ksigma2[col][1] * i2_qnorm[rg][1]);
          }
        }
        vals[m] = valid ? score : -INFINITY;
        part_max = fmaxf(part_max, vals[m]);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_max = fmaxf(part_max, XorLane(part_max, off));
      }
      const float prev_max = running_max;
      const float next_max = fmaxf(prev_max, part_max);
      const float prior_scale =
          isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0F;
      float part_sum = 0.0F;
      __half p[kPerLane];
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const float w = isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0F;
        part_sum += w;
        p[m] = static_cast<__half>(w);
        if constexpr (!kVectorSoftmax)
          p_lds[rg][(seg * kPerLane) + m] = p[m];
      }
      if constexpr (kVectorSoftmax)
        __builtin_memcpy(&p_lds[rg][seg * kPerLane], p, sizeof(p));
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_sum += XorLane(part_sum, off);
      }
      running_max = next_max;
      // The completed partial sum, then one fused update: written out so
      // fast-math cannot reassociate the reduction into the update.
      running_sum = __fmaf_rn(prior_scale, running_sum, part_sum);
      if (seg == 0) {
        row_scale[kVectorSoftmax ? (rb * 16) + ((row % 2) * 8) + (row / 2)
                                 : rg] = prior_scale;
        // Before a row's first visible key its sums are zero.
        if (isfinite(prev_max) && prior_scale != 1.0F)
          rescaled_at[rb] = step;
      }
    }
  };

  // --- rescale the running O by the tile's new maximum, then O += P V. A
  // lane touches only rows 2i + half_id, so the factors are read once per
  // row block.
  const auto accumulate = [&](const Tile& tile, std::uint32_t step) {
#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
      if (static_cast<std::uint32_t>(
              __builtin_amdgcn_readfirstlane(rescaled_at[rb])) != step)
        continue;
      if constexpr (kPackedDense) {
        // Four packed row tiles keep every accumulator live; read each
        // row's rescale factor at the use instead of holding scale[8].
#pragma unroll
        for (std::uint32_t t = 0; t < 2; ++t) {
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i) {
            o_acc[rb][t][i] *= row_scale[(rb * 16) + (2 * i) + half_id];
          }
        }
      } else {
        float scale[8];
        if constexpr (kVectorSoftmax) {
          const auto* factors = reinterpret_cast<const float4*>(
              &row_scale[(rb * 16) + (half_id * 8)]);
          const float4 f0 = factors[0];
          const float4 f1 = factors[1];
          scale[0] = f0.x, scale[1] = f0.y, scale[2] = f0.z, scale[3] = f0.w;
          scale[4] = f1.x, scale[5] = f1.y, scale[6] = f1.z, scale[7] = f1.w;
        } else {
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i)
            scale[i] = row_scale[(rb * 16) + (2 * i) + half_id];
        }
#pragma unroll
        for (std::uint32_t t = 0; t < 2; ++t) {
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i) {
            o_acc[rb][t][i] *= scale[i];
          }
        }
      }
    }
    // One row block at a time, fenced: the products of several blocks held
    // together would take the registers that let a fourth block fit a WGP.
    v16h v_frag[2];
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t)
      v_frag[t] = LoadFrag(&v_lds[vt_row(((wave + (t * 8)) * 16) + sub)]);
#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
      const v16h p_frag = LoadFrag(p_lds[(rb * 16) + sub]);
#pragma unroll
      for (std::uint32_t t = 0; t < 2; ++t) {
        // The tail below reads the sums as they were before this tile. Pinned
        // here, only the pair in use is duplicated, not all of them.
        if constexpr (!kPackHeads || kPackedDense)
          asm volatile("" : "+v"(o_acc[rb][t]));
        v8f next = Wmma(p_frag, v_frag[t], o_acc[rb][t]);
        if constexpr (!kPackHeads || kPackedDense) {
          const std::uint32_t first_key = tile.block[0] * ratio;
          // WMMA's dot accumulation can change its last bits when zero
          // probabilities multiply populated future values instead of the
          // zero padding at a chunk boundary. Accumulate each query's final
          // partial tile over its visible keys only. Earlier complete tiles
          // retain the matrix-core path.
          if (first_key + kKeys - 1 > start_pos + query_start) {
            const std::uint32_t dim = ((wave + (t * 8)) * 16) + sub;
            if constexpr (!kPackHeads) {
              // Visible keys of the lane's first row, below one for none. The
              // other rows' counts follow from it: held through the sweep, they
              // cost a register each.
              auto visible = static_cast<std::int32_t>(
                  start_pos + row_query(rb, 0) + half_id + 1 - first_key);
              asm volatile("" : "+v"(visible));
#pragma unroll
              for (std::uint32_t i = 0; i < 8; ++i) {
                const std::uint32_t row = (2 * i) + half_id;
                const std::int32_t row_visible =
                    visible + static_cast<std::int32_t>(2 * i);
                if (row_visible < static_cast<std::int32_t>(kKeys)) {
                  float acc = o_acc[rb][t][i];
                  for (std::int32_t key = 0; key < row_visible; ++key) {
                    acc = fmaf(__half2float(p_lds[(rb * 16) + row][key]),
                               __half2float(v_lds[vt_row(dim) + key]), acc);
                  }
                  next[i] = acc;
                }
              }
            } else {
              // Packed dense rows share a query across eight heads: each
              // row's visibility comes from its query, not from 2i.
#pragma unroll
              for (std::uint32_t i = 0; i < 8; ++i) {
                const std::uint32_t row = (2 * i) + half_id;
                const std::uint32_t absolute_query =
                    start_pos + row_query(rb, row);
                if (absolute_query < first_key + kKeys - 1) {
                  const auto row_visible = static_cast<std::int32_t>(
                      absolute_query - first_key) + 1;
                  float acc = o_acc[rb][t][i];
                  for (std::int32_t key = 0; key < row_visible; ++key) {
                    acc = fmaf(__half2float(p_lds[(rb * 16) + row][key]),
                               __half2float(v_lds[vt_row(dim) + key]), acc);
                  }
                  next[i] = acc;
                }
              }
            }
          }
        }
        o_acc[rb][t] = next;
      }
      __builtin_amdgcn_sched_barrier(0);
    }
  };

  // Software-pipelined key sweep. Phase A of step j accumulates tile j's PV
  // while the score waves compute tile j + 1's S; phase B runs tile j + 1's
  // softmax while staging K for tile j + 2 and V for tile j + 1, whose
  // registers were loaded one step earlier. Every row sees the same S, P,
  // rescale and accumulation sequence as a sequential sweep.
  std::uint32_t step = 1;
  if (tid < kRowBlocks)
    rescaled_at[tid] = 0;
  uint4 k_regs[kKRegs] = {};
  uint4 v_regs[kVRegs] = {};
  Tile cur;     // tile j: P in p_lds, V in v_lds
  Tile next;    // tile j + 1: K in k_lds
  Tile k_tile;  // tile j + 2: K in k_regs
  Tile v_tile;  // tile j + 1 V in v_regs
  const std::uint32_t dense_start =
      (!sparse && window != 0)
          ? ((window_min_key / ratio) / kBlocksPerTile) * kBlocksPerTile
          : 0u;
  std::uint32_t cursor = gather_tile(dense_start, cur);
  if (cur.count != 0) {
    load_k(cur, k_regs);
    load_v(cur, v_regs);
  }
  stage_k(k_regs, cur);
  stage_v(v_regs);
  cursor = gather_tile(cursor, next);
  if (next.count != 0) {
    load_k(next, k_regs);
    load_v(next, v_regs);
  }
  SyncLds();
  if (cur.count != 0)
    scores();
  SyncLds();
  if (cur.count != 0)
    softmax(cur, step);
  stage_k(k_regs, next);
  v_tile = next;
  cursor = gather_tile(cursor, k_tile);
  if (k_tile.count != 0)
    load_k(k_tile, k_regs);
  SyncLds();

  while (cur.count != 0) {
    // Phase A: k_lds = K(j + 1), v_lds = V(j), p_lds = P(j).
    if (next.count != 0)
      scores();
    accumulate(cur, step);
    ++step;
    // Finish PV before the barrier. Left alone, the compiler sinks these
    // WMMAs into phase B behind the softmax, which is the critical path.
#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb)
#pragma unroll
      for (std::uint32_t t = 0; t < 2; ++t)
        asm volatile("" : "+v"(o_acc[rb][t]));
    SyncLds();
    // Phase B.
    if (next.count != 0)
      softmax(next, step);
    stage_v(v_regs);
    stage_k(k_regs, k_tile);
    cur = next;
    next = k_tile;
    v_tile = next;
    cursor = gather_tile(cursor, k_tile);
    if (k_tile.count != 0)
      load_k(k_tile, k_regs);
    if (v_tile.count != 0)
      load_v(v_tile, v_regs);
    SyncLds();
  }
  if (tid < kRows * kSoftmaxLanes && tid % kSoftmaxLanes == 0)
    row_sum[tid / kSoftmaxLanes] = running_sum;
  SyncLds();

  // --- epilogue: normalize and apply the sigmoid output gate ---
  // Its indices are recomputed: kept through the sweep they cost registers.
  std::uint32_t end_tid = threadIdx.x;
  asm volatile("" : "+v"(end_tid));
  const std::uint32_t end_wave = end_tid >> 5u;
  const std::uint32_t end_sub = end_tid & 15u;
  const std::uint32_t end_half = (end_tid >> 4u) & 1u;
#pragma unroll
  for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = end_wave + (t * 8);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t row = (2 * i) + end_half;
        if (!row_live(rb, row)) {
          continue;
        }
        const float denominator = row_sum[(rb * 16) + row];
        const std::size_t offset =
            (static_cast<std::size_t>(row_query(rb, row)) * kAttnWidth) +
            (static_cast<std::size_t>(row_head(rb, row)) * kHeadDim) +
            (dim_tile * 16) + end_sub;
        float value =
            (denominator > 0.0F) ? (o_acc[rb][t][i] / denominator) : 0.0F;
        if constexpr (kKv != KvFormat::kInt2) {
          if (gate != nullptr) {
            value *= SigmoidF(gate[offset]);
          }
        }
        out[offset] = value;
      }
    }
  }
}

/// Undoes the Hadamard rotation of int2 attention outputs and applies the
/// output gate for every query head of rows [first_row, n_tokens).
__global__ void FinalizeInt2AttentionKernel(float* out, const float* gate,
                                            std::uint32_t heads,
                                            std::uint32_t d,
                                            std::uint32_t first_row) {
  if (threadIdx.x >= 32 || d % 128u != 0)
    return;
  const std::uint32_t row = first_row + blockIdx.x;
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t lane = threadIdx.x;
  float* base = out + (static_cast<std::size_t>(row) * heads + head) * d;
  const float* gbase =
      gate != nullptr
          ? gate + (static_cast<std::size_t>(row) * heads + head) * d
          : nullptr;
  for (std::uint32_t b = 0; b < d / 128u; ++b) {
    float v[4];
#pragma unroll
    for (int c = 0; c < 4; ++c)
      v[c] = base[b * 128u + c * 32u + lane];
    Hadamard128Reg(v, lane);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const std::uint32_t at = b * 128u + c * 32u + lane;
      float value = v[c];
      if (gbase != nullptr)
        value *= SigmoidF(gbase[at]);
      base[at] = value;
    }
  }
}

__device__ __forceinline__ float NpuAttnStreamValue(const std::uint8_t* stream,
                                                    std::uint32_t tl,
                                                    std::uint32_t cc) {
  constexpr std::uint32_t kTileRowsC = 512;
  constexpr std::uint32_t kTileN = 128;
  constexpr std::uint32_t kGroupsPerTile = kTileRowsC * kTileN / 8;
  constexpr std::uint32_t kTilesN = 1024 / kTileN;
  const std::uint32_t tile_row = tl / kTileRowsC;
  const std::uint32_t r = tl % kTileRowsC;
  const std::uint32_t tile_col = cc / kTileN;
  const std::uint32_t c = cc % kTileN;
  const std::uint32_t rib = r & 7;
  const std::uint32_t br = (r >> 3) & 1;
  const std::uint32_t sr = r >> 4;
  const std::uint32_t bc = (c >> 3) & 1;
  const std::uint32_t sc = c >> 4;
  const std::uint32_t gi = rib | (bc << 3) | (br << 4) | (sc << 5) | (sr << 8);
  const std::uint8_t* p =
      stream +
      (std::size_t{tile_row * kTilesN + tile_col} * kGroupsPerTile + gi) * 9;
  return static_cast<float>(static_cast<std::int8_t>(p[1 + (c & 7)])) *
         (ldexpf(1.0F, static_cast<int>(p[0]) - 127) / 64.0F);
}
