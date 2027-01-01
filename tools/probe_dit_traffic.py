"""Models the traffic of the DiT self attention.

The kernel stages the key and value planes of every plane it can see for each
block, so the question is how often the same plane is fetched from DRAM.
"""

# The DiT runs on the latent grid: 30 x 40 tokens, 24 heads, head dim 128.
token_h, token_w = 30, 40
heads, head_dim = 24, 128
window_h, window_w = 22, 40
latent_frames = 6
kv_capacity = 22

# The kernel's grid: (spatial tiles, frame pairs, heads) with 4x16 query tiles.
tiles_y = (token_h + 3) // 4
tiles_x = (token_w + 15) // 16
spatial = tiles_x * tiles_y
blocks = spatial * ((latent_frames + 1) // 2) * heads

# Every block walks cap + frames planes and stages the key and the value.
planes = kv_capacity + latent_frames
# A block reads the key and value of the whole plane for the rows it needs.
plane_bytes = token_h * token_w * head_dim * 2

print(f"blocks per layer: {blocks}")
print(f"planes per block: {planes}")
print(f"plane bytes:      {plane_bytes / 1e6:.1f} MB")
print()
traffic = blocks * planes * plane_bytes * 2
print(f"staging traffic:  {traffic / 1e9:.1f} GB per layer")
print(f"at 224 GB/s:      {traffic / 1e9 / 224 * 1e3:.1f} ms per layer")
print(f"30 layers:        {traffic / 1e9 / 224 * 1e3 * 30:.0f} ms")
print()
print(f"distinct cache:   {planes * plane_bytes * 2 / 1e6:.1f} MB "
      f"(L2 is 32 MB)")
