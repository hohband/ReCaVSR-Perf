"""Models the traffic of the FlashDecoder attention.

The kernel reads the key and value planes of the cache for every block, so the
question is how much of the cache is read twice.
"""

# Grid: (qf * tiles_x * tiles_y, 1, heads)
# tiles_x = ceil(width / 16), tiles_y = ceil(height / 4)
lat_h, lat_w = 60, 80
tiles_x, tiles_y = (lat_w + 15) // 16, (lat_h + 3) // 4
heads = 8
tokens = lat_h * lat_w

# The window is 24 x 24 and the block covers 4 rows x 16 columns of queries.
window = 24
plane_bytes = tokens * 64 * 2  # one plane of the cache, bf16

for name, qf, planes in (("backbone", 1, 2), ("refine", 4, 8)):
    blocks = qf * tiles_x * tiles_y * heads
    # Every block reads the planes of its window: 24 rows x 40 columns.
    keys_per_block = 24 * 40
    read = blocks * planes * keys_per_block * 64 * 2 * 2  # K and V
    useful = blocks * planes * tokens * 64 * 2 * 2
    print(f"{name}: {blocks} blocks, {planes} planes")
    print(f"  cache bytes read  {read / 1e9:8.2f} GB")
    print(f"  distinct bytes    {useful / 1e9:8.2f} GB")
    print(f"  amplification    {read / useful:8.2f}x")
    print(f"  at 224 GB/s       {read / 1e9 / 224 * 1e3:8.2f} ms per frame")
    print()
