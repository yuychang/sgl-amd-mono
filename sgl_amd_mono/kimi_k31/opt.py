# SPDX-License-Identifier: Apache-2.0
"""Option bits of the wide launches (``gfx950.layer.kda_layer(opt=)``, ``gfx950.dsa_post.dsa_post(opt=)``;
wide.py: ``SGLANG_AMD_MONO_K31_WIDE_OPT``): bits 1, 2, 4 and 2048 for buckets of up to ``OPT_SMALL_ROWS`` rows, bits
8, 16, 32, 256 and 512 for the buckets past them, bits 64, 1024 and 8192 for every bucket (4096: 33 .. ``OPT_SMALL_ROWS`` rows); the outputs are the same. A bit that does
not apply to a bucket is dropped from its build: the kernel is the one built without it."""

OPT_SDOWN_PLACE = (
    1  # shared down tasks from CTA m on: not behind the route rows of CTAs 0 .. m - 1
)
OPT_TOPK_SLIM = 2  # a route row's top-k on 3 words a candidate and the 14 real wires of the lane sort
OPT_SMALL_ROWS = 64
OPT_KDA_AHEAD = 4  # a KDA head's f_b rows and state issued before the in_proj task its CTA runs first
OPT_TOPK_SLIM_WIDE = 8  # OPT_TOPK_SLIM for the buckets past OPT_SMALL_ROWS rows
# more (request, head) tasks than CTAs: the heads that would run second on a CTA run first instead, on in_proj
# column tiles split in two row halves over the CTAs in_proj left idle (kda_layer only)
OPT_HEADS_EARLY = 16
# wide.py's tile configs: row tiles cut to the bucket (wide.FIT_*; same K pieces, same sums); the bit selects
# configs, the launches themselves do not read it
OPT_ROW_FIT = 32
# a seam's Gram entries among the bank snapshots come from the row's cache when an earlier seam of the step
# exchanged them (``attnres.attnres_row(gcache=)``; the caller says how many snapshots: ``gram_cached=``)
OPT_GRAM_CACHE = 64
# wide.py's tile configs: narrower MoE front column tiles at 97 .. 128 rows (wide.FIT_FRONT; same row tile, same K
# slices, same sums: more tasks, each with less weight to read a K step)
OPT_FRONT_COLS = 256
# the tail of an aux16 sort build at OPT_SMALL_ROWS + 1 .. moe_front.GROUP_MAX_ROWS rows on group CTAs
# (``moe_front.route_group``): four rows' top-k a CTA, one a wave, from sorted lists in LDS, started on the router
# tiles alone; the rows' copies on the CTA's other waves; the sort made by the groups together; the shared down
# tasks on the CTAs past the groups (not behind route rows). Same picks, weights and outputs; the sort is the
# order-free one (an expert's pairs in the order their atomics land), as ``sort_rows`` past 64 rows
OPT_TAIL_GROUPS = 512
# a tile GEMM's waves make no MFMA for a 16-row unit wholly past the bucket's rows, and a thread's x pieces past its
# first are neither loaded nor stored for such rows (``tile_mma.mma_tile``'s ``pad_skip``; x rows past the bucket
# read 0 and their outputs are masked: every other sum is made as before). For the stages on one row tile
# (``tile_mma.pad_units``): 36 .. 48 rows fill three of a 64-row tile's four units, 66 .. 80 rows five of a 96-row
# tile's six; on a tile of more than 64 rows the x pieces alone are worth it for any row past the bucket
OPT_PAD_SKIP = 1024
# OPT_TAIL_GROUPS for the aux16 sort builds of up to OPT_SMALL_ROWS rows (in place of bits 1 and 2 there). The
# one-CTA sort of these buckets orders an expert's pairs by row, so the groups keep an expert's rows as a 64-bit
# mask (device atomic ORs) and a pair's rank is the count of its expert's rows below its own: the same sort buffer
OPT_TAIL_GROUPS_SMALL = 2048
# wide.py's tile configs: narrower MoE front column tiles at 33 .. OPT_SMALL_ROWS rows (wide.FIT_FRONT_SMALL; as
# OPT_FRONT_COLS: same row tile, same K slices, same sums)
OPT_FRONT_COLS_SMALL = 4096
# group builds (OPT_TAIL_GROUPS / OPT_TAIL_GROUPS_SMALL) whose front is one row tile: the router columns of the MoE
# front on their own narrow column tiles (``moe_front.ROUTER_TILE``; same row tile, same K slices, same sums), the
# other tiles from the first latent column on. A group's top-k waits for the router tiles alone, and a narrow tile's
# K loop is shorter (a 60-row router GEMM alone: 9.9 us on 64 x 96 tiles, 6.2 on 64 x 32): the picks start earlier
OPT_ROUTER_TILES = 8192

# in_proj's weights read from Kimi-K3's tiled copy into registers while its CTAs wait for x (``stages.ip_reg``): buckets
# of up to 32 rows; the launch's ``w_ip`` is then the tiled copy. Same MFMAs in the same order
OPT_IP_REG = 1 << 20
# a KDA head's recurrence split over two / four CTAs by state rows (``stages.kda_wide.kda_part``), where every part has a
# CTA: up to 10 / 5 requests. Same sums in the same order
OPT_HEAD_SPLIT2 = 1 << 21
OPT_HEAD_SPLIT4 = 1 << 22

# a block-write launch also gathers the bank row it writes (the raw prefix, as DSpark's "prefix" capture of the layer
# before it does) and SGLang's bank takes that copy: no all-gather after the launch (wide.py only)
OPT_BANK_ROW = 1 << 23
# a CTA's hand-off stores are all issued before one of its waves polls again (``stages.coll.issued``): a polling wave can
# keep the others of its CTA from issuing, and the poll may need what they store (kda_layer, dsa_post and
# draft_post_mlp)
OPT_POLL_FENCE = 1 << 24
# round trips a wait did not need (kda_layer and dsa_post). gfx9's vmcnt counts stores too, so the wave that pushes a
# seam's scalars to the eight ranks saw its polls return only once its own pushes were acknowledged: another wave polls.
# And a region's address is looked up once for a stage's eight loads, not between them
OPT_POLL_APART = 1 << 25
# OPT_IP_REG's x straight from memory into LDS where it took two rounds of register loads (17 .. 24 rows: 1.0 us faster at
# 24, 0.2 .. 0.4 slower at 32)
OPT_X_DIRECT = 1 << 26
# norm weights read before they are needed: a seam's with its row, not after the exchange, where every wave waited for
# the read and the pushing wave for its pushes' acknowledgements too (kda_layer and dsa_post); the MoE tail's latent norm
# before the row's flags, not after its sum (kda_layer)
OPT_NORM_AHEAD = 1 << 28
# a split KDA head (OPT_HEAD_SPLIT*) reads ahead of its wait for in_proj: the argument table and its small inputs before
# the CTA's in_proj task, its f_b and state rows while that task's K slices merge, into the LDS its x has left; then one
# round of polls where it took four, and no address looked up on the way to the core (kda_layer)
OPT_HEAD_AHEAD = 1 << 29
# past 128 rows (22 requests of 6 tokens), where the launches lose the group tail and take tiles of 192 rows for 132:
# OPT_TAIL_GROUPS up to moe_front.GROUP_WRAP_ROWS rows: one group a four rows and the 224 shared down tasks no longer fit
# the CTAs in one round there, and the few past it run behind a group's routing (kda_layer and dsa_post)
OPT_TAIL_WRAP = 1 << 31
# wide.py's tile configs, same K slices and sums: one row tile for the MoE front in place of two, each weight byte read
# once (wide.FIT_FRONT_WIDE; kda_layer and dsa_post), and in_proj's row tile cut to 160 rows (wide.FIT_INP)
OPT_FRONT_FIT = 1 << 32
OPT_INP_FIT = 1 << 33

# the routed experts of a wide step in one launch of this package (gfx950/experts.py) on the sort the wide launch made,
# not through SGLang and aiter's fused_moe: 16 .. 288 rows, wide.py only
OPT_EXPERTS = 1 << 34

# the MoE front's weights read into registers between a CTA's o_proj task and the MLP seam's x (``stages.front_reg``):
# builds whose front is one row tile on 8 K slices, on CTAs that hold no row of the seam (front_reg.applies). Same MFMAs
# in the same order (kda_layer and dsa_post)
OPT_FRONT_REG = 1 << 35

# wide.py's tile configs at 65 .. 128 rows, where o_proj and the shared down take two 64-row tiles a column tile and so
# read every weight byte twice: one row tile each (kda_layer and dsa_post)
OPT_SDOWN_ONE = 1 << 37  # the shared down (wide.FIT_SDOWN_ONE): same sums
# o_proj on two K slices, as at 33 .. 64 rows (wide.FIT_OPROJ_ONE). NOT the bytes of the launch without it: a row gets
# those it has at 33 .. 64 rows, each slice's sum rounded to bf16 before the two are added
OPT_OPROJ_ONE = 1 << 38
# o_proj on one K slice still, its column tiles 32 wide (wide.FIT_OPROJ_COLS): same sums
OPT_OPROJ_COLS = 1 << 39

# what a server runs: every bit (each leaves the launches' outputs bit for bit the same). SGLANG_AMD_MONO_K31_WIDE_OPT
# replaces the word, for debugging: 0 is the launches before the bits
WIDE_OPT = (
    OPT_SDOWN_PLACE
    | OPT_TOPK_SLIM
    | OPT_KDA_AHEAD
    | OPT_TOPK_SLIM_WIDE
    | OPT_HEADS_EARLY
    | OPT_ROW_FIT
    | OPT_GRAM_CACHE
    | OPT_FRONT_COLS
    | OPT_TAIL_GROUPS
    | OPT_PAD_SKIP
    | OPT_TAIL_GROUPS_SMALL
    | OPT_FRONT_COLS_SMALL
    | OPT_ROUTER_TILES
)
# measured on the replay bench only: off until a served run has them (a server takes them through the variable)
OFF_OPT = (
    OPT_IP_REG
    | OPT_HEAD_SPLIT2
    | OPT_HEAD_SPLIT4
    | OPT_BANK_ROW
    | OPT_POLL_FENCE
    | OPT_POLL_APART
    | OPT_X_DIRECT
    | OPT_NORM_AHEAD
    | OPT_HEAD_AHEAD
    | OPT_TAIL_WRAP
    | OPT_FRONT_FIT
    | OPT_INP_FIT
    | OPT_EXPERTS
    | OPT_FRONT_REG
    | OPT_SDOWN_ONE
    | OPT_OPROJ_ONE
    | OPT_OPROJ_COLS
)
