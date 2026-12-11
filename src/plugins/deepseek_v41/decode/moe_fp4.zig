//! The MoE for decode rows (R = 1..`max_rows`) over mxfp4 routed experts, in two launches: gate/up with the clamped
//! SwiGLU and the shared expert's, then the down projections, the combine and the hc expand. `moe_up.zig` and
//! `moe_down.zig` serve the affine 2- and 3-bit packs; this serves the pack that keeps the release's experts as shipped.
//! Its twin (`moeTwin`, up to `twin_rows`) runs the same statements for each row expert-major, so a wide verify reads
//! each routed expert of its union once and every row keeps its own launch's words.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const dsv41 = @import("../deepseek_v41.zig");
const decode = @import("decode.zig");
const env = @import("../../../env.zig");
const moe_up = @import("moe_up.zig");
const params = @import("../../../sdk/quant/params.zig");

const A = mlx.mlx_array;

pub const UP_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_up.metal");
pub const DOWN_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_down.metal");
pub const HEADER = moe_up.HEADER ++ kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_header.metal");
/// Rows the two launches take: a tensor rank's whole decode batch (`region_rows`, `moeFused`, its group's cap); one Mac
/// stops at a verify block (`decode.max_rows`, `ffnDecode`), where its chain runs compiled.
pub const max_rows = dsv41.region_rows;

pub const TWIN_HEADER = HEADER ++ kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_twin_header.metal");
pub const TWIN_PLAN_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_twin_plan.metal");
pub const TWIN_UP_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_twin_up.metal");
pub const TWIN_DOWN_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_twin_down.metal");
pub const TWIN_SUM_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_twin_sum.metal");

pub const UP_INS = [_][*:0]const u8{ "x", "w", "scales", "sw", "sscales", "inds", "wts", "lim" };
pub const DOWN_INS = [_][*:0]const u8{ "x", "w", "scales", "sw", "sscales", "inds", "res", "post", "comb" };
pub const TWIN_PLAN_INS = [_][*:0]const u8{"inds"};
pub const TWIN_UP_INS = UP_INS ++ [_][*:0]const u8{"plan"};
pub const TWIN_DOWN_INS = [_][*:0]const u8{ "x", "w", "scales", "sw", "sscales", "inds", "plan" };
pub const TWIN_SUM_INS = [_][*:0]const u8{ "parts", "res", "post", "comb" };

/// Threads a threadgroup of the gate/up launch: two simdgroups.
const up_threads = 64;

/// The most rows the twin takes: a tensor rank's widest planned verify (16 users, a draft block of 3).
pub const twin_rows = 64;
/// The fewest rows `fused` runs on the twin; fewer take the launches, whose words it repeats.
pub const twin_from = 8;
/// The twin's threadgroups unless a deal says otherwise: eight simdgroups.
const twin_threads = 256;
/// The plan's threadgroup: one, of `twin_threads`.
const plan_threads = twin_threads;

/// How the twin deals its work; every choice gives each row the same words (`deals` names them). The field defaults
/// are the plain deal (`base`); `twin_tune` is the one that runs.
pub const Tune = struct {
    /// Slots a pass decodes an expert's codes for.
    rg: u8 = 4,
    /// Output columns a gate/up simdgroup takes: a slot's x is read once for all of them.
    cs: u8 = 1,
    /// Output columns a down lane sums.
    dc: u8 = 2,
    /// The most threadgroups the items are dealt over.
    groups: u16 = 1024,
    /// Each pass its own item: a many-slot expert's slots, and the shared expert's rows, spread over simdgroups.
    split: bool = false,
    /// Threads a threadgroup of the gate/up and down passes.
    tg: u16 = twin_threads,
    /// The plan kernel counts an expert's slots from its slots' own threads and row bits (its FAST), not by a walk of
    /// every slot.
    plan: bool = false,
    /// Experts a simdgroup of the router's gate takes (`gateRows`), one sum a lane each.
    gate: u8 = 1,
    /// The gate loads bf16 x and gate rows eight values a load.
    gate_words: bool = false,
    /// Rows of x a simdgroup of the gate takes (with `gate_words`): a gate row is read once for them.
    gate_rows: u8 = 1,
    /// The fewest rows the gate's deal serves; fewer run a simdgroup an expert by values.
    gate_from: u8 = 0,
    /// The shared expert's down pass sums twice `dc` columns a lane.
    sdw: bool = false,
    /// Rows a pass of the shared expert takes (0: `rg`, a routed pass's slots).
    srg: u8 = 0,
    /// Slots a down pass takes (0: `rg`), and slots a plan entry holds (0: `rg`): each kernel walks an entry in runs
    /// of its own count, so the two may differ over one plan. The shared passes keep `sharedRows`.
    drg: u8 = 0,
    span: u8 = 0,
    /// The order the down pass's simdgroups take its items in: 0 entry by entry, the shared expert's first; 1 column
    /// block by column block (every entry in turn); 2 in runs, a column block's shared passes before each run of the
    /// routed items in entry order; 3 picks 2 per call of 16 rows or more where the plan holds more than `dth` entries
    /// a thousand slots (spread routes), else 1.
    dmix: u8 = 0,
    dth: u16 = 0,
    /// In entry order (`dmix` 2, or 3 where it picks 2) a routed down pass loads its codes 4 bank rows x 128 B at a
    /// time and moves a step's codes to the lane whose chain they are (2 columns a lane, 8 lanes a column only).
    dld: bool = false,
    /// How a routed gate/up pass closes its outputs (SwiGLU, weight, bf16): 0 all on lane 0; 1 a lane each (every
    /// lane holds the same simd_sum bits).
    close: u8 = 0,
    /// An expert's plan entries are near-equal (5 slots: 3 + 2), not runs of `span` and a rest (4 + 1).
    even: bool = false,
    /// An expert of at most `one` slots is one plan entry whatever `span` is (0: none): no second pass over it.
    one: u8 = 0,
    /// Rows a shared pass of the down launch takes (0: `sharedRows`).
    dsrg: u8 = 0,
    /// A gate/up pass of `pair` slots or more decodes a column's gate and up words before either row's products (0:
    /// never): the same statements in another order.
    pair: u8 = 0,
    /// The fewest rows that take `dsrg` and `dplan`: under 12 rows wide shared passes and a second plan launch cost
    /// more than they save.
    dfrom: u8 = 0,
    /// The down launch reads its own plan, an expert's slots in runs of the down's slots a pass, whatever cut the
    /// gate/up launch's plan takes.
    dplan: bool = false,
    /// The fewest rows a tensor rank runs on the twin (`moeFused`); fewer take the launches.
    from: u8 = twin_from,
    /// A bench's probe, never a named deal: the shared expert's passes are skipped (its slot is left unwritten), so
    /// the difference to the whole twin is the shared expert's time.
    probe_no_shared: bool = false,

    /// Rows a shared pass takes.
    pub fn sharedRows(t: Tune) usize {
        return if (t.srg != 0) t.srg else t.rg;
    }
};
pub const twin_tune: Tune = .{ .cs = 2, .split = true, .groups = 4096 };

/// The deals by name (`dsv41-twin-tune=<name>`, the routes bench's lines), `twin_tune` first. A grid as large as a
/// call's items (`gmax`) leaves the balance to the GPU's own dispatch: each simdgroup gets about one item.
pub const deals = [_]struct { name: []const u8, t: Tune }{
    .{ .name = "cs2-split-g4096", .t = twin_tune },
    .{ .name = "base", .t = .{} },
    .{ .name = "split-g8192", .t = .{ .split = true, .groups = 8192 } },
    .{ .name = "cs2-split-g8192", .t = .{ .cs = 2, .split = true, .groups = 8192 } },
    .{ .name = "cs2-dc4-split-g8192", .t = .{ .cs = 2, .dc = 4, .split = true, .groups = 8192 } },
    .{ .name = "cs2-split-g16384", .t = .{ .cs = 2, .split = true, .groups = 16384 } },
    .{ .name = "cs2-split-gmax", .t = .{ .cs = 2, .split = true, .groups = 65535 } },
    .{ .name = "cs2-dc4-split-gmax", .t = .{ .cs = 2, .dc = 4, .split = true, .groups = 65535 } },
    .{ .name = "cs2-split-gmax-t128", .t = .{ .cs = 2, .split = true, .groups = 65535, .tg = 128 } },
    .{ .name = "cs4-rg2-split-g8192", .t = .{ .cs = 4, .rg = 2, .split = true, .groups = 8192 } },
    // The single changes measured faster, for attribution.
    .{ .name = "plan", .t = .{ .cs = 2, .split = true, .groups = 4096, .plan = true } },
    .{ .name = "sdw", .t = .{ .cs = 2, .split = true, .groups = 4096, .sdw = true } },
    .{ .name = "gate2w-r4", .t = .{ .cs = 2, .split = true, .groups = 4096, .gate = 2, .gate_words = true, .gate_rows = 4 } },
    .{ .name = "plan-sdw", .t = .{ .cs = 2, .split = true, .groups = 4096, .plan = true, .sdw = true } },
    // The three together, at every width (the deal the pair's first combined arm ran).
    .{ .name = "m2", .t = .{ .cs = 2, .split = true, .groups = 4096, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4 } },
    // `m2` with the twin and the gate's deal from 6 rows: a lone request's verify of 6 rows runs the twin too, and
    // its one-row steps keep the plain gate.
    .{ .name = "m3", .t = .{ .cs = 2, .split = true, .groups = 4096, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 6, .from = 6 } },
    // Fewer slots a routed pass (m1's), alone and with the shared passes kept at 4 rows.
    .{ .name = "rg2", .t = .{ .rg = 2, .cs = 2, .split = true, .groups = 4096 } },
    .{ .name = "rg3", .t = .{ .rg = 3, .cs = 2, .split = true, .groups = 4096 } },
    .{ .name = "rg2-s4", .t = .{ .rg = 2, .cs = 2, .split = true, .groups = 4096, .srg = 4 } },
    .{ .name = "rg3-s4", .t = .{ .rg = 3, .cs = 2, .split = true, .groups = 4096, .srg = 4 } },
    // `m3` with 3 (m1's measured win) or 2 slots a routed pass and shared passes of 4 rows.
    .{ .name = "all", .t = .{ .rg = 3, .srg = 4, .cs = 2, .split = true, .groups = 4096, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 6, .from = 6 } },
    // m1's down pass over `plan-sdw` (no gate change: the twin-alone bench times these).
    .{ .name = "ps-d3m-g8192", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .drg = 3, .span = 4, .dmix = 1 } },
    .{ .name = "ps-d3m", .t = .{ .cs = 2, .split = true, .groups = 4096, .plan = true, .sdw = true, .drg = 3, .span = 4, .dmix = 1 } },
    .{ .name = "p-d3m-g8192", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .drg = 3, .span = 4, .dmix = 1 } },
    .{ .name = "ps-g8192", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true } },
    .{ .name = "ps-d3-g8192", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .drg = 3, .span = 4 } },
    .{ .name = "ps-d3", .t = .{ .cs = 2, .split = true, .groups = 4096, .plan = true, .sdw = true, .drg = 3, .span = 4 } },
    // m1's down pass over `m3`: 3 slots a down pass on the gate/up plan's 4-slot entries, items column block by
    // column block, 8192 threadgroups (`m4`); the parts alone for attribution.
    .{ .name = "m4", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 6, .from = 6, .drg = 3, .span = 4, .dmix = 1 } },
    // `m4` with the twin and the gate's deal from 5 rows (s1: a lone 5-row verify -18 us a layer; from 4 or 3 rows it loses).
    .{ .name = "m4f5", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 5, .from = 5, .drg = 3, .span = 4, .dmix = 1 } },
    // `m4f5` with a gate/up pass of 3 slots or more in the paired order (`p3`), and the down launch on its own plan in
    // runs of 3 with shared passes of 8 rows, both from 16 rows (`d3-ds8`); the two together are the candidate. `r5p3`: gate/up passes
    // of up to 5 slots over near-equal entries. `r2o4`: no gate/up pass over 2 slots (one entry up to 4 slots, walked
    // 2 a pass), the best form without the paired order.
    .{ .name = "m4f5-p3", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 5, .from = 5, .drg = 3, .span = 4, .dmix = 1, .pair = 3 } },
    .{ .name = "m4f5-d3-ds8", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 5, .from = 5, .drg = 3, .span = 4, .dmix = 1, .dplan = true, .dsrg = 8, .dfrom = 16 } },
    .{ .name = "m4f5-p3-d3-ds8", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 5, .from = 5, .drg = 3, .span = 4, .dmix = 1, .pair = 3, .dplan = true, .dsrg = 8, .dfrom = 16 } },
    .{ .name = "m4f5-r5p3-d3-ds8", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 5, .from = 5, .drg = 3, .span = 5, .dmix = 1, .rg = 5, .srg = 4, .even = true, .pair = 3, .dplan = true, .dsrg = 8, .dfrom = 16 } },
    .{ .name = "m4f5-r2o4-d3-ds8", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 5, .from = 5, .drg = 3, .span = 2, .dmix = 1, .rg = 2, .srg = 4, .one = 4, .dplan = true, .dsrg = 8, .dfrom = 16 } },
    .{ .name = "m4-g4096", .t = .{ .cs = 2, .split = true, .groups = 4096, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 6, .from = 6, .drg = 3, .span = 4, .dmix = 1 } },
    .{ .name = "m3-g8192", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 6, .from = 6 } },
    .{ .name = "m3-dm", .t = .{ .cs = 2, .split = true, .groups = 4096, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 6, .from = 6, .dmix = 1 } },
    // `m4` with the down items entry by entry (`m5`): no order change, so nothing that depends on how spread the
    // routes are.
    .{ .name = "m5", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 6, .from = 6, .drg = 3, .span = 4 } },
    .{ .name = "m5-g4096", .t = .{ .cs = 2, .split = true, .groups = 4096, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 6, .from = 6, .drg = 3, .span = 4 } },
    // `m4f5` with a routed gate/up pass's outputs closed a lane each (`close` 1), and the down's order picked a call
    // at a time: column block by column block on concentrated routes, entry by entry past `dth` entries a thousand
    // slots (`m7`); the parts alone, for attribution.
    .{ .name = "m7", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 5, .from = 5, .drg = 3, .span = 4, .dmix = 3, .dth = DTH4, .close = 1 } },
    // `m7` with the routed down passes loading whole lines (`m8`), and that part alone.
    .{ .name = "m8", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 5, .from = 5, .drg = 3, .span = 4, .dmix = 3, .dth = DTH4, .close = 1, .dld = true } },
    .{ .name = "ps-d3-g8192-a-ld", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .drg = 3, .span = 4, .dmix = 3, .dth = DTH4, .dld = true } },
    // `m9` = `m4f5-p3-d3-ds8` (the paired gate/up order; from 16 rows the down's own plan in runs of 3 and shared
    // passes of 8 rows) with `m8`'s three changes on top: both tracks' exact changes in one deal.
    .{ .name = "m9", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 5, .from = 5, .drg = 3, .span = 4, .dmix = 3, .dth = DTH3, .close = 1, .dld = true, .pair = 3, .dplan = true, .dsrg = 8, .dfrom = 16 } },
    .{ .name = "m7c", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 5, .from = 5, .drg = 3, .span = 4, .dmix = 1, .close = 1 } },
    .{ .name = "ps-d3m-g8192-c1", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .drg = 3, .span = 4, .dmix = 1, .close = 1 } },
    .{ .name = "ps-d3-g8192-a", .t = .{ .cs = 2, .split = true, .groups = 8192, .plan = true, .sdw = true, .drg = 3, .span = 4, .dmix = 3, .dth = DTH4 } },
    .{ .name = "m3-rg2-s4", .t = .{ .rg = 2, .srg = 4, .cs = 2, .split = true, .groups = 4096, .plan = true, .sdw = true, .gate = 2, .gate_words = true, .gate_rows = 4, .gate_from = 6, .from = 6 } },
};

/// Entries a thousand slots past which a plan of 4-slot entries takes the down's items entry by entry (`dmix` 3): every
/// dumped route set past it ran faster so, and none with hot experts below it did.
const DTH4 = 515;
/// The same switch over a down plan in runs of 3 slots (more entries a slot for the same routes).
const DTH3 = 560;

/// `name`'s place in `deals`.
fn dealIndex(comptime name: []const u8) usize {
    inline for (deals, 0..) |d, i| if (comptime std.mem.eql(u8, d.name, name)) return i;
    @compileError("no deal " ++ name);
}

/// The deal `name` names (`default`: `twin_tune`), or null.
pub fn dealNamed(name: []const u8) ?Tune {
    if (std.mem.eql(u8, name, "default")) return twin_tune;
    for (deals) |d| if (std.mem.eql(u8, d.name, name)) return d.t;
    return null;
}

/// The pipelines and the swiglu clamp they read (`dsv4_swiglu_limit`).
pub const Kernels = struct {
    up: mlx.mlx_fast_metal_kernel,
    down: mlx.mlx_fast_metal_kernel,
    twin_plan: mlx.mlx_fast_metal_kernel,
    twin_up: mlx.mlx_fast_metal_kernel,
    twin_down: mlx.mlx_fast_metal_kernel,
    twin_sum: mlx.mlx_fast_metal_kernel,
    lim: A,
    /// Free axes of the two launches (the same words on any): the gate/up launch's threads a threadgroup (its
    /// simdgroups are independent, `dsv41-moe-up-tg`) and the down launch's column groups a threadgroup
    /// (`dsv41-moe-down-passes`).
    up_tg: c_int = up_threads,
    down_np: usize = 1,

    pub fn deinit(self: Kernels) void {
        inline for (.{ self.up, self.down, self.twin_plan, self.twin_up, self.twin_down, self.twin_sum }) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
        _ = mlx.mlx_array_free(self.lim);
    }
};

pub fn build(limit: f32) !Kernels {
    var ks: [6]mlx.mlx_fast_metal_kernel = undefined;
    var made: usize = 0;
    errdefer for (ks[0..made]) |k| {
        _ = mlx.mlx_fast_metal_kernel_free(k);
    };
    const specs = .{
        .{ "dsv41_dec_moe_fp4_up", &UP_INS, "out", UP_SOURCE, HEADER },
        .{ "dsv41_dec_moe_fp4_down", &DOWN_INS, "out", DOWN_SOURCE, HEADER },
        .{ "dsv41_dec_moe_fp4_twin_plan", &TWIN_PLAN_INS, "plan", TWIN_PLAN_SOURCE, "" },
        .{ "dsv41_dec_moe_fp4_twin_up", &TWIN_UP_INS, "out", TWIN_UP_SOURCE, TWIN_HEADER },
        .{ "dsv41_dec_moe_fp4_twin_down", &TWIN_DOWN_INS, "parts", TWIN_DOWN_SOURCE, TWIN_HEADER },
        .{ "dsv41_dec_moe_fp4_twin_sum", &TWIN_SUM_INS, "out", TWIN_SUM_SOURCE, "" },
    };
    inline for (specs) |sp| {
        ks[made] = try dsv41.buildKernel(sp[0], sp[1], &.{sp[2]}, sp[3], sp[4]);
        made += 1;
    }
    return .{ .up = ks[0], .down = ks[1], .twin_plan = ks[2], .twin_up = ks[3], .twin_down = ks[4], .twin_sum = ks[5], .lim = mlx.mlx_array_new_data(&[_]f32{limit}, &[_]c_int{1}, 1, .float32) };
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn dims(a: A, axis: usize) usize {
    return @intCast(mlx.getShape(a)[axis]);
}

/// The gate/up half of `h2`'s MoE (`h2` `[R, K]`, `idx` `[R, k]` u32, `wts` `[R, k]` f32; R <= `max_rows`) as
/// `[R, k + 1, N]`: slot j < k the clamped SwiGLU of row r's j-th expert times its weight, slot k the shared expert's.
/// Null where the layer's formats are not the served ones (routed mxfp4 group 32 with no biases, shared mxfp8, a bf16
/// stream) or the shape is not.
pub fn moeUp(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, kern: Kernels, ly: *const dsv41.Layer, h2: A, idx: A, wts: A) !?A {
    if (!mlx.streamIsGpu(sc.s)) return null;
    const g = upArgs(m, ly, h2, idx, wts, max_rows) orelse return null;
    return try runUp(sc, kern, g.rows, g.k, g.n, g.topk, h2, g.w, g.s, g.sw, g.ss, idx, wts);
}

/// A gate/up call both launches serve: its widths and the banks they bind (an expert bank's one-expert view).
const Up = struct { rows: usize, k: usize, n: usize, topk: usize, experts: usize, w: A, s: A, sw: A, ss: A };

/// `moeUp`'s checks at up to `cap` rows.
fn upArgs(m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, h2: A, idx: A, wts: A, cap: usize) ?Up {
    const gu = ly.experts.gu orelse return null;
    const sgu = ly.shared_gu orelse return null;
    if (gu.s.ctx == null or gu.b.ctx != null or sgu.s.ctx == null) return null;
    if (mlx.getShape(h2).len != 2 or mlx.getShape(idx).len != 2 or mlx.getShape(gu.w).len != 3) return null;
    const rows = dims(h2, 0);
    const k = dims(h2, 1);
    const topk = dims(idx, 1);
    const n2 = dims(gu.w, 1);
    if (rows < 1 or rows > cap or topk < 1 or topk > 16 or k == 0 or k % 1024 != 0 or n2 % 2 != 0) return null;
    if (dims(idx, 0) != rows or !std.mem.eql(c_int, mlx.getShape(idx), mlx.getShape(wts))) return null;
    if (gu.qp.mode != .mxfp4 or gu.qp.bits != 4 or gu.qp.group_size != 32 or dims(gu.w, 2) != k / 8 or dims(gu.s, 1) != n2 or dims(gu.s, 2) != k / 32) return null;
    if (sgu.qp.mode != .mxfp8 or sgu.qp.bits != 8 or sgu.qp.group_size != 32) return null;
    if (mlx.mlx_array_dtype(h2) != .bfloat16 or h2.ctx == null or m.act != .bfloat16) return null;
    if (mlx.mlx_array_dtype(gu.w) != .uint32 or mlx.mlx_array_dtype(gu.s) != .uint8) return null;
    if (mlx.mlx_array_dtype(idx) != .uint32 or mlx.mlx_array_dtype(wts) != .float32) return null;
    const sw = mlx.getShape(sgu.w);
    const ss = mlx.getShape(sgu.s);
    if (sw.len != 2 or ss.len != 2 or sw[0] != ci(n2) or sw[1] != ci(k / 4) or ss[0] != ci(n2) or ss[1] != ci(k / 32)) return null;
    if (mlx.mlx_array_dtype(sgu.w) != .uint32 or mlx.mlx_array_dtype(sgu.s) != .uint8) return null;
    const vgu = if (ly.experts.views) |v| v[0] else gu;
    return .{ .rows = rows, .k = k, .n = n2 / 2, .topk = topk, .experts = dims(gu.w, 0), .w = vgu.w, .s = vgu.s, .sw = sgu.w, .ss = sgu.s };
}

/// The gate/up launch over arrays already checked.
pub fn runUp(sc: *dsv41.Scope, kern: Kernels, rows: usize, k: usize, n: usize, topk: usize, x: A, w: A, scales: A, sw: A, sscales: A, idx: A, wts: A) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(topk + 1), ci(n) }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(32 * n * (topk * rows + 1)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, kern.up_tg, 1, 1));
    inline for (.{ .{ "R", rows }, .{ "K", k }, .{ "N", n }, .{ "TOPK", topk } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const ins = [_]A{ x, w, scales, sw, sscales, idx, wts, kern.lim };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern.up, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// Output columns a down threadgroup takes: the fewest whose lanes split a row's K / 32 units evenly (32 / NC lanes a
/// column), else 8; null where N or the combine's lanes (NC x hc) do not fit.
pub fn downCols(k: usize, n: usize, hc: usize) ?usize {
    const units = k / 32;
    const nc: usize = for ([_]usize{ 1, 2, 4, 8 }) |c| {
        if (units % (32 / c) == 0) break c;
    } else 8;
    if (n % nc != 0 or nc * hc > 32) return null;
    return nc;
}

/// x' `[R, hc, N]` = `hcExpand(x1, y, sp)` for y = the `idx` `[R, k]` experts' down rows plus the shared expert's over
/// `act` `[R, k + 1, K]` (what `moeUp` makes). Null where the kernel does not serve the call: the down bank is not
/// mxfp4 group 32, the shared is not mxfp8, the stream is not bf16, or K is not a multiple of 32.
pub fn moeDown(sc: *dsv41.Scope, kern: Kernels, ly: *const dsv41.Layer, act: A, idx: A, x1: A, sp: *const dsv41.Split) !?A {
    if (!mlx.streamIsGpu(sc.s)) return null;
    if (mlx.getShape(act).len != 3 or mlx.getShape(idx).len != 2) return null;
    const R = dims(act, 0);
    const topk = dims(idx, 1);
    if (dims(act, 1) != topk + 1 or dims(idx, 0) != R) return null;
    if (mlx.mlx_array_dtype(act) != .bfloat16 or mlx.mlx_array_dtype(idx) != .uint32) return null;
    const d = downArgs(ly, R, dims(act, 2), topk, x1, sp, max_rows) orelse return null;
    return try runDown(sc, kern, R, d.k, d.n, d.hc, d.nc, topk, act, d.w, d.s, d.sw, d.ss, idx, x1, sp.post, sp.comb);
}

/// A down call both launches serve over `R` rows of `topk + 1` slots `k` wide: the output width, hc, columns a
/// threadgroup (`downCols`) and the banks they bind.
const Down = struct { k: usize, n: usize, hc: usize, nc: usize, w: A, s: A, sw: A, ss: A };

/// `moeDown`'s checks at up to `cap` rows.
fn downArgs(ly: *const dsv41.Layer, R: usize, K: usize, topk: usize, x1: A, sp: *const dsv41.Split, cap: usize) ?Down {
    const down = if (ly.experts.views) |v| &v[1] else &ly.experts.down;
    const shared = &ly.shared[2];
    if (mlx.getShape(x1).len != 3 or down.w.ctx == null or shared.w.ctx == null) return null;
    const N = dims(x1, 2);
    const hc = dims(x1, 1);
    if (R < 1 or R > cap or dims(x1, 0) != R or topk < 1 or topk > 16 or hc < 1 or hc > 32) return null;
    if (K == 0 or K % 32 != 0 or sp.post.ctx == null or sp.comb.ctx == null) return null;
    if (down.qp.mode != .mxfp4 or down.qp.bits != 4 or down.qp.group_size != 32 or down.s.ctx == null or down.b.ctx != null) return null;
    if (shared.qp.mode != .mxfp8 or shared.qp.bits != 8 or shared.qp.group_size != 32 or shared.s.ctx == null) return null;
    if (mlx.mlx_array_dtype(x1) != .bfloat16) return null;
    if (mlx.mlx_array_dtype(down.w) != .uint32 or mlx.mlx_array_dtype(down.s) != .uint8 or mlx.mlx_array_dtype(shared.w) != .uint32 or mlx.mlx_array_dtype(shared.s) != .uint8) return null;
    if (mlx.mlx_array_dtype(sp.post) != .float32 or mlx.mlx_array_dtype(sp.comb) != .float32 or mlx.mlx_array_size(sp.post) != R * hc or mlx.mlx_array_size(sp.comb) != R * hc * hc) return null;
    if (mlx.getShape(down.w).len != 3 or mlx.getShape(down.s).len != 3 or dims(down.w, 1) != N or dims(down.w, 2) != K / 8 or dims(down.s, 1) != N or dims(down.s, 2) != K / 32) return null;
    if (mlx.getShape(shared.w).len != 2 or mlx.getShape(shared.s).len != 2 or dims(shared.w, 0) != N or dims(shared.w, 1) != K / 4 or dims(shared.s, 0) != N or dims(shared.s, 1) != K / 32) return null;
    const nc = downCols(K, N, hc) orelse return null;
    return .{ .k = K, .n = N, .hc = hc, .nc = nc, .w = down.w, .s = down.s, .sw = shared.w, .ss = shared.s };
}

/// The down launch over arrays already checked, `nc` from `downCols`.
pub fn runDown(sc: *dsv41.Scope, kern: Kernels, R: usize, K: usize, N: usize, hc: usize, nc: usize, topk: usize, act: A, w: A, scales: A, sw: A, sscales: A, idx: A, x1: A, post: A, comb: A) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const shape = [_]c_int{ ci(R), ci(hc), ci(N) };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, shape.len, .bfloat16));
    const tg = 32 * (topk + 1);
    // The deal's column groups a threadgroup where they cut the columns evenly, else one.
    const np: usize = if (kern.down_np > 1 and N % (nc * kern.down_np) == 0 and kern.down_np * nc * (topk + 1) <= 4096) kern.down_np else 1;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(N / (nc * np) * tg), ci(R), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    inline for (.{ .{ "K", K }, .{ "N", N }, .{ "TOPK", topk }, .{ "HC", hc }, .{ "NC", nc }, .{ "NP", np } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const ins = [_]A{ act, w, scales, sw, sscales, idx, x1, post, comb };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern.down, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// A tensor rank's MoE rows `[R, dim]` (bf16 parts) on the launches or, given a deal, on the twin (the same words): the
/// down's hc expand over `unit` (one copy, no residual, a unit post) is the MoE output itself. Null where they decline.
pub fn fused(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, kern: Kernels, ly: *const dsv41.Layer, h: A, idx: A, wts: A, unit: *const dsv41.Split, twin: ?Tune) !?A {
    const y = if (twin) |t| try moeTwinTuned(sc, m, kern, ly, h, idx, wts, unit.pre, unit, t) else blk: {
        const act = try moeUp(sc, m, kern, ly, h, idx, wts) orelse return null;
        break :blk try moeDown(sc, kern, ly, act, idx, unit.pre, unit);
    };
    return try sc.reshape(y orelse return null, &.{ ci(dims(h, 0)), ci(dims(h, 1)) });
}

/// The most experts a bank may hold for the twin's plan (its threadgroup keeps a word an expert).
const twin_experts = 1024;

/// `moeDown(moeUp(h2), x1, sp)` over up to `twin_rows` rows, each row's words those of its own launch: the routes
/// planned expert-major, gate/up and down passes that read each routed expert of the call's union once, then the
/// sum of each row's slots and the hc expand. Null where the launches decline the layer or the shape.
pub fn moeTwin(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, kern: Kernels, ly: *const dsv41.Layer, h2: A, idx: A, wts: A, x1: A, sp: *const dsv41.Split) !?A {
    return moeTwinTuned(sc, m, kern, ly, h2, idx, wts, x1, sp, twin_tune);
}

/// `moeTwin` dealt as `t` says.
pub fn moeTwinTuned(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, kern: Kernels, ly: *const dsv41.Layer, h2: A, idx: A, wts: A, x1: A, sp: *const dsv41.Split, t: Tune) !?A {
    if (!mlx.streamIsGpu(sc.s)) return null;
    const g = upArgs(m, ly, h2, idx, wts, twin_rows) orelse return null;
    const d = downArgs(ly, g.rows, g.n, g.topk, x1, sp, twin_rows) orelse return null;
    const bank = ly.experts.down.w;
    if (g.experts > twin_experts or bank.ctx == null or dims(bank, 0) != g.experts) return null;
    const plan = try runTwinPlan(sc, kern, idx, g.rows, g.topk, g.experts, t);
    const act = try runTwinUp(sc, kern, g, h2, idx, wts, plan, t);
    const down_plan = if (t.dplan and g.rows >= t.dfrom) try runTwinPlan(sc, kern, idx, g.rows, g.topk, g.experts, downTune(t, g.rows)) else plan;
    const parts = try runTwinDown(sc, kern, d, g, act, idx, down_plan, t);
    return try runTwinSum(sc, kern, g.rows, g.topk, d.n, d.hc, parts, x1, sp.post, sp.comb);
}

/// Threadgroups a twin pass takes `per` items an entry over: the plan's entries (at most one an expert, or with `split`
/// one a pass) and the shared expert's items, eight simdgroups a threadgroup, up to `t.groups`; the simdgroups take
/// the items in turn.
pub fn twinGroups(rows: usize, topk: usize, experts: usize, per: usize, t: Tune) usize {
    const sgs: usize = t.tg / 32;
    const slots = rows * topk;
    const entries = if (t.split) @min(slots, experts + slots / spanOf(t)) else @min(experts, slots);
    const shared = if (t.probe_no_shared) 0 else if (t.split) (rows + t.sharedRows() - 1) / t.sharedRows() else 1;
    return @max(1, @min(t.groups, ((entries + shared) * per + sgs - 1) / sgs));
}

/// `want` where `n` splits into blocks of `want` x `unit` columns, else 1.
pub fn twinCols(n: usize, unit: usize, want: usize) usize {
    return if (n % (want * unit) == 0) want else 1;
}

/// Words of the twin's plan of `rows` x `topk` routes (`dec_moe_fp4_twin_plan.metal`).
pub fn planWords(rows: usize, topk: usize) usize {
    return 2 + 2 * rows * topk;
}

/// How the plan cuts an expert's slots into entries: runs of `span`, or with `even` near-equal entries of at most
/// `span`; an expert of at most `one` slots is one entry.
pub const Cut = struct { span: usize, even: bool = false, one: usize = 0 };

/// A deal's cut: a pass's slots an entry with `split`, else an expert's.
fn planCut(topk: usize, t: Tune) Cut {
    return if (t.split) .{ .span = spanOf(t), .even = t.even, .one = t.one } else .{ .span = twin_rows * topk };
}

fn spanOf(t: Tune) usize {
    return if (t.span != 0) t.span else t.rg;
}

/// `t` as the down pass reads it: its own slots a pass over the plan's entries, the shared passes as the deal says.
fn downTune(t: Tune, rows: usize) Tune {
    var d = t;
    d.span = @intCast(spanOf(t));
    d.srg = if (t.dsrg != 0 and rows >= t.dfrom) t.dsrg else @intCast(t.sharedRows());
    if (t.drg != 0) d.rg = t.drg;
    if (t.dplan and rows >= t.dfrom) {
        d.span = d.rg;
        d.even = false;
        d.one = 0;
    }
    return d;
}

const Tpl = struct { [*:0]const u8, usize };

/// One launch of a twin kernel: its inputs in order, one output, the template ints in order, then T = bf16 if `typed`.
fn twinLaunch(sc: *dsv41.Scope, k: mlx.mlx_fast_metal_kernel, ins: []const A, shape: []const c_int, dt: mlx.mlx_dtype, grid: [2]usize, tg: usize, ints: []const Tpl, typed: bool) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, shape.ptr, shape.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(grid[0]), ci(grid[1]), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    for (ints) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    if (typed) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// The twin's plan of `idx` `[rows, topk]` (ids below `experts`): `planWords` u32.
pub fn runTwinPlan(sc: *dsv41.Scope, kern: Kernels, idx: A, rows: usize, topk: usize, experts: usize, t: Tune) !A {
    const shape = [_]c_int{ci(planWords(rows, topk))};
    const cut = planCut(topk, t);
    return twinLaunch(sc, kern.twin_plan, &.{idx}, &shape, .uint32, .{ plan_threads, 1 }, plan_threads, &.{ .{ "E", experts }, .{ "TOPK", topk }, .{ "NMAX", twin_rows * topk }, .{ "TPG", plan_threads }, .{ "SPAN", cut.span }, .{ "FAST", @intFromBool(t.plan) }, .{ "ONE", cut.one }, .{ "EVEN", @intFromBool(cut.even) } }, false);
}

/// The twin's gate/up over a call `upArgs` checked: `moeUp`'s output.
pub fn runTwinUp(sc: *dsv41.Scope, kern: Kernels, g: Up, x: A, idx: A, wts: A, plan: A, t: Tune) !A {
    const shape = [_]c_int{ ci(g.rows), ci(g.topk + 1), ci(g.n) };
    const cs = twinCols(g.n, 1, t.cs);
    const groups = twinGroups(g.rows, g.topk, g.experts, g.n / cs, t);
    return twinLaunch(sc, kern.twin_up, &.{ x, g.w, g.s, g.sw, g.ss, idx, wts, kern.lim, plan }, &shape, .bfloat16, .{ groups * t.tg, 1 }, t.tg, &.{ .{ "K", g.k }, .{ "N", g.n }, .{ "TOPK", g.topk }, .{ "RG", t.rg }, .{ "CS", cs }, .{ "SPLIT", @intFromBool(t.split) }, .{ "SHARED", @intFromBool(!t.probe_no_shared) }, .{ "SRG", t.sharedRows() }, .{ "PAIR", t.pair }, .{ "PE", t.close } }, true);
}

/// The twin's down sums `[rows * (topk + 1), N]` f32 over `act` (`[rows, topk + 1, K]`), each where the launch adds it.
pub fn runTwinDown(sc: *dsv41.Scope, kern: Kernels, d: Down, g: Up, act: A, idx: A, plan: A, tune: Tune) !A {
    const t = downTune(tune, g.rows);
    const shape = [_]c_int{ ci(g.rows * (g.topk + 1)), ci(d.n) };
    const dc = twinCols(d.n, d.nc, t.dc);
    const groups = twinGroups(g.rows, g.topk, g.experts, d.n / (d.nc * dc), t);
    return twinLaunch(sc, kern.twin_down, &.{ act, d.w, d.s, d.sw, d.ss, idx, plan }, &shape, .float32, .{ groups * t.tg, 1 }, t.tg, &.{ .{ "K", d.k }, .{ "N", d.n }, .{ "TOPK", g.topk }, .{ "NC", d.nc }, .{ "DC", dc }, .{ "RG", t.rg }, .{ "SPLIT", @intFromBool(t.split) }, .{ "SWIDE", @intFromBool(t.sdw and d.n / (d.nc * dc) % 2 == 0) }, .{ "SHARED", @intFromBool(!t.probe_no_shared) }, .{ "SRG", t.sharedRows() }, .{ "MIX", t.dmix }, .{ "TH", t.dth }, .{ "LD", @intFromBool(t.dld) } }, true);
}

/// The down launch's close over the twin's `parts`: `[rows, hc, n]`.
pub fn runTwinSum(sc: *dsv41.Scope, kern: Kernels, rows: usize, topk: usize, n: usize, hc: usize, parts: A, x1: A, post: A, comb: A) !A {
    const shape = [_]c_int{ ci(rows), ci(hc), ci(n) };
    return twinLaunch(sc, kern.twin_sum, &.{ parts, x1, post, comb }, &shape, .bfloat16, .{ n, rows }, @min(twin_threads, n), &.{ .{ "N", n }, .{ "TOPK", topk }, .{ "HC", hc } }, true);
}

/// The plan `dec_moe_fp4_twin_plan` writes for `ids` (`[R, topk]` row-major, each below `experts`), an expert's slots
/// cut into entries as `cut` says, into `out` (`planWords`): the host's copy the contract and the tests read.
pub fn planOf(ids: []const u32, experts: usize, cut: Cut, out: []u32) void {
    @memset(out, 0);
    var n: u32 = 0;
    var at: u32 = 0;
    for (0..experts) |e| {
        const c: u32 = @intCast(std.mem.count(u32, ids, &[_]u32{@intCast(e)}));
        const entries: u32 = if (c <= cut.one) @min(c, 1) else @intCast((c + cut.span - 1) / cut.span);
        for (0..entries) |j| {
            const k: u32 = @intCast(j);
            out[1 + n] = at + if (cut.even) k * (c / entries) + @min(k, c % entries) else k * @as(u32, @intCast(cut.span));
            n += 1;
        }
        for (ids, 0..) |id, i| if (id == e) {
            out[2 + ids.len + at] = @intCast(i);
            at += 1;
        };
    }
    out[0] = n;
    out[1 + n] = at;
}

// ── the kernel contract ──

const kc = @import("../../../sdk/testing/kernel_contract/root.zig");
const kit = @import("../../deepseek_v4/contract_kit.zig");
const cv = @import("../contract.zig");

const spec = kit.spec;
const metal = kit.metal;
const Shape = kit.Shape;
const Fill = kit.Fill;
const Sum = kit.Sum;

const adt: mlx.mlx_dtype = .bfloat16;
const TOPK = 6;
const HC = 4;
/// fp32's unit roundoff.
const u = 0x1p-24;

fn bf(v: f64) f64 {
    return spec.roundTo(.bf16, v);
}

fn depth(s: Shape) usize {
    return s.k;
}

const up_l = cv.launch("dsv41_dec_moe_fp4_up", &UP_INS, &.{"out"}, UP_SOURCE, HEADER, 0, up_threads, false);
const down_l = cv.launch("dsv41_dec_moe_fp4_down", &DOWN_INS, &.{"out"}, DOWN_SOURCE, HEADER, 4 * (TOPK + 1), 32 * (TOPK + 1), false);
const plan_l = cv.launch("dsv41_dec_moe_fp4_twin_plan", &TWIN_PLAN_INS, &.{"plan"}, TWIN_PLAN_SOURCE, "", 4 * (twin_rows * 16 + twin_experts) + 12 * twin_experts + 8 * (plan_threads / 32), plan_threads, false);
const twin_up_l = cv.launch("dsv41_dec_moe_fp4_twin_up", &TWIN_UP_INS, &.{"out"}, TWIN_UP_SOURCE, TWIN_HEADER, 0, twin_threads, false);
const twin_down_l = cv.launch("dsv41_dec_moe_fp4_twin_down", &TWIN_DOWN_INS, &.{"parts"}, TWIN_DOWN_SOURCE, TWIN_HEADER, 0, twin_threads, false);
const sum_l = cv.launch("dsv41_dec_moe_fp4_twin_sum", &TWIN_SUM_INS, &.{"out"}, TWIN_SUM_SOURCE, "", 0, twin_threads, false);

/// e2m1 magnitudes by code bits 0..2; bit 3 is the sign.
const e2m1 = [8]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };

/// The code of the integer magnitude `c` (1, 2, 3, 4 or 6: the e2m1 values that are integers).
fn intCode(c: u32) u32 {
    return switch (c) {
        1 => 2,
        2 => 4,
        3 => 5,
        4 => 6,
        else => 7,
    };
}

/// An mxfp4 operand of rows `lead..` x K as the kernel binds it: words (eight 4-bit codes, the first in the low nibble)
/// and e8m0 scales, both held as integer-valued float64.
const Fp4 = struct {
    w: []f64,
    s: []f64,
    k: usize,

    fn add(c: anytype, lead: []const usize, K: usize) !Fp4 {
        var wd: [3]usize = undefined;
        @memcpy(wd[0..lead.len], lead);
        var sd = wd;
        wd[lead.len] = K / 8;
        sd[lead.len] = K / 32;
        return .{ .w = try c.add(.uint32, wd[0 .. lead.len + 1]), .s = try c.add(.uint8, sd[0 .. lead.len + 1]), .k = K };
    }

    fn rows(self: Fp4) usize {
        return self.s.len / (self.k / 32);
    }

    fn code(self: Fp4, row: usize, i: usize) u32 {
        const word: u32 = @intFromFloat(self.w[row * (self.k / 8) + i / 8]);
        return (word >> @intCast(4 * (i % 8))) & 15;
    }

    /// Row `row`'s codes written from `codes`.
    fn pack(self: Fp4, row: usize, codes: []const u32) void {
        for (0..self.k / 8) |j| {
            var word: u32 = 0;
            for (0..8) |b| word |= codes[8 * j + b] << @intCast(4 * b);
            self.w[row * (self.k / 8) + j] = @floatFromInt(word);
        }
    }

    fn weight(self: Fp4, row: usize, i: usize) f64 {
        const c = self.code(row, i);
        const v = e2m1[c & 7];
        return (if (c & 8 != 0) -v else v) * std.math.pow(f64, 2, self.s[row * (self.k / 32) + i / 32] - 127);
    }

    /// Random codes under scales near 2^-6.
    fn random(self: Fp4, rng: std.Random, scratch: std.mem.Allocator) !void {
        const codes = try scratch.alloc(u32, self.k);
        defer scratch.free(codes);
        for (0..self.rows()) |r| {
            for (codes) |*c| c.* = rng.uintLessThan(u32, 16);
            self.pack(r, codes);
        }
        for (self.s) |*e| e.* = @floatFromInt(119 + rng.uintLessThan(u32, 5));
    }

    /// Every row the same mirrored halves: integer magnitudes on the first half (1 on the first 8 entries, up to 6
    /// elsewhere), their negatives on the shuffled second (`perm`), unit scales.
    fn mirrored(self: Fp4, rng: std.Random, perm: []const usize, scratch: std.mem.Allocator) !void {
        const codes = try scratch.alloc(u32, self.k);
        defer scratch.free(codes);
        const h = self.k / 2;
        const mags = [_]u32{ 1, 2, 3, 4, 6 };
        for (0..self.rows()) |r| {
            for (0..h) |i| {
                const c = if (i < 8) intCode(1) else intCode(mags[rng.uintLessThan(usize, mags.len)]);
                codes[i] = c;
                codes[h + perm[i]] = c | 8;
            }
            self.pack(r, codes);
        }
        @memset(self.s, 127);
    }

    /// Row `r` against `x` [K]: the sum (`sum`'s accumulator) and its terms' magnitude.
    fn dot(self: Fp4, r: usize, x: []const f64, sum: Sum, t: []f64) [2]f64 {
        var mag: f64 = 0;
        for (0..self.k) |i| {
            const term = x[i] * self.weight(r, i);
            t[i] = term;
            mag += @abs(term);
        }
        return .{ sum.of(t[0..self.k]), mag };
    }
};

/// Integers 0..8 as e4m3 codes (all exact).
const int_codes = [_]u8{ 0x00, 0x38, 0x40, 0x44, 0x48, 0x4C, 0x50, 0x54, 0x58 };

fn packBytes(words: []f64, bytes: []const u8) void {
    for (words, 0..) |*w, i| w.* = @floatFromInt(std.mem.readInt(u32, bytes[4 * i ..][0..4], .little));
}

/// Row `r` input i of an mxfp8 operand (`words` of e4m3 bytes, e8m0 `exps`) as float64.
fn sharedAt(words: []const f64, exps: []const f64, r: usize, i: usize, k: usize) f64 {
    const word: u32 = @intFromFloat(words[r * (k / 4) + i / 4]);
    const byte: u8 = @truncate(word >> @intCast(8 * (i % 4)));
    return kc.host.e4m3(byte) * std.math.pow(f64, 2, exps[r * (k / 32) + i / 32] - 127);
}

/// Fills an mxfp8 operand `[rows, k]` with random bytes (the NaN code excluded) or, for `.stress`, mirrored integers.
fn fillShared(rng: std.Random, words: []f64, exps: []f64, rows: usize, K: usize, f: Fill, perm: []const usize, scratch: std.mem.Allocator) !void {
    const bytes = try scratch.alloc(u8, rows * K);
    defer scratch.free(bytes);
    switch (f) {
        .random, .nonfinite => {
            // e4m3 codes of exponent 5..9 (never the NaN code) under scales near 2^-6: weights near 0.02.
            for (bytes) |*b| b.* = @as(u8, @intCast(rng.uintLessThan(u32, 2))) << 7 | @as(u8, @intCast(5 + rng.uintLessThan(u32, 5))) << 3 | @as(u8, @intCast(rng.uintLessThan(u32, 8)));
            for (exps) |*e| e.* = @floatFromInt(120 + rng.uintLessThan(u32, 3));
        },
        .stress => {
            for (0..rows) |r| {
                const h = K / 2;
                for (0..h) |i| {
                    const c: u8 = if (i < 8) 1 else @intCast(rng.intRangeAtMost(u32, 1, 8));
                    bytes[r * K + i] = int_codes[c];
                    bytes[r * K + h + perm[i]] = int_codes[c] | 0x80;
                }
            }
            @memset(exps, 127);
        },
    }
    packBytes(words, bytes);
}

/// The block's gate/up half: `rows` decode rows over `Params.experts` routed mxfp4 experts plus the shared mxfp8 expert.
const UpK = struct {
    /// `deal`: the twin's deal (`deals`), read by `TwinUpK` alone.
    pub const Params = struct { experts: usize = 8, lim: f64 = 10, deal: usize = 0 };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.rows > max_rows or s.n == 0 or s.k == 0 or s.k % 1024 != 0 or p.experts < TOPK or p.experts > 64) return null;
        var g = metal.Geometry{ .grid = .{ ci(32 * s.n * (TOPK * s.rows + 1)), 1, 1 }, .tg = .{ up_threads, 1, 1 } };
        g.out(&.{ ci(s.rows), TOPK + 1, ci(s.n) }, adt);
        g.int("R", s.rows);
        g.int("K", s.k);
        g.int("N", s.n);
        g.int("TOPK", TOPK);
        g.dtype("T", adt);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const p = k.p;
        const R = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const x = try k.add(adt, &.{ R, K });
        const routed = try Fp4.add(k, &.{ p.experts, 2 * N }, K);
        const sw = try k.add(.uint32, &.{ 2 * N, K / 4 });
        const ss = try k.add(.uint8, &.{ 2 * N, K / 32 });
        const inds = try k.add(.uint32, &.{ R, TOPK });
        const wts = try k.add(.float32, &.{ R, TOPK });
        const lim = try k.add(.float32, &.{1});
        kit.uniform(rng, x, -2, 2);
        kit.uniform(rng, wts, 0.05, 0.5);
        lim[0] = p.lim;
        for (0..R) |row| {
            var pool: [64]usize = undefined;
            for (pool[0..p.experts], 0..) |*e, i| e.* = i;
            rng.shuffle(usize, pool[0..p.experts]);
            for (0..TOPK) |j| inds[row * TOPK + j] = @floatFromInt(pool[j]);
        }
        const perm = try k.scratch().alloc(usize, K / 2);
        defer k.scratch().free(perm);
        switch (f) {
            .random, .nonfinite => {
                try routed.random(rng, k.scratch());
                try fillShared(rng, sw, ss, 2 * N, K, f, perm, k.scratch());
                if (f == .nonfinite) kit.plantRows(x, R, K);
            },
            .stress => {
                cv.mirroredX(rng, x[0..K], perm);
                for (1..R) |row| mirrorRow(rng, x[row * K ..][0..K], perm);
                try routed.mirrored(rng, perm, k.scratch());
                try fillShared(rng, sw, ss, 2 * N, K, f, perm, k.scratch());
            },
        }
    }

    /// The mirrored x row for the same `perm` as the banks (x[h + perm[i]] = x[i] + 1 on the first 8, else x[i]).
    fn mirrorRow(rng: std.Random, x: []f64, perm: []const usize) void {
        const h = x.len / 2;
        for (0..h) |i| {
            x[i] = @floatFromInt(rng.intRangeAtMost(i32, 1, 64));
            x[h + perm[i]] = x[i] + @as(f64, if (i < 8) 1 else 0);
        }
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * (TOPK + 1) * s.n;
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const R = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const routed: Fp4 = .{ .w = k.in(1), .s = k.in(2), .k = K };
        const t = try k.scratch().alloc(f64, K);
        defer k.scratch().free(t);
        const lim = k.in(7)[0];
        for (0..R) |row| for (0..TOPK + 1) |j| for (0..N) |c| {
            const x = k.in(0)[row * K ..][0..K];
            var g: [2]f64 = undefined;
            var up: [2]f64 = undefined;
            var wt: f64 = 1;
            if (j < TOPK) {
                const e: usize = @intFromFloat(k.in(5)[row * TOPK + j]);
                g = routed.dot(e * 2 * N + c, x, sum, t);
                up = routed.dot(e * 2 * N + N + c, x, sum, t);
                wt = k.in(6)[row * TOPK + j];
            } else {
                g = sharedDot(k, c, x, sum, t);
                up = sharedDot(k, N + c, x, sum, t);
            }
            const gt = bf(g[0]);
            const ut = bf(up[0]);
            const gc = kit.minN(gt, lim);
            const uc = if (std.math.isNan(ut)) kit.nan else std.math.clamp(ut, -lim, lim);
            const sig = 1 / (1 + @exp(-gc));
            const o = (row * (TOPK + 1) + j) * N + c;
            out[o] = gc * sig * uc * wt;
            // Each sum's error (and its bf16 rounding) reaches y scaled by y's slope in it.
            const slope_g = @abs(sig * (1 + gc * (1 - sig)) * uc * wt);
            mag[o] = (g[1] + @abs(g[0]) * 0x1p-8 / spec.gamma(@floatFromInt(K), u)) * slope_g * 2 + (up[1] + @abs(up[0]) * 0x1p-8 / spec.gamma(@floatFromInt(K), u)) * @abs(gc * sig * wt) * 2;
        };
    }

    /// Row `r` of the shared bank against `x`: the sum and its terms' magnitude.
    fn sharedDot(k: anytype, r: usize, x: []const f64, sum: Sum, t: []f64) [2]f64 {
        var mag: f64 = 0;
        for (0..k.shape.k) |i| {
            const w = sharedAt(k.in(3), k.in(4), r, i, k.shape.k);
            t[i] = x[i] * w;
            mag += @abs(x[i] * w);
        }
        return .{ sum.of(t[0..k.shape.k]), mag };
    }
};

/// The block's down half: `rows` decode rows over `Params.experts` routed mxfp4 experts plus the shared mxfp8 expert, y
/// rounded to bf16 once, then the hc expand.
const DownK = struct {
    /// `deal`: the twin's deal (an index into `deals`; the launch ignores it).
    pub const Params = struct { experts: usize = 8, deal: usize = 0 };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows < 1 or s.rows > max_rows or s.n == 0 or s.k == 0 or s.k % 32 != 0 or p.experts < TOPK or p.experts > 64) return null;
        const nc = downCols(s.k, s.n, HC) orelse return null;
        const tg = 32 * (TOPK + 1);
        var g = metal.Geometry{ .grid = .{ ci(s.n / nc * tg), ci(s.rows), 1 }, .tg = .{ tg, 1, 1 } };
        g.out(&.{ ci(s.rows), HC, ci(s.n) }, adt);
        g.int("K", s.k);
        g.int("N", s.n);
        g.int("TOPK", TOPK);
        g.int("HC", HC);
        g.int("NC", nc);
        g.int("NP", 1);
        g.dtype("T", adt);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        try fillSlots(k, f, rng);
        const R = k.shape.rows;
        const N = k.shape.n;
        const res = try k.add(adt, &.{ R, HC, N });
        const post = try k.add(.float32, &.{ R, HC });
        const comb = try k.add(.float32, &.{ R, HC, HC });
        kit.uniform(rng, res, -3, 3);
        kit.uniform(rng, post, 0, 2);
        kit.uniform(rng, comb, 0, 0.5);
        if (f == .stress) {
            // Post 1, comb 0: the output is the summed dots, exact.
            @memset(post, 1);
            @memset(comb, 0);
        }
    }

    /// The slots' activations, the banks and the routes (inputs 0..5) over `Params.experts` experts.
    fn fillSlots(k: anytype, f: Fill, rng: std.Random) !void {
        const p = k.p;
        const R = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const x = try k.add(adt, &.{ R, TOPK + 1, K });
        const routed = try Fp4.add(k, &.{ p.experts, N }, K);
        const sw = try k.add(.uint32, &.{ N, K / 4 });
        const ss = try k.add(.uint8, &.{ N, K / 32 });
        const inds = try k.add(.uint32, &.{ R, TOPK });
        kit.uniform(rng, x, -2, 2);
        // Distinct experts in a row; rows may share them.
        for (0..R) |r| {
            var used: [64]bool = @splat(false);
            for (inds[r * TOPK ..][0..TOPK]) |*v| {
                var e = rng.uintLessThan(usize, p.experts);
                while (used[e]) e = (e + 1) % p.experts;
                used[e] = true;
                v.* = @floatFromInt(e);
            }
        }
        const perm = try k.scratch().alloc(usize, K / 2);
        defer k.scratch().free(perm);
        switch (f) {
            .random, .nonfinite => {
                try routed.random(rng, k.scratch());
                try fillShared(rng, sw, ss, N, K, f, perm, k.scratch());
                if (f == .nonfinite) kit.plantRows(x, R * (TOPK + 1), K);
            },
            .stress => {
                // Every slot's activations the same mirrored halves.
                cv.mirroredX(rng, x[0..K], perm);
                for (1..R * (TOPK + 1)) |i| @memcpy(x[i * K ..][0..K], x[0..K]);
                try routed.mirrored(rng, perm, k.scratch());
                try fillShared(rng, sw, ss, N, K, f, perm, k.scratch());
            },
        }
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * HC * s.n;
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const R = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const routed: Fp4 = .{ .w = k.in(1), .s = k.in(2), .k = K };
        const t = try k.scratch().alloc(f64, K);
        defer k.scratch().free(t);
        // y's one bf16 rounding, as a sum error: gamma(K) of the terms' magnitude covers an eighth-bit of the sum.
        const flip = 0x1p-8 / spec.gamma(@floatFromInt(K), u);
        var parts: [TOPK + 1]f64 = undefined;
        for (0..R) |r| for (0..N) |d| {
            var m: f64 = 0;
            for (&parts, 0..) |*part, s| {
                const q = slotDot(k, routed, r, s, d, sum, t);
                part.* = q[0];
                m += q[1];
            }
            const tot = sum.of(&parts);
            const y = bf(tot);
            m += (@abs(tot) + @abs(y)) * flip;
            for (0..HC) |i| {
                const po = k.in(7)[r * HC + i];
                var acc = po * y;
                var cm: f64 = 0;
                for (0..HC) |j| {
                    const term = k.in(8)[(r * HC + j) * HC + i] * k.in(6)[(r * HC + j) * N + d];
                    acc += term;
                    cm += @abs(term);
                }
                out[(r * HC + i) * N + d] = acc;
                mag[(r * HC + i) * N + d] = @abs(po) * m + cm;
            }
        };
    }

    /// Slot s of row r through output column d (s < TOPK its pick's expert, s = TOPK the shared): the sum and its
    /// terms' magnitude.
    fn slotDot(k: anytype, routed: Fp4, r: usize, s: usize, d: usize, sum: Sum, t: []f64) [2]f64 {
        const N = k.shape.n;
        const K = k.shape.k;
        const x = k.in(0)[(r * (TOPK + 1) + s) * K ..][0..K];
        if (s < TOPK) return routed.dot(@as(usize, @intFromFloat(k.in(5)[r * TOPK + s])) * N + d, x, sum, t);
        var mag: f64 = 0;
        for (0..K) |i| {
            t[i] = x[i] * sharedAt(k.in(3), k.in(4), d, i, K);
            mag += @abs(t[i]);
        }
        return .{ sum.of(t[0..K]), mag };
    }
};

/// The twin's plan as a host input after a test type's routes (input 5, `[R, TOPK]`).
fn addPlan(k: anytype, experts: usize) !void {
    const R = k.shape.rows;
    const ids = try k.scratch().alloc(u32, R * TOPK);
    defer k.scratch().free(ids);
    for (ids, k.in(5)) |*id, v| id.* = @intFromFloat(v);
    const words = try k.scratch().alloc(u32, planWords(R, TOPK));
    defer k.scratch().free(words);
    planOf(ids, experts, planCut(TOPK, twin_tune), words);
    for (try k.add(.uint32, &.{words.len}), words) |*o, w| o.* = @floatFromInt(w);
}

/// The plan: shape rows = R, n = experts, k = picks a row; entries of `Params.span` slots (0: an expert's); exact
/// against `planOf`.
const TwinPlanK = struct {
    pub const Params = struct { span: usize = 0, fast: bool = false, even: bool = false, one: usize = 0 };

    fn cut(p: Params, s: Shape) Cut {
        return .{ .span = if (p.span == 0) twin_rows * s.k else p.span, .even = p.even, .one = p.one };
    }

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows < 1 or s.rows > twin_rows or s.n < 1 or s.n > twin_experts or s.k < 1 or s.k > 16) return null;
        var g = metal.Geometry{ .grid = .{ plan_threads, 1, 1 }, .tg = .{ plan_threads, 1, 1 } };
        g.out(&.{ci(planWords(s.rows, s.k))}, .uint32);
        g.int("E", s.n);
        g.int("TOPK", s.k);
        g.int("NMAX", twin_rows * s.k);
        g.int("TPG", plan_threads);
        g.int("SPAN", cut(p, s).span);
        g.int("FAST", @intFromBool(p.fast));
        g.int("ONE", p.one);
        g.int("EVEN", @intFromBool(p.even));
        return g;
    }

    pub fn fill(k: anytype, _: Fill, rng: std.Random) !void {
        const ids = try k.add(.uint32, &.{ k.shape.rows, k.shape.k });
        // Half the picks on the last expert: long runs of one expert beside singletons.
        for (ids) |*id| id.* = @floatFromInt(if (rng.boolean()) k.shape.n - 1 else rng.uintLessThan(usize, k.shape.n));
    }

    pub fn count(_: Params, s: Shape) usize {
        return planWords(s.rows, s.k);
    }

    pub fn compute(k: anytype, out: []f64, _: []f64, _: Sum) !void {
        const ids = try k.scratch().alloc(u32, k.in(0).len);
        defer k.scratch().free(ids);
        for (ids, k.in(0)) |*id, v| id.* = @intFromFloat(v);
        const words = try k.scratch().alloc(u32, out.len);
        defer k.scratch().free(words);
        planOf(ids, k.shape.n, cut(k.p, k.shape), words);
        for (out, words) |*o, w| o.* = @floatFromInt(w);
    }

    pub fn check(k: anytype, _: spec.Gate) !?[]const u8 {
        const want = try k.scratch().alloc(f64, count(k.p, k.shape));
        defer k.scratch().free(want);
        try compute(k, want, &.{}, .{});
        const got = std.mem.bytesAsSlice(u32, k.rig.outputBytes());
        for (want, got, 0..) |w, v, i| if (v != @as(u32, @intFromFloat(w)))
            return try std.fmt.bufPrint(&k.msg, "word {d} is {d}, expected {d}", .{ i, v, w });
        return null;
    }
};

/// The twin's gate/up: `UpK`'s inputs and formula plus the plan, up to `twin_rows` rows; its bytes are the launch's
/// over slices of `max_rows` rows.
const TwinUpK = struct {
    pub const Params = UpK.Params;

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.rows > twin_rows or s.n == 0 or s.k == 0 or s.k % 1024 != 0 or p.experts < TOPK or p.experts > 64) return null;
        const t = deals[p.deal].t;
        const cs = twinCols(s.n, 1, t.cs);
        var g = metal.Geometry{ .grid = .{ ci(twinGroups(s.rows, TOPK, p.experts, s.n / cs, t) * t.tg), 1, 1 }, .tg = .{ t.tg, 1, 1 } };
        g.out(&.{ ci(s.rows), TOPK + 1, ci(s.n) }, adt);
        g.int("K", s.k);
        g.int("N", s.n);
        g.int("TOPK", TOPK);
        g.int("RG", t.rg);
        g.int("CS", cs);
        g.int("SPLIT", @intFromBool(t.split));
        g.int("SHARED", 1);
        g.int("SRG", t.sharedRows());
        g.int("PAIR", t.pair);
        g.int("PE", t.close);
        g.dtype("T", adt);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        try UpK.fill(k, f, rng);
        try addPlan(k, k.p.experts);
    }

    pub const count = UpK.count;
    pub const compute = UpK.compute;

    pub fn replaced(k: anytype) ![]const u8 {
        const kern = try build(@floatCast(k.p.lim));
        defer kern.deinit();
        var sc = dsv41.Scope.init(k.scratch(), k.rig.stream());
        defer sc.deinit();
        const R = k.shape.rows;
        var parts: [twin_rows / max_rows + 1]A = undefined;
        var n: usize = 0;
        var lo: usize = 0;
        while (lo < R) : (lo += max_rows) {
            const hi = @min(R, lo + max_rows);
            const a = k.args;
            parts[n] = try runUp(&sc, kern, hi - lo, k.shape.k, k.shape.n, TOPK, try sc.slice(a[0], 0, lo, hi), a[1], a[2], a[3], a[4], try sc.slice(a[5], 0, lo, hi), try sc.slice(a[6], 0, lo, hi));
            n += 1;
        }
        return k.rig.bytesOf(&.{if (n == 1) parts[0] else try sc.concat(parts[0..n], 0)});
    }
};

/// The twin's down sums: `DownK`'s slots and banks plus the plan; output each slot's f32 sum `[R * (TOPK + 1), N]`.
const TwinDownK = struct {
    pub const Params = DownK.Params;

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows < 1 or s.rows > twin_rows or s.n == 0 or s.k == 0 or s.k % 32 != 0 or p.experts < TOPK or p.experts > 64) return null;
        const nc = downCols(s.k, s.n, HC) orelse return null;
        const t = downTune(deals[p.deal].t, s.rows);
        const dc = twinCols(s.n, nc, t.dc);
        var g = metal.Geometry{ .grid = .{ ci(twinGroups(s.rows, TOPK, p.experts, s.n / (nc * dc), t) * t.tg), 1, 1 }, .tg = .{ t.tg, 1, 1 } };
        g.out(&.{ ci(s.rows * (TOPK + 1)), ci(s.n) }, .float32);
        g.int("K", s.k);
        g.int("N", s.n);
        g.int("TOPK", TOPK);
        g.int("NC", nc);
        g.int("DC", dc);
        g.int("RG", t.rg);
        g.int("SPLIT", @intFromBool(t.split));
        g.int("SWIDE", @intFromBool(t.sdw and s.n / (nc * dc) % 2 == 0));
        g.int("SHARED", 1);
        g.int("SRG", t.sharedRows());
        g.int("MIX", t.dmix);
        g.int("TH", t.dth);
        g.int("LD", @intFromBool(t.dld));
        g.dtype("T", adt);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        try DownK.fillSlots(k, f, rng);
        try addPlan(k, k.p.experts);
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * (TOPK + 1) * s.n;
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const N = k.shape.n;
        const routed: Fp4 = .{ .w = k.in(1), .s = k.in(2), .k = k.shape.k };
        const t = try k.scratch().alloc(f64, k.shape.k);
        defer k.scratch().free(t);
        for (0..k.shape.rows) |r| for (0..TOPK + 1) |s| for (0..N) |d| {
            const q = DownK.slotDot(k, routed, r, s, d, sum, t);
            out[(r * (TOPK + 1) + s) * N + d] = q[0];
            mag[(r * (TOPK + 1) + s) * N + d] = q[1];
        };
    }
};

fn sumDepth(s: Shape) usize {
    return s.k + HC;
}

/// The twin's close: each row's `k` = TOPK + 1 f32 slot sums added in order, rounded to bf16, then the hc expand.
const TwinSumK = struct {
    pub const Params = struct {};

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        if (s.rows < 1 or s.rows > twin_rows or s.n == 0 or s.k != TOPK + 1) return null;
        var g = metal.Geometry{ .grid = .{ ci(s.n), ci(s.rows), 1 }, .tg = .{ ci(@min(twin_threads, s.n)), 1, 1 } };
        g.out(&.{ ci(s.rows), HC, ci(s.n) }, adt);
        g.int("N", s.n);
        g.int("TOPK", TOPK);
        g.int("HC", HC);
        g.dtype("T", adt);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const R = k.shape.rows;
        const N = k.shape.n;
        const parts = try k.add(.float32, &.{ R * (TOPK + 1), N });
        const res = try k.add(adt, &.{ R, HC, N });
        const post = try k.add(.float32, &.{ R, HC });
        const comb = try k.add(.float32, &.{ R, HC, HC });
        kit.uniform(rng, parts, -2, 2);
        kit.uniform(rng, res, -3, 3);
        kit.uniform(rng, post, 0, 2);
        kit.uniform(rng, comb, 0, 0.5);
        switch (f) {
            .random => {},
            .nonfinite => kit.plantRows(parts, R * (TOPK + 1), N),
            .stress => {
                // Odd a, c past 2^13: slots a, 1 - a, c, 1 - c and zeros add to 2 in fp32 in any order; fp16 and bf16
                // round each to a multiple of 8, so their sums land on another multiple of 8.
                for (0..R) |r| for (0..N) |d| {
                    const a: f64 = @floatFromInt(8193 + 2 * rng.uintLessThan(u32, 4000));
                    const c: f64 = @floatFromInt(8193 + 2 * rng.uintLessThan(u32, 4000));
                    const slots = [TOPK + 1]f64{ a, 1 - a, c, 1 - c, 0, 0, 0 };
                    for (slots, 0..) |x, j| parts[(r * (TOPK + 1) + j) * N + d] = x;
                };
                @memset(post, 1);
                @memset(comb, 0);
            },
        }
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * HC * s.n;
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const N = k.shape.n;
        const flip = 0x1p-8 / spec.gamma(@floatFromInt(sumDepth(k.shape)), u);
        var t: [TOPK + 1]f64 = undefined;
        for (0..k.shape.rows) |r| for (0..N) |d| {
            var m: f64 = 0;
            for (&t, 0..) |*v, j| {
                v.* = k.in(0)[(r * (TOPK + 1) + j) * N + d];
                m += @abs(v.*);
            }
            const tot = sum.of(&t);
            const y = bf(tot);
            m += (@abs(tot) + @abs(y)) * flip;
            for (0..HC) |i| {
                const po = k.in(2)[r * HC + i];
                var acc = po * y;
                var cm: f64 = 0;
                for (0..HC) |j| {
                    const term = k.in(3)[(r * HC + j) * HC + i] * k.in(1)[(r * HC + j) * N + d];
                    acc += term;
                    cm += @abs(term);
                }
                out[(r * HC + i) * N + d] = acc;
                mag[(r * HC + i) * N + d] = @abs(po) * m + cm;
            }
        };
    }
};

/// Served shapes cut the output width to a few columns: each runs the same code at its own index; the reduction length
/// and the rows (R = 1..`max_rows`, over 8 experts so the rows share most of them) are the release's.
pub fn register(set: *kc.Set) !void {
    try kit.add(set, UpK, &up_l, .{}, .{
        .name = "dsv41 dec moe_fp4 up (mxfp4 routed + mxfp8 shared)",
        .accum = .f32,
        .depth = depth,
        .ops = 8,
        .mids = 1,
        .out = .bf16,
        .tiles = .{ .{}, .{}, .{ .size = 1024, .step = 1024, .min = 1024 } },
        .served = &.{ .{ .rows = 1, .n = 64, .k = 5120 }, .{ .rows = 3, .n = 17, .k = 5120 }, .{ .rows = max_rows, .n = 64, .k = 5120 } },
        .sums = .{ .f16 = 30, .bf16 = 30, .why = "a wrong sum's activation tends to 0, so a miss tops out near 1 / the bound" },
    });
    try kit.add(set, DownK, &down_l, .{}, .{
        .name = "dsv41 dec moe_fp4 down (mxfp4 routed + mxfp8 shared, hc expand)",
        .accum = .f32,
        .depth = depth,
        .ops = 4,
        .mids = 1,
        .out = .bf16,
        .tiles = .{ .{}, .{}, .{ .size = 32, .step = 32, .min = 32 } },
        .served = &.{ .{ .rows = 1, .n = 64, .k = 2304 }, .{ .rows = max_rows, .n = 64, .k = 2304 }, .{ .rows = 2, .n = 32, .k = 32 } },
    });
    try kit.add(set, TwinPlanK, &plan_l, .{}, .{
        .name = "dsv41 dec moe_fp4 twin plan (routes expert-major)",
        .accum = .none,
        .depth = noDepth,
        .out = .u32,
        .nan = .{ .stated = "integer routes in, integer plan out" },
        .served = &.{ .{ .rows = 16, .n = 384, .k = TOPK }, .{ .rows = 1, .n = 384, .k = TOPK }, .{ .rows = twin_rows, .n = 384, .k = TOPK }, .{ .rows = twin_rows, .n = 8, .k = TOPK }, .{ .rows = 5, .n = twin_experts, .k = 16 } },
    });
    try kit.add(set, TwinPlanK, &plan_l, .{ .span = 4 }, .{
        .name = "dsv41 dec moe_fp4 twin plan (routes in runs of 4 slots)",
        .accum = .none,
        .depth = noDepth,
        .out = .u32,
        .nan = .{ .stated = "integer routes in, integer plan out" },
        .served = &.{ .{ .rows = 16, .n = 384, .k = TOPK }, .{ .rows = twin_rows, .n = 384, .k = TOPK }, .{ .rows = twin_rows, .n = 8, .k = TOPK } },
    });
    inline for (.{ .{ 0, "dsv41 dec moe_fp4 twin plan (counts and row bits)" }, .{ 4, "dsv41 dec moe_fp4 twin plan (counts and row bits, runs of 4 slots)" } }) |f| try kit.add(set, TwinPlanK, &plan_l, .{ .span = f[0], .fast = true }, .{
        .name = f[1],
        .accum = .none,
        .depth = noDepth,
        .out = .u32,
        .nan = .{ .stated = "integer routes in, integer plan out" },
        .served = &.{ .{ .rows = 16, .n = 384, .k = TOPK }, .{ .rows = 1, .n = 384, .k = TOPK }, .{ .rows = twin_rows, .n = 384, .k = TOPK }, .{ .rows = twin_rows, .n = 8, .k = TOPK }, .{ .rows = 5, .n = twin_experts, .k = 16 }, .{ .rows = twin_rows, .n = twin_experts, .k = 16 } },
    });
    inline for (.{ .{ 4, true, 0, "dsv41 dec moe_fp4 twin plan (counts and row bits, near-equal entries of at most 4 slots)" }, .{ 3, true, 0, "dsv41 dec moe_fp4 twin plan (counts and row bits, near-equal entries of at most 3 slots)" }, .{ 2, true, 4, "dsv41 dec moe_fp4 twin plan (counts and row bits, one entry up to 4 slots, near-equal entries of 2 past it)" }, .{ 3, false, 4, "dsv41 dec moe_fp4 twin plan (counts and row bits, one entry up to 4 slots, runs of 3 past it)" } }) |f| try kit.add(set, TwinPlanK, &plan_l, .{ .span = f[0], .fast = true, .even = f[1], .one = f[2] }, .{
        .name = f[3],
        .accum = .none,
        .depth = noDepth,
        .out = .u32,
        .nan = .{ .stated = "integer routes in, integer plan out" },
        .served = &.{ .{ .rows = 16, .n = 384, .k = TOPK }, .{ .rows = 1, .n = 384, .k = TOPK }, .{ .rows = twin_rows, .n = 384, .k = TOPK }, .{ .rows = twin_rows, .n = 8, .k = TOPK } },
    });
    // The twin's rows: 1 to `twin_rows` over 8 experts, so most experts take several passes of `twin_tune.rg` slots.
    const rows_tile: spec.Tile = .{ .size = twin_tune.rg, .step = 1, .min = 1 };
    try kit.add(set, TwinUpK, &twin_up_l, .{}, .{
        .name = "dsv41 dec moe_fp4 twin up (expert-major, the launch's words a row)",
        .accum = .f32,
        .depth = depth,
        .ops = 8,
        .mids = 1,
        .out = .bf16,
        .replaces = "dsv41 dec moe_fp4 up over slices of 16 rows",
        .tiles = .{ rows_tile, .{}, .{ .size = 1024, .step = 1024, .min = 1024 } },
        .served = &.{ .{ .rows = 17, .n = 17, .k = 5120 }, .{ .rows = 1, .n = 64, .k = 5120 }, .{ .rows = twin_rows, .n = 64, .k = 5120 } },
        .sums = .{ .f16 = 30, .bf16 = 30, .why = "a wrong sum's activation tends to 0, so a miss tops out near 1 / the bound" },
    });
    try kit.add(set, TwinUpK, &twin_up_l, .{ .deal = dealIndex("m4f5-p3") }, .{
        .name = "dsv41 dec moe_fp4 twin up (a pass of 3 slots or more decodes a column's two words first)",
        .accum = .f32,
        .depth = depth,
        .ops = 8,
        .mids = 1,
        .out = .bf16,
        .replaces = "dsv41 dec moe_fp4 up over slices of 16 rows",
        .tiles = .{ rows_tile, .{}, .{ .size = 1024, .step = 1024, .min = 1024 } },
        .served = &.{ .{ .rows = 17, .n = 17, .k = 5120 }, .{ .rows = 1, .n = 64, .k = 5120 }, .{ .rows = twin_rows, .n = 64, .k = 5120 } },
        .sums = .{ .f16 = 30, .bf16 = 30, .why = "a wrong sum's activation tends to 0, so a miss tops out near 1 / the bound" },
    });
    try kit.add(set, TwinDownK, &twin_down_l, .{}, .{
        .name = "dsv41 dec moe_fp4 twin down (expert-major slot sums)",
        .accum = .f32,
        .depth = depth,
        .ops = 1,
        .out = .f32,
        .tiles = .{ rows_tile, .{}, .{ .size = 32, .step = 32, .min = 32 } },
        .served = &.{ .{ .rows = 6, .n = 64, .k = 2304 }, .{ .rows = twin_rows, .n = 64, .k = 1152 }, .{ .rows = 17, .n = 32, .k = 32 } },
    });
    try kit.add(set, TwinDownK, &twin_down_l, .{ .deal = dealIndex("sdw") }, .{
        .name = "dsv41 dec moe_fp4 twin down (the shared pass sums 4 columns a lane)",
        .accum = .f32,
        .depth = depth,
        .ops = 1,
        .out = .f32,
        .tiles = .{ rows_tile, .{}, .{ .size = 32, .step = 32, .min = 32 } },
        .served = &.{ .{ .rows = 6, .n = 64, .k = 2304 }, .{ .rows = twin_rows, .n = 64, .k = 1152 }, .{ .rows = 17, .n = 32, .k = 32 } },
    });
    try kit.add(set, TwinSumK, &sum_l, .{}, .{
        .name = "dsv41 dec moe_fp4 twin sum (slot sums, hc expand)",
        .accum = .f32,
        .depth = sumDepth,
        .ops = 2,
        .mids = 1,
        .out = .bf16,
        .served = &.{ .{ .rows = 6, .n = 5120, .k = TOPK + 1 }, .{ .rows = twin_rows, .n = 64, .k = TOPK + 1 }, .{ .rows = 3, .n = 17, .k = TOPK + 1 } },
    });
}

fn noDepth(_: Shape) usize {
    return 0;
}

// ── tests ──

const testing = std.testing;
const fixture = @import("fixture.zig");
const none: A = .{ .ctx = null };

/// A fixture layer whose routed experts are mxfp4, at the release's widths.
fn fp4Fixture(gpa: std.mem.Allocator) !*fixture.Fixture {
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 16, .ctx = 0, .experts_fp4 = true });
    const ly = fx.layer(20);
    try testing.expectEqual(params.QuantMode.mxfp4, ly.experts.gu.?.qp.mode);
    try testing.expectEqual(params.QuantMode.mxfp4, ly.experts.down.qp.mode);
    return fx;
}

/// Today's gate/up half: `routed`'s gather, clamped SwiGLU and weight, then the shared expert's quantized matmul and
/// SwiGLU: `[R, k + 1, N]`.
fn todaysUp(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, h2: A, idx: A, wts: A) !A {
    const sgu = ly.shared_gu.?;
    const rows = dims(h2, 0);
    const topk = dims(idx, 1);
    const k = dims(h2, 1);
    const n = dims(ly.experts.gu.?.w, 1) / 2;
    const xe = try moe_up.reshape(sc, h2, &.{ ci(rows), 1, 1, ci(k) });
    const gt, const up = try dsv41.gateUp(sc, &ly.experts, xe, none, idx, false);
    const routed = try moe_up.astype(sc, try moe_up.mul(sc, try dsv41.clampedSwiglu(sc, gt, up, m.cfg.dsv4_swiglu_limit), try moe_up.reshape(sc, wts, &.{ ci(rows), ci(topk), 1, 1 })), m.act);
    var y = mlx.mlx_array_new();
    const sy = try moe_up.own(sc, mlx.mlx_quantized_matmul(&y, h2, sgu.w, sgu.s, none, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", sc.s), y);
    const sh = try moe_up.astype(sc, try dsv41.clampedSwiglu(sc, try moe_up.sliceLast(sc, sy, 0, n), try moe_up.sliceLast(sc, sy, n, 2 * n), m.cfg.dsv4_swiglu_limit), m.act);
    return moe_up.concat(sc, &.{ try moe_up.reshape(sc, routed, &.{ ci(rows), ci(topk), ci(n) }), try moe_up.reshape(sc, sh, &.{ ci(rows), 1, ci(n) }) }, 1);
}

/// `bank` dequantized to f32 (`mode` with `bits`).
fn dequantF32(sc: *dsv41.Scope, w: A, s: A, bits: usize, mode: [*:0]const u8) !A {
    var d = mlx.mlx_array_new();
    return moe_up.own(sc, mlx.mlx_dequantize(&d, w, s, none, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(@intCast(bits)), mode, none, .{ .value = .float32, .has_value = true }, sc.s), d);
}

/// The gate/up activations from the dequantized banks (each expert against every row in f32, the picks and the SwiGLU
/// after): `[R, k + 1, N]`.
fn truthUp(gpa: std.mem.Allocator, sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, h2: A, ids: []const u32, wts: []const f32) ![]f32 {
    const gu = ly.experts.gu.?;
    const sgu = ly.shared_gu.?;
    const rows = dims(h2, 0);
    const topk = ids.len / rows;
    const n = dims(gu.w, 1) / 2;
    var xt = mlx.mlx_array_new();
    const x32 = try moe_up.own(sc, mlx.mlx_transpose(&xt, try moe_up.astype(sc, h2, .float32), sc.s), xt);
    var y = mlx.mlx_array_new();
    const yb = try dsv41.hostF32(try moe_up.own(sc, mlx.mlx_matmul(&y, try dequantF32(sc, gu.w, gu.s, 4, "mxfp4"), x32, sc.s), y)); // [E, 2N, R]
    defer gpa.free(yb);
    var ys = mlx.mlx_array_new();
    const yh = try dsv41.hostF32(try moe_up.own(sc, mlx.mlx_matmul(&ys, try dequantF32(sc, sgu.w, sgu.s, 8, "mxfp8"), x32, sc.s), ys)); // [2N, R]
    defer gpa.free(yh);
    const lim: f64 = m.cfg.dsv4_swiglu_limit;
    const out = try gpa.alloc(f32, rows * (topk + 1) * n);
    for (0..rows) |row| for (0..topk + 1) |j| for (0..n) |c| {
        const g: f64, const up: f64, const wt: f64 = if (j < topk) blk: {
            const e: usize = ids[row * topk + j];
            break :blk .{ yb[(e * 2 * n + c) * rows + row], yb[(e * 2 * n + n + c) * rows + row], wts[row * topk + j] };
        } else .{ yh[c * rows + row], yh[(n + c) * rows + row], 1 };
        const gc = @min(g, lim);
        const uc = std.math.clamp(up, -lim, lim);
        out[(row * (topk + 1) + j) * n + c] = @floatCast(gc / (1 + @exp(-gc)) * uc * wt);
    };
    return out;
}

test "dsv41 dec moe_fp4: gate/up over mxfp4 experts, rows 1 to a decode batch, against today's path and f32 truth" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fp4Fixture(gpa);
    defer fx.deinit();
    const m = fx.m;
    const ly = fx.layer(20);
    const kern = try build(m.cfg.dsv4_swiglu_limit);
    defer kern.deinit();
    var prng = std.Random.DefaultPrng.init(0xf04);
    const topk = ly.top_k;
    const k = m.cfg.hidden_size;
    for ([_]usize{ 1, 2, 4, 6, 7, 12, 16 }) |rows| for ([_]moe_up.Routing{ .random, .shared_all, .disjoint }) |how| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const h2 = try sc.keep(try fx.normal(&.{ ci(rows), ci(k) }, .bfloat16, 0, 1));
        var ids: [16 * 16]u32 = undefined;
        var ws: [16 * 16]f32 = undefined;
        moe_up.route(prng.random(), how, rows, topk, 16, &ids, &ws);
        const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ ci(rows), ci(topk) }, 2, .uint32));
        const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), ci(topk) }, 2, .float32));
        const got = (try moeUp(&sc, m, kern, ly, h2, idx, wts)).?;
        const want = try todaysUp(&sc, m, ly, h2, idx, wts);
        const tr = try truthUp(gpa, &sc, m, ly, h2, ids[0 .. rows * topk], ws[0 .. rows * topk]);
        defer gpa.free(tr);
        const g = try dsv41.hostF32(got);
        defer gpa.free(g);
        const w = try dsv41.hostF32(want);
        defer gpa.free(w);
        var label: [64]u8 = undefined;
        try decode.expectNoWorse(try std.fmt.bufPrint(&label, "moe_fp4 up R={d} {s}", .{ rows, @tagName(how) }), g, w, tr);
        // A row of a launch equals its own one-row launch, bit for bit: a slot's greedy rounds never depend on its company.
        const gb = try moe_up.bitsOf(got);
        defer gpa.free(gb);
        const per = (topk + 1) * dims(got, 2);
        for (0..rows) |row| {
            var rs = dsv41.Scope.init(gpa, mlx.gpuStream());
            defer rs.deinit();
            const one = (try moeUp(&rs, m, kern, ly, try moe_up.sliceRow(&rs, h2, row), try moe_up.sliceRow(&rs, idx, row), try moe_up.sliceRow(&rs, wts, row))).?;
            const ob = try moe_up.bitsOf(one);
            defer gpa.free(ob);
            try testing.expectEqualSlices(u16, ob, gb[row * per ..][0..per]);
        }
    };
}

/// Row `row` of `a` (`[R, ...]`) as `[1, ...]`.
fn rowOf(sc: *dsv41.Scope, a: A, row: usize) !A {
    const sh = mlx.getShape(a);
    var flat: usize = 1;
    for (sh[1..]) |d| flat *= @intCast(d);
    var shape: [4]c_int = undefined;
    shape[0] = 1;
    @memcpy(shape[1..sh.len], sh[1..]);
    return moe_up.reshape(sc, try moe_up.sliceRow(sc, try moe_up.reshape(sc, a, &.{ sh[0], ci(flat) }), row), shape[0..sh.len]);
}

/// Today's down half: the routed gather over the weighted activations, the shared down, `addShared` and `hcExpand`.
fn todaysDown(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, act: A, idx: A, x1: A, sp: *const dsv41.Split) !A {
    const rows = dims(act, 0);
    const topk = dims(idx, 1);
    const k = dims(act, 2);
    const d = dims(x1, 2);
    var rt = mlx.mlx_array_new();
    const routed_act = try moe_up.reshape(sc, try moe_up.own(sc, mlx.mlx_slice(&rt, act, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ ci(rows), ci(topk), ci(k) }, 3, &[_]c_int{ 1, 1, 1 }, 3, sc.s), rt), &.{ ci(rows), ci(topk), 1, ci(k) });
    const dn = try dsv41.gatherMm(sc, routed_act, &ly.experts.down, none, try moe_up.astype(sc, idx, .uint32), false);
    const routed_sum = try sc.sum(try moe_up.astype(sc, try moe_up.reshape(sc, dn, &.{ ci(rows), ci(topk), ci(d) }), .float32), 1, false);
    var st = mlx.mlx_array_new();
    const shared_act = try moe_up.reshape(sc, try moe_up.own(sc, mlx.mlx_slice(&st, act, &[_]c_int{ 0, ci(topk), 0 }, 3, &[_]c_int{ ci(rows), ci(topk + 1), ci(k) }, 3, &[_]c_int{ 1, 1, 1 }, 3, sc.s), st), &.{ ci(rows), ci(k) });
    const y = try dsv41.addShared(sc, m, routed_sum, try ly.shared[2].apply(sc, shared_act));
    return dsv41.hcExpand(sc, x1, y, sp);
}

/// The stream the down half makes from the dequantized banks, summed in float64: `[R, hc, N]`.
fn truthDown(gpa: std.mem.Allocator, sc: *dsv41.Scope, ly: *const dsv41.Layer, act: A, ids: []const u32, x1: A, sp: *const dsv41.Split) ![]f32 {
    const rows = dims(act, 0);
    const topk = dims(act, 1) - 1;
    const k = dims(act, 2);
    const n = dims(x1, 2);
    const hc = dims(x1, 1);
    const a = try dsv41.hostF32(act);
    defer gpa.free(a);
    const xs = try dsv41.hostF32(x1);
    defer gpa.free(xs);
    const post = try dsv41.hostF32(sp.post);
    defer gpa.free(post);
    const comb = try dsv41.hostF32(sp.comb);
    defer gpa.free(comb);
    const bank = try dsv41.hostF32(try dequantF32(sc, ly.experts.down.w, ly.experts.down.s, 4, "mxfp4")); // [E, N, K]
    defer gpa.free(bank);
    const sbank = try dsv41.hostF32(try dequantF32(sc, ly.shared[2].w, ly.shared[2].s, 8, "mxfp8")); // [N, K]
    defer gpa.free(sbank);
    const out = try gpa.alloc(f32, rows * hc * n);
    const y = try gpa.alloc(f64, n);
    defer gpa.free(y);
    for (0..rows) |r| {
        for (y, 0..) |*v, c| {
            var s: f64 = 0;
            for (0..topk) |j| {
                const w = bank[(@as(usize, ids[r * topk + j]) * n + c) * k ..][0..k];
                const x = a[(r * (topk + 1) + j) * k ..][0..k];
                for (w, x) |wv, xv| s += @as(f64, wv) * xv;
            }
            const w = sbank[c * k ..][0..k];
            const x = a[(r * (topk + 1) + topk) * k ..][0..k];
            for (w, x) |wv, xv| s += @as(f64, wv) * xv;
            v.* = s;
        }
        for (0..hc) |h| for (0..n) |c| {
            var acc: f64 = 0;
            for (0..hc) |j| acc += @as(f64, comb[(r * hc + j) * hc + h]) * xs[(r * hc + j) * n + c];
            out[(r * hc + h) * n + c] = @floatCast(@as(f64, post[r * hc + h]) * y[c] + acc);
        };
    }
    return out;
}

test "dsv41 dec moe_fp4: down over mxfp4 experts, rows 1 to a decode batch, against today's path and f32 truth" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fp4Fixture(gpa);
    defer fx.deinit();
    const m = fx.m;
    const ly = fx.layer(20);
    const kern = try build(m.cfg.dsv4_swiglu_limit);
    defer kern.deinit();
    var prng = std.Random.DefaultPrng.init(0xd04);
    const topk = ly.top_k;
    const inter = m.cfg.moe_intermediate_size;
    const hc = m.cfg.dsv4_hc_mult;
    for ([_]usize{ 1, 2, 4, 6, 7, 12, 16 }) |rows| for ([_]moe_up.Routing{ .random, .shared_all, .disjoint }) |how| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const act = try sc.keep(try fx.normal(&.{ ci(rows), ci(topk + 1), ci(inter) }, .bfloat16, 0, 0.5));
        var ids: [16 * 16]u32 = undefined;
        var ws: [16 * 16]f32 = undefined;
        moe_up.route(prng.random(), how, rows, topk, 16, &ids, &ws);
        const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ ci(rows), ci(topk) }, 2, .uint32));
        const x1 = try sc.keep(try fx.stream(rows));
        const sp: dsv41.Split = .{ .pre = none, .post = try sc.keep(try fx.uniform(&.{ ci(rows), ci(hc) }, 0.05, 1.5)), .comb = try sc.keep(try fx.uniform(&.{ ci(rows), ci(hc), ci(hc) }, -0.5, 0.5)) };
        const got = (try moeDown(&sc, kern, ly, act, idx, x1, &sp)).?;
        const want = try todaysDown(&sc, m, ly, act, idx, x1, &sp);
        const tr = try truthDown(gpa, &sc, ly, act, ids[0 .. rows * topk], x1, &sp);
        defer gpa.free(tr);
        const g = try dsv41.hostF32(got);
        defer gpa.free(g);
        const w = try dsv41.hostF32(want);
        defer gpa.free(w);
        var label: [64]u8 = undefined;
        try decode.expectNoWorse(try std.fmt.bufPrint(&label, "moe_fp4 down R={d} {s}", .{ rows, @tagName(how) }), g, w, tr);
        const gb = try moe_up.bitsOf(got);
        defer gpa.free(gb);
        const per = hc * dims(got, 2);
        for (0..rows) |row| {
            var rs = dsv41.Scope.init(gpa, mlx.gpuStream());
            defer rs.deinit();
            const sp1: dsv41.Split = .{ .pre = none, .post = try rowOf(&rs, sp.post, row), .comb = try rowOf(&rs, sp.comb, row) };
            const one = (try moeDown(&rs, kern, ly, try rowOf(&rs, act, row), try rowOf(&rs, idx, row), try rowOf(&rs, x1, row), &sp1)).?;
            const ob = try moe_up.bitsOf(one);
            defer gpa.free(ob);
            try testing.expectEqualSlices(u16, ob, gb[row * per ..][0..per]);
        }
    };
}

test "dsv41 moe axes: the gate/up launch on any threadgroup size and the down launch on any column groups a threadgroup give the default launches' words at 1 to 6 rows, and a planted column does not" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fp4Fixture(gpa);
    defer fx.deinit();
    const m = fx.m;
    const ly = fx.layer(20);
    const kern = try build(m.cfg.dsv4_swiglu_limit);
    defer kern.deinit();
    // The control: a later column group reads the weights one column on.
    var planted = kern;
    planted.down = try dsv41.buildKernel("dsv41_dec_moe_fp4_down_planted", &DOWN_INS, &.{"out"}, comptime dsv41.patched(DOWN_SOURCE, "const uint d0 = (threadgroup_position_in_grid.x * NP + ps) * NC;", "const uint d0 = (threadgroup_position_in_grid.x * NP + ps) * NC + (ps > 0u ? 1u : 0u);"), HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(planted.down);
    planted.down_np = 4;
    var prng = std.Random.DefaultPrng.init(0xa15);
    const topk = ly.top_k;
    const k = m.cfg.hidden_size;
    const hc = m.cfg.dsv4_hc_mult;
    var cases: usize = 0;
    for (1..decode.max_rows + 1) |rows| for ([_]moe_up.Routing{ .random, .shared_all }) |how| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const h2 = try sc.keep(try fx.normal(&.{ ci(rows), ci(k) }, .bfloat16, 0, 1));
        var ids: [16 * 16]u32 = undefined;
        var ws: [16 * 16]f32 = undefined;
        moe_up.route(prng.random(), how, rows, topk, 16, &ids, &ws);
        const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ ci(rows), ci(topk) }, 2, .uint32));
        const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), ci(topk) }, 2, .float32));
        const x1 = try sc.keep(try fx.stream(rows));
        const sp: dsv41.Split = .{ .pre = none, .post = try sc.keep(try fx.uniform(&.{ ci(rows), ci(hc) }, 0.05, 1.5)), .comb = try sc.keep(try fx.uniform(&.{ ci(rows), ci(hc), ci(hc) }, -0.5, 0.5)) };
        const act = (try moeUp(&sc, m, kern, ly, h2, idx, wts)).?;
        const want = (try moeDown(&sc, kern, ly, act, idx, x1, &sp)).?;
        for ([_]c_int{ 32, 128, 256, 512, 1024 }) |tg| {
            var kv = kern;
            kv.up_tg = tg;
            if (!try fixture.sameWords(act, (try moeUp(&sc, m, kv, ly, h2, idx, wts)).?)) {
                std.debug.print("\n[moe-axes] rows={d} gate/up threadgroups of {d} threads: DIFFERS\n", .{ rows, tg });
                return error.TestUnexpectedResult;
            }
        }
        for ([_]usize{ 2, 4, 8, 16, 32, 64 }) |np| {
            var kv = kern;
            kv.down_np = np;
            if (!try fixture.sameWords(want, (try moeDown(&sc, kv, ly, act, idx, x1, &sp)).?)) {
                std.debug.print("\n[moe-axes] rows={d} down with {d} column groups a threadgroup: DIFFERS\n", .{ rows, np });
                return error.TestUnexpectedResult;
            }
        }
        try testing.expect(!try fixture.sameWords(want, (try moeDown(&sc, planted, ly, act, idx, x1, &sp)).?));
        cases += 1;
    };
    std.debug.print("\n[moe-axes] {d} cases (1 to 6 rows, two routings): gate/up at 32 to 1024 threads a threadgroup and down at 2 to 64 column groups a threadgroup give the default words; the planted column differs\n", .{cases});
}

test "dsv41 dec moe_fp4: one Mac takes the launches up to a verify block, its compiled chain past it" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 16, .ctx = 0, .experts_fp4 = true, .fused = true });
    defer fx.deinit();
    const m = fx.m;
    const ly = fx.layer(20);
    const hc = m.cfg.dsv4_hc_mult;
    var ids: [16 * 6]u32 = undefined;
    for (&ids, 0..) |*e, i| e.* = @intCast(i % 6);
    const ws: [16 * 6]f32 = @splat(0.1);
    for ([_]usize{ decode.max_rows, decode.max_rows + 1 }) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const h = try sc.keep(try fx.normal(&.{ ci(rows), ci(m.cfg.hidden_size) }, .bfloat16, 0, 1));
        const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ ci(rows), 6 }, 2, .uint32));
        const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), 6 }, 2, .float32));
        const x1 = try sc.keep(try fx.stream(rows));
        const sp: dsv41.Split = .{ .pre = none, .post = try sc.keep(try fx.uniform(&.{ ci(rows), ci(hc) }, 0.05, 1.5)), .comb = try sc.keep(try fx.uniform(&.{ ci(rows), ci(hc), ci(hc) }, -0.5, 0.5)) };
        const y = try dsv41.ffnDecode(&sc, m, ly, h, idx, wts, x1, &sp);
        try testing.expectEqual(rows <= decode.max_rows, y != null);
    }
}

test "dsv41 dec moe_fp4: a tensor rank takes the launches or their twin up to the cap its group's plan carries, the chain past it" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 16, .ctx = 0, .experts_fp4 = true, .fused = true, .tp = .{ .rank = 0, .size = 2 } });
    defer fx.deinit();
    const m = fx.m;
    const ly = fx.layer(20);
    try testing.expectEqual(dsv41.tp_moe_cap, m.tp_moe_rows);
    try testing.expectEqual(@as(usize, twin_rows), m.tp_moe_rows);
    var ids: [(twin_rows + 1) * 6]u32 = undefined;
    for (&ids, 0..) |*e, i| e.* = @intCast(i % 6);
    const ws: [(twin_rows + 1) * 6]f32 = @splat(0.1);
    for ([_]usize{ decode.max_rows, max_rows, twin_rows }) |cap| {
        m.tp_moe_rows = cap;
        for ([_]usize{ decode.max_rows, decode.max_rows + 1, max_rows, max_rows + 1, twin_rows, twin_rows + 1 }) |rows| {
            var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
            defer sc.deinit();
            const h = try sc.keep(try fx.normal(&.{ ci(rows), ci(m.cfg.hidden_size) }, .bfloat16, 0, 1));
            const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ ci(rows), 6 }, 2, .uint32));
            const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), 6 }, 2, .float32));
            const y = try dsv41.moeFused(&sc, m, ly, h, idx, wts);
            try testing.expectEqual(rows <= cap, y != null);
        }
    }
}

/// This rank's MoE rows on today's launches, a slice of at most `max_rows` rows at a time.
fn slicedLaunches(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, h: A, idx: A, wts: A) !A {
    const R = dims(h, 0);
    var parts: [twin_rows / max_rows + 1]A = undefined;
    var n: usize = 0;
    var lo: usize = 0;
    while (lo < R) : (lo += max_rows) {
        const hi = @min(R, lo + max_rows);
        parts[n] = (try fused(sc, m, m.dec.moe_fp4.?, ly, try sc.slice(h, 0, lo, hi), try sc.slice(idx, 0, lo, hi), try sc.slice(wts, 0, lo, hi), &m.tp_units[hi - lo - 1], null)) orelse return error.TestUnexpectedResult;
        n += 1;
    }
    return if (n == 1) parts[0] else sc.concat(parts[0..n], 0);
}

/// This rank's MoE rows on the twin, dealt as `t` says.
fn twinRows(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, h: A, idx: A, wts: A, t: Tune) !A {
    const R = dims(h, 0);
    const unit = &m.tp_units[R - 1];
    const y = (try moeTwinTuned(sc, m, m.dec.moe_fp4.?, ly, h, idx, wts, unit.pre, unit, t)) orelse return error.TestUnexpectedResult;
    return sc.reshape(y, &.{ ci(R), ci(dims(h, 1)) });
}

/// The twin's deals the routes bench times side by side: rows a pass, columns a gate/up simdgroup and a down lane,
/// passes as their own items, the grid. Each must give every row the launch's words.
const bench_tunes = deals;

/// The deals the routes bench times behind the router, the default first.
const ffn_deals = [_][]const u8{ "default", "m4f5", "m4f5-p3", "m4f5-d3-ds8", "m4f5-p3-d3-ds8", "m8", "m9", "m5" };

/// The first row (of `per` words) where `a` and `b` differ, or null.
fn rowDiff(a: []const u16, b: []const u16, per: usize) ?usize {
    return (std.mem.indexOfDiff(u16, a, b) orelse return null) / per;
}

/// One rank of a tensor pair at the release's widths, 16 experts.
fn rankFixture(gpa: std.mem.Allocator) !*fixture.Fixture {
    return fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 16, .ctx = 0, .experts_fp4 = true, .fused = true, .tp = .{ .rank = 0, .size = 2 } });
}

test "dsv41 dec moe_fp4 twin: each row of a call of 1 to 64 rows has its own launch's words, every deal the bench times" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try rankFixture(gpa);
    defer fx.deinit();
    const m = fx.m;
    const ly = fx.layer(20);
    const dim = m.cfg.hidden_size;
    var prng = std.Random.DefaultPrng.init(0x7417);
    var bad: usize = 0;
    for ([_]usize{ 1, 2, 3, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64 }) |rows| for ([_]moe_up.Routing{ .random, .shared_all, .disjoint }) |how| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        var ids: [twin_rows * TOPK]u32 = undefined;
        var ws: [twin_rows * TOPK]f32 = undefined;
        moe_up.route(prng.random(), how, rows, TOPK, 16, &ids, &ws);
        const h = try sc.keep(try fx.normal(&.{ ci(rows), ci(dim) }, .bfloat16, 0, 1));
        const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ ci(rows), TOPK }, 2, .uint32));
        const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), TOPK }, 2, .float32));
        const launches = try moe_up.bitsOf(try slicedLaunches(&sc, m, ly, h, idx, wts));
        defer gpa.free(launches);
        // Every deal is tried, so one that fails does not hide the others.
        for (bench_tunes) |bt| {
            const twin = twinBits(&sc, m, ly, h, idx, wts, bt.t) catch |e| {
                std.debug.print("[moe-twin] rows={d} {s} {s}: {s}\n", .{ rows, @tagName(how), bt.name, @errorName(e) });
                bad += 1;
                continue;
            };
            defer gpa.free(twin);
            if (rowDiff(twin, launches, dim)) |r| {
                std.debug.print("[moe-twin] rows={d} {s} {s}: row {d} differs from its launch's\n", .{ rows, @tagName(how), bt.name, r });
                bad += 1;
            }
        }
    };
    try testing.expectEqual(@as(usize, 0), bad);
}

fn twinBits(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, h: A, idx: A, wts: A, t: Tune) ![]const u16 {
    return moe_up.bitsOf(try twinRows(sc, m, ly, h, idx, wts, t));
}

test "dsv41 dec moe_fp4 twin: the row bar catches a moved row and the chain's other sums (control)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try rankFixture(gpa);
    defer fx.deinit();
    const m = fx.m;
    const ly = fx.layer(20);
    const dim = m.cfg.hidden_size;
    const rows = 32;
    const moved = 21;
    var ids: [rows * TOPK]u32 = undefined;
    var ws: [rows * TOPK]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0xc017);
    moe_up.route(prng.random(), .random, rows, TOPK, 16, &ids, &ws);
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const h = try sc.keep(try fx.normal(&.{ rows, ci(dim) }, .bfloat16, 0, 1));
    const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ rows, TOPK }, 2, .uint32));
    const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ rows, TOPK }, 2, .float32));
    const launches = try moe_up.bitsOf(try slicedLaunches(&sc, m, ly, h, idx, wts));
    defer gpa.free(launches);
    // Row `moved` takes row moved + 1's input: that row alone must fail the bar.
    const h2 = try sc.concat(&.{ try sc.slice(h, 0, 0, moved), try sc.slice(h, 0, moved + 1, moved + 2), try sc.slice(h, 0, moved + 1, rows) }, 0);
    for ([_]Tune{ twin_tune, dealNamed("m4").?, dealNamed("m4f5-p3-d3-ds8").?, dealNamed("m4f5-r2o4-d3-ds8").?, dealNamed("m7").?, dealNamed("m8").?, dealNamed("m9").? }) |t| {
        const twin = try moe_up.bitsOf(try twinRows(&sc, m, ly, h2, idx, wts, t));
        defer gpa.free(twin);
        try testing.expectEqual(@as(?usize, moved), rowDiff(twin, launches, dim));
        try testing.expect(std.mem.eql(u16, twin[(moved + 1) * dim ..], launches[(moved + 1) * dim ..]));
    }
    // The chain past 16 rows (sorted experts, f32 parts) sums in another order: its bf16 rows must fail it too.
    const chain = try moe_up.bitsOf(try sc.astype(try dsv41.moePartial(&sc, m, ly, h, idx, wts), .bfloat16));
    defer gpa.free(chain);
    try testing.expect(rowDiff(chain, launches, dim) != null);
}

/// `a`'s f32 words.
fn wordsOf(a: A) ![]const u32 {
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, a, false, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(c));
    const p = mlx.mlx_array_data_float32(c) orelse return error.NoData;
    return testing.allocator.dupe(u32, @as([*]const u32, @ptrCast(p))[0..mlx.mlx_array_size(c)]);
}

test "dsv41 dec moe_fp4 twin: the router gate gives a row the same logits at 1, 2, 4 and 8 experts a simdgroup, by values or words, and a moved row fails (control)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    // 20 experts: the last simdgroup of 8 holds 4.
    const E = 20;
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = E, .ctx = 0, .experts_fp4 = true, .fused = true, .tp = .{ .rank = 0, .size = 2 } });
    defer fx.deinit();
    const m = fx.m;
    const ly = fx.layer(20);
    const dim = m.cfg.hidden_size;
    for ([_]usize{ 1, 6, 16, 33, 58, 64 }) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const h = try sc.keep(try fx.normal(&.{ ci(rows), ci(dim) }, .bfloat16, 0, 1));
        m.twin_tune.gate = 1;
        m.twin_tune.gate_words = false;
        const want = try wordsOf(try dsv41.gateRows(&sc, m, ly, h));
        defer gpa.free(want);
        try testing.expectEqual(rows * E, want.len);
        for ([_]bool{ false, true }) |words| for ([_]u8{ 1, 2, 4, 8 }) |ec| for ([_]u8{ 1, 2, 4 }) |rc| {
            m.twin_tune.gate = ec;
            m.twin_tune.gate_words = words;
            m.twin_tune.gate_rows = rc;
            const got = try wordsOf(try dsv41.gateRows(&sc, m, ly, h));
            defer gpa.free(got);
            try testing.expectEqualSlices(u32, want, got);
        };
        m.twin_tune.gate_rows = 1;
        if (rows == 1) continue;
        // Row 0 takes row 1's input: that row alone must differ.
        const got = try wordsOf(try dsv41.gateRows(&sc, m, ly, try sc.concat(&.{ try sc.slice(h, 0, 1, 2), try sc.slice(h, 0, 1, rows) }, 0)));
        defer gpa.free(got);
        try testing.expect(!std.mem.eql(u32, want[0..E], got[0..E]));
        try testing.expectEqualSlices(u32, want[E..], got[E..]);
    }
}

test "dsv41 dec moe_fp4 twin: deals by name, the default first, an unknown name none" {
    try testing.expectEqual(twin_tune, deals[0].t);
    try testing.expectEqual(@as(?Tune, .{ .cs = 2, .split = true, .groups = 4096 }), dealNamed("default"));
    for (deals, 0..) |a, i| for (deals[i + 1 ..]) |b| try testing.expect(!std.mem.eql(u8, a.name, b.name));
    try testing.expectEqual(@as(?Tune, .{}), dealNamed("base"));
    try testing.expectEqual(@as(?Tune, .{ .cs = 2, .split = true, .groups = 65535, .tg = 128 }), dealNamed("cs2-split-gmax-t128"));
    try testing.expectEqual(@as(?Tune, null), dealNamed("1"));
}

test "dsv41 dec moe_fp4 twin: a tensor rank's load takes the deal dsv41-twin-tune names, the default for an unknown one" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    for ([_]struct { [*:0]const u8, Tune }{ .{ "dsv41-twin-tune=base", .{} }, .{ "dsv41-twin-tune=cs2-split-g8192", .{ .cs = 2, .split = true, .groups = 8192 } }, .{ "dsv41-twin-tune=nope", twin_tune } }) |c| {
        const diag = env.override(.MLX_SERVE_DIAG, c[0]);
        defer diag.restore();
        const fx = try rankFixture(gpa);
        defer fx.deinit();
        try testing.expectEqual(c[1], fx.m.twin_tune);
    }
}

test "dsv41 dec moe_fp4 twin: the host plan lists the union in expert order, each expert's slots in slot order" {
    const ids = [_]u32{ 3, 0, 3, 3, 2, 0 };
    var out: [planWords(1, 6)]u32 = undefined;
    planOf(&ids, 4, .{ .span = 64 }, &out);
    // 3 entries (experts 0, 2, 3) from slots 0, 2, 3 of 6, zeros to word 7; the slots: expert 0's 1 and 5, 2's 4, 3's
    // 0, 2, 3.
    try testing.expectEqualSlices(u32, &.{ 3, 0, 2, 3, 6, 0, 0, 0, 1, 5, 4, 0, 2, 3 }, &out);
    // Runs of 2 slots: expert 3's three slots are two entries.
    planOf(&ids, 4, .{ .span = 2 }, &out);
    try testing.expectEqualSlices(u32, &.{ 4, 0, 2, 3, 5, 6, 0, 0, 1, 5, 4, 0, 2, 3 }, &out);
    // One entry up to 3 slots: expert 3's three slots stay one entry at runs of 2.
    planOf(&ids, 4, .{ .span = 2, .one = 3 }, &out);
    try testing.expectEqualSlices(u32, &.{ 3, 0, 2, 3, 6, 0, 0, 0, 1, 5, 4, 0, 2, 3 }, &out);
    // Near-equal entries: 5 slots of one expert at most 4 an entry are 3 + 2 (runs: 4 + 1), 9 at most 4 are 3 + 3 + 3.
    const five = [_]u32{ 1, 1, 1, 1, 1, 0 };
    planOf(&five, 4, .{ .span = 4, .even = true }, &out);
    try testing.expectEqualSlices(u32, &.{ 3, 0, 1, 4, 6, 0, 0, 0, 5, 0, 1, 2, 3, 4 }, &out);
    planOf(&five, 4, .{ .span = 4 }, &out);
    try testing.expectEqualSlices(u32, &.{ 3, 0, 1, 5, 6, 0, 0, 0, 5, 0, 1, 2, 3, 4 }, &out);
    const nine = [_]u32{ 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0 };
    var out2: [planWords(2, 6)]u32 = undefined;
    planOf(&nine, 4, .{ .span = 4, .even = true }, &out2);
    try testing.expectEqualSlices(u32, &.{ 4, 0, 3, 6, 9, 12 }, out2[0..6]);
    try testing.expectEqual(@as(usize, 4), twinCols(64, 8, 2) * twinCols(32, 8, 2));
    try testing.expectEqual(@as(usize, 1), twinCols(24, 8, 2));
    // The grid covers the plan's items (at most one entry an expert, plus the shared) up to its cap.
    try testing.expectEqual(@as(usize, 1), twinGroups(1, 6, 384, 1, .{}));
    try testing.expectEqual(@as(usize, (7 * 1152 + 7) / 8), twinGroups(1, 6, 384, 1152, .{}));
    try testing.expectEqual(@as(usize, 1024), twinGroups(64, 6, 384, 1152, .{}));
    // Split into passes of 4: 64 rows' 384 slots are at most 384 entries, the shared expert's 16 passes.
    try testing.expectEqual(@as(usize, (400 * 4 + 7) / 8), twinGroups(64, 6, 384, 4, .{ .split = true, .groups = 4096 }));
}

test "dsv41 dec moe_fp4: formats and shapes it does not serve are declined" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fp4Fixture(gpa);
    defer fx.deinit();
    const m = fx.m;
    const kern = try build(m.cfg.dsv4_swiglu_limit);
    defer kern.deinit();
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const k = m.cfg.hidden_size;
    var ids: [17 * 6]u32 = undefined;
    for (&ids, 0..) |*e, i| e.* = @intCast(i % 6);
    const ws: [17 * 6]f32 = @splat(0.1);
    var served: ?A = null;
    for ([_]usize{ 2, 17 }) |rows| {
        const h2 = try sc.keep(try fx.normal(&.{ ci(rows), ci(k) }, .bfloat16, 0, 1));
        const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ ci(rows), 6 }, 2, .uint32));
        const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), 6 }, 2, .float32));
        var ly = fx.layer(20).*;
        const out = try moeUp(&sc, m, kern, &ly, h2, idx, wts);
        if (rows == 2) served = out else try testing.expect(out == null); // more rows than a decode batch
        if (rows != 2) continue;
        ly.experts.gu.?.qp.mode = .affine;
        try testing.expect(try moeUp(&sc, m, kern, &ly, h2, idx, wts) == null);
        ly = fx.layer(20).*;
        ly.experts.gu.?.qp.group_size = 64;
        try testing.expect(try moeUp(&sc, m, kern, &ly, h2, idx, wts) == null);
        ly = fx.layer(20).*;
        ly.shared_gu.?.qp.mode = .affine;
        try testing.expect(try moeUp(&sc, m, kern, &ly, h2, idx, wts) == null);
        ly = fx.layer(20).*;
        try testing.expect(try moeUp(&sc, m, kern, &ly, try moe_up.astype(&sc, h2, .float32), idx, wts) == null); // an f32 stream
    }
    try testing.expect(served != null); // the unchanged layer is served: the declines above are the changes
}

/// The twin's four declared launches against its wrappers at `rows`; the plan kernel against the host's plan too.
fn twinDrift(a: std.mem.Allocator, kern: Kernels, rows: usize) !void {
    const none_up: Up = .{ .rows = rows, .k = 0, .n = 0, .topk = TOPK, .experts = 8, .w = none, .s = none, .sw = none, .ss = none };
    {
        const c = try a.create(kit.Case(TwinUpK));
        defer {
            c.deinit();
            a.destroy(c);
        }
        c.* = .init(a, &twin_up_l, .{});
        try testing.expect(try c.prepare(.{ .rows = rows, .n = 9, .k = 2048 }, .random, 7));
        try c.run();
        const mine = try a.dupe(u8, c.rig.outputBytes());
        defer a.free(mine);
        var sc = dsv41.Scope.init(a, c.rig.stream());
        defer sc.deinit();
        var kl = kern;
        kl.lim = c.args[7];
        const plan = try runTwinPlan(&sc, kl, c.args[5], rows, TOPK, 8, twin_tune);
        const host = try a.dupe(u8, try c.rig.bytesOf(&.{c.args[8]}));
        defer a.free(host);
        for ([_]bool{ false, true }) |fast| {
            var t = twin_tune;
            t.plan = fast;
            try testing.expectEqualSlices(u8, host, try c.rig.bytesOf(&.{try runTwinPlan(&sc, kl, c.args[5], rows, TOPK, 8, t)}));
            // Each cut of an expert's slots against the host's plan of the same routes.
            for ([_]Tune{ .{ .split = true, .span = 4, .even = true }, .{ .split = true, .span = 3, .even = true }, .{ .split = true, .span = 2, .even = true, .one = 4 }, .{ .split = true, .span = 3, .one = 4 } }) |cut_t| {
                var ct = cut_t;
                ct.plan = fast;
                const ids = try a.alloc(u32, rows * TOPK);
                defer a.free(ids);
                @memcpy(std.mem.sliceAsBytes(ids), try c.rig.bytesOf(&.{c.args[5]}));
                const want = try a.alloc(u32, planWords(rows, TOPK));
                defer a.free(want);
                planOf(ids, 8, planCut(TOPK, ct), want);
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), try c.rig.bytesOf(&.{try runTwinPlan(&sc, kl, c.args[5], rows, TOPK, 8, ct)}));
            }
        }
        var g = none_up;
        g.k = 2048;
        g.n = 9;
        g.w = c.args[1];
        g.s = c.args[2];
        g.sw = c.args[3];
        g.ss = c.args[4];
        const theirs = try runTwinUp(&sc, kl, g, c.args[0], c.args[5], c.args[6], plan, twin_tune);
        try testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{theirs}), mine);
    }
    {
        const c = try a.create(kit.Case(TwinDownK));
        defer {
            c.deinit();
            a.destroy(c);
        }
        c.* = .init(a, &twin_down_l, .{});
        try testing.expect(try c.prepare(.{ .rows = rows, .n = 64, .k = 256 }, .random, 7));
        try c.run();
        const mine = try a.dupe(u8, c.rig.outputBytes());
        defer a.free(mine);
        var sc = dsv41.Scope.init(a, c.rig.stream());
        defer sc.deinit();
        const d: Down = .{ .k = 256, .n = 64, .hc = HC, .nc = downCols(256, 64, HC).?, .w = c.args[1], .s = c.args[2], .sw = c.args[3], .ss = c.args[4] };
        const theirs = try runTwinDown(&sc, kern, d, none_up, c.args[0], c.args[5], c.args[6], twin_tune);
        try testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{theirs}), mine);
    }
    {
        const c = try a.create(kit.Case(TwinSumK));
        defer {
            c.deinit();
            a.destroy(c);
        }
        c.* = .init(a, &sum_l, .{});
        try testing.expect(try c.prepare(.{ .rows = rows, .n = 64, .k = TOPK + 1 }, .random, 7));
        try c.run();
        const mine = try a.dupe(u8, c.rig.outputBytes());
        defer a.free(mine);
        var sc = dsv41.Scope.init(a, c.rig.stream());
        defer sc.deinit();
        const theirs = try runTwinSum(&sc, kern, rows, TOPK, 64, HC, c.args[0], c.args[1], c.args[2], c.args[3]);
        try testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{theirs}), mine);
    }
}

test "dsv41 dec moe_fp4: the declared launches are the wrappers', byte for byte" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const kern = try build(10);
    defer kern.deinit();
    for ([_]usize{ 1, 2, decode.max_rows, max_rows, max_rows + 1, twin_rows }) |rows| {
        try twinDrift(a, kern, rows);
        if (rows > max_rows) continue;
        {
            const c = try a.create(kit.Case(UpK));
            defer {
                c.deinit();
                a.destroy(c);
            }
            c.* = .init(a, &up_l, .{});
            try testing.expect(try c.prepare(.{ .rows = rows, .n = 9, .k = 2048 }, .random, 7));
            try c.run();
            const mine = try a.dupe(u8, c.rig.outputBytes());
            defer a.free(mine);
            var sc = dsv41.Scope.init(a, c.rig.stream());
            defer sc.deinit();
            var kl = kern;
            kl.lim = c.args[7];
            const theirs = try runUp(&sc, kl, rows, 2048, 9, TOPK, c.args[0], c.args[1], c.args[2], c.args[3], c.args[4], c.args[5], c.args[6]);
            try testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{theirs}), mine);
        }
        {
            const c = try a.create(kit.Case(DownK));
            defer {
                c.deinit();
                a.destroy(c);
            }
            c.* = .init(a, &down_l, .{});
            try testing.expect(try c.prepare(.{ .rows = rows, .n = 64, .k = 256 }, .random, 7));
            try c.run();
            const mine = try a.dupe(u8, c.rig.outputBytes());
            defer a.free(mine);
            var sc = dsv41.Scope.init(a, c.rig.stream());
            defer sc.deinit();
            var ly: dsv41.Layer = undefined;
            ly.experts = .{ .gate = .{ .w = none }, .up = .{ .w = none }, .down = .{ .w = c.args[1], .s = c.args[2], .b = none, .qp = .{ .bits = 4, .group_size = 32, .mode = .mxfp4 } } };
            ly.shared[2] = .{ .w = c.args[3], .s = c.args[4], .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
            const got = (try moeDown(&sc, kern, &ly, c.args[0], c.args[5], c.args[6], &.{ .pre = none, .post = c.args[7], .comb = c.args[8] })) orelse return error.Declined;
            try testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{got}), mine);
        }
    }
}

test "dsv41 dec moe_fp4: the registered kernels pass the contract's gates 1-4" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var set = kc.Set.init(testing.allocator);
    defer set.deinit();
    try register(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(testing.allocator, set.kernels.items, 0xc0de, &tally);
    try testing.expectEqual(@as(usize, 0), tally.problems());
}

// ── the ubench ──

/// The stream's width and the routed picks a row: the release's.
const bench_hidden = 4096;
/// Experts a bank holds and shared copies the steps rotate through: at a quarter width a bank is still 302 MB, past
/// the system cache, so every step reads its weights from DRAM.
const bench_experts = 128;
const bench_copies = 24;
const bench_steps = 64;

/// e8m0 bytes 120..127 (weights near 2^-4) of `shape`.
fn benchScales(shape: []const c_int, seed: u64) !A {
    const eb = try moe_up.randomBits(shape, 1, seed);
    defer _ = mlx.mlx_array_free(eb);
    const eight = mlx.mlx_array_new_data(&[_]u8{8}, &[_]c_int{1}, 1, .uint8);
    defer _ = mlx.mlx_array_free(eight);
    const base = mlx.mlx_array_new_data(&[_]u8{120}, &[_]c_int{1}, 1, .uint8);
    defer _ = mlx.mlx_array_free(base);
    var rem = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rem);
    try mlx.check(mlx.mlx_remainder(&rem, eb, eight, mlx.gpuStream()));
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&o, rem, base, mlx.gpuStream()));
    return o;
}

/// e4m3 words with no NaN code (bit 6 of each byte clear) of `shape`.
fn benchE4m3(shape: []const c_int, seed: u64) !A {
    const raw = try moe_up.randomBits(shape, 4, seed);
    defer _ = mlx.mlx_array_free(raw);
    const mask = mlx.mlx_array_new_data(&[_]u32{0xBFBFBFBF}, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(mask);
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_bitwise_and(&o, raw, mask, mlx.gpuStream()));
    return o;
}

/// One rank's MoE at the intermediate width `w` (2304 whole, 1152 at two ranks, 576 at four), one decode row: the two
/// launches over random banks, each step fed by the one before through a one-scalar add.
const FpBench = struct {
    gpa: std.mem.Allocator,
    w: usize,
    hc: usize,
    kern: Kernels,
    held: std.ArrayList(A) = .empty,
    gu: A = none,
    gs: A = none,
    dw: A = none,
    ds: A = none,
    sgu: [bench_copies][2]A = undefined,
    sdn: [bench_copies][2]A = undefined,
    ids: [bench_steps]A = undefined,
    wts: [bench_steps]A = undefined,
    x0: A = none,
    act0: A = none,
    x1: A = none,
    post: A = none,
    comb: A = none,
    zero: A = none,

    fn hold(b: *FpBench, a: A) !A {
        try b.held.append(b.gpa, a);
        return a;
    }

    fn init(gpa: std.mem.Allocator, w: usize, hc: usize) !*FpBench {
        const b = try gpa.create(FpBench);
        errdefer gpa.destroy(b);
        b.* = .{ .gpa = gpa, .w = w, .hc = hc, .kern = try build(10) };
        const H: c_int = bench_hidden;
        const W: c_int = @intCast(w);
        const E: c_int = bench_experts;
        b.gu = try b.hold(try moe_up.randomBits(&.{ E, 2 * W, @divExact(H, 8) }, 4, 1));
        b.gs = try b.hold(try benchScales(&.{ E, 2 * W, @divExact(H, 32) }, 2));
        b.dw = try b.hold(try moe_up.randomBits(&.{ E, H, @divExact(W, 8) }, 4, 3));
        b.ds = try b.hold(try benchScales(&.{ E, H, @divExact(W, 32) }, 4));
        for (&b.sgu, &b.sdn, 0..) |*g, *d, i| {
            g.* = .{ try b.hold(try benchE4m3(&.{ 2 * W, @divExact(H, 4) }, 100 + i)), try b.hold(try benchScales(&.{ 2 * W, @divExact(H, 32) }, 200 + i)) };
            d.* = .{ try b.hold(try benchE4m3(&.{ H, @divExact(W, 4) }, 300 + i)), try b.hold(try benchScales(&.{ H, @divExact(W, 32) }, 400 + i)) };
        }
        var prng = std.Random.DefaultPrng.init(42);
        const rnd = prng.random();
        for (&b.ids, &b.wts) |*idx, *wt| {
            var ids: [TOPK]u32 = undefined;
            var ws: [TOPK]f32 = undefined;
            for (0..TOPK) |j| {
                ids[j] = while (true) {
                    const e = rnd.uintLessThan(u32, bench_experts);
                    if (std.mem.indexOfScalar(u32, ids[0..j], e) == null) break e;
                };
                ws[j] = 0.05 + 0.3 * rnd.float(f32);
            }
            idx.* = try b.hold(mlx.mlx_array_new_data(&ids, &[_]c_int{ 1, TOPK }, 2, .uint32));
            wt.* = try b.hold(mlx.mlx_array_new_data(&ws, &[_]c_int{ 1, TOPK }, 2, .float32));
        }
        b.x0 = try b.hold(try normal(&.{ 1, H }, 0));
        b.act0 = try b.hold(try normal(&.{ 1, TOPK + 1, W }, 1));
        b.x1 = try b.hold(try normal(&.{ 1, @intCast(hc), H }, 2));
        var post: [32]f32 = undefined;
        var comb: [32 * 32]f32 = undefined;
        for (post[0..hc], 0..) |*p, i| p.* = 0.5 + 0.1 * @as(f32, @floatFromInt(i));
        for (comb[0 .. hc * hc], 0..) |*c, i| c.* = 1.0 / @as(f32, @floatFromInt(hc + i % 3));
        b.post = try b.hold(mlx.mlx_array_new_data(&post, &[_]c_int{ 1, @intCast(hc) }, 2, .float32));
        b.comb = try b.hold(mlx.mlx_array_new_data(&comb, &[_]c_int{ 1, @intCast(hc), @intCast(hc) }, 3, .float32));
        b.zero = try b.hold(mlx.mlx_array_new_data(&[_]f32{0}, &[_]c_int{1}, 1, .float32));
        try moe_up.evalAll(b.held.items);
        return b;
    }

    fn normal(shape: []const c_int, seed: u64) !A {
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, 500 + seed));
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&o, shape.ptr, shape.len, .bfloat16, 0, 1, key, mlx.gpuStream()));
        return o;
    }

    fn deinit(b: *FpBench) void {
        b.kern.deinit();
        for (b.held.items) |a| _ = mlx.mlx_array_free(a);
        b.held.deinit(b.gpa);
        b.gpa.destroy(b);
    }

    /// `base` plus zero times `prev`'s first value: the next step waits on the last without changing its input.
    fn dep(sc: *dsv41.Scope, base: A, prev: A, zero: A) !A {
        const first = try sc.slice(try sc.reshape(prev, &.{-1}), 0, 0, 1);
        return sc.astype(try sc.add(base, try sc.mul(try sc.astype(first, .float32), zero)), .bfloat16);
    }

    /// Bytes the gate/up launch's weights read: six experts' 2w rows and the shared expert's, codes and scales. The
    /// down launch reads half that (`hidden` rows of w inputs).
    fn upBytes(b: *const FpBench) f64 {
        const fp4: f64 = @floatFromInt(2 * b.w * bench_hidden / 2 + 2 * b.w * bench_hidden / 32);
        const fp8: f64 = @floatFromInt(2 * b.w * bench_hidden + 2 * b.w * bench_hidden / 32);
        return TOPK * fp4 + fp8;
    }
};

const UpCtx = struct {
    b: *FpBench,
    sc: *dsv41.Scope,
    prev: A,
    pub fn step(c: *UpCtx, i: usize) !A {
        const b = c.b;
        const s = b.sgu[i % bench_copies];
        c.prev = try runUp(c.sc, b.kern, 1, bench_hidden, b.w, TOPK, try FpBench.dep(c.sc, b.x0, c.prev, b.zero), b.gu, b.gs, s[0], s[1], b.ids[i % bench_steps], b.wts[i % bench_steps]);
        return c.prev;
    }
};

const DownCtx = struct {
    b: *FpBench,
    sc: *dsv41.Scope,
    prev: A,
    pub fn step(c: *DownCtx, i: usize) !A {
        const b = c.b;
        const s = b.sdn[i % bench_copies];
        const nc = downCols(b.w, bench_hidden, b.hc).?;
        c.prev = try runDown(c.sc, b.kern, 1, b.w, bench_hidden, b.hc, nc, TOPK, try FpBench.dep(c.sc, b.act0, c.prev, b.zero), b.dw, b.ds, s[0], s[1], b.ids[i % bench_steps], b.x1, b.post, b.comb);
        return c.prev;
    }
};

/// The dependency op alone, which both launches' chains carry.
const DepOnly = struct {
    b: *FpBench,
    sc: *dsv41.Scope,
    prev: A,
    pub fn step(c: *DepOnly, _: usize) !A {
        c.prev = try FpBench.dep(c.sc, c.b.x0, c.prev, c.b.zero);
        return c.prev;
    }
};

test "dsv41 dec moe_fp4: ubench, one row at widths 2304 1152 576, hc 4 and 1 (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or !mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    for ([_]usize{ 2304, 1152, 576 }) |w| for ([_]usize{ 4, 1 }) |hc| {
        const b = try FpBench.init(gpa, w, hc);
        defer b.deinit();
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        var dep: DepOnly = .{ .b = b, .sc = &sc, .prev = b.x0 };
        var up: UpCtx = .{ .b = b, .sc = &sc, .prev = b.x0 };
        var down: DownCtx = .{ .b = b, .sc = &sc, .prev = b.x0 };
        const first_ms = try moe_up.firstCallMs(&up) + try moe_up.firstCallMs(&down);
        const dep_us = try moe_up.deviceUs(&dep, bench_steps);
        var up_us: f64 = std.math.inf(f64);
        var down_us: f64 = std.math.inf(f64);
        for (0..3) |_| {
            up_us = @min(up_us, try moe_up.deviceUs(&up, bench_steps) - dep_us);
            down_us = @min(down_us, try moe_up.deviceUs(&down, bench_steps) - dep_us);
        }
        const up_floor = b.upBytes() / decode.stream_bytes_per_us;
        std.debug.print("[dec-ubench] moe_fp4 w={d} hc={d} R=1 (dependency op {d:.1} us taken off, first calls {d:.0} ms): up {d:.1} us ({d:.0}% of floor {d:.1}), down {d:.1} us ({d:.0}% of floor {d:.1})\n", .{ w, hc, dep_us, first_ms, up_us, 100 * up_floor / up_us, up_floor, down_us, 50 * up_floor / down_us, up_floor / 2 });
    };
}

/// One rank's MoE over `rows` rows: the launches (over 16-row slices of a wider batch), their twin, the routed and
/// shared chain (`moePartial`), or the dependency op alone; each step fed by the one before. A chain's arrays live in
/// its own scope, freed when the next chain starts: held for a whole arm, a 64-row twin's slot sums alone took
/// ~20 GB an arm, and later arms ran past the GPU's working set.
const RowsCtx = struct {
    /// Holds the inputs; a chain's arrays go to `chain`.
    sc: *dsv41.Scope,
    chain: ?dsv41.Scope = null,
    m: *const dsv41.Dsv41Model,
    ly: *const dsv41.Layer,
    /// `sorted`: the prompt's sorted experts (`moePrefill`).
    what: enum { launches, twin, chain, dependency, sorted },
    /// The twin's deal.
    tune: Tune = twin_tune,
    /// The layer's router runs ahead of the MoE as in a served layer (gate, top-k) and the step takes its routes, not
    /// the dumped ones: the launches then depend on each other as a layer's do. Fewer rows than the deal's `from`
    /// take the launches, as `moeFused` deals them.
    routed: bool = false,
    h: A,
    zero: A,
    idx: []const A,
    wts: []const A,
    prev: A,

    pub fn step(c: *RowsCtx, i: usize) !A {
        if (i == 0) {
            c.free();
            c.chain = dsv41.Scope.init(c.sc.a, c.sc.s);
            c.prev = c.h;
        }
        const sc = &c.chain.?;
        const h = try FpBench.dep(sc, c.h, c.prev, c.zero);
        var idx = c.idx[i % c.idx.len];
        var wts = c.wts[i % c.wts.len];
        if (c.routed) {
            @constCast(c.m).twin_tune.gate = c.tune.gate;
            @constCast(c.m).twin_tune.gate_words = c.tune.gate_words;
            @constCast(c.m).twin_tune.gate_rows = c.tune.gate_rows;
            @constCast(c.m).twin_tune.gate_from = c.tune.gate_from;
            defer @constCast(c.m).twin_tune.gate = 1;
            defer @constCast(c.m).twin_tune.gate_words = false;
            defer @constCast(c.m).twin_tune.gate_rows = 1;
            defer @constCast(c.m).twin_tune.gate_from = 0;
            const r = try dsv41.routeFrom(sc, c.m, c.ly, try dsv41.gateRows(sc, c.m, c.ly, h), none);
            idx = r.idx;
            wts = r.wts;
        }
        c.prev = switch (c.what) {
            .dependency => h,
            .launches => try slicedLaunches(sc, c.m, c.ly, h, idx, wts),
            .twin => if (c.routed and dims(h, 0) < c.tune.from) try slicedLaunches(sc, c.m, c.ly, h, idx, wts) else try twinRows(sc, c.m, c.ly, h, idx, wts, c.tune),
            .chain => try dsv41.moePartial(sc, c.m, c.ly, h, idx, wts),
            .sorted => try dsv41.moePrefill(sc, c.m, c.ly, h, idx, wts, try dsv41.shared(sc, c.m, c.ly, h)),
        };
        return c.prev;
    }

    fn free(c: *RowsCtx) void {
        if (c.chain) |*s| s.deinit();
        c.chain = null;
    }
};

test "dsv41 dec moe_fp4: ubench, rows 1 to a decode batch on one rank of two, the launches against the twin and the routed chain (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or !mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 384, .ctx = 0, .experts_fp4 = true, .fused = true, .tp = .{ .rank = 0, .size = 2 } });
    defer fx.deinit();
    const m = fx.m;
    const ly = fx.layer(20);
    var prng = std.Random.DefaultPrng.init(7);
    for ([_]usize{ 1, 4, 6, 7, 8, 12, 16 }) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        var idx: [bench_steps]A = undefined;
        var wts: [bench_steps]A = undefined;
        for (&idx, &wts) |*i, *w| {
            var ids: [max_rows * TOPK]u32 = undefined;
            var ws: [max_rows * TOPK]f32 = undefined;
            moe_up.route(prng.random(), .random, rows, TOPK, 384, &ids, &ws);
            i.* = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ ci(rows), TOPK }, 2, .uint32));
            w.* = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), TOPK }, 2, .float32));
        }
        const h = try sc.keep(try fx.normal(&.{ ci(rows), ci(m.cfg.hidden_size) }, .bfloat16, 0, 1));
        const zero = try sc.keep(mlx.mlx_array_new_data(&[_]f32{0}, &[_]c_int{1}, 1, .float32));
        const arms = [_]@FieldType(RowsCtx, "what"){ .launches, .twin, .chain, .dependency };
        var ctx: [arms.len]RowsCtx = undefined;
        for (&ctx, arms) |*c, what| c.* = .{ .sc = &sc, .m = m, .ly = ly, .what = what, .h = h, .zero = zero, .idx = &idx, .wts = &wts, .prev = h };
        defer for (&ctx) |*c| c.free();
        const first_ms = try moe_up.firstCallMs(&ctx[0]);
        for (ctx[1..3]) |*c| _ = try moe_up.firstCallMs(c);
        const dep_us = try moe_up.deviceUs(&ctx[3], bench_steps);
        var us: [3]f64 = @splat(std.math.inf(f64));
        for (0..3) |_| for (&us, ctx[0..3]) |*t, *c| {
            t.* = @min(t.*, try moe_up.deviceUs(c, bench_steps) - dep_us);
        };
        std.debug.print("[dec-ubench] moe_fp4 rows R={d} (rank 0 of 2, 384 experts; dependency op {d:.1} us taken off, first launches {d:.0} ms): launches {d:.1} us, twin {d:.1} us, routed chain {d:.1} us ({d:.2}x)\n", .{ rows, dep_us, first_ms, us[0], us[1], us[2], us[2] / us[0] });
    }
}

/// Deals the routes bench no longer times.
fn benchSkips(name: []const u8) bool {
    for ([_][]const u8{ "base", "split-g8192", "cs2-split-g8192", "cs2-dc4-split-g8192", "cs2-split-g16384", "cs2-split-gmax", "cs2-dc4-split-gmax", "cs2-split-gmax-t128", "cs4-rg2-split-g8192" }) |n| if (std.mem.eql(u8, n, name)) return true;
    return false;
}

/// The least of three timings of a deal's chain, the dependency op taken off.
fn dealUs(c: *RowsCtx, dep_us: f64) !f64 {
    _ = try moe_up.firstCallMs(c);
    var t_us: f64 = std.math.inf(f64);
    for (0..3) |_| t_us = @min(t_us, try moe_up.deviceUs(c, bench_steps) - dep_us);
    return t_us;
}

/// `ids.len / TOPK` rows of TOPK distinct experts of 384, expert e drawn with weight (e + 10)^-1.4: a set's union
/// comes out near the dumped routes' (64 / 99 / 124 / 132 / 145 experts at 16 / 32 / 48 / 54 / 64 rows).
fn synthRoutes(rng: std.Random, rows: usize, ids: []u32) void {
    for (0..rows) |r| {
        var key: [384]f64 = undefined;
        for (&key, 0..) |*k, e| k.* = @log(rng.float(f64)) * std.math.pow(f64, @floatFromInt(e + 10), 1.4);
        for (0..TOPK) |j| {
            const e = std.mem.findMax(f64, &key);
            ids[r * TOPK + j] = @intCast(e);
            key[e] = -std.math.inf(f64);
        }
    }
}

fn bytesOf(a: A) f64 {
    if (a.ctx == null) return 0;
    return @floatFromInt(mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a));
}

/// Bytes one routed expert's weights take on this rank (codes and scales), and the shared expert's.
fn expertBytes(ly: *const dsv41.Layer) [2]f64 {
    const e = &ly.experts;
    var routed: f64 = bytesOf(e.down.w) + bytesOf(e.down.s);
    if (e.gu) |gu| routed += bytesOf(gu.w) + bytesOf(gu.s) else routed += bytesOf(e.gate.w) + bytesOf(e.gate.s) + bytesOf(e.up.w) + bytesOf(e.up.s);
    var sh: f64 = bytesOf(ly.shared[2].w) + bytesOf(ly.shared[2].s);
    if (ly.shared_gu) |gu| sh += bytesOf(gu.w) + bytesOf(gu.s);
    if (ly.shared_gu == null) for (ly.shared[0..2]) |l| {
        sh += bytesOf(l.w) + bytesOf(l.s);
    };
    return .{ routed / @as(f64, @floatFromInt(mlx.getShape(e.down.w)[0])), sh };
}

test "dsv41 dec moe_fp4: dumped routes on one rank of two, the twin, today's launches in 16-row slices and the sorted experts against the union's bytes (DSV41_BENCH_ROUTES)" {
    // DSV41_BENCH_ROUTES = a file of `[route-dump]` lines with their ids (`dsv41-route-ids`), any rows.
    const path = std.mem.span(env.get(.DSV41_BENCH_ROUTES) orelse return error.SkipZigTest);
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const text: ?[]u8 = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(256 << 20)) catch null;
    defer if (text) |t| gpa.free(t);
    const Set = struct { rows: usize, ids: []u32 };
    var sets: std.ArrayList(Set) = .empty;
    defer {
        for (sets.items) |x| gpa.free(x.ids);
        sets.deinit(gpa);
    }
    var buf: [dsv41.batch_rows * TOPK]u32 = undefined;
    if (text) |t| {
        var lines = std.mem.splitScalar(u8, t, '\n');
        while (lines.next()) |line| {
            if (std.mem.indexOf(u8, line, "[route-dump]") == null) continue;
            const got = (try dsv41.readRouteIds(line, &buf)) orelse continue;
            if (got.ids.len != got.rows * TOPK) return error.TestUnexpectedResult;
            try sets.append(gpa, .{ .rows = got.rows, .ids = try gpa.dupe(u32, got.ids) });
        }
    } else {
        // No file there: sets drawn from a popularity curve fitted to the dump's unions (`synthRoutes`).
        std.debug.print("[route-bench] no dump at {s}: synthetic routes\n", .{path});
        var sp = std.Random.DefaultPrng.init(0x5e7);
        for ([_]usize{ 1, 2, 3, 4, 5, 6, 8, 12, 16, 32, 48, 58, 64 }) |rows| for (0..6) |_| {
            const ids = try gpa.alloc(u32, rows * TOPK);
            synthRoutes(sp.random(), rows, ids);
            try sets.append(gpa, .{ .rows = rows, .ids = ids });
        };
    }
    if (sets.items.len == 0) return error.SkipZigTest;
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 384, .ctx = 0, .experts_fp4 = true, .fused = true, .tp = .{ .rank = 0, .size = 2 } });
    defer fx.deinit();
    const m = fx.m;
    const ly = fx.layer(20);
    const per = expertBytes(ly);
    var prng = std.Random.DefaultPrng.init(7);
    var done: [dsv41.batch_rows + 1]bool = @splat(false);
    for (sets.items) |first| {
        const rows = first.rows;
        if (done[rows]) continue;
        done[rows] = true;
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        var idx: [bench_steps]A = undefined;
        var wts: [bench_steps]A = undefined;
        var n: usize = 0;
        var union_sum: f64 = 0;
        var seen: [384]bool = undefined;
        var by_slots: [8]f64 = @splat(0);
        for (sets.items) |x| {
            if (x.rows != rows or n == bench_steps) continue;
            if (std.mem.max(u32, x.ids) >= 384) return error.TestUnexpectedResult;
            @memset(&seen, false);
            for (x.ids) |e| seen[e] = true;
            union_sum += @floatFromInt(std.mem.count(bool, &seen, &.{true}));
            // The set's passes by slots (runs of `twin_tune.rg` an expert).
            var held: [384]u32 = @splat(0);
            for (x.ids) |e| held[e] += 1;
            for (held) |c| {
                by_slots[twin_tune.rg - 1] += c / twin_tune.rg;
                if (c % twin_tune.rg != 0) by_slots[c % twin_tune.rg - 1] += 1;
            }
            const ws = try gpa.alloc(f32, x.ids.len);
            defer gpa.free(ws);
            for (ws) |*w| w.* = 0.05 + 0.3 * prng.random().float(f32);
            idx[n] = try sc.keep(mlx.mlx_array_new_data(x.ids.ptr, &[_]c_int{ ci(rows), TOPK }, 2, .uint32));
            wts[n] = try sc.keep(mlx.mlx_array_new_data(ws.ptr, &[_]c_int{ ci(rows), TOPK }, 2, .float32));
            n += 1;
        }
        const experts = union_sum / @as(f64, @floatFromInt(n));
        for (&by_slots) |*c| c.* /= @floatFromInt(n);
        std.debug.print("[route-bench-passes] rows={d} sets={d} experts={d:.1} routed passes a set by slots: 1: {d:.1}, 2: {d:.1}, 3: {d:.1}, 4: {d:.1}\n", .{ rows, n, experts, by_slots[0], by_slots[1], by_slots[2], by_slots[3] });
        const floor_us = (experts * per[0] + per[1]) / decode.stream_bytes_per_us;
        const h = try sc.keep(try fx.normal(&.{ ci(rows), ci(m.cfg.hidden_size) }, .bfloat16, 0, 1));
        const zero = try sc.keep(mlx.mlx_array_new_data(&[_]f32{0}, &[_]c_int{1}, 1, .float32));
        // The twin, today's launches in 16-row slices, the sorted experts; then the dependency op alone.
        const arms = [_]@FieldType(RowsCtx, "what"){ .twin, .launches, .sorted, .dependency };
        var ctx: [arms.len]RowsCtx = undefined;
        for (&ctx, arms) |*c, what| c.* = .{ .sc = &sc, .m = m, .ly = ly, .what = what, .h = h, .zero = zero, .idx = idx[0..n], .wts = wts[0..n], .prev = h };
        defer for (&ctx) |*c| c.free();
        for (ctx[0..3]) |*c| _ = try moe_up.firstCallMs(c);
        const dep_us = try moe_up.deviceUs(&ctx[3], bench_steps);
        var us: [3]f64 = @splat(std.math.inf(f64));
        for (0..3) |_| for (&us, ctx[0..3]) |*t, *c| {
            t.* = @min(t.*, try moe_up.deviceUs(c, bench_steps) - dep_us);
        };
        std.debug.print("[route-bench] rows={d} sets={d} experts={d:.1} (+1 shared, {d:.2} MB an expert on this rank) floor={d:.1} us: twin {d:.1} us ({d:.0}% of floor), launches in 16-row slices {d:.1} us ({d:.0}% of floor), sorted experts {d:.1} us ({d:.0}% of floor)\n", .{ rows, n, experts, per[0] / 1e6, floor_us, us[0], 100 * floor_us / us[0], us[1], 100 * floor_us / us[1], us[2], 100 * floor_us / us[2] });
        // The twin's other deals, one line each, against the same dependency op.
        for (bench_tunes[1..]) |bt| {
            // The gate is not in this chain, so a deal that differs by its gate alone is skipped (the `m4f5` family
            // is timed whole: its twin part is what differs); the older deals are measured (TW2B).
            if ((bt.t.gate != 1 and !std.mem.startsWith(u8, bt.name, "m4f5")) or benchSkips(bt.name)) continue;
            var c: RowsCtx = .{ .sc = &sc, .m = m, .ly = ly, .what = .twin, .tune = bt.t, .h = h, .zero = zero, .idx = idx[0..n], .wts = wts[0..n], .prev = h };
            defer c.free();
            const t_us = dealUs(&c, dep_us) catch |e| {
                std.debug.print("[route-bench-twin] rows={d} {s}: {s}\n", .{ rows, bt.name, @errorName(e) });
                continue;
            };
            std.debug.print("[route-bench-twin] rows={d} floor={d:.1} us {s}: {d:.1} us ({d:.0}% of floor)\n", .{ rows, floor_us, bt.name, t_us, 100 * floor_us / t_us });
        }
        // What the shared expert's passes take: the default deal with them skipped.
        {
            var probe = twin_tune;
            probe.probe_no_shared = true;
            var c: RowsCtx = .{ .sc = &sc, .m = m, .ly = ly, .what = .twin, .tune = probe, .h = h, .zero = zero, .idx = idx[0..n], .wts = wts[0..n], .prev = h };
            defer c.free();
            if (dealUs(&c, dep_us)) |t_us| {
                std.debug.print("[route-bench-probe] rows={d} twin {d:.1} us, without the shared expert's passes {d:.1} us: the shared expert takes {d:.1} us\n", .{ rows, us[0], t_us, us[0] - t_us });
            } else |e| std.debug.print("[route-bench-probe] rows={d}: {s}\n", .{ rows, @errorName(e) });
        }
        // The router ahead of the twin, as a layer runs them: a step is the dependency op, the gate, the top-k and the
        // twin over the router's own routes (the fixture's gate, a wider union than the dump's). Arms alternate; the
        // dependency op is not taken off.
        var fc: [ffn_deals.len]RowsCtx = undefined;
        for (&fc, ffn_deals) |*c, name| c.* = .{ .sc = &sc, .m = m, .ly = ly, .what = .twin, .tune = dealNamed(name).?, .routed = true, .h = h, .zero = zero, .idx = idx[0..n], .wts = wts[0..n], .prev = h };
        defer for (&fc) |*c| c.free();
        for (&fc) |*c| _ = try moe_up.firstCallMs(c);
        var f_us: [ffn_deals.len]f64 = @splat(std.math.inf(f64));
        for (0..4) |_| for (&f_us, &fc) |*t, *c| {
            t.* = @min(t.*, try moe_up.deviceUs(c, bench_steps));
        };
        for (f_us, ffn_deals) |t, name| std.debug.print("[route-bench-ffn] rows={d} router + twin {s}: {d:.1} us a step ({d:.1} against default)\n", .{ rows, name, t, t - f_us[0] });
    }
}
