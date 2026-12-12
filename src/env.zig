//! The process environment, in one place. Every variable the code reads is registered in `vars` (kind, type,
//! default, owning folder, the release that first shipped it, one line of doc) and read through the accessors
//! below, which refuse an unregistered name at compile time. Nothing else calls getenv/setenv or walks environ
//! (`zig build lint`, rule env-read).
//!
//! When a value is read: `public` and `tuning` variables once, by `init` at startup (before it, as in tests and
//! the iOS library, on every call); `kill` and `fixture` variables on every call, so a call site that latches its
//! answer decides how often. A `diag` is no variable of its own: it is a token of `MLX_SERVE_DIAG` (`STEP_TRACE`
//! is `step-trace`; `token=value` gives a value), read when `MLX_SERVE_DIAG` is.

const std = @import("std");
const builtin = @import("builtin");

const is_windows = builtin.os.tag == .windows;

pub const Kind = enum {
    /// Picks one of two arms of a path (a default-on path's `=0`, or an opt-in arm); retires two releases after
    /// `since`, with its losing arm.
    kill,
    /// Traces, profiles, dumps, probes, µbenches and fault injection; never changes what is served. Armed only
    /// through `MLX_SERVE_DIAG`, so its name carries no `MLX_SERVE_` prefix.
    diag,
    /// A number or plan the code should measure instead; becomes a constant or a per-machine table, two releases
    /// after `since`.
    tuning,
    /// A user-facing or system variable; no expiry.
    public,
    /// A test input: fixture paths and env-gated tests; unset, the test skips.
    fixture,
};

pub const Type = enum { flag, int, float, text };

pub const Var = struct {
    kind: Kind,
    type: Type,
    /// What unset means: a value, a named constant, or the arm in words.
    default: []const u8,
    /// The folder under src/ that reads it.
    owner: []const u8,
    /// The release that first shipped it (`-` for the system's own variables).
    since: []const u8,
    doc: []const u8,
};

/// The registration of `name`; a name missing from `vars` is a compile error.
pub fn info(comptime name: @EnumLiteral()) Var {
    const n = @tagName(name);
    if (!@hasDecl(vars, n)) @compileError("env: " ++ n ++ " is not registered in src/env.zig");
    return @field(vars, n);
}

/// The raw value of a registered variable, or null when unset.
pub fn get(comptime name: @EnumLiteral()) ?[*:0]const u8 {
    return named(@tagName(name));
}

/// `get` for a name built at compile time (a plugin's `tag ++ "_ROUTE_TRACE"`, a helper's comptime parameter).
pub fn named(comptime n: []const u8) ?[*:0]const u8 {
    if (!@hasDecl(vars, n)) @compileError("env: " ++ n ++ " is not registered in src/env.zig");
    const z = comptime std.fmt.comptimePrint("{s}", .{n});
    switch (comptime @field(vars, n).kind) {
        .public, .tuning => if (snapshot_taken) return Slot(n).value,
        .diag => return diagFind(span(.MLX_SERVE_DIAG) orelse "", comptime diagToken(n), &DiagValue(n).buf),
        .kill, .fixture => {},
    }
    return std.c.getenv(z);
}

pub fn span(comptime name: @EnumLiteral()) ?[:0]const u8 {
    return if (get(name)) |v| std.mem.span(v) else null;
}

/// Set and not starting with `0`: `FOO=0` is off, `FOO=` and `FOO=yes` are on.
pub fn on(comptime name: @EnumLiteral()) bool {
    comptime expectType(name, .flag);
    return onValue(get(name));
}

/// A default-on kill switch: on unless `FOO=0` (`on` reads unset as off).
pub fn notOff(comptime name: @EnumLiteral()) bool {
    comptime expectType(name, .flag);
    return notOffValue(get(name));
}

pub fn notOffValue(raw: ?[*:0]const u8) bool {
    const v = raw orelse return true;
    return v[0] != '0';
}

/// A kill switch whose default the caller decides (a DeepSeek-V4.1 tensor pair's decode levers are on there and off
/// elsewhere): unset is `default`, `FOO=0` is off, any other value on.
pub fn onOr(comptime name: @EnumLiteral(), default: bool) bool {
    comptime expectType(name, .flag);
    const v = get(name) orelse return default;
    return v[0] != '0';
}

/// Set at all, `FOO=0` included.
pub fn present(comptime name: @EnumLiteral()) bool {
    return get(name) != null;
}

/// Exactly `1`.
pub fn one(comptime name: @EnumLiteral()) bool {
    comptime expectType(name, .flag);
    const v = get(name) orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// Base 10; `default` when unset, empty or unparseable.
pub fn int(comptime name: @EnumLiteral(), comptime T: type, default: T) T {
    comptime expectType(name, .int);
    return intValue(T, get(name), default);
}

/// A finite, non-negative number; `default` otherwise.
pub fn float(comptime name: @EnumLiteral(), default: f32) f32 {
    comptime expectType(name, .float);
    return floatValue(get(name), default);
}

/// `on`, asked once: the first answer is latched in `cache`.
pub fn onCached(cache: *?bool, comptime name: @EnumLiteral()) bool {
    if (cache.*) |v| return v;
    const v = on(name);
    cache.* = v;
    return v;
}

/// A variable whose name is chosen at run time (`--api-key-env`, a provider's key variable, a plugin's lever
/// through the Host table); read on every call, registered or not.
pub fn byName(name: [*:0]const u8) ?[*:0]const u8 {
    return std.c.getenv(name);
}

/// The process environment as the C runtime holds it, for a child process that inherits it (`posix_spawn`).
pub fn block() [*:null]?[*:0]u8 {
    return std.c.environ;
}

/// Whether any diag token starting with `prefix` is armed and not `0` (the qwen4 profilers, `qwen4-profile-`).
pub fn diagAny(comptime prefix: []const u8) bool {
    var it = std.mem.splitScalar(u8, span(.MLX_SERVE_DIAG) orelse "", ',');
    while (it.next()) |item| {
        if (!std.mem.startsWith(u8, item, prefix)) continue;
        const eq = std.mem.indexOfScalar(u8, item, '=') orelse return true;
        if (!std.mem.startsWith(u8, item[eq + 1 ..], "0")) return true;
    }
    return false;
}

/// Reads every `public` and `tuning` variable (`MLX_SERVE_DIAG` among them) once; `main` calls it first.
pub fn init() void {
    @setEvalBranchQuota(10_000);
    inline for (comptime std.meta.declarations(vars)) |n| {
        switch (comptime @field(vars, n).kind) {
            .public, .tuning => Slot(n).value = std.c.getenv(n),
            else => {},
        }
    }
    snapshot_taken = true;
}

/// Sets a registered variable for this process; `get` answers with it from then on.
pub fn set(comptime name: @EnumLiteral(), value: [*:0]const u8) void {
    _ = comptime info(name);
    _ = setForeign(@tagName(name), value);
    if (snapshot_taken) init();
}

/// Sets a variable another library reads (MLX's distributed rank, ds4's kernel sources); false when the C
/// runtime refuses.
pub fn setForeign(name: [*:0]const u8, value: [*:0]const u8) bool {
    return (if (is_windows) c._putenv_s(name, value) else c.setenv(name, value, 1)) == 0;
}

/// Unsets a variable `setForeign` set.
pub fn unsetForeign(name: [*:0]const u8) void {
    _ = if (is_windows) c._putenv_s(name, "") else c.unsetenv(name);
}

/// Whether `name` is one of `vars` (a plugin option may not reuse it).
pub fn registered(name: []const u8) bool {
    inline for (comptime std.meta.declarations(vars)) |n| if (std.mem.eql(u8, n, name)) return true;
    return false;
}

pub fn unset(comptime name: @EnumLiteral()) void {
    _ = comptime info(name);
    _ = if (is_windows) c._putenv_s(@tagName(name), "") else c.unsetenv(@tagName(name));
    if (snapshot_taken) init();
}

/// Test seam: `name` holds `value` (null: unset) until `restore` puts back what was there.
pub fn override(comptime name: @EnumLiteral(), value: ?[*:0]const u8) Override(name) {
    var o: Override(name) = .{};
    if (get(name)) |v| {
        const s = std.mem.span(v);
        o.len = @min(s.len, o.buf.len - 1);
        @memcpy(o.buf[0..o.len], s[0..o.len]);
        o.buf[o.len] = 0;
        o.had = true;
    }
    if (value) |v| set(name, v) else unset(name);
    return o;
}

pub fn Override(comptime name: @EnumLiteral()) type {
    return struct {
        buf: [512]u8 = undefined,
        len: usize = 0,
        had: bool = false,

        pub fn restore(self: *const @This()) void {
            if (self.had) set(name, self.buf[0..self.len :0].ptr) else unset(name);
        }
    };
}

pub fn onValue(raw: ?[*:0]const u8) bool {
    const v = raw orelse return false;
    return v[0] != '0';
}

pub fn intValue(comptime T: type, raw: ?[*:0]const u8, default: T) T {
    const s = std.mem.span(raw orelse return default);
    if (s.len == 0) return default;
    return std.fmt.parseInt(T, s, 10) catch default;
}

pub fn floatValue(raw: ?[*:0]const u8, default: f32) f32 {
    const s = std.mem.span(raw orelse return default);
    if (s.len == 0) return default;
    const v = std.fmt.parseFloat(f32, s) catch return default;
    return if (std.math.isFinite(v) and v >= 0) v else default;
}

const c = struct {
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    extern "c" fn _putenv_s(name: [*:0]const u8, value: [*:0]const u8) c_int;
};

var snapshot_taken = false;

/// One process-lifetime slot per snapshotted variable, keyed by its registration (a decl's address is unique).
fn Slot(comptime n: []const u8) type {
    return SlotOf(&@field(vars, n));
}

fn SlotOf(comptime v: *const Var) type {
    return struct {
        const of = v;
        var value: ?[*:0]const u8 = null;
    };
}

fn expectType(comptime name: @EnumLiteral(), comptime t: Type) void {
    if (info(name).type != t) @compileError("env: " ++ @tagName(name) ++ " is registered as ." ++ @tagName(info(name).type));
}

/// `STEP_TRACE` -> `step-trace`.
fn diagToken(comptime n: []const u8) []const u8 {
    var out: [n.len]u8 = undefined;
    for (n, 0..) |ch, i| out[i] = if (ch == '_') '-' else std.ascii.toLower(ch);
    const final = out;
    return &final;
}

/// The longest value a diag token carries (`DiagValue.buf` less its NUL): a longer one is cut, so a consumer that turns
/// a diag value into a path must refuse a value this long rather than use a truncated one.
pub const diag_value_max = 255;

/// A diag's value, NUL-terminated for `get`: one buffer per registration.
fn DiagValue(comptime n: []const u8) type {
    return struct {
        const of = &@field(vars, n);
        var buf: [diag_value_max + 1]u8 = undefined;
    };
}

/// What the comma list gives `token`: `1` for the bare token, the text after `=` for `token=value` (copied into
/// `out`), null when absent.
fn diagFind(list: []const u8, token: []const u8, out: []u8) ?[*:0]const u8 {
    var it = std.mem.splitScalar(u8, list, ',');
    while (it.next()) |item| {
        if (std.mem.eql(u8, item, token)) return "1";
        if (item.len > token.len and item[token.len] == '=' and std.mem.startsWith(u8, item, token)) {
            const v = item[token.len + 1 ..];
            if (out.len == 0) return null;
            // `out` is the caller's buffer: a value wider than it is cut to what it holds, and to what a diag token
            // promises to carry.
            const len = @min(v.len, @min(diag_value_max, out.len - 1));
            @memcpy(out[0..len], v[0..len]);
            out[len] = 0;
            return out[0..len :0].ptr;
        }
    }
    return null;
}

/// Every environment variable the code reads, one line each; sorted by kind, then name.
pub const vars = struct {
    // ── public ──
    pub const CUDA_HOME: Var = .{ .kind = .public, .type = .text, .default = "/usr/local/cuda or /opt/cuda when present", .owner = "mlx", .since = "26.10.2", .doc = "CUDA toolkit root for MLX's JIT on Linux; exported when unset" };
    pub const CUDA_PATH: Var = .{ .kind = .public, .type = .text, .default = "unset", .owner = "mlx", .since = "26.10.2", .doc = "Windows CUDA toolkit: its bin goes first on PATH, and it counts as CUDA_HOME" };
    pub const HF_ENDPOINT: Var = .{ .kind = .public, .type = .text, .default = "https://huggingface.co", .owner = "sdk/util", .since = "26.11.3", .doc = "hub base URL for `pull` and every model download (a mirror such as https://hf-mirror.com); HF_TOKEN is sent to it" };
    pub const HF_TOKEN: Var = .{ .kind = .public, .type = .text, .default = "unset", .owner = "host/cli", .since = "26.7.1", .doc = "Hugging Face token sent by `pull`" };
    pub const HOME: Var = .{ .kind = .public, .type = .text, .default = "/tmp where a caller needs one", .owner = "host", .since = "-", .doc = "the user's home: ~/.mlx-serve (models, settings, logs, caches)" };
    pub const HY3D_PAINT_DIR: Var = .{ .kind = .public, .type = .text, .default = "the pack's paint/ dir", .owner = "host/media_jobs", .since = "26.7.2", .doc = "Hunyuan3D paint-stage model dir override (absolute, with a config.json)" };
    pub const LTX_AUDIO_DIR: Var = .{ .kind = .public, .type = .text, .default = "the model dir", .owner = "plugins/ltx", .since = "26.7.1", .doc = "dir holding the LTX audio VAE and vocoder files" };
    pub const LTX_GEMMA_DIR: Var = .{ .kind = .public, .type = .text, .default = "the Gemma encoder under ~/.mlx-serve/models", .owner = "plugins/ltx", .since = "26.6.13", .doc = "LTX text encoder (Gemma) dir, absolute" };
    pub const MLXSERVE_DEVICE: Var = .{ .kind = .public, .type = .text, .default = "the GPU", .owner = "mlx", .since = "26.7.2", .doc = "iOS: `cpu` forces the CPU device" };
    pub const MLXSERVE_LOWMEM: Var = .{ .kind = .public, .type = .flag, .default = "by total RAM", .owner = "host/media_jobs", .since = "26.7.2", .doc = "low-memory media mode (1 on, 0 off)" };
    pub const MLX_ENABLE_TF32: Var = .{ .kind = .public, .type = .flag, .default = "on", .owner = "mlx", .since = "26.9.3", .doc = "MLX's own TF32 switch; the QSA score and Idol's 3xTF32 RePo follow it" };
    pub const MLX_ENABLE_INT8_QMM: Var = .{ .kind = .public, .type = .flag, .default = "off", .owner = "mlx", .since = "unreleased", .doc = "MLX v0.33 int8 MMA dispatch for affine QMM; off until the contract proves it" };
    pub const MLX_METAL_FAST_SYNCH: Var = .{ .kind = .public, .type = .flag, .default = "on in a Thunderbolt group, else MLX's off", .owner = "engines/mlx/cluster", .since = "unreleased", .doc = "MLX's shared-memory GPU/CPU fences; the group's collectives hand off through them" };
    pub const MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS: Var = .{ .kind = .public, .type = .int, .default = "1000 on macOS, else 0 (off)", .owner = "mlx", .since = "unreleased", .doc = "how often MLX re-requests residency of its wired sets; 0 opts out, and the [wired] line then warns" };
    pub const MLX_PTX_CACHE_DIR: Var = .{ .kind = .public, .type = .text, .default = "$TMPDIR/mlx/<mlx stamp>/ptx", .owner = "mlx", .since = "26.10.3", .doc = "MLX's CUDA PTX cache; exported per MLX build when unset" };
    pub const MLX_SERVE_ANE_CACHE_CAP_GB: Var = .{ .kind = .public, .type = .int, .default = "40", .owner = "engines/ane", .since = "26.10.3", .doc = "ANE compile cache cap, GB (read by lib/ane)" };
    pub const MLX_SERVE_ANE_CACHE_DIR: Var = .{ .kind = .public, .type = .text, .default = "~/.mlx-serve/ane-cache", .owner = "engines/ane", .since = "26.10.3", .doc = "ANE compile cache root (read by lib/ane)" };
    pub const MLX_SERVE_API_KEY: Var = .{ .kind = .public, .type = .text, .default = "unset (keyless)", .owner = "host/launch", .since = "26.11.5", .doc = "the server's --api-key for `launch`: sent on its model list and written into the agent's config" };
    pub const MLX_SERVE_CACHE_LIMIT: Var = .{ .kind = .public, .type = .text, .default = "by RAM; 16 GiB once a DeepSeek-V4.1 tensor pair loads", .owner = "mlx", .since = "26.7.12", .doc = "MLX allocator cache cap" };
    pub const MLX_SERVE_DIAG: Var = .{ .kind = .public, .type = .text, .default = "unset", .owner = ".", .since = "-", .doc = "comma list of diag tokens (`step-trace`, `decode-graph-dump=/path`): arms each diag variable by name" };
    pub const MLX_SERVE_DSV4_DSPARK: Var = .{ .kind = .public, .type = .flag, .default = "on (drafting; --dspark sets 1 to load the stages)", .owner = "engines/mlx/spec", .since = "26.7.12", .doc = "DeepSeek-V4 DSpark drafting (=0 off)" };
    pub const MLX_SERVE_GPU_CEILING_MB: Var = .{ .kind = .public, .type = .int, .default = "0 (the machine's)", .owner = "host/registry", .since = "26.9.5", .doc = "GPU memory ceiling for the admission guards, MiB, never above the Metal working set; --gpu-ceiling-gib and --memory-preset set the same and win" };
    pub const MLX_SERVE_KERNEL_DIR: Var = .{ .kind = .public, .type = .text, .default = "unset", .owner = "mlx", .since = "unreleased", .doc = "dir of .metal files that replace the built-in kernel sources by name" };
    pub const MLX_SERVE_KIT: Var = .{ .kind = .public, .type = .text, .default = "~/.mlx-serve/kit", .owner = "host/plugins", .since = "unreleased", .doc = "the plugin kit dir `mlx-serve plugin` builds against" };
    pub const MLX_SERVE_LAYA_BATCH_WINDOW_US: Var = .{ .kind = .public, .type = .int, .default = "0", .owner = "host/media_jobs", .since = "26.9.6", .doc = "Decision batch window, microseconds (name kept from Laya)" };
    pub const MLX_SERVE_LAYA_MAX_INPUT_TOKENS: Var = .{ .kind = .public, .type = .int, .default = "DecisionLimits default", .owner = "host/media_jobs", .since = "26.9.6", .doc = "Decision input token limit per request (name kept from Laya)" };
    pub const MLX_SERVE_LAYA_MAX_QUESTIONS: Var = .{ .kind = .public, .type = .int, .default = "DecisionLimits default", .owner = "host/media_jobs", .since = "26.9.6", .doc = "Decision questions per request limit (name kept from Laya)" };
    pub const MLX_SERVE_RAW_DUMP_FILE: Var = .{ .kind = .public, .type = .text, .default = "unset", .owner = "host/api", .since = "26.7.2", .doc = "path: append every tools request's full pre-parse text (debug log level)" };
    pub const MLX_SERVE_ROUND_COST_PERSIST: Var = .{ .kind = .public, .type = .flag, .default = "off", .owner = "engines/mlx/spec", .since = "26.8.10", .doc = "=1: persist the measured round-cost table" };
    pub const MLX_SERVE_SSD_WRITE_THROUGH: Var = .{ .kind = .public, .type = .flag, .default = "writeThroughEnabledFromEnv(null)", .owner = "engines/mlx", .since = "26.9.2", .doc = "SSD tier write-through at commit" };
    pub const MLX_SERVE_WIRED: Var = .{ .kind = .public, .type = .text, .default = "the default policy", .owner = "mlx", .since = "26.7.12", .doc = "Metal wired-memory policy" };
    pub const PATH: Var = .{ .kind = .public, .type = .text, .default = "empty", .owner = "mlx", .since = "-", .doc = "executable search path; Windows CUDA prepends its bin" };
    pub const SHELL: Var = .{ .kind = .public, .type = .text, .default = "bash or zsh by platform", .owner = "host/launch", .since = "-", .doc = "login shell for `launch`" };
    pub const TEMP: Var = .{ .kind = .public, .type = .text, .default = "/tmp", .owner = "mlx", .since = "-", .doc = "Windows temp dir (the PTX cache root)" };
    pub const TMPDIR: Var = .{ .kind = .public, .type = .text, .default = "/tmp", .owner = "mlx", .since = "-", .doc = "temp dir (the PTX cache root)" };
    pub const USERPROFILE: Var = .{ .kind = .public, .type = .text, .default = "unset", .owner = "sdk/util", .since = "-", .doc = "Windows: the HOME when HOME is unset" };

    // ── kill switches and opt-in arms ──
    pub const DSV41_COPY_SIZE: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "engines/mlx/spec", .since = "26.11.3", .doc = "DeepSeek-V4.1 single-stream copy rounds verify the drafts their measured survival pays for (=0: every copied draft, as many as the match holds)" };
    pub const DSV41_TP_SUM: Var = .{ .kind = .kill, .type = .text, .default = "auto", .owner = "plugins/deepseek_v41", .since = "26.11.3", .doc = "DeepSeek-V4.1 tensor group sums: auto (activation dtype past a pair, a pair's rule otherwise), bf16 (at any size), f32 (a wider payload past a pair); any other value refuses the load; rank 0's value reaches the workers in its plan" };
    pub const MINIMAX_H3_GLUE_FUSED: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/minimax_h3", .since = "26.10.2", .doc = "H3 fused glue kernels (=0: the op chain)" };
    pub const MINIMAX_H3_VSA: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/minimax_h3", .since = "26.10.3", .doc = "H3 trained VSA sparse attention (=0: dense attention, no gate branch)" };
    pub const MLX_SERVE_MING_FUSED: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/ming_tts", .since = "26.11.3", .doc = "Ming-3.0-tts fused DiT and LM kernels (=0: the op chain)" };
    pub const MLX_SERVE_MING_SYSTEM: Var = .{ .kind = .public, .type = .text, .default = "你是一个友好的AI助手。", .owner = "plugins/ming_image", .since = "unreleased", .doc = "Ming-Image's system-turn content in its chat template (unset: the release's line); empty drops the system turn, so the caption conditioning is steered by the prompt alone" };
    pub const MLX_SERVE_INKLING2_FUSED: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/inkling2", .since = "26.11.4", .doc = "Inkling 2 one-row step kernels (=0: the op chain)" };
    pub const MLX_SERVE_INKLING2_TREE: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/inkling2", .since = "26.11.4", .doc = "Inkling 2 DFlash2 GPU draft tree and fused accept (=0: chain verify)" };
    pub const MLX_SERVE_CUDA_QMV_TC: Var = .{ .kind = .kill, .type = .flag, .default = "on where measured (sm_120)", .owner = "sdk/blocks/qmm", .since = "26.10.3", .doc = "CUDA tensor-core 4-bit GEMV for 2..8 rows" };
    pub const MLX_SERVE_DSV41_ATTN_F16: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "DeepSeek-V4.1 f16 attention (=0: f32)" };
    pub const MLX_SERVE_DSV41_CED: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "DeepSeek-V4.1 CED prefill chunks (=0: full forward)" };
    pub const MLX_SERVE_DSV41_ENGRAM_LRU_MB: Var = .{ .kind = .kill, .type = .text, .default = "256", .owner = "plugins/deepseek_v41", .since = "26.11.1", .doc = "DeepSeek-V4.1 Engram LRU's size in MiB: the rows kept across a conversation's turns and their index, 1 to 16384, billed at load beside the host's bytes" };
    pub const MLX_SERVE_DSV41_HEAD8: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "DeepSeek-V4.1 dense LM head requantized to 8-bit (=0: as shipped)" };
    pub const MLX_SERVE_DSV41_EXACT: Var = .{ .kind = .kill, .type = .text, .default = "off", .owner = "plugins/deepseek_v41", .since = "26.11.3", .doc = "DeepSeek-V4.1 exact DSpark. 1: verify rows run plain decode's kernels, so a greedy drafted request's output equals plain decode bit for bit, one request at a time (copy verifies cut to 5 drafts). solo: that, and every request on the model decodes alone (no batched decode, DSpark never yields to company), so each request's tokens are its solo plain decode's at any load" };
    pub const MLX_SERVE_DSV41_FLASH_ATTN: Var = .{ .kind = .kill, .type = .text, .default = "on", .owner = "plugins/deepseek_v41", .since = "26.11.1", .doc = "DeepSeek-V4.1 wide prompt layers' attention spans on a streamed EXL3 bank: unset, empty or 1, each span as one flash kernel (keys in blocks of 128, an online softmax, the scores and probabilities never in memory), its heads into the run region; NOT exact (the probabilities round to f16 before the division); =1 refuses a wide span the kernel cannot take; 0: the exact gather" };
    pub const MLX_SERVE_DSV41_DEC_BATCH: Var = .{ .kind = .kill, .type = .flag, .default = "on on a DeepSeek-V4.1 tensor pair, else off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 batched decode: what each state took a launch for runs over the batch. The rows are roped in one launch a kernel at each row's own position, the states' attention is one launch a run of up to 8 states that carry the same number of picks, and a layer reads the stream the layer before wrote where no state changed its rows. The same words: every kernel works a row at a time. Each rank reads its own" };
    pub const MLX_SERVE_DSV41_DEC_ENGRAM: Var = .{ .kind = .kill, .type = .flag, .default = "on on a DeepSeek-V4.1 tensor pair, else off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 batched decode: at an Engram layer the states of a call of up to 64 rows take one dequantize, one projection and one gate launch together, where each took its own. An mxfp8 projection runs MLX's one-row statements over the rows with the weight read once a 16-row chunk (else MLX's one-row kernel over a grid of the rows), so each row, a verify state's too, gets the words of its own one-row call. Each rank reads its own" };
    pub const MLX_SERVE_DSV41_GROUP_BUCKETS: Var = .{ .kind = .kill, .type = .flag, .default = "off (the group's row chooser)", .owner = "engines/mlx/spec", .since = "unreleased", .doc = "DeepSeek-V4.1 DSpark group rounds verify 16, 24, 32, 48 or 64 rows in all (any count up to 16 with fewer slots), the one with the most expected tokens a ms on a tensor pair's measured verify and draft table, refitted on the rounds; a slot drafts only where its rows cover its draft, each slot's drafts priced by its own acceptance counts" };
    pub const MLX_SERVE_DSV41_SOLO_COSTS: Var = .{ .kind = .kill, .type = .flag, .default = "off (the GLM-5.3 verify ladder)", .owner = "engines/mlx/spec", .since = "unreleased", .doc = "A lone DeepSeek-V4.1 request's DSpark rounds are priced on the model's measured round costs: the verify by rows and the draft, seeded from a tensor pair's single-user rounds and scaled to the model's plain step, then each row count's own rounds. The rows a round verifies, the copies it takes and what its drafting backoff charges read them" };
    pub const MLX_SERVE_F16_PREFILL: Var = .{ .kind = .kill, .type = .flag, .default = "off", .owner = "sdk/blocks", .since = "26.10.4", .doc = "bf16 prefill dequant+GEMM and sorted affine gather_qmm in fp16 (GPUs without fast bf16 math, e.g. M1)" };
    pub const MLX_SERVE_GDN_STATE_F32: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "engines/mlx", .since = "26.10.2", .doc = "f32 GDN recurrent state (=0: bf16)" };
    pub const MLX_SERVE_H3_RESIDENT: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "plugins/minimax_h3", .since = "26.10.2", .doc = "H3 DiT resident between requests" };
    pub const MLX_SERVE_KV_ATTN_MMA: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "sdk/blocks/attention", .since = "26.11.3", .doc = "packed-KV decode attention on the simdgroup-matrix kernel (=0: the block kernel, or matmul2d on M4/M5 past 16K keys)" };
    pub const MLX_SERVE_BATCH_PIPELINE: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "engines/mlx", .since = "unreleased", .doc = "a pooled model's batched decode builds each tick from the last tick's samples while they are still on the GPU. =0: each tick reads its samples first" };
    pub const MLX_SERVE_KV_POOL: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "engines/mlx", .since = "unreleased", .doc = "a batched decode keeps its slots' KV in one array per layer. =0: each slot keeps its own KV and is padded" };
    pub const MLX_SERVE_NATIVE_GROUPS: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "engines/mlx/spec", .since = "26.11.4", .doc = "a served drafter's slots, sampled or greedy, run their rounds as one group tick (=0: they decode plain in the batched group)" };
    pub const MLX_SERVE_KEYED_SAMPLING: Var = .{ .kind = .kill, .type = .flag, .default = "off (keyed only where the decode is row-exact)", .owner = "engines/mlx/sampling", .since = "26.11.2", .doc = "every clean sampled request draws through the keyed sampler (Gumbel-max keyed by seed, position and id; an unseeded request gets a seed), and DSpark's stochastic arm keeps a draft only while it equals the keyed draw at its position (the serial verdict): a drafted request emits what serial decoding draws from the same rows' logits, at the same acceptance law" };
    pub const MLX_SERVE_PREFIX_CACHE_PRESSURE: Var = .{ .kind = .kill, .type = .flag, .default = "on", .owner = "engines/mlx", .since = "unreleased", .doc = "a change in the macOS memory-pressure level re-clamps every hot-cache budget against free memory (=0: only a model load or unload does)" };

    // ── diagnostics ──
    pub const ANE_DRAFT_DEBUG: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "engines/ane", .since = "26.10.3", .doc = "keeps the ANE drafter program's intermediate tensors for the parity test" };
    pub const ANE_TRACE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "engines/ane", .since = "26.10.3", .doc = "ANE engine per-call timings in the log" };
    pub const DECODE_FWD_UBENCH: Var = .{ .kind = .diag, .type = .int, .default = "0", .owner = "engines/mlx", .since = "26.7.12", .doc = "time N decode-width forwards after load (tests/fwd_ubench.sh)" };
    pub const DECODE_FWD_UBENCH_KV: Var = .{ .kind = .diag, .type = .int, .default = "0", .owner = "engines/mlx", .since = "26.8.11", .doc = "KV tokens prefilled before the forward ubench" };
    pub const DECODE_FWD_UBENCH_S: Var = .{ .kind = .diag, .type = .int, .default = "1", .owner = "engines/mlx", .since = "26.8.11", .doc = "rows per forward in the ubench" };
    pub const DECODE_FWD_UBENCH_TREE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "engines/mlx", .since = "26.10.1", .doc = "16-row ubench forwards as a spec tree" };
    pub const DECODE_GRAPH_DUMP: Var = .{ .kind = .diag, .type = .text, .default = "unset", .owner = "engines/mlx", .since = "26.9.6", .doc = "path: print one decode forward's lazy graph" };
    pub const DECODE_PROFILE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "engines/mlx/diag", .since = "26.7.10", .doc = "per-layer decode profile (syncs every layer)" };
    pub const DFLASH_TRACE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "engines/mlx/spec/mtp", .since = "26.8.5", .doc = "DFlash per-round trace (exactly 1)" };
    pub const DISPATCH_PROBE: Var = .{ .kind = .diag, .type = .int, .default = "0", .owner = "engines/mlx/diag", .since = "26.7.12", .doc = "count the dispatches of N decode steps" };
    pub const DSPARK_FORCE_DEPTH: Var = .{ .kind = .diag, .type = .int, .default = "unset (the round's own choice)", .owner = "engines/mlx/spec", .since = "unreleased", .doc = "K: every DeepSeek-V4.1 DSpark round, a group's slots and a lone request's, drafts and verifies min(K, drafted) drafts, the row choice and drafting backoff bypassed; a lone request copies none (0: the plain step, a lone request's pipelined); depth measurement" };
    pub const DSPARK_GROUP_BLOCK: Var = .{ .kind = .diag, .type = .int, .default = "unset (the model's block, 5)", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 group DSpark rounds draft K tokens a staged slot instead of the model's block (1 to the block; a lone round keeps the block): drafts and acceptance change, the verified words do not. Rank 0's plan carries it to the workers; a measurement" };
    pub const DSV41_HEAD_ARGMAX_GATHER: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "Gather each vocabulary shard's best value and ID on greedy DSpark verifies. Rank zero selects the result for both ranks." };
    pub const DSV41_GROUP_COSTS: Var = .{ .kind = .diag, .type = .flag, .default = "off (the group's row chooser on its fitted cost shape)", .owner = "engines/mlx/spec", .since = "unreleased", .doc = "DeepSeek-V4.1 DSpark group rounds price their rows on the round costs this process measures (a plain step by slots, what each draft row adds, the draft by staged slots and block, seeded from a tensor pair's 16-user rounds), at the group's own rate; each draft at no less than its slot's measured acceptance at its place; a staged slot's backoff charged what it adds to a drafting group, the group's own backoff what drafting at all cost. A line at load, and an info line every 64 rounds" };
    pub const DSPARK_PROFILE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v4", .since = "26.7.12", .doc = "DeepSeek-V4 DSpark per-round profile" };
    pub const DSPARK_TRACE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v4", .since = "26.7.12", .doc = "DeepSeek-V4 DSpark draft trace" };
    pub const DSV41_COMMIT_EARLY: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 DSpark rounds (group, and a lone state's) on a tensor pair, rank 0: the kept rows go to the DSpark windows on the GPU as soon as the round accepts them, and the other ranks are told then (a worker needs the binary that knows the message), so the writes run while the hosts finish the round; the same writes, so the same words" };
    pub const DSV41_COMMIT_EXACT: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 group DSpark rounds: every verify state writes its DSpark windows with the others' in one batch, each row the words of its own state's commit (a one-row keep on the one-row twin, 2 to 5 rows on the twin of MLX's `fp_qmv_wide`), so the drafts read the same windows; each rank reads its own" };
    pub const DSV41_COMMIT_RB2: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 with dsv41-commit-exact: two output rows per lane for the batched wide main_proj and wkv calls on kept rows, preserving each dot product's order" };
    pub const DSV41_COMMIT_SPLIT: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 with dsv41-commit-exact: commit long or excess keeps separately so the other states still write their DSpark windows in a batch" };
    pub const DSV41_DECODE_PROFILE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 batched decode stages (`[dsv41-dprof]`) on rank 0, one info line per shape every 32 calls (syncs every stage; its numbers are shares of a slower call). What each state runs for itself is timed over every state at once: `state_graph` (the host building those graphs), `win`, `compress`, `index` and `attn`" };
    pub const DSV41_DEC_PROJ_VERIFY: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 batched decode: a verify state's index queries and ratio-1 compressor rows also run on the batch's one-row twins, so each verify row gets plain decode's words for its token (the same math; MLX's few-row call rounds otherwise); measurement only, set it alike on every rank" };
    pub const DSV41_DEC_SUM_SPLIT: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "Split the tensor pair's 52..64-row bf16 decode sums at 512 KiB. Rank zero selects the mode for both ranks." };
    pub const DSV41_DIGEST: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 prompt chunk digest (`[dsv41-digest]`): at each chunk's end, on each rank that arms it, one info line a layer with a hash of its window ring, one a 4096-row block of its compressed rows and of its index keys, one a span of the stream the rank holds, and one for the logits at the prompt's end; two runs of one prompt part at the first line that differs (compare stream lines with the rank removed); each chunk's arrays are waited for, so timings are not the production path's" };
    pub const DSV41_DRAFT_AHEAD: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "engines/mlx/spec", .since = "unreleased", .doc = "Rank 0 of a DeepSeek-V4.1 tensor pair launches the next DSpark draft as the round before it ends: a lone greedy request's when its next tick drafts from its stages (its backoff owes no plain step, no copy round is due), a measured group round's for the slots its next round will stage (the group's gate and their backoffs owe none, no copy is due); the next round takes it where its states, positions and tokens match, else drafts afresh. Drafts never move the words; rank 0 reads it" };
    pub const DSV41_DRAFT_EARLY: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 group draft hands its first stage's query and kv projections to the GPU as soon as they are built, so the GPU starts while the host builds the rest of the draft: the same kernels on the same inputs, so the same words; each rank reads its own" };
    pub const DSV41_DRAFT_FREE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 group draft lets go of its graph's handles (all but its ids, confidences and rows) once it is handed to the GPU, so the frees run under the draft instead of after its read-back; each rank reads its own" };
    pub const DSV41_DRAFT_ATTN_GEMM: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 batched DSpark draft's stage attention runs its two f32 products as one launch each over the run's states instead of one or two MLX launches a state: MLX's own NAX GEMM statements on each state's shapes (the logits on its split K, the values on its regular kernel), so the same words; on NAX with TF32 where MLX takes those kernels, else today's calls. It turns `dsv41-draft-attn-ragged` on (the launch writes the pad). `=sm`: the softmax's max, sink, exps and row sum run as one launch too, MLX's statements in its order. Each rank reads its own" };
    pub const DSV41_DRAFT_ATTN_JOIN: Var = .{ .kind = .diag, .type = .text, .default = "unset (one product a state)", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 batched DSpark draft's stage attention runs its f32 products once over the run's states instead of once a state: qk = the logits' product, pv = the values', the bare token or all = both. Each rank reads its own; a product whose batched call MLX runs on another kernel changes the drafts' bits (the bit test `dsv41 draft attn join` names which do)" };
    pub const DSV41_DRAFT_ATTN_RAGGED: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 batched DSpark draft's states whose stage windows differ in length (contexts under the sliding window) share one stage attention call instead of one op chain a state: each state's logits are padded with -inf to the call's longest row, rows that MLX sums in one order a call (to 64 elements, or 65 to 512). The same draft words; each rank reads its own" };
    pub const DSV41_MARKOV_SHARD: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 on a tensor group: a lone DSpark draft's Markov chain in two launches a position and one more (each position's bias over the rank's rows and its best, then the tokens and confidences), around the op chain's gathers, the op chain's words; each rank reads its own" };
    pub const DSV41_MOE_ACT_ROWS: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 MoE calls of up to 16 rows (a lone DSpark draft's stages): the routed and shared experts' clamped SwiGLU, routing weight and cast in one launch each, the op chain's f32 roundings with its sigmoid read from a table of MLX's own, so the same words; each rank reads its own" };
    pub const DSV41_MOE_SB: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 sorted MoE gathers on 32-row double-buffered tiles (the DSpark stages' at a group draft's 48 rows) run on one weight buffer with the next K step's words in registers (`sb`), the same tiles and MMAs so the same words; each rank reads its own" };
    pub const DSV41_PLAIN_COMMIT_LATE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 DSpark: a plain decode step's window rows (main_proj and each stage's wkv) go to the GPU in an evaluation of their own right after the step's logits, so the token's read does not wait for them; the same ops, so the same words; each rank reads its own" };
    pub const DSV41_DRAFT_PROFILE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 batched DSpark draft stages (`[dsv41-draft-prof]`) on rank 0, one info line per state count every 32 drafts: the stages' input projections, attention (its host graph apart), output and sum, MoE and sum, then the head, the Markov chain and the host read before the verify (syncs every stage; its numbers are shares of a slower draft)" };
    pub const DSV41_ENGRAM_GCD: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 decode pass's Engram read-ahead (its `Prefetch`) runs as a work item on one of GCD's parked threads instead of a thread started for it, so its first rows come sooner after the token that names them: the same reads of the same rows; macOS only, each rank reads its own" };
    pub const DSV41_ENGRAM_EARLY: Var = .{ .kind = .diag, .type = .int, .default = "0 (off)", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 batched decode: an Engram layer's projection (it reads the table rows only, never the stream) runs in launches of 16 rows handed to the GPU ahead of its layer, N (1 to 4) of them behind each earlier layer once the rows are read, the rest just ahead of its own layer; the same kernel on the same rows, so the same words, and each rank reads its own. Measurement: the launches run beside the cross-rank sums and the small kernels of the layers before" };
    pub const DSV41_ENGRAM_EARLY_ROWS: Var = .{ .kind = .diag, .type = .int, .default = "16", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "with `dsv41-engram-early`: the rows a launch of the Engram projection takes (16, 32, 48 or 64). Fewer launches read the weight fewer times; a longer launch needs a longer stretch of the layers before it to run under. The same words at any value; each rank reads its own" };
    pub const DSV41_ENGRAM_READERS: Var = .{ .kind = .diag, .type = .int, .default = "64", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 Engram decode reads: the pool's threads, so the reads in flight (1 to 256), taken when the pool starts; the same bytes at any count, each rank reads its own. Measurement: the `dsv41 engram readers ubench` sweeps the counts on a pack's table" };
    pub const DSV41_WO_A_DEAL: Var = .{ .kind = .diag, .type = .text, .default = "unset (8x1)", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 fused wo_a at 1 to 3 rows as `<simdgroups>x<passes>`: simdgroups a threadgroup and weight passes of simdgroups x 8 outputs each, the head merged once for all of them. Every deal gives the same words; each rank reads its own" };
    pub const DSV41_ATTN_FRESH: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A lone DeepSeek-V4.1 decode call's attention reads the call's own window rows from the projection's output and the older keys from the ring as it was before the call, instead of waiting for the ring's write: the same key words; each rank reads its own" };
    pub const DSV41_ATTN_PSG: Var = .{ .kind = .diag, .type = .int, .default = "4", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 decode attention partials of a lone call: simdgroups a threadgroup (4, 8 or 16). Four score the keys; the P V dims are dealt over all of them. A dim's sum keeps its order, so the same words; each rank reads its own" };
    pub const DSV41_FFN_PRE_ONE: Var = .{ .kind = .diag, .type = .int, .default = "0 (off)", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 tensor rank runs a lone decode call's FFN up to its routes (the hc stage, the router's logits, the top-k) as one launch in place of three dependent ones; the value is the experts a router threadgroup (4, 8, 16 or 32; a bare token = 8). Each statement that makes a word keeps its threads and order, so the same words; each rank reads its own" };
    pub const DSV41_ROUTE_ONE_BARRIER: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 tensor rank takes the top-k of a decode call of up to 6 rows with one threadgroup barrier a pick (every simdgroup reduces the simdgroups' bests itself) in place of two barriers and a scan: the same routes and weights; each rank reads its own" };
    pub const DSV41_HC_STAGE_MC: Var = .{ .kind = .diag, .type = .int, .default = "1", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "With dsv41-route-one-barrier: the FFN's hc stage of a DeepSeek-V4.1 decode call of 4 to 6 rows takes this many mixes a threadgroup (2, 3, 4 or 6) over the one expanded stream, so its launch fits one pass of the GPU's cores. Each mix keeps its sums: the same words; each rank reads its own" };
    pub const DSV41_IN_PROJ_PASSES: Var = .{ .kind = .diag, .type = .int, .default = "1", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 decode in_proj: quads of q_kv / weights_proj / compressor rows a threadgroup takes one after the other (2, 4 or 8), the stream collapsed once for all of them. A row's dot is the same on any count; each rank reads its own" };
    pub const DSV41_IN_PROJ_FUSE_ROWS: Var = .{ .kind = .diag, .type = .int, .default = "2", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "With dsv41-in-proj-passes past 1: DeepSeek-V4.1 decode calls of up to this many rows (2 to 6) collapse the stream inside the in_proj launch, as 1 and 2 rows do today, instead of a stage launch before it. The same statements, so the same words; each rank reads its own" };
    pub const DSV41_MOE_UP_TG: Var = .{ .kind = .diag, .type = .int, .default = "64", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 decode MoE over mxfp4 experts, the gate/up launch of 1 to 6 rows: threads a threadgroup (32 to 1024). Its simdgroups are independent, so the same words on any size; each rank reads its own" };
    pub const DSV41_MOE_DOWN_PASSES: Var = .{ .kind = .diag, .type = .int, .default = "1", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 decode MoE over mxfp4 experts, the down launch of 1 to 6 rows: column groups a threadgroup takes one after the other. A column's sums are the same on any count; each rank reads its own" };
    pub const DSV41_ENGRAM_TRACE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "log each rank's Engram prompt grid references, distinct rows, LRU hits, table read time and take wait" };
    pub const DSV41_GAP_SPIN: Var = .{ .kind = .diag, .type = .int, .default = "0 (off)", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A lone DeepSeek-V4.1 DSpark round keeps one GPU thread spinning on a second stream from each read-back to the next commit, for at most this many microseconds a launch, so the commit does not find an idle GPU. No model kernel changes; each rank reads its own" };
    pub const DSV41_HOST_EARLY: Var = .{ .kind = .diag, .type = .text, .default = "unset (off)", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 DSpark rounds, the same words (each rank reads its own): draft = a draft's graph is handed to the GPU stage by stage, so a stage runs while the host builds the next; verify = a group verify's first layer hands its projections over before its attention is built; all (or the bare token) = both" };
    pub const DSV41_HOST_GAPS: Var = .{ .kind = .diag, .type = .int, .default = "0 (off)", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 decode: every N passes each rank writes a [dsv41-host-gaps] info line a pass kind (lone draft, verify, plain step; group draft, verify, plain step) from host timestamps: gap = read-back to the pass's first commit (the GPU has nothing queued), entry = the engine's part of it, mark = the plugin's prologue after it (a batched call: up to its first layer), steps = two points inside that prologue (a batched call: before and after rank 0's batch message), build = first to last commit, wait = last commit to read-back; with each report a line of MLX's buffer pool and active MB. Nothing else changes" };
    pub const DSV41_HC_MIX_DECODE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 batched decode calls of 17 to 64 rows launch the HC mix kernel with the rows and mixes a threadgroup measured fastest at each width on an M5 Ultra (`hcMixDecodeGeo`), in place of 4 rows and 6 mixes. With `=pad` each launch takes the lightest threadgroup that covers its rows in a grid of 72 to 80 threadgroups, some of them empty: one pass over the GPU's 80 cores at every width. The lanes that set the sums' order (the threadgroup's 1024 threads) do not change, so every mix keeps its words; each rank reads its own. Measurement" };
    pub const DSV41_HC_MIX_G: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 wide prompt layers (256 rows and up, the stock 1024-thread HC kernels) compute their 24 HC mixes by the stock launch's simdgroups: a threadgroup per stock simdgroup over a run of rows with its weights in registers, then the sums over the simdgroups in the stock order (prompt/hc_mix_g.zig); the same words, the stream read once a row. Each rank reads its own" };
    pub const DSV41_ROUTER_16: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 wide routers (MLX's regular NAX kernel's rows, a pair's NAX load) hand the matrix unit the bf16 rows and f16 weights in their own types, memory-fed 32-deep calls, where today's launch casts both to f32 (prompt/gate_gemm.zig `.gate16`). Each rank reads its own" };
    pub const DSV41_ROPE_PAIRS: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 wide prompt layers (256 rows and up, a pair's load) rope their query tails a thread a row and rope pair over every head, the angle's cos and sin made once for the row's heads (kernels/rope_tail_pairs.metal); the same words as rope_tail_only. Each rank reads its own" };
    pub const DSV41_COMP_MEM16: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 split prompt layers (a pair's NAX load, MLX's TF32 matmul on) project a ratio-2 compressor's kv and gate for every span of the rank in one launch with the bf16 rows and weights straight into the matrix unit, K in MLX's split partitions summed in its order (prompt/comp_split.zig); the same words as the per-span f32 chain. Each rank reads its own" };
    pub const DSV41_QMV_TWIN_R8: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 batched decode calls past 8 rows run the mxfp8 projection twin (the Engram projection, the index queries) at 8 rows a threadgroup and 4 outputs a simdgroup, in chunks of 8 rows, in place of 16 rows and 2 outputs: 8-15% faster at 16 to 64 rows on an M5 Ultra. Every variant gives a row its one-row words; each rank reads its own. Measurement" };
    pub const DSV41_PLAIN_EARLY: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A lone DeepSeek-V4.1 decode step whose token is still on the GPU commits the first layer it builds after reading that token back (the Engram layer) at its projections, so the GPU starts while the host builds the rest of the layer: the same kernels on the same inputs, so the same words; each rank reads its own" };
    pub const DSV41_PLAIN_SPLIT: Var = .{ .kind = .diag, .type = .int, .default = "0 (off)", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "Every N lone plain decode steps on a GPU token, one `[dsv41-plain-split]` info line: the host's mean us from the token's read-back to the step's next commit, and in it the Engram hash, the read-ahead's start and the wait for its rows. Timestamps only; each rank reads its own" };
    pub const DSV41_POOL_HOLD_IDLE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "engines/mlx/spec", .since = "unreleased", .doc = "With dsv41-pool-hold: a request's end keeps MLX's buffer pool (no more than the hold) when no other slot decodes too, where today the engine returns it then, so the next request's first rounds allocate and wire every buffer again. Allocation only, so the same words; rank 0's engine" };
    pub const DSV41_POOL_HOLD: Var = .{ .kind = .diag, .type = .int, .default = "0 (off: every cadence returns the pool)", .owner = "engines/mlx/spec", .since = "unreleased", .doc = "A DeepSeek-V4.1 DSpark request (lone or in a group) returns MLX's buffer pool at its 256-token cadence only when the pool holds more than this many MB; under it the cadence restarts and the next passes reuse the pool's buffers instead of allocating them again. A finished request's cleanup keeps the pool the same way while other slots decode. Allocation only, so the same words; rank 0's engine" };
    pub const DSV41_PREFILL_PROFILE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 prompt chunk stages (`[dsv41-prof]`), one info line a chunk on each rank that arms it (syncs every stage; arm every rank of a tensor group alike); each stage evaluated apart can change MLX's fusion, so its outputs, not only its timings, are not the production path's. The index scan is two stages, `idx_score` (the scores) and `idx_topk` (the picks from them), and `idx_cells` counts the scores made, rows times keys" };
    pub const DSV41_READ_CPU: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 DSpark rounds: the drafted ids and confidences and a greedy verify's ids reach the host through a view on the CPU stream, which MLX feeds through its fence, sooner than the command buffer's end. The same bits; each rank reads its own" };
    pub const DSV41_ROUTE_DUMP: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "rank 0 of a tensor split logs the routes of layers 0, 20 and 39 in one batched round of 64 (`[route-dump]`: rows, distinct experts, experts by rows), read on the host after the round" };
    pub const DSV41_ROUTER_TWIN: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "Share a tensor rank's bf16 router weights across up to 64 decode rows. Set on each rank." };
    pub const DSV41_ROUTE_IDS: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "`dsv41-route-dump` with each line's expert ids (` ids=`, row by row), what the MoE route bench reads (DSV41_BENCH_ROUTES)" };
    pub const DSV41_WO_A_RB2: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 batched calls of 2 rows or more run wo_a on the rows twin's rows_twin_wide_rb.metal (a group's words outermost, two output rows a lane, so each x read feeds both): the words of MLX's fp_qmv_wide at 2-16 rows and of the default twin past them, so each rank reads its own; the rows twin's load line names it" };
    pub const DSV41_ROWS_KEPT: Var = .{ .kind = .diag, .type = .text, .default = "unset (the default rows twin)", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 batched rounds past 16 rows run q_kv, wq_b and wo_b on the kept rows twin (rows_twin_kept.metal: the threadgroup deal picked a call); `short` also takes its short dequant, `all` that and wo_a's kept grouped kernel, `bare` is `all` with one-tile threadgroups whose matrix op runs outside the tile guard, `head` is `bare` with the 8-bit head on the kept kernel's tile-pair deals; the same words as the default twin every way, so each rank reads its own; one load line names it" };
    pub const DSV41_SOLO_WO_B: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 tensor rank runs wo_b of a lone 6-row decode call (a DSpark verify of 1 + 5 rows) on the rows twin instead of MLX's `fp_qmv_nax`: the same words, each rank reads its own" };
    pub const DSV41_SOLO_OFF: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "Use the plain single-Mac DeepSeek-V4.1 prompt path. Without this switch the resident model takes all eligible prompt improvements. Naming individual dsv41-solo prompt lifts isolates those lifts." };
    pub const DSV41_SOLO_HC: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 Mac outside a tensor split runs its wide prompt layers' HC mixes on a tensor pair's tiles (prompt/hc_tiles.zig `r8`; with dsv41-hc-mix-g by the stock launch's simdgroups): the stock sums, so the same words. Measurement" };
    pub const DSV41_SOLO_COMBINE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 Mac outside a tensor split runs a wide prompt MoE call's shared down projection as a tensor pair does: one NAX GEMM whose store adds the routed rows (kernels/combine_epi.metal), the stored shared row and the combine's order as before, so the same words. Measurement" };
    pub const DSV41_SOLO_CSORT: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 Mac outside a tensor split sorts a wide prompt MoE call's routed slots by a tensor pair's counting sort (prompt/moe_csort.zig: one histogram, scan and scatter for the order, inverse, weights and both tile lists) in place of two argsorts: the same order, so the same words. Measurement" };
    pub const DSV41_SOLO_FP4_GU: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 Mac outside a tensor split runs a wide prompt MoE call's mxfp4 gate/up bank (the Lossless pack) on a tensor pair's paired NAX kernel with its f32 epilogue (gate, up, clamped SwiGLU and weight in one launch) in place of the two gathers and moe_act: the same words. An affine bank takes the paired kernel already. Measurement" };
    pub const DSV41_SOLO_WHOLE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 Mac outside a tensor split runs a wide prompt MoE call's mapped (row-map and paired) NAX gathers with a tensor pair's whole fragments (gather_mapped_seg's WHOLE: a simdgroup's two fragments run whole once each holds a row); each launch's canary checks its words against the plain kernel's, so the same words. Measurement" };
    pub const DSV41_SOLO_WOA4: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 Mac outside a tensor split runs a wide prompt span's grouped wo_a on a tensor pair's four column bands (prompt/dense_tiles.zig `woa4`, MLX's batched matmul over independent output bands, each with the whole K): the same words. wo_a only; wq_b keeps MLX's schedule. Measurement" };
    pub const DSV41_SOLO_DENSE_KEEP: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 Mac outside a tensor split keeps its encoder layers' q_kv, wq_b, wo_a, wo_b and shared expert dequantized from the load on (`keepDense`), as a tensor pair does, so a prompt chunk does not dequantize them again: the same dequantization, so the same words. Costs about 6 GiB at the release's widths, which the load's bill counts. Measurement" };
    pub const DSV41_SOLO_POOL: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/config", .since = "unreleased", .doc = "A DeepSeek-V4.1 Mac outside a tensor split keeps MLX's buffer pool between prompt chunks and past the last one, through the first token (`ModelConfig.prefillKeepsPool`), as a tensor pair does, while the machine has room for it (`prefillPoolHasRoom`): the next chunk reuses the buffers instead of allocating them again. Allocation only, so the same words; it holds up to the pool cap (dsv41-solo-pool-cap). Measurement" };
    pub const DSV41_SOLO_POOL_CAP: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 Mac outside a tensor split raises MLX's buffer-pool cap to a tensor pair's 16 GiB for its load (`mlx_state.pair_pool_bytes`, put back when it unloads) and its prompt chunks keep their pool under it (`ModelConfig.prefillPoolCap`), unless MLX_SERVE_CACHE_LIMIT names a cap. Up to 16 GiB of free buffers stay in the process, at decode too. Allocation only, so the same words. Measurement" };
    pub const DSV41_HC_H_FIRST: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 verify of 17 to 64 rows hands its HC stage's normed input over without waiting for the stage's mixes: hc_norm's collapse and norm read the stream and the previous mix only, so they run on a stand-in for the mixes and the split runs on hc_split (hc_norm's split statements) after the mix; the same words, each rank reads its own" };
    pub const DSV41_ENGRAM_WIRE: Var = .{ .kind = .diag, .type = .int, .default = "0 (off)", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 tensor rank, batched decode: an Engram layer's projection in launches of this many output columns (a multiple of 256), one carried by each cross-rank sum of the layers before it so it runs while the sum is on the wire, the rest at its layer. A column's words are its own weight row's, whichever launch holds it; each rank reads its own" };
    pub const DSV41_IDX_SHORT: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 decode call (up to 6 rows a state) whose rows reach at most `index_topk` index keys at an index source takes every key it reaches as its picks, ascending then -1, without the index queries, weights, scores or top-k launches: the fused top-k keeps all of them whatever their scores, so the same picks; each rank reads its own" };
    pub const DSV41_VERIFY_COMP_BATCH: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 batched round of 2 to 16 states pools every state's groups at a ratio-2 KV source in one launch per step (the pairs gathered, pooled, normed, the index keys on the gemv twin, both roped at a position a row), then appends each state's rows, in place of a chain of launches a state: every op is a row's or a group's own, so the same words, and each rank reads its own" };
    pub const DSV41_SOLO_WAIT_OFF: Var = .{ .kind = .diag, .type = .text, .default = "unset (every cut on)", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 DSpark rounds, for an A/B of their wait cuts (each gives the same words; each rank reads its own): engram = a verify reads its Engram rows at its forward, not while the draft runs (a lone round's every row, a group round's first rows); host = a lone verify commits its first layer whole and a round frees its handles where it lets go of them; all (or the bare token) = every cut off. The `[dsv41-solo-wait]` and `[dsv41-group-wait]` info lines count them: rank 0 at the end of each request, every rank at its next prompt chunk" };
    pub const DSV41_ATTN_WIN: Var = .{ .kind = .diag, .type = .text, .default = "unset: every key staged", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "a wide prompt layer's attention on exact variants of its launches (prompt/attn_core.zig): `qk` the scores read a row's window keys where they lie, with no staging, `pv` the heads do, `both`; `pv32` a 32-head rank's heads take all 32 heads in one tensor-op call, two simdgroups a threadgroup; `pv32win` = pv + pv32, `qkpv32` = qk + pv32, `all` = qk + pv + pv32; `frag` a 32-head rank's scores and heads on the fragment kernels (the keys loaded straight into the tensor op's register operand, nothing staged in threadgroup memory). `frag4` unrolls four score steps and stores four channels together at 512 channels and four groups. The same operands in the same steps" };
    pub const DSV41_ATTN_ORDER: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "a tensor pair's wide prompt layer commits a full piece's spans' attention stage by stage (their scores, then their probabilities, then the piece's heads and sum) in place of span by span: the same launches on the same inputs, encoded so the launches of a stage overlap" };
    pub const DSV41_IDX_GROUP_REAL: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 tensor pair groups a split index layer's spans by the rank's real score scratch (128 rows of f32 scores a span, no candidate mask) under the same 2.5 GiB bound: fewer evaluations and picks gathers a long chunk, the same picks; rank 0's plan carries it" };
    pub const DSV41_IDX_UNIT_SCALE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "Test the NAX pair's factored int8 index scorer. Coded rows whose scaled head weights fit the normal-range proof apply the key unit after the head sum" };
    pub const DSV41_IDX_ROW_PAIRS: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "Give each simdgroup two query rows in order and read adjacent key tiles across the grid's y axis. Implies dsv41-idx-keys-direct on a NAX pair." };
    pub const DSV41_IDX_BALANCE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "Balance the encoder index queries and keys by reciprocal powers of two in the int8 coder. Each rank keeps its original bf16 fallback and score words." };
    pub const DSV41_IDX_KEYS_DIRECT: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A NAX pair's factored int8 index scorer (implies dsv41-idx-unit-scale) reads each 32-key tile where it lies for launches whose key count is a multiple of 32, with no threadgroup copy and no barrier a tile: the same operands, so the same words; each rank reads its own" };
    pub const DSV41_ATTN_ORDER_FROM: Var = .{ .kind = .diag, .type = .int, .default = "0 (every chunk)", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "with dsv41-attn-order: a prompt chunk commits its pieces' attention stage by stage only from this position on, before it span by span: the same launches on the same inputs (only the commit order moves); each rank reads its own" };
    pub const DSV41_TAIL_AHEAD: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "a tensor pair's rank 0 reads a prompt's last chunk ahead with the tail under 512 rows the engine merges into it, so that chunk runs whole on rows read during the one before, not led with its first half while its rows are read: the same words; rank 0's choice" };
    pub const DSV41_IDX8_STATS: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 int8 index scorer counts (`[dsv41-idx8]`), armed with `dsv41-prefill-profile` on the same ranks: for each index layer of a prompt chunk, how many of the chunk's new keys (and whole 32-key tiles) and of its queries' heads (and whole rows) the int8 scorer takes, why the others are refused, and how far apart the blocks' scales lie; counted on the host, on any load" };
    pub const DSV41_TAP_DIR: Var = .{ .kind = .diag, .type = .text, .default = "unset (no tap)", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "calibration tap directory for the built-in DeepSeek-V4.1 ablation stream tap: each prompt forward's per-layer stream means (its last rows) as tap-<stamp>.npy beside its .json sidecar, the dir 0700, the files 0600; a bare token or =0 leaves it off" };
    pub const DSV41_TP_INLINE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "engines/mlx/cluster", .since = "unreleased", .doc = "Rank 0 of a DeepSeek-V4.1 tensor group sends a message and its int32 parts of up to 16 KiB (a step's ids, a batch or draft body) in one write on the worker's bell instead of a header and each part on the RDMA link; a worker takes either. The same message; rank 0 reads it" };
    pub const DSV41_TP_MASKS: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "engines/mlx/cluster", .since = "unreleased", .doc = "Together with dsv41-tp-inline on rank 0, include the batch's suppression masks as true intervals when they fit the bell. Requires workers that understand the mask flag" };
    pub const DSV41_TICK: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "engines/mlx/spec", .since = "unreleased", .doc = "DeepSeek-V4.1 groups of 16 on a tensor pair log the engine tick in microseconds on rank 0 and the time between batch, commit and draft messages on the worker" };
    pub const DSV41_TP_MSG_US: Var = .{ .kind = .diag, .type = .int, .default = "0 (off)", .owner = "engines/mlx/cluster", .since = "unreleased", .doc = "Rank 0 of a DeepSeek-V4.1 tensor group: every N messages to the workers, one `[dist] tp messages` info line with their mean and longest time to send (us) and how many rode the bell (`dsv41-tp-inline`)" };
    pub const DSV41_TWIN_TUNE: Var = .{ .kind = .diag, .type = .text, .default = "unset (`default`)", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "a tensor rank's MoE twin deal by name (`moe_fp4.deals`: default = cs2-split-g4096, base, split-g8192, cs2-split-g8192, cs2-dc4-split-g8192, cs2-split-g16384, cs2-split-gmax, cs2-dc4-split-gmax, cs2-split-gmax-t128, cs4-rg2-split-g8192); every deal gives the same words, so each rank reads its own; one load line names it" };
    pub const DSV41_VERIFY_WHOLE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 batched decode call (a group verify or plain step) builds its stream and FFN mix as one array each, the states' rows views of them, where today each state's rows are built apart and joined again in the first layer: the same rows in the same order, so the same words, with fewer launches and host ops before the first commit; each rank reads its own" };
    pub const DSV41_WOA_RUN_FOUR: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "Group four prompt spans per rank in each output projection and scatter on full wide halves. Rank zero sends the plan to both ranks." };
    pub const DSV41_WOA_GROUP_Y: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "A DeepSeek-V4.1 tensor pair's full prompt piece runs its grouped wo_a launch (woa_piece.metal) with the group as the slow part of threadgroup y instead of threadgroup z, so a group's tiles run together: the same words (only where a tile runs moves); each rank reads its own. Measurement" };
    pub const DSV41_VERIFY_COMMIT_ROWS: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "DeepSeek-V4.1 group DSpark rounds: a verify state that kept 2 or more rows writes its DSpark windows with the other states' in one batch on one-row words (a one-row keep always does); MLX's few-row call rounds them otherwise. Only the drafts' context changes, never the verified words; measurement, set it alike on every rank" };
    pub const DSV41_VERIFY_HC_FUSE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "Fuse the hyper-connection stages of 17 to 64 row tensor verifies. Set on each rank." };
    pub const DSV4_SKIP_MOE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v4", .since = "26.8.1", .doc = "set: DeepSeek-V4 decode skips the MoE (timing only, garbage output)" };
    pub const DSV4_TRACE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/deepseek_v4", .since = "26.8.1", .doc = "DeepSeek-V4 decode trace (exactly 1)" };
    pub const DUMP_RESTORE: Var = .{ .kind = .diag, .type = .text, .default = "unset", .owner = "engines/mlx/cache", .since = "26.9.3", .doc = "dir: dump restored prefix-cache state" };
    pub const FORCE_GPU_FAMILY_FALLBACK: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "mlx", .since = "26.7.10", .doc = "=1: report no NAX (the pre-NAX GPU-family fallback)" };
    pub const GDN_UBENCH: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/blocks/gdn", .since = "26.7.7", .doc = "GDN µbench: sequential kernel vs bare qmm at 27B shapes (attribution)" };
    pub const GGUF_NAX_UBENCH: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/quant/gguf", .since = "26.11.2", .doc = "GGUF expert-bank ubenches at the DeepSeek-V4.1 Coder's shapes (prefill on the matrix units, decode gathers) against MLX's 2-bit affine" };
    pub const GQMM_UBENCH: Var = .{ .kind = .diag, .type = .text, .default = "unset", .owner = "sdk/blocks/moe", .since = "26.10.2", .doc = "gather-QMM NAX ubench (`sweep`: every tile config)" };
    pub const H3_SPLIT_SHARE: Var = .{ .kind = .diag, .type = .float, .default = "the calibrated cut", .owner = "plugins/minimax_h3", .since = "26.10.3", .doc = "H3 cluster: share of rows kept on this Mac (0..1)" };
    pub const KVQ_UBENCH: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "engines/mlx/cache", .since = "26.7.12", .doc = "kv-quant decode attention ubench" };
    pub const LAGUNA_UBENCH: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/laguna", .since = "26.7.12", .doc = "Laguna-XS decode µbench: bf16 attention projections" };
    pub const LAYER_CAP: Var = .{ .kind = .diag, .type = .int, .default = "0 (all layers)", .owner = "engines/mlx/diag", .since = "26.7.12", .doc = "run only the first N layers (timing only, garbage output; DeepSeek-V4 too)" };
    pub const LTX_AUDIO_TRACE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/ltx", .since = "26.7.1", .doc = "LTX audio decoder shape trace on stderr" };
    pub const MINIMAX_H3_ABLATE: Var = .{ .kind = .diag, .type = .text, .default = "unset", .owner = "plugins/minimax_h3", .since = "26.8.2", .doc = "H3 ablation arms" };
    pub const MLX_FAULT_CHUNK: Var = .{ .kind = .diag, .type = .int, .default = "0", .owner = "mlx", .since = "26.9.2", .doc = "inject a Metal OOM at the n-th prefill checkpoint" };
    pub const MLX_FAULT_KIND: Var = .{ .kind = .diag, .type = .text, .default = "the OOM", .owner = "mlx", .since = "26.10.3", .doc = "injected fault kind (`cuda_lost`)" };
    pub const MLX_FAULT_STEP: Var = .{ .kind = .diag, .type = .int, .default = "0", .owner = "mlx", .since = "26.9.2", .doc = "inject a Metal OOM at the n-th decode checkpoint" };
    pub const MOE_NAX_FRINGE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/blocks/moe", .since = "unreleased", .doc = "With moe-nax-memfed, load the last expert fragment whole where the input buffer permits it and fetch mapped weights before the barrier. Each rank reads its own." };
    pub const MOE_NAX_MEMFED: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/blocks/moe", .since = "unreleased", .doc = "The sorted MoE gathers without a row map (a prompt's down projection) run a full 16-row fragment's 32-deep K sub-step as one matrix-unit call that reads the activations and the weight tile from memory itself, in place of fragment loads and two 16-deep calls: the same K steps in the same order, so the same words. Read when the gather kernels are first built; each rank reads its own. Measurement" };
    pub const MOE_NAX_K32: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/blocks/moe", .since = "unreleased", .doc = "The sorted MoE gathers' matrix-unit calls (prompt experts: gate/up, down) take two 16-deep steps of K a call instead of one: the unit runs the same steps in the same order, so the same words, and pays a call's fixed cost once. Read when the gather kernels are first built; each rank reads its own. Measurement" };
    pub const MOE_GATHER_TRACE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/blocks/moe", .since = "26.7.10", .doc = "trace in the MoE gather ubench" };
    pub const MOE_GATHER_UBENCH: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/blocks/moe", .since = "26.7.10", .doc = "MoE decode gather µbench" };
    pub const MOE_WSUM_UBENCH: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/blocks/moe", .since = "26.10.1", .doc = "MoE prefill expert reduction ubench" };
    pub const MTP_TRACE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "engines/mlx/spec", .since = "26.7.7", .doc = "MTP per-round trace (exactly 1)" };
    pub const MTP_TRACE_SYNC: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "engines/mlx/spec/mtp", .since = "26.8.11", .doc = "drain the GPU before each traced MTP verify" };
    pub const MUSIC3_COST_PROBE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/music3", .since = "26.8.6", .doc = "Music3 depth decoder cost laps" };
    pub const PREFILL_QMM_UBENCH: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/blocks/linear", .since = "26.7.10", .doc = "prefill qmm µbench: stock qmm vs dequant+GEMM at 27B prefill shapes" };
    pub const PREFILL_TRACE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "engines/mlx/generate", .since = "26.5.6", .doc = "prefill phase trace at info (exactly 1)" };
    pub const QWEN4_DEBUG_SCORES: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/qwen4_exp/qsa", .since = "26.8.11", .doc = "set: qwen4 QSA indexer scores on stderr" };
    pub const QWEN4_DUMP_QSA_BLOCKS: Var = .{ .kind = .diag, .type = .text, .default = "off", .owner = "plugins/qwen4_exp/qsa", .since = "26.9.3", .doc = "dump the QSA selected blocks" };
    pub const QWEN4_GDN_CHECK: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/blocks/gdn", .since = "26.8.11", .doc = "check the fused GDN arm against the op chain per layer" };
    pub const QWEN4_NO_POOLED: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/qwen4_exp/qsa", .since = "26.8.11", .doc = "set: fail when the QSA pooled-key cache is missing" };
    pub const QWEN4_OPCOUNT: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/qwen4_exp", .since = "26.8.11", .doc = "qwen4 forward op counts" };
    pub const QWEN4_PROFILE_ATTN: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/qwen4_exp", .since = "26.10.1", .doc = "qwen4 attention profile" };
    pub const QWEN4_PROFILE_FWD: Var = .{ .kind = .diag, .type = .text, .default = "off", .owner = "plugins/qwen4_exp", .since = "26.8.11", .doc = "qwen4 forward profile (1: verify widths, all: every width)" };
    pub const QWEN4_PROFILE_QSA: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/qwen4_exp/qsa", .since = "26.9.1", .doc = "qwen4 QSA profile" };
    pub const QWEN4_STANDIN: Var = .{ .kind = .diag, .type = .text, .default = "unset", .owner = "sdk/diag", .since = "26.8.11", .doc = "qwen4 stand-in arms, comma list (gdn, ...)" };
    pub const QWEN4_STREAM_F32: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/qwen4_exp", .since = "26.8.11", .doc = "set: qwen4 residual stream in f32 (the math oracle)" };
    pub const STEP_TRACE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "engines/mlx/generate", .since = "26.10.2", .doc = "per-step decode trace" };
    pub const TTS_TRACE: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "plugins/qwen3_tts", .since = "26.6.13", .doc = "Qwen3-TTS first frames' codes on stderr" };
    pub const VERIFY_WIDTH_UBENCH: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/blocks/linear", .since = "26.8.5", .doc = "spec-verify width sweep µbench" };
    pub const MLX_SERVE_GGUF_INT8_ACT: Var = .{ .kind = .public, .type = .flag, .default = "off", .owner = "sdk/quant/gguf", .since = "26.11.2", .doc = "LOSSY, opt-in: quantize activations to q8_1 and dot GGUF weights with __dp4a, llama.cpp's own decode numerics (CUDA; k-quants are ALU-bound without it)" };
    pub const GGUF_PREFILL_UBENCH: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/quant/gguf", .since = "26.11.2", .doc = "GGUF linear ubench across prefill widths: the materialize + GEMM split per shape" };
    pub const GGUF_MOE_UBENCH: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/quant/gguf", .since = "26.11.2", .doc = "GGUF MoE decode gather ubench: the gather against the same weight volume through the plain matvec" };
    pub const GGUF_Q8_UBENCH: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/quant/gguf", .since = "26.11.2", .doc = "GGUF q8_0 decode matvec ubench: GB/s per kernel over the LFM2 shapes" };
    pub const VQMM_FN_UBENCH: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/blocks/linear", .since = "26.10.2", .doc = "verifyQmm Flash Next shapes µbench: stock vs plain vs NAX per width" };
    pub const VQMM_MIXED_UBENCH: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/blocks/linear", .since = "26.7.10", .doc = "verifyQmm mixed-width NAX µbench" };
    pub const VQMM_PARITY_DEBUG: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/blocks/linear", .since = "26.8.10", .doc = "test input read by `expectVerifyQmmNoWorseThanStock`" };
    pub const VQMM_UBENCH: Var = .{ .kind = .diag, .type = .flag, .default = "off", .owner = "sdk/blocks/linear", .since = "26.7.7", .doc = "verifyQmm µbench: kernel vs stock per 27B shape" };

    // ── test inputs ──
    pub const ACESTEP_COND: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.7.2", .doc = "acestep oracle: condition encoder matches reference" };
    pub const ACESTEP_COVER_COND: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.8.10", .doc = "acestep oracle: cover DiT velocity matches reference" };
    pub const ACESTEP_COVER_E2E_LATENTS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.8.10", .doc = "acestep oracle: cover e2e denoise matches reference" };
    pub const ACESTEP_COVER_E2E_NOISE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.8.10", .doc = "acestep oracle: cover e2e denoise matches reference" };
    pub const ACESTEP_COVER_E2E_TEXT_HIDDEN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.8.10", .doc = "acestep oracle: cover e2e denoise matches reference" };
    pub const ACESTEP_COVER_NOISE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.8.10", .doc = "acestep oracle: cover DiT velocity matches reference" };
    pub const ACESTEP_COVER_SRC: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.8.10", .doc = "acestep oracle: cover e2e denoise matches reference" };
    pub const ACESTEP_COVER_V1: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.8.10", .doc = "acestep oracle: cover DiT velocity matches reference" };
    pub const ACESTEP_DETOK: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.8.10", .doc = "acestep oracle: FSQ detokenizer matches reference (cos + scale)" };
    pub const ACESTEP_DIT_NOISE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.7.2", .doc = "acestep oracle: DiT velocity matches reference" };
    pub const ACESTEP_DIT_V1: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.7.2", .doc = "acestep oracle: DiT velocity matches reference" };
    pub const ACESTEP_E2E_LATENTS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.7.2", .doc = "acestep oracle: e2e denoise matches reference" };
    pub const ACESTEP_LYRIC_EMBEDS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.7.2", .doc = "acestep oracle: condition encoder matches reference" };
    pub const ACESTEP_LYRIC_LEN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.7.2", .doc = "acestep oracle: condition encoder matches reference" };
    pub const ACESTEP_REFCOND: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.8.10", .doc = "acestep oracle: condition encoder with reference audio matches reference" };
    pub const ACESTEP_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the tests skip", .owner = "plugins/acestep", .since = "26.7.2", .doc = "ACE-Step pack for the live engine tests" };
    pub const ACESTEP_TEXT_HIDDEN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.7.2", .doc = "acestep oracle: text encoder hidden states match reference" };
    pub const ACESTEP_TEXT_IDS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.7.2", .doc = "acestep oracle: prompt tokenization matches reference ids" };
    pub const ACESTEP_TEXT_LEN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.7.2", .doc = "acestep oracle: condition encoder matches reference" };
    pub const ACESTEP_TOK_HINTS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.8.10", .doc = "acestep oracle: FSQ tokenizer hints + indices match reference" };
    pub const ACESTEP_TOK_INDICES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.8.10", .doc = "acestep oracle: FSQ tokenizer hints + indices match reference" };
    pub const ACESTEP_TOK_Z: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.8.10", .doc = "acestep oracle: FSQ tokenizer hints + indices match reference" };
    pub const ACESTEP_VAEDEC_LAT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.7.2", .doc = "acestep oracle: VAE decode matches reference" };
    pub const ACESTEP_VAEDEC_WAV: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.7.2", .doc = "acestep oracle: VAE decode matches reference" };
    pub const ACESTEP_VAEENC_AUDIO: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.7.2", .doc = "acestep oracle: condition encoder with reference audio matches reference" };
    pub const ACESTEP_VAEENC_MEAN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/acestep", .since = "26.7.2", .doc = "acestep oracle: VAE encode mean matches reference" };
    pub const ANE_CORES_27B: Var = .{ .kind = .fixture, .type = .flag, .default = "off", .owner = "engines/ane", .since = "26.10.3", .doc = "dump: the shared prefill cores for the ANE runner (ANE_CORES_DIR, ANE_CORES_CTXS)" };
    pub const ANE_CORES_CTXS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/ane", .since = "26.10.3", .doc = "dump: the shared prefill cores for the ANE runner (ANE_CORES_DIR, ANE_CORES_CTXS)" };
    pub const ANE_CORES_DIR: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/ane", .since = "26.10.3", .doc = "dump: the shared prefill cores for the ANE runner (ANE_CORES_DIR, ANE_CORES_CTXS)" };
    pub const ANE_CORES_NO_GDN: Var = .{ .kind = .fixture, .type = .flag, .default = "off", .owner = "engines/ane", .since = "26.10.3", .doc = "dump: the shared prefill cores for the ANE runner (ANE_CORES_DIR, ANE_CORES_CTXS)" };
    pub const ANE_DRAFT_DIR: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/ane", .since = "26.10.3", .doc = "dump: the drafter program for the ANE runner (ANE_DRAFT_DIR, ANE_DRAFT_PACK = a drafter dir)" };
    pub const ANE_DRAFT_PACK: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/ane", .since = "26.10.3", .doc = "dump: the drafter program for the ANE runner (ANE_DRAFT_DIR, ANE_DRAFT_PACK = a drafter dir)" };
    pub const ANE_DUMP_CTXS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/ane", .since = "26.10.3", .doc = "dump: one lane program for the ANE runner (ANE_DUMP_DIR, ANE_DUMP_PACK, ANE_DUMP_FIRST/LAYERS…" };
    pub const ANE_DUMP_DIR: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/ane", .since = "26.10.3", .doc = "dump: one lane program for the ANE runner (ANE_DUMP_DIR, ANE_DUMP_PACK, ANE_DUMP_FIRST/LAYERS…" };
    pub const ANE_DUMP_FIRST: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "engines/ane", .since = "26.10.3", .doc = "dump: one lane program for the ANE runner (ANE_DUMP_DIR, ANE_DUMP_PACK, ANE_DUMP_FIRST/LAYERS…" };
    pub const ANE_DUMP_LANE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/ane", .since = "26.10.3", .doc = "dump: one lane program for the ANE runner (ANE_DUMP_DIR, ANE_DUMP_PACK, ANE_DUMP_FIRST/LAYERS…" };
    pub const ANE_DUMP_LANES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/ane", .since = "26.10.3", .doc = "dump: one lane program for the ANE runner (ANE_DUMP_DIR, ANE_DUMP_PACK, ANE_DUMP_FIRST/LAYERS…" };
    pub const ANE_DUMP_LAYERS: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "engines/ane", .since = "26.10.3", .doc = "dump: one lane program for the ANE runner (ANE_DUMP_DIR, ANE_DUMP_PACK, ANE_DUMP_FIRST/LAYERS…" };
    pub const ANE_DUMP_PACK: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/ane", .since = "26.10.3", .doc = "dump: one lane program for the ANE runner (ANE_DUMP_DIR, ANE_DUMP_PACK, ANE_DUMP_FIRST/LAYERS…" };
    pub const ANE_HEAD_DIR: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/ane", .since = "26.10.3", .doc = "dump: head variants for the ANE runner (ANE_HEAD_DIR, ANE_HEAD_PARTS, ANE_HEAD_NOT)" };
    pub const ANE_HEAD_NOT: Var = .{ .kind = .fixture, .type = .flag, .default = "off", .owner = "engines/ane", .since = "26.10.3", .doc = "dump: head variants for the ANE runner (ANE_HEAD_DIR, ANE_HEAD_PARTS, ANE_HEAD_NOT)" };
    pub const ANE_HEAD_PARTS: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "engines/ane", .since = "26.10.3", .doc = "dump: head variants for the ANE runner (ANE_HEAD_DIR, ANE_HEAD_PARTS, ANE_HEAD_NOT)" };
    pub const ANE_TEST_LANES: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "engines/ane", .since = "26.10.3", .doc = "test input read by `testModel`" };
    pub const ANE_TEST_PACK: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/ane", .since = "26.10.3", .doc = "test input read by `testModel`" };
    pub const CLEF_HTTP_URL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/clef", .since = "26.10.2", .doc = "clef HTTP: discovery, both APIs, images, invalid inputs, isolation and unload (CLEF_HTTP_URL)" };
    pub const CLEF_TEST_EXPECTED: Var = .{ .kind = .fixture, .type = .text, .default = "tests/fixtures/clef/expected.json", .owner = "plugins/clef", .since = "26.10.2", .doc = "Clef HTTP oracle" };
    pub const CLEF_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/clef", .since = "26.10.2", .doc = "clef: live joint head agrees with the published MLX loader" };
    pub const CLEF_TEST_REFERENCE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/clef", .since = "26.10.2", .doc = "clef: live joint head agrees with the published MLX loader" };
    pub const CLEF_TEST_VISION_REFERENCE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/clef", .since = "26.10.2", .doc = "clef: live joint head agrees with the published MLX loader" };
    pub const DFLASH2_ASSISTANT_DIR: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/mlx/spec/dflash", .since = "26.8.10", .doc = "dflash2 fixture parity: conv block forward + greedy selector path vs z-lab model_mlx" };
    pub const DFLASH2_FIXTURES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/mlx/spec/dflash", .since = "26.8.10", .doc = "dflash2 fixture parity: conv block forward + greedy selector path vs z-lab model_mlx" };
    pub const DFLASH_ASSISTANT_DIR: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/mlx/spec/dflash", .since = "26.8.5", .doc = "dflash fixture parity: encoder + two draft rounds vs transformers reference" };
    pub const DFLASH_FIXTURES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/mlx/spec/dflash", .since = "26.8.5", .doc = "dflash fixture parity: encoder + two draft rounds vs transformers reference" };
    pub const DSV41_BENCH_ATTN: Var = .{ .kind = .fixture, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 bench: one-token decode attention as a dependent chain (DSV41_BENCH_ATTN)" };
    pub const DSV41_PREFILL_TEXT: Var = .{ .kind = .fixture, .type = .text, .default = "unset", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "Prompt text file for the DeepSeek prefill benchmark." };
    pub const DSV41_BENCH_ENGRAM: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "Directory of a split MXFP8 release pack for the 8192-token Engram reader benchmark (resident scales, as a tensor pair loads them)." };
    pub const DSV41_BENCH_GATHER32: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "dsv41 bench: a tensor rank's 32-head attention core per 8192-row chunk, the f16 fallback against the matrix-unit gather (DSV41_BENCH_GATHER32 = reps)" };
    pub const DSV41_BENCH_HC: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 bench: one hyper-connection stage as a dependent chain (DSV41_BENCH_HC = rows)" };
    pub const DSV41_BENCH_MOEK: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 bench: one-token FFN as a dependent chain, composed vs kernels (DSV41_BENCH_MOEK)" };
    pub const DSV41_BENCH_MOEP: Var = .{ .kind = .fixture, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "dsv41 bench: a tensor rank's MXFP4 experts over an 8192-row prompt chunk, split gate/up vs the paired kernel (DSV41_BENCH_MOEP)" };
    pub const DSV41_BENCH_ROUTES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "dsv41 dec moe_fp4: a file of `[route-dump]` lines with their ids (`dsv41-route-ids`); a tensor rank's MoE timed on those routes, today's launches in 16-row slices and the sorted experts, against the routes' union bytes" };
    pub const DSV41_REGION_ROWS: Var = .{ .kind = .fixture, .type = .flag, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "dsv41 region rows: 16 rows inside a 16-, 32- and 64-row compiled stretch compared bit for bit, layer by layer and stretch by stretch (`[region-rows]` lines)" };
    pub const DSV41_ENGRAM_BENCH: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "a pack dir: dsv41 engram readers ubench times a decode read of 768 and 2304 cold rows of its first Engram table at 8 to 256 reads in flight (`[engram-readers]` lines)" };
    pub const DSV41_DRAFT_BLOCK: Var = .{ .kind = .fixture, .type = .flag, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "dsv41 draft block: 16 states' first k drafts from a 5-row block and from a (k + 1)-row block compared bit for bit (`[draft-block]` lines)" };
    pub const DSV41_WIDE_VERIFY: Var = .{ .kind = .fixture, .type = .flag, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "dsv41 wide verify: a tensor rank's 16 states verifying 1 + k rows (k = 1..3) against k + 1 plain 16-state steps, logits bit for bit (`[wide-verify]` lines)" };
    pub const DSV41_BENCH_ENGRAM_RUN: Var = .{ .kind = .fixture, .type = .text, .default = "unset", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "Repetitions timing a rank's MXFP8 Engram projection and gate over 256-row spans or all its rows together." };
    pub const DSV41_BENCH_DEC_ENGRAM: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test checks the words only", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "dsv41 dec engram: an Engram layer's write for a batch of decode states timed a launch a state and as one launch, and its projection alone on each variant of the mxfp8 twin (DSV41_BENCH_DEC_ENGRAM = reps)" };
    pub const DSV41_BENCH_COMPRESS_RUN: Var = .{ .kind = .fixture, .type = .text, .default = "unset", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "Repetitions timing the split compressor and CED boundary on the release shapes." };
    pub const DSV41_BENCH_OUT_PIECE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test checks the words only", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "dsv41 out piece: a tensor rank's wo_a, wo_b and sum pieces per 8192-row chunk timed span by span, with one wo_b a piece and with one wo_a launch a piece, and a layer's dense weights dequantized (DSV41_BENCH_OUT_PIECE = reps)" };
    pub const DSV41_BENCH_COMBINE_EPI: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test checks the words only", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "dsv41 combine epi: a layer's shared down projection and MoE combine per 8192 rows timed as two passes and as one GEMM with the combine in its store (DSV41_BENCH_COMBINE_EPI = reps)" };
    pub const DSV41_BENCH_IDX_UNIT: Var = .{ .kind = .fixture, .type = .int, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "dsv41 idx unit bench: repetitions of each scorer over one rank's three index layers in a 32768-token chunk starting at 520 or 928 Ki tokens" };
    pub const DSV41_BENCH_IDX_PAD: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "dsv41 idx pad bench: a tensor rank's index stage over a 32768-row chunk's three encoder index layers at 65k, 262k and 520k keys, each span's scores at its own size against padded sizes and the padded scores picked by the decode top-k's block pipeline, with the wide layers' own buffers after every index layer, under named MLX buffer-pool caps, and on NAX the padded sizes on the int8 scorer (DSV41_BENCH_IDX_PAD = reps, then caps in GiB; default 16, a pair's, and 32; gN: at most N spans evaluated together; s: also time the scores without the picks)" };
    pub const DSV41_BENCH_IDX_BALANCE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: skip timing", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "Repetitions for the dsv41 idx balance bench of a late span with staged and direct keys." };
    pub const DSV41_BENCH_IDX_DIRECT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "dsv41 idx keys direct bench: a tensor rank's 128 rows of a span over 262k and 491k keys, the factored int8 scorer with its key tiles staged against read where they lie (dsv41-idx-keys-direct), on coded rows and on rows with a refused head one in seven, ms and ps a cell and the score words that differ (DSV41_BENCH_IDX_DIRECT = reps)" };
    pub const DSV41_BENCH_IDX_INT8: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "dsv41 idx int8 bench: a tensor rank's 128 rows of a span scored over 65k, 262k and 520k keys by the wide NAX scorer and by the int8 one (coded inputs, and inputs that refuse some query rows, some key tiles, both or all), ms and ps a cell, and the count of score words and picks that differ (DSV41_BENCH_IDX_INT8 = reps, then the pool cap in GiB, default 16)" };
    pub const DSV41_EXACT_GATE: Var = .{ .kind = .fixture, .type = .flag, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.11.3", .doc = "dsv41 exact: verify rows equal serial steps bit for bit at the release shapes (DSV41_EXACT_GATE)" };
    pub const DSV41_EXACT_GATE_BATCHED: Var = .{ .kind = .fixture, .type = .text, .default = "unset: every part exact", .owner = "plugins/deepseek_v41", .since = "26.11.3", .doc = "dsv41 exact gate: the parts it leaves on the batched kernels (comma list of tail, engram, head, argmax), to measure what each contributes" };
    pub const DSV41_EXACT_GATE_OFF: Var = .{ .kind = .fixture, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "26.11.3", .doc = "dsv41 exact gate: run it with exact off and print the differences instead of asserting" };
    pub const DSV41_DEC_UBENCH: Var = .{ .kind = .fixture, .type = .flag, .default = "unset: the ubenches skip", .owner = "plugins/deepseek_v41", .since = "26.11.1", .doc = "dsv41 decode kernels: each kernel's ubench vs its byte floor and the chain it replaces" };
    pub const DSV41_GROUP: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.11.1", .doc = "dsv41 group: batched plain steps, verifies and drafts timed by states and rows (DSV41_GROUP)" };
    pub const DSV41_PHASE0B_MLX: Var = .{ .kind = .fixture, .type = .flag, .default = "unset: the test skips", .owner = "sdk/weights/streamed", .since = "26.10.2", .doc = "streamed-bank MLX device tests (a GPU-lock-held run)" };
    pub const DSV41_PPL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.2", .doc = "dsv41 perplexity: non-overlapping windows of a token corpus through extend (DSV41_PPL)" };
    pub const DSV41_PPL_HEAD8: Var = .{ .kind = .fixture, .type = .flag, .default = "off", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 perplexity: non-overlapping windows of a token corpus through extend (DSV41_PPL)" };
    pub const DSV41_PPL_TEXT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.2", .doc = "dsv41 perplexity: non-overlapping windows of a token corpus through extend (DSV41_PPL)" };
    pub const DSV41_PPL_WINDOWS: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/deepseek_v41", .since = "26.10.2", .doc = "dsv41 perplexity: non-overlapping windows of a token corpus through extend (DSV41_PPL)" };
    pub const DSV41_ROUND: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 DSpark round: draft, verify and finish timed apart, greedy (DSV41_ROUND)" };
    pub const DSV41_ROUND_OFFSET: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 DSpark round: draft, verify and finish timed apart, greedy (DSV41_ROUND)" };
    pub const DSV41_ROUND_TEXT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 DSpark round: draft, verify and finish timed apart, greedy (DSV41_ROUND)" };
    pub const DSV41_STEP: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 decode step: serial one-token steps as the server pipelines them (DSV41_STEP)" };
    pub const DSV41_STEP_CTX: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 decode step: serial one-token steps as the server pipelines them (DSV41_STEP)" };
    pub const DSV41_TINY: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.2", .doc = "dsv41 fixture: prefill, chunked prefill, spans and decode match DeepSeek's reference (DSV41_TINY)" };
    pub const DSV41_VERIFY_ROWS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 verify width: time of a verify block per draft count (DSV41_VERIFY_ROWS)" };
    pub const DSV41_VISION_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "test input read by `fixtureEnv`" };
    pub const DSV41_VISION_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v41", .since = "26.10.3", .doc = "dsv41 vision: tower, aligner and span match the reference" };
    pub const CACHE_TRANSFER_SLOW_E2E: Var = .{ .kind = .fixture, .type = .flag, .default = "off: the 512 MiB peer transfer test skips", .owner = "plugins/deepseek_v41", .since = "unreleased", .doc = "run the opt-in HTTP cache import test with a body over 512 MiB" };
    pub const DSV4_MINI: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/mlx/spec", .since = "26.7.12", .doc = "dsv4: nextPld on a chokepoint-disabled generator stays serial (DSV4_MINI)" };
    pub const DSV4_REAL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/deepseek_v4", .since = "26.7.12", .doc = "dsv4: forwardPrefill on the REAL mirror continues 'The capital of France is' (DSV4_REAL)" };
    pub const FLINT_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/flint", .since = "26.10.3", .doc = "flint fixture: one-shot and chunked prefill + decode vs rec_mlx's model (FLINT_MODEL, FLINT_FIXTURE)" };
    pub const FLINT_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/flint", .since = "26.10.3", .doc = "flint fixture: one-shot and chunked prefill + decode vs rec_mlx's model (FLINT_MODEL, FLINT_FIXTURE)" };
    pub const FLUX_DECODED: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/flux2", .since = "26.6.13", .doc = "flux VAE reproduces decoded image" };
    pub const FLUX_IDS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/flux2", .since = "26.6.13", .doc = "flux end-to-end pipeline matches reference image" };
    pub const FLUX_IMGIDS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/flux2", .since = "26.6.13", .doc = "flux DiT reproduces noise_step0" };
    pub const FLUX_LATENTS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/flux2", .since = "26.6.13", .doc = "flux DiT reproduces noise_step0" };
    pub const FLUX_MASK: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/flux2", .since = "26.6.13", .doc = "flux end-to-end pipeline matches reference image" };
    pub const FLUX_NOISE0: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/flux2", .since = "26.6.13", .doc = "flux DiT reproduces noise_step0" };
    pub const FLUX_PACKED: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/flux2", .since = "26.6.13", .doc = "flux VAE reproduces decoded image" };
    pub const FLUX_PE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/flux2", .since = "26.6.13", .doc = "flux DiT reproduces noise_step0" };
    pub const FLUX_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/flux2", .since = "26.6.13", .doc = "flux DiT reproduces noise_step0" };
    pub const FLUX_TXTIDS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/flux2", .since = "26.6.13", .doc = "flux DiT reproduces noise_step0" };
    pub const GLB_FIXTURE_OUT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "sdk/mesh", .since = "26.7.2", .doc = "glb: write swift fixture" };
    pub const GLB_TEXTURED_FIXTURE_OUT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "sdk/mesh", .since = "26.7.2", .doc = "glb: write textured swift fixture" };
    pub const GLM5_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/glm5_next", .since = "26.10.2", .doc = "glm5_next fixture: one-shot and chunked prefill + decode vs mlx-vlm glm5_next (GLM5_MODEL…" };
    pub const GLM5_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/glm5_next", .since = "26.10.2", .doc = "glm5_next fixture: one-shot and chunked prefill + decode vs mlx-vlm glm5_next (GLM5_MODEL…" };
    pub const GLM5_MTP_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/glm5_next", .since = "26.10.2", .doc = "glm5_next MTP fixture: the pack's mtp.0 layer drafts as mlx-vlm's drafter, one-shot and row by row…" };
    pub const GLM5_REAL_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/glm5_next", .since = "26.10.2", .doc = "glm5_next verify windows of 2..16 rows track the same rows decoded one at a time (GLM5_REAL_MODEL)" };
    pub const GLM5_VISION_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/glm5_next", .since = "26.10.2", .doc = "test input read by `fixtureEnv`" };
    pub const GLM5_VISION_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/glm5_next", .since = "26.10.2", .doc = "glm vision: tower and merger match the reference" };
    pub const H3_VSA_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/minimax_h3", .since = "26.10.3", .doc = "h3 vsa: the gather arm equals FastVideo's reference on its own fixture" };
    pub const H3_VSA_UBENCH: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/minimax_h3", .since = "26.10.3", .doc = "h3 vsa kernel: ubench against dense attention at a 720p clip's packed shape" };
    pub const HY3DP_DINO_IN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint oracle: DINO features + ImageProjModel context match reference" };
    pub const HY3DP_DINO_OUT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint oracle: DINO features + ImageProjModel context match reference" };
    pub const HY3DP_DINO_PROJ: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint oracle: DINO features + ImageProjModel context match reference" };
    pub const HY3DP_FWD_SMOKE: Var = .{ .kind = .fixture, .type = .flag, .default = "off", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint-unet: full forward runs end-to-end (shape + finite)" };
    pub const HY3DP_REF_DOWN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint-unet oracle: dual-UNet ref cache matches reference" };
    pub const HY3DP_REF_IN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint-unet oracle: dual-UNet ref cache matches reference" };
    pub const HY3DP_REF_MID: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint-unet oracle: dual-UNet ref cache matches reference" };
    pub const HY3DP_REF_UP: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint-unet oracle: dual-UNet ref cache matches reference" };
    pub const HY3DP_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint oracle: VAE encode matches reference" };
    pub const HY3DP_UNET_LATENTS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint-unet oracle: full 2.5D step matches reference" };
    pub const HY3DP_UNET_NORMAL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint-unet oracle: full 2.5D step matches reference" };
    pub const HY3DP_UNET_POSITION: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint-unet oracle: full 2.5D step matches reference" };
    pub const HY3DP_UNET_POSMAPS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint-unet oracle: full 2.5D step matches reference" };
    pub const HY3DP_UNET_V: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint-unet oracle: full 2.5D step matches reference" };
    pub const HY3DP_VAE_DEC_IN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint oracle: VAE decode matches reference" };
    pub const HY3DP_VAE_DEC_OUT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint oracle: VAE decode matches reference" };
    pub const HY3DP_VAE_ENC_IN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint oracle: VAE encode matches reference" };
    pub const HY3DP_VAE_ENC_OUT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d-paint oracle: VAE encode matches reference" };
    pub const HY3D_DENOISE_CTX: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: denoise loop matches reference" };
    pub const HY3D_DENOISE_GUIDANCE: Var = .{ .kind = .fixture, .type = .float, .default = "the test's own", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: denoise loop matches reference" };
    pub const HY3D_DENOISE_INIT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: denoise loop matches reference" };
    pub const HY3D_DENOISE_OUT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: denoise loop matches reference" };
    pub const HY3D_DENOISE_STEPS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: denoise loop matches reference" };
    pub const HY3D_DINO_IN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: DINO features match reference" };
    pub const HY3D_DINO_OUT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: DINO features match reference" };
    pub const HY3D_E2E_GRID: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: e2e SDF grid matches reference" };
    pub const HY3D_E2E_MIN: Var = .{ .kind = .fixture, .type = .float, .default = "the test's own", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: e2e SDF grid matches reference" };
    pub const HY3D_E2E_NVERT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: e2e SDF grid matches reference" };
    pub const HY3D_E2E_RES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: e2e SDF grid matches reference" };
    pub const HY3D_SDF: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: latent to SDF matches reference" };
    pub const HY3D_SDF_LAT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: latent to SDF matches reference" };
    pub const HY3D_SDF_PTS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: latent to SDF matches reference" };
    pub const HY3D_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: DINO features match reference" };
    pub const HY3D_VEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: DiT velocity matches reference" };
    pub const HY3D_VEL_CTX: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: DiT velocity matches reference" };
    pub const HY3D_VEL_LAT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: DiT velocity matches reference" };
    pub const HY3D_VEL_SIGMA: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/hunyuan3d", .since = "26.7.2", .doc = "hy3d oracle: DiT velocity matches reference" };
    pub const HY3_MODEL_DIR: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "host/chat", .since = "26.7.8", .doc = "renderChatTemplate: REAL Hy3 chat_template.jinja renders without fallback (HY3_MODEL_DIR)" };
    pub const INKLING2_PACK: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/inkling2", .since = "26.11.3", .doc = "an Inkling 2 pack dir whose lm_head the last-row test reads" };
    pub const INKLING2_RELEASE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/inkling2", .since = "26.11.4", .doc = "the Inkling 2 Mini release's directory, for the tests that load it" };
    pub const INKLING2_DFLASH2_PACK: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/inkling2", .since = "26.11.4", .doc = "the Inkling 2 Mini release's files with its DFlash2 draft as `drafter/`, for the tests that run them together" };
    pub const INKLING2_DFLASH2_DIR: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/inkling2", .since = "26.11.4", .doc = "incoai/Inkling-2-Mini-DFlash2's directory, for the DFlash2 parity test" };
    pub const INKLING2_DFLASH2_FIXTURES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/inkling2", .since = "26.11.4", .doc = "tests/dump_inkling2_dflash2_fixtures.py's output (the reference's block rows and selector path)" };
    pub const KOKORO_FIXTURES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the tests skip", .owner = "plugins/kokoro", .since = "26.7.12", .doc = "Kokoro reference fixtures dir" };
    pub const KOKORO_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the tests skip", .owner = "plugins/kokoro", .since = "26.7.12", .doc = "Kokoro pack for the live tests" };
    pub const KREA_DECODED: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea VAE reproduces decoded image" };
    pub const KREA_E2E: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea end-to-end pipeline matches reference image" };
    pub const KREA_E2E_H: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea end-to-end pipeline matches reference image" };
    pub const KREA_E2E_SEED: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea end-to-end pipeline matches reference image" };
    pub const KREA_E2E_STEPS: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea end-to-end pipeline matches reference image" };
    pub const KREA_E2E_W: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea end-to-end pipeline matches reference image" };
    pub const KREA_IDS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea text encoder reproduces hidden states" };
    pub const KREA_MASK: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea text encoder reproduces hidden states" };
    pub const KREA_PE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea text encoder reproduces hidden states" };
    pub const KREA_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea VAE encoder round-trips through the decoder" };
    pub const KREA_TE_MIN: Var = .{ .kind = .fixture, .type = .float, .default = "the test's own", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea text encoder reproduces hidden states" };
    pub const KREA_VAE_LATENT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea VAE reproduces decoded image" };
    pub const KREA_VAE_LATH: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea VAE reproduces decoded image" };
    pub const KREA_VEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea DiT reproduces velocity" };
    pub const KREA_VEL_CTX: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea DiT reproduces velocity" };
    pub const KREA_VEL_IMG: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea DiT reproduces velocity" };
    pub const KREA_VEL_POS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea DiT reproduces velocity" };
    pub const KREA_VEL_VALID: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/krea", .since = "26.6.13", .doc = "krea DiT reproduces velocity" };
    pub const LAGUNA_FIXTURES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "sdk/blocks/rope", .since = "26.7.10", .doc = "laguna yarn parity vs modeling_laguna.py (LAGUNA_FIXTURES)" };
    pub const LFM2_VISION_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/lfm2", .since = "26.8.6", .doc = "lfm2 vision live: tower parity vs the executed reference" };
    pub const LFM2_VISION_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/lfm2", .since = "26.8.6", .doc = "lfm2 vision live: tower parity vs the executed reference" };
    pub const LLAMA_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/llama", .since = "26.5.7", .doc = "test input read by `testModelPath`" };
    pub const LOGPROBS_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/mlx/grammar", .since = "26.9.6", .doc = "constrained generation returns one logprob entry per token, paired with that token" };
    pub const LTX_ADA_EMB: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT adaLN conditioning reproduces AdaLayerNormSingle" };
    pub const LTX_ADA_PARAMS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT adaLN conditioning reproduces AdaLayerNormSingle" };
    pub const LTX_AUDIO_ENC_LATENT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.7.1", .doc = "audio VAE encoder matches the reference latent (cos)" };
    pub const LTX_AUDIO_ENC_MIN: Var = .{ .kind = .fixture, .type = .float, .default = "the test's own", .owner = "plugins/ltx", .since = "26.7.1", .doc = "audio VAE encoder matches the reference latent (cos)" };
    pub const LTX_AUDIO_ENC_WAVE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.7.1", .doc = "audio VAE encoder matches the reference latent (cos)" };
    pub const LTX_AUDIO_LATENT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.7.1", .doc = "audio VAE decode matches the reference mel (cos)" };
    pub const LTX_AUDIO_MEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.7.1", .doc = "audio VAE decode matches the reference mel (cos)" };
    pub const LTX_AUDIO_MEL_MIN: Var = .{ .kind = .fixture, .type = .float, .default = "the test's own", .owner = "plugins/ltx", .since = "26.7.1", .doc = "audio VAE decode matches the reference mel (cos)" };
    pub const LTX_AUDIO_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the tests skip", .owner = "plugins/ltx", .since = "26.7.1", .doc = "LTX audio VAE + vocoder dir for the live tests" };
    pub const LTX_AUDIO_WAVE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.7.1", .doc = "vocoder matches the reference waveform (cos)" };
    pub const LTX_AUDIO_WAVE_MIN: Var = .{ .kind = .fixture, .type = .float, .default = "the test's own", .owner = "plugins/ltx", .since = "26.7.1", .doc = "vocoder matches the reference waveform (cos)" };
    pub const LTX_B0_A2VG: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT block-0 forward reproduces BasicAVTransformerBlock" };
    pub const LTX_B0_AAP: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT block-0 forward reproduces BasicAVTransformerBlock" };
    pub const LTX_B0_AH: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT block-0 forward reproduces BasicAVTransformerBlock" };
    pub const LTX_B0_APP: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT block-0 forward reproduces BasicAVTransformerBlock" };
    pub const LTX_B0_ATEXT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT block-0 forward reproduces BasicAVTransformerBlock" };
    pub const LTX_B0_AVA: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT block-0 forward reproduces BasicAVTransformerBlock" };
    pub const LTX_B0_AVV: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT block-0 forward reproduces BasicAVTransformerBlock" };
    pub const LTX_B0_OUTA: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT block-0 forward reproduces BasicAVTransformerBlock" };
    pub const LTX_B0_OUTV: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT block-0 forward reproduces BasicAVTransformerBlock" };
    pub const LTX_B0_V2AG: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT block-0 forward reproduces BasicAVTransformerBlock" };
    pub const LTX_B0_VAP: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT block-0 forward reproduces BasicAVTransformerBlock" };
    pub const LTX_B0_VH: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT block-0 forward reproduces BasicAVTransformerBlock" };
    pub const LTX_B0_VPP: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT block-0 forward reproduces BasicAVTransformerBlock" };
    pub const LTX_B0_VTEXT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT block-0 forward reproduces BasicAVTransformerBlock" };
    pub const LTX_CONNT_AIN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx connectorTransform reproduces Embeddings1DConnector" };
    pub const LTX_CONNT_AOUT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx connectorTransform reproduces Embeddings1DConnector" };
    pub const LTX_CONNT_VIN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx connectorTransform reproduces Embeddings1DConnector" };
    pub const LTX_CONNT_VOUT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx connectorTransform reproduces Embeddings1DConnector" };
    pub const LTX_CONN_AUDIO: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx connectorProject reproduces TextEmbeddingProjection" };
    pub const LTX_CONN_STACK: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx connectorProject reproduces TextEmbeddingProjection" };
    pub const LTX_CONN_VIDEO: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx connectorProject reproduces TextEmbeddingProjection" };
    pub const LTX_CONVIN_X: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx decoderConv3d matches reference conv_in" };
    pub const LTX_CONVIN_Y: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx decoderConv3d matches reference conv_in" };
    pub const LTX_DIFFVAE_CONTEXT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.8.6", .doc = "diffvae parity: every stage reproduces the reference decoder" };
    pub const LTX_DIFFVAE_LATENT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.8.6", .doc = "diffvae parity: every stage reproduces the reference decoder" };
    pub const LTX_DIFFVAE_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.8.6", .doc = "diffvae decode runs the whole ladder on the shipped checkpoint" };
    pub const LTX_DIFFVAE_PEAK: Var = .{ .kind = .fixture, .type = .flag, .default = "off", .owner = "plugins/ltx", .since = "26.8.6", .doc = "diffvae decode peak stays inside the budget the residency bill promises" };
    pub const LTX_DIFFVAE_PIXELS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.8.6", .doc = "diffvae parity: every stage reproduces the reference decoder" };
    pub const LTX_DIFFVAE_STAGE0: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.8.6", .doc = "diffvae parity: every stage reproduces the reference decoder" };
    pub const LTX_DIFFVAE_STAGE1: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.8.6", .doc = "diffvae parity: every stage reproduces the reference decoder" };
    pub const LTX_DIFFVAE_STAGE2: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.8.6", .doc = "diffvae parity: every stage reproduces the reference decoder" };
    pub const LTX_DIFFVAE_VPRED: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.8.6", .doc = "diffvae parity: every stage reproduces the reference decoder" };
    pub const LTX_DIFFVAE_XT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.8.6", .doc = "diffvae parity: every stage reproduces the reference decoder" };
    pub const LTX_ENC_H: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/ltx", .since = "26.7.1", .doc = "ltx VAE encoder reproduces reference VideoEncoder" };
    pub const LTX_ENC_LATENT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.7.1", .doc = "ltx VAE encoder reproduces reference VideoEncoder" };
    pub const LTX_ENC_PIXELS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.7.1", .doc = "ltx VAE encoder reproduces reference VideoEncoder" };
    pub const LTX_ENC_W: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/ltx", .since = "26.7.1", .doc = "ltx VAE encoder reproduces reference VideoEncoder" };
    pub const LTX_FRAMES_LATENT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT latent-to-frames reproduces reference decode" };
    pub const LTX_FRAMES_REF: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT latent-to-frames reproduces reference decode" };
    pub const LTX_FWD_ALAT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditForward reproduces LTXModel velocity" };
    pub const LTX_FWD_ATEXT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditForward reproduces LTXModel velocity" };
    pub const LTX_FWD_AVEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditForward reproduces LTXModel velocity" };
    pub const LTX_FWD_VLAT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditForward reproduces LTXModel velocity" };
    pub const LTX_FWD_VTEXT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditForward reproduces LTXModel velocity" };
    pub const LTX_FWD_VVEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditForward reproduces LTXModel velocity" };
    pub const LTX_GEMMA_IDS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx gemmaCapture reproduces reference hidden states" };
    pub const LTX_GEMMA_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx gemmaCapture reproduces reference hidden states" };
    pub const LTX_GEMMA_S0: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx gemmaCapture reproduces reference hidden states" };
    pub const LTX_GEMMA_S1: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx gemmaCapture reproduces reference hidden states" };
    pub const LTX_GEMMA_S24: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx gemmaCapture reproduces reference hidden states" };
    pub const LTX_GEMMA_S48: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx gemmaCapture reproduces reference hidden states" };
    pub const LTX_NSA_PARAMS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditNormedSA reproduces compute_video_normed_sa" };
    pub const LTX_NSA_REF: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditNormedSA reproduces compute_video_normed_sa" };
    pub const LTX_NSA_VH: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditNormedSA reproduces compute_video_normed_sa" };
    pub const LTX_POS_A: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditRope matches reference precompute_rope_freqs" };
    pub const LTX_POS_V: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditRope matches reference precompute_rope_freqs" };
    pub const LTX_ROPE_ACOS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditRope matches reference precompute_rope_freqs" };
    pub const LTX_ROPE_ASIN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditRope matches reference precompute_rope_freqs" };
    pub const LTX_ROPE_AXCOS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditRope matches reference precompute_rope_freqs" };
    pub const LTX_ROPE_AXSIN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditRope matches reference precompute_rope_freqs" };
    pub const LTX_ROPE_VCOS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditRope matches reference precompute_rope_freqs" };
    pub const LTX_ROPE_VSIN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditRope matches reference precompute_rope_freqs" };
    pub const LTX_ROPE_VXCOS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditRope matches reference precompute_rope_freqs" };
    pub const LTX_ROPE_VXSIN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditRope matches reference precompute_rope_freqs" };
    pub const LTX_SAMP_COND_A: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditSampleCfg reproduces guided denoise loop" };
    pub const LTX_SAMP_COND_V: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditSampleCfg reproduces guided denoise loop" };
    pub const LTX_SAMP_FINAL_A: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditSampleCfg reproduces guided denoise loop" };
    pub const LTX_SAMP_FINAL_V: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditSampleCfg reproduces guided denoise loop" };
    pub const LTX_SAMP_NEG_A: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditSampleCfg reproduces guided denoise loop" };
    pub const LTX_SAMP_NEG_V: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditSampleCfg reproduces guided denoise loop" };
    pub const LTX_SAMP_NOISE_A: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditSampleCfg reproduces guided denoise loop" };
    pub const LTX_SAMP_NOISE_V: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT ditSampleCfg reproduces guided denoise loop" };
    pub const LTX_SAMP_SIGMAS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT dynamicShiftSchedule matches reference" };
    pub const LTX_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx loader: connector + vae_decoder key map" };
    pub const LTX_TEXT_AUDIO: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT encodeTextLtx reproduces PromptEncoder" };
    pub const LTX_TEXT_IDS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT encodeTextLtx reproduces PromptEncoder" };
    pub const LTX_TEXT_VIDEO: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx DiT encodeTextLtx reproduces PromptEncoder" };
    pub const LTX_UP_LATENT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.7.1", .doc = "ltx latent upsampler reproduces reference LatentUpsampler" };
    pub const LTX_UP_OUT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.7.1", .doc = "ltx latent upsampler reproduces reference LatentUpsampler" };
    pub const LTX_VAE_DECODED: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx vaeDecode reproduces reference VideoDecoder" };
    pub const LTX_VAE_DIR: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.9.1", .doc = "ltx preview: the Latent2RGB preview resembles the decoded frame" };
    pub const LTX_VAE_LATENT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ltx", .since = "26.6.13", .doc = "ltx vaeDecode reproduces reference VideoDecoder" };
    pub const MAGEFLOW_DIT_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/mage_flow", .since = "26.7.11", .doc = "MageFlow DiT forward parity (env-gated)" };
    pub const MAGEFLOW_DIT_MASKED_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/mage_flow", .since = "26.7.11", .doc = "MageFlow DiT masked parity (env-gated)" };
    pub const MAGEFLOW_E2E_BF16_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/mage_flow", .since = "26.7.11", .doc = "MageFlow end-to-end DiT-loop parity bf16 (env-gated)" };
    pub const MAGEFLOW_EDIT_E2E_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/mage_flow", .since = "26.7.11", .doc = "MageFlow edit loop parity bf16 (env-gated)" };
    pub const MAGEFLOW_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/mage_flow", .since = "26.7.11", .doc = "MageFlow VAE decode parity (env-gated)" };
    pub const MAGEFLOW_TE_EDIT_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/mage_flow", .since = "26.7.11", .doc = "MageFlow TE edit parity (env-gated)" };
    pub const MAGEFLOW_TE_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/mage_flow", .since = "26.7.11", .doc = "MageFlow TE conditioning parity (env-gated)" };
    pub const MAGEFLOW_VAE_ENC_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/mage_flow", .since = "26.7.11", .doc = "MageFlow VAE encode parity (env-gated)" };
    pub const MAGEFLOW_VAE_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/mage_flow", .since = "26.7.11", .doc = "MageFlow VAE decode parity (env-gated)" };
    pub const MAGEFLOW_VIT_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/mage_flow", .since = "26.7.11", .doc = "MageFlow ViT parity (env-gated)" };
    pub const MINICPM5_MODEL_DIR: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "host/chat", .since = "26.9.1", .doc = "renderChatTemplate: REAL MiniCPM5 chat_template.jinja multi-turn tool history renders without…" };
    pub const MINICPM_VISION_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_5", .since = "26.10.3", .doc = "test input read by `fixtureEnv`" };
    pub const MINICPM_VISION_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_5", .since = "26.10.3", .doc = "minicpm vision: tower stages and merger match the reference" };
    pub const MINIMAX_H3_AUDIO_ENC_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/minimax_h3", .since = "26.8.3", .doc = "minimax h3 audio live: encoder parity vs the executed reference" };
    pub const MINIMAX_H3_DIR: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/minimax_h3", .since = "26.8.2", .doc = "minimax h3 live: generates a clip" };
    pub const MINIMAX_H3_FLASH_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/minimax_h3", .since = "26.11.3", .doc = "minimax h3 flash parity: one two-time DiT forward vs stable-diffusion.cpp" };
    pub const MINIMAX_H3_FRAMES: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/minimax_h3", .since = "26.8.2", .doc = "minimax h3 live: generates a clip" };
    pub const MINIMAX_H3_GEMM_UBENCH: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/minimax_h3", .since = "26.8.3", .doc = "minimax h3 live: projection gemm ubench" };
    pub const MINIMAX_H3_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/minimax_h3", .since = "26.8.2", .doc = "minimax h3 audio live: encoder parity vs the executed reference" };
    pub const MINIMAX_H3_OUT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/minimax_h3", .since = "26.8.2", .doc = "minimax h3 live: generates a clip" };
    pub const MINIMAX_H3_PROMPT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/minimax_h3", .since = "26.8.2", .doc = "minimax h3 live: generates a clip" };
    pub const MINIMAX_H3_SDPA_UBENCH: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/minimax_h3", .since = "26.8.2", .doc = "minimax h3 live: sdpa shape ubench" };
    pub const MINIMAX_H3_SIZE: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/minimax_h3", .since = "26.8.2", .doc = "minimax h3 live: generates a clip" };
    pub const MINIMAX_H3_SPLIT_OVERFLOW: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/minimax_h3", .since = "26.10.2", .doc = "minimax h3 live: the SwiGLU fallback reads every row of a [S, 28672] fc1 output past 2^31" };
    pub const MINIMAX_H3_STEPS: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/minimax_h3", .since = "26.8.2", .doc = "minimax h3 live: generates a clip" };
    pub const MINIMAX_H3_VAE_ENC_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/minimax_h3", .since = "26.8.2", .doc = "minimax h3 vae live: encoder parity vs the executed reference" };
    pub const MINIMAX_H3_VIT_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/minimax_h3", .since = "26.8.3", .doc = "minimax h3 live: vision tower parity vs the executed reference" };
    pub const MINIMAX_H3_WIDTH: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/minimax_h3", .since = "26.8.2", .doc = "minimax h3 live: generates a clip" };
    pub const MLX_CUDA_QMV_MAX_ROWS: Var = .{ .kind = .fixture, .type = .flag, .default = "off", .owner = "mlx", .since = "26.10.3", .doc = "fp quantized matmul on GB10: 8 rows equal each row alone, bit for bit, and no worse than the tiled…" };
    pub const MLX_SERVE_ANE_FORCE: Var = .{ .kind = .fixture, .type = .text, .default = "unset", .owner = "engines/mlx", .since = "26.8.10", .doc = "allows --ane-prefill on NAX GPUs, where it measured a loss" };
    pub const MLX_SERVE_FORCE_BATCHED: Var = .{ .kind = .fixture, .type = .flag, .default = "off", .owner = "engines/mlx", .since = "26.5.6", .doc = "=1: batched decode even with one slot" };
    pub const MLX_SERVE_GGUF_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "sdk/quant/gguf", .since = "26.10.1", .doc = "real GGUF: stands in for a model dir, and --engine turns it off (set MLX_SERVE_GGUF_TEST_MODEL)" };
    pub const MLX_SERVE_GOLDEN_DIR: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "sdk/testing", .since = "unreleased", .doc = "golden-output dir for the golden tests" };
    pub const MLX_SERVE_JINJA_CONFORMANCE_DUMP: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the references are compared", .owner = "host/chat", .since = "unreleased", .doc = "dir: the jinja conformance test writes each template's host-built inputs there for tests/jinja_conformance_ref.py instead of comparing" };
    pub const MLX_SERVE_KERNEL_CONTRACT_OFFLINE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "sdk/testing/kernel_contract", .since = "unreleased", .doc = "kernel contract offline: each record's M1/M2 limit is what the toolchain compiles" };
    pub const MLX_SERVE_KIT_PLUGINS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "host/plugins", .since = "unreleased", .doc = "dir of kit-built plugin dylibs the loader test opens" };
    pub const MLX_SERVE_PRESSURE_OVERRIDE: Var = .{ .kind = .fixture, .type = .text, .default = "unset", .owner = "sdk/util", .since = "unreleased", .doc = "file whose memory-pressure level (1/2/4 or normal/warning/critical) `PressureGauge` reads in place of the kernel's" };
    pub const MLX_SERVE_TAPE_RECORD: Var = .{ .kind = .fixture, .type = .text, .default = "unset: tapes are compared", .owner = "sdk/testing", .since = "26.11.2", .doc = "dir: proof tapes record this run as <sha256 of the played tape>.tape instead of comparing (re-baseline after an MLX bump)" };
    pub const MLX_SERVE_TEST_ANE_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/ane", .since = "unreleased", .doc = "test input read by `realPack`" };
    pub const MLX_SERVE_TEST_DS4_GGUF: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/ds4", .since = "unreleased", .doc = "test input read by `realGguf`" };
    pub const MLX_SERVE_TEST_LLAMA_GGUF: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/llama", .since = "unreleased", .doc = "test input read by `realGguf`" };
    pub const MLX_SERVE_TEST_MEDIA_PLUGINS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: empty", .owner = "build/test_runner.zig", .since = "unreleased", .doc = "comma-separated pure-SDK media plugin names owned by the `media` split test suite" };
    pub const MLX_SERVE_TEST_SHARD: Var = .{ .kind = .fixture, .type = .text, .default = "unset: every test", .owner = "build/test_runner.zig", .since = "unreleased", .doc = "k/n: this test process runs every n-th test from k; a `sharded:` test splits its own work the same way" };
    pub const MLX_SERVE_TEST_SUITE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: every test", .owner = "build/test_runner.zig", .since = "unreleased", .doc = "core|llm|media|contracts: narrows a split unit-test binary to its owned test partition" };
    pub const MOE_UBENCH: Var = .{ .kind = .fixture, .type = .flag, .default = "off", .owner = "sdk/blocks/moe", .since = "26.10.2", .doc = "moe gather kernels: microbench (MOE_UBENCH=1)" };
    pub const MING_IMAGE_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ming_image", .since = "26.11.5", .doc = "Ming-Image: conditioning, DiT, VAE and pipeline match the release on a tiny pack (tests/dump_ming_image_fixtures.py)" };
    pub const MING_IMAGE_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/ming_image", .since = "26.11.5", .doc = "Ming-Image: conditioning, DiT, VAE and pipeline match the release on a tiny pack (tests/dump_ming_image_fixtures.py)" };
    pub const MOSS_IMAGE_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/moss_image", .since = "26.10.3", .doc = "MOSS-Image: the prompt is the release template over one trimmed user turn, thinking on" };
    pub const MOSS_IMAGE_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/moss_image", .since = "26.10.3", .doc = "MOSS-Image: the prompt is the release template over one trimmed user turn, thinking on" };
    pub const MTP_LMHEAD_TEST_FILE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "sdk/blocks/linear", .since = "26.9.3", .doc = "verify vocabulary projections preserve solo logits across request widths (MTP_LMHEAD_TEST_FILE)" };
    pub const MTP_REPLAY_REPORT: Var = .{ .kind = .fixture, .type = .flag, .default = "off", .owner = "engines/mlx/spec", .since = "26.9.5", .doc = "print the MTP depth-policy replay report" };
    pub const MTP_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/mlx/spec/mtp", .since = "26.9.3", .doc = "plain to prime resumes the same MTP history and next draft as legacy hidden capture" };
    pub const MUSE_VISION_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/muse_glimmer", .since = "26.8.5", .doc = "muse vision live: tower parity vs the executed reference" };
    pub const MUSE_VISION_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/muse_glimmer", .since = "26.8.5", .doc = "muse vision live: tower parity vs the executed reference" };
    pub const MUSIC3_COST_FRAMES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/music3", .since = "26.8.6", .doc = "music3 frame cost probe (env-gated, informational)" };
    pub const MUSIC3_FIXTURES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the tests skip", .owner = "plugins/music3", .since = "26.8.6", .doc = "Music3 reference fixtures dir" };
    pub const MUSIC3_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the tests skip", .owner = "plugins/music3", .since = "26.8.6", .doc = "Music3 pack for the live tests" };
    pub const MUSIC3_WAV_OUT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/music3", .since = "26.8.6", .doc = "music3 wav dump harness (env-gated, fixed seed)" };
    pub const NEMOTRON_DIARIZATION_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/nemotron_diarization", .since = "26.10.3", .doc = "nemotron diarization: features, speaker activity and the cache match the references" };
    pub const NEMOTRON_DIARIZATION_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/nemotron_diarization", .since = "26.10.3", .doc = "nemotron diarization: features, speaker activity and the cache match the references" };
    pub const PIXAL3D_DINOV3: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/pixal3d", .since = "26.10.3", .doc = "pixal3d oracle: crop, DINOv3 tokens, NAF and the projection reproduce every stage's conditioning…" };
    pub const PIXAL3D_FACES: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/pixal3d", .since = "26.10.3", .doc = "pixal3d end to end: a cutout (PIXAL3D_IMAGE) or posed views (PIXAL3D_VIEWS) become a textured GLB…" };
    pub const PIXAL3D_FIXTURES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the tests skip", .owner = "plugins/pixal3d", .since = "26.10.3", .doc = "Pixal3D reference fixtures dir" };
    pub const PIXAL3D_FOV_DEG: Var = .{ .kind = .fixture, .type = .float, .default = "the test's own", .owner = "plugins/pixal3d", .since = "26.10.3", .doc = "pixal3d end to end: a cutout (PIXAL3D_IMAGE) or posed views (PIXAL3D_VIEWS) become a textured GLB…" };
    pub const PIXAL3D_IMAGE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/pixal3d", .since = "26.10.3", .doc = "pixal3d oracle: crop, DINOv3 tokens, NAF and the projection reproduce every stage's conditioning…" };
    pub const PIXAL3D_NAF: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/pixal3d", .since = "26.10.3", .doc = "naf oracle: the upsampled map at sampled pixels matches the reference (PIXAL3D_FIXTURES…" };
    pub const PIXAL3D_OUT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/pixal3d", .since = "26.10.3", .doc = "pixal3d end to end: a cutout (PIXAL3D_IMAGE) or posed views (PIXAL3D_VIEWS) become a textured GLB…" };
    pub const PIXAL3D_PACK: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/pixal3d", .since = "26.10.3", .doc = "pixal3d end to end: a cutout (PIXAL3D_IMAGE) or posed views (PIXAL3D_VIEWS) become a textured GLB…" };
    pub const PIXAL3D_RES: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/pixal3d", .since = "26.10.3", .doc = "pixal3d end to end: a cutout (PIXAL3D_IMAGE) or posed views (PIXAL3D_VIEWS) become a textured GLB…" };
    pub const PIXAL3D_STEPS: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/pixal3d", .since = "26.10.3", .doc = "pixal3d end to end: a cutout (PIXAL3D_IMAGE) or posed views (PIXAL3D_VIEWS) become a textured GLB…" };
    pub const IDOL_FIXTURES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/idol", .since = "26.11.1", .doc = "Idol reference fixtures dir (tests/dump_idol_fixtures.py)" };
    pub const IDOL_PACK: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/idol", .since = "26.11.1", .doc = "Idol pack dir the oracles and the end-to-end run load" };
    pub const IDOL_IMAGE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/idol", .since = "26.11.1", .doc = "idol end to end: an image becomes a splat (PLY + GLB)" };
    pub const IDOL_OUT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/idol", .since = "26.11.1", .doc = "idol end to end: the dir the PLY and GLB are written to" };
    pub const IDOL_STEPS: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/idol", .since = "26.11.1", .doc = "idol end to end: sampler steps" };
    pub const PIXAL3D_TEX: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/pixal3d", .since = "26.10.3", .doc = "pixal3d end to end: a cutout (PIXAL3D_IMAGE) or posed views (PIXAL3D_VIEWS) become a textured GLB…" };
    pub const PIXAL3D_VIEWS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/pixal3d", .since = "26.10.3", .doc = "pixal3d end to end: a cutout (PIXAL3D_IMAGE) or posed views (PIXAL3D_VIEWS) become a textured GLB…" };
    pub const PIXAL3D_WEIGHTS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/pixal3d", .since = "26.10.3", .doc = "test input read by `ditOracle`" };
    pub const QV_GH: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "sdk/vision", .since = "26.6.12", .doc = "qwen vision parity vs reference embeddings (QWEN_VISION_TEST_MODEL)" };
    pub const QV_GW: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "sdk/vision", .since = "26.6.12", .doc = "qwen vision parity vs reference embeddings (QWEN_VISION_TEST_MODEL)" };
    pub const QWEN3_ALIGNER_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_asr", .since = "26.10.3", .doc = "qwen3-aligner: the prompt, the classes and the times match the reference" };
    pub const QWEN3_ALIGNER_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_asr", .since = "26.10.3", .doc = "qwen3-aligner: the prompt, the classes and the times match the reference" };
    pub const QWEN3_ASR_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_asr", .since = "26.10.3", .doc = "qwen3-asr: features and audio tower match the reference" };
    pub const QWEN3_ASR_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_asr", .since = "26.10.3", .doc = "qwen3-asr: features and audio tower match the reference" };
    pub const QWEN4_EMBEDDED_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/mlx", .since = "26.10.2", .doc = "local oQ Qwen4 metadata defers convention until loaded weights" };
    pub const QWEN4_EXTERNAL_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "engines/mlx", .since = "26.10.2", .doc = "local legacy Qwen4 metadata keeps external folded default" };
    pub const QWEN4_DENSE_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen4_exp", .since = "unreleased", .doc = "qwen4 dense fixture: transformers' logits for the QWEN4_DENSE_MODEL pack (tests/dump_qwen4_dense_fixture.py)" };
    pub const QWEN4_DENSE_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen4_exp", .since = "unreleased", .doc = "qwen4 dense fixture: a tiny dense Qwen4 pack in mlx-vlm's layout" };
    pub const QWEN4_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen4_exp", .since = "26.8.11", .doc = "qwen4 batched decode: one forwardMoeBatchedDecode tick == two serial ticks (GDN + PLE history + QSA…" };
    pub const QWEN4_FIXTURE_BF16: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen4_exp", .since = "26.8.11", .doc = "qwen4 fixture bf16: residual streams track a bf16 reference (QWEN4_FIXTURE_BF16)" };
    pub const QWEN4_FIXTURE_ROWS: Var = .{ .kind = .fixture, .type = .flag, .default = "off", .owner = "sdk/testing", .since = "26.8.11", .doc = "print per-row parity numbers" };
    pub const QWEN4_FIXTURE_VISION: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen4_exp", .since = "26.8.11", .doc = "qwen4 fixture vision: tower parity, pre-tile splice + M-RoPE prefill/decode, QSA mask at 3-D block…" };
    pub const QWEN4_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen4_exp", .since = "26.8.11", .doc = "row-axis verify: every row of a group verify is byte-identical to its solo verify" };
    pub const QWEN4_YARN_FIXTURES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "sdk/vision", .since = "26.9.1", .doc = "qwen4 yarn parity vs HF and vLLM (QWEN4_YARN_FIXTURES)" };
    pub const QWEN_IMAGE_E2E_GUIDANCE: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/qwen_image", .since = "26.9.5", .doc = "QwenImage e2e on a real pack (env-gated)" };
    pub const QWEN_IMAGE_E2E_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen_image", .since = "26.9.5", .doc = "QwenImage load leaves the DiT and VAE resident (env-gated)" };
    pub const QWEN_IMAGE_E2E_OUT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen_image", .since = "26.9.5", .doc = "QwenImage e2e on a real pack (env-gated)" };
    pub const QWEN_IMAGE_E2E_SIZE: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/qwen_image", .since = "26.9.5", .doc = "QwenImage e2e on a real pack (env-gated)" };
    pub const QWEN_IMAGE_E2E_STEPS: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/qwen_image", .since = "26.9.5", .doc = "QwenImage e2e on a real pack (env-gated)" };
    pub const QWEN_IMAGE_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen_image", .since = "26.9.5", .doc = "QwenImage edit expandImagePads expansion counts" };
    pub const QWEN_IMAGE_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen_image", .since = "26.9.5", .doc = "QwenImage edit expandImagePads expansion counts" };
    pub const QWEN_MID_SYSTEM_MODEL_DIR: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "host/chat", .since = "26.10.2", .doc = "mid-system: real Qwen pack loaded through ChatConfig preserves tool-round prefixes" };
    pub const QWEN_PREPROCESS_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "sdk/vision", .since = "26.7.11", .doc = "qwen preprocessing parity vs reference pixel_values (QWEN_PREPROCESS_FIXTURE)" };
    pub const QWEN_VISION_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "sdk/vision", .since = "26.6.12", .doc = "qwen vision parity vs reference embeddings (QWEN_VISION_TEST_MODEL)" };
    pub const QWEN_VISION_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "sdk/vision", .since = "26.6.12", .doc = "qwen vision parity vs reference embeddings (QWEN_VISION_TEST_MODEL)" };
    pub const RADIO_VISION_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/nemotron_h", .since = "26.10.3", .doc = "radio full checkpoint: image/video embeddings and EVS match the official fp32 oracle" };
    pub const RADIO_VISION_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/nemotron_h", .since = "26.10.3", .doc = "radio full checkpoint: image/video embeddings and EVS match the official fp32 oracle" };
    pub const REPLAY_DUMP_SOFT: Var = .{ .kind = .fixture, .type = .flag, .default = "off", .owner = "host/chat", .since = "26.7.5", .doc = "tool traffic replay: captured agent traffic survives parse + schema coercion" };
    pub const SA3_CROSS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/stable_audio3", .since = "26.10.2", .doc = "sa3 oracle: prompt tokens, T5Gemma rows and conditioning match the reference" };
    pub const SA3_DIT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/stable_audio3", .since = "26.10.2", .doc = "sa3 oracle: one DiT velocity, the seeded 8-step sample and the SAME-S decode match the reference" };
    pub const SA3_GLOBAL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/stable_audio3", .since = "26.10.2", .doc = "sa3 oracle: prompt tokens, T5Gemma rows and conditioning match the reference" };
    pub const SA3_LAT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/stable_audio3", .since = "26.10.2", .doc = "sa3 oracle: one DiT velocity, the seeded 8-step sample and the SAME-S decode match the reference" };
    pub const SA3_PATCH: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/stable_audio3", .since = "26.10.2", .doc = "sa3 oracle: one DiT velocity, the seeded 8-step sample and the SAME-S decode match the reference" };
    pub const SA3_T5: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/stable_audio3", .since = "26.10.2", .doc = "sa3 oracle: prompt tokens, T5Gemma rows and conditioning match the reference" };
    pub const SA3_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/stable_audio3", .since = "26.10.2", .doc = "test input read by `testEngine`" };
    pub const SA3_TOK: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/stable_audio3", .since = "26.10.2", .doc = "sa3 oracle: prompt tokens, T5Gemma rows and conditioning match the reference" };
    pub const SA3_X: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/stable_audio3", .since = "26.10.2", .doc = "sa3 oracle: one DiT velocity, the seeded 8-step sample and the SAME-S decode match the reference" };
    pub const SINGLE_MTP_TEST_CONTEXT: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/qwen4_exp", .since = "26.9.3", .doc = "single-stream verify optimizations preserve native outputs and captures (QWEN4_TEST_MODEL)" };
    pub const TOKENIZER_PARITY_CASES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "host/tokenizer", .since = "26.10.2", .doc = "tokenizer parity: encode() matches HF `tokenizers` ids (TOKENIZER_PARITY_MODEL)" };
    pub const TOKENIZER_PARITY_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "host/tokenizer", .since = "26.10.2", .doc = "tokenizer parity: encode() matches HF `tokenizers` ids (TOKENIZER_PARITY_MODEL)" };
    pub const TRELLIS2_DUMP: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/trellis2", .since = "26.10.3", .doc = "trellis2 end to end: an RGBA cutout becomes a textured GLB (TRELLIS2_PACK, TRELLIS2_IMAGE…" };
    pub const TRELLIS2_FACES: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/trellis2", .since = "26.10.3", .doc = "trellis2 end to end: an RGBA cutout becomes a textured GLB (TRELLIS2_PACK, TRELLIS2_IMAGE…" };
    pub const TRELLIS2_FIXTURES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the tests skip", .owner = "plugins/trellis2", .since = "26.10.3", .doc = "TRELLIS.2 reference fixtures dir" };
    pub const TRELLIS2_IMAGE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/trellis2", .since = "26.10.3", .doc = "trellis2 end to end: an RGBA cutout becomes a textured GLB (TRELLIS2_PACK, TRELLIS2_IMAGE…" };
    pub const TRELLIS2_LOAD: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/trellis2", .since = "26.10.3", .doc = "trellis2 end to end: an RGBA cutout becomes a textured GLB (TRELLIS2_PACK, TRELLIS2_IMAGE…" };
    pub const TRELLIS2_OUT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/trellis2", .since = "26.10.3", .doc = "trellis2 end to end: an RGBA cutout becomes a textured GLB (TRELLIS2_PACK, TRELLIS2_IMAGE…" };
    pub const TRELLIS2_PACK: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/trellis2", .since = "26.10.3", .doc = "trellis2 end to end: an RGBA cutout becomes a textured GLB (TRELLIS2_PACK, TRELLIS2_IMAGE…" };
    pub const TRELLIS2_RES: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/trellis2", .since = "26.10.3", .doc = "trellis2 end to end: an RGBA cutout becomes a textured GLB (TRELLIS2_PACK, TRELLIS2_IMAGE…" };
    pub const TRELLIS2_SS_DEC: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/trellis2", .since = "26.10.3", .doc = "trellis2 oracle: the sparse-structure decoder matches the reference logits (TRELLIS2_SS_DEC…" };
    pub const TRELLIS2_STEPS: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/trellis2", .since = "26.10.3", .doc = "trellis2 end to end: an RGBA cutout becomes a textured GLB (TRELLIS2_PACK, TRELLIS2_IMAGE…" };
    pub const TRELLIS2_TEX: Var = .{ .kind = .fixture, .type = .int, .default = "the test's own", .owner = "plugins/trellis2", .since = "26.10.3", .doc = "trellis2 end to end: an RGBA cutout becomes a textured GLB (TRELLIS2_PACK, TRELLIS2_IMAGE…" };
    pub const TRELLIS2_WEIGHTS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the tests skip", .owner = "plugins/trellis2", .since = "26.10.3", .doc = "TRELLIS.2 weights dir" };
    pub const TTS_FRAMES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_tts", .since = "26.6.13", .doc = "talker+predictor reproduce greedy oracle codes" };
    pub const TTS_INPUT_IDS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_tts", .since = "26.6.13", .doc = "talker+predictor reproduce greedy oracle codes" };
    pub const TTS_PARITY_8BIT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_tts", .since = "26.7.2", .doc = "8-bit checkpoint parity vs bf16 (greedy, cloned voice)" };
    pub const TTS_PARITY_BF16: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_tts", .since = "26.7.2", .doc = "8-bit checkpoint parity vs bf16 (greedy, cloned voice)" };
    pub const TTS_QUANT_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_tts", .since = "26.7.2", .doc = "8-bit quantized checkpoint loads and produces non-silent audio" };
    pub const TTS_REF_AUDIO: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_tts", .since = "26.6.13", .doc = "codec decoder reproduces reference audio" };
    pub const TTS_REF_CODES: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_tts", .since = "26.6.13", .doc = "talker+predictor reproduce greedy oracle codes" };
    pub const TTS_SPK_EMB: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_tts", .since = "26.6.13", .doc = "speaker encoder (ECAPA-TDNN) matches the Python oracle" };
    pub const TTS_SPK_MEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_tts", .since = "26.6.13", .doc = "speaker encoder (ECAPA-TDNN) matches the Python oracle" };
    pub const TTS_SPK_REF: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_tts", .since = "26.6.13", .doc = "speaker encoder (ECAPA-TDNN) matches the Python oracle" };
    pub const TTS_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_tts", .since = "26.6.13", .doc = "generateCodes yields at frame boundaries and stops on cancel" };
    pub const TTS_VOICE_FIXTURE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_tts", .since = "26.11.3", .doc = "a voice prefix matches the reference" };
    pub const TTS_VOICE_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_tts", .since = "26.11.3", .doc = "a voice prefix matches the reference" };
    pub const TTS_WAV_OUT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/qwen3_tts", .since = "26.6.13", .doc = "end-to-end native TTS produces non-silent audio" };
    pub const YUE2_AR_LOGITS0: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/yue2", .since = "26.10.2", .doc = "yue2 AR path: prefill and a cached decode step match the reference logits" };
    pub const YUE2_AR_LOGITS1: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/yue2", .since = "26.10.2", .doc = "yue2 AR path: prefill and a cached decode step match the reference logits" };
    pub const YUE2_AR_NEXT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/yue2", .since = "26.10.2", .doc = "yue2 AR path: prefill and a cached decode step match the reference logits" };
    pub const YUE2_AR_PREFIX: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/yue2", .since = "26.10.2", .doc = "yue2 AR path: prefill and a cached decode step match the reference logits" };
    pub const YUE2_NAR_AR: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/yue2", .since = "26.10.2", .doc = "yue2 NAR path: velocity and the seeded 4-step solve match the reference" };
    pub const YUE2_NAR_CODEC: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/yue2", .since = "26.10.2", .doc = "yue2 NAR path: velocity and the seeded 4-step solve match the reference" };
    pub const YUE2_NAR_LAT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/yue2", .since = "26.10.2", .doc = "yue2 NAR path: velocity and the seeded 4-step solve match the reference" };
    pub const YUE2_NAR_PREFIX_LEN: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/yue2", .since = "26.10.2", .doc = "yue2 NAR path: velocity and the seeded 4-step solve match the reference" };
    pub const YUE2_NAR_STATE: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/yue2", .since = "26.10.2", .doc = "yue2 NAR path: velocity and the seeded 4-step solve match the reference" };
    pub const YUE2_NAR_V: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/yue2", .since = "26.10.2", .doc = "yue2 NAR path: velocity and the seeded 4-step solve match the reference" };
    pub const YUE2_TEST_MODEL: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/yue2", .since = "26.10.2", .doc = "test input read by `testEngine`" };
    pub const YUE2_TOK_IDS: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/yue2", .since = "26.10.2", .doc = "yue2 tokenizer: the tiktoken ranks encode like the reference" };
    pub const YUE2_TOK_TEXT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/yue2", .since = "26.10.2", .doc = "yue2 tokenizer: the tiktoken ranks encode like the reference" };
    pub const YUE2_VAE_AUDIO: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/yue2", .since = "26.10.2", .doc = "yue2 VAE: two tiles of random latents decode like the reference" };
    pub const YUE2_VAE_LAT: Var = .{ .kind = .fixture, .type = .text, .default = "unset: the test skips", .owner = "plugins/yue2", .since = "26.10.2", .doc = "yue2 VAE: two tiles of random latents decode like the reference" };
    pub const _GPU_WINDOW_LOCKED: Var = .{ .kind = .fixture, .type = .flag, .default = "unset: the GPU test refuses", .owner = "plugins", .since = "26.10.2", .doc = "set by the GPU window orchestrator: the GPU-lock-held child may run device tests" };
};

// ── tests ──

const testing = std.testing;

test "notOff: a default-on switch is off only at 0, where on reads unset as off" {
    try testing.expect(notOffValue(null));
    try testing.expect(notOffValue(""));
    try testing.expect(notOffValue("1"));
    try testing.expect(!notOffValue("0"));
    try testing.expect(!onValue(null));
}

test "value readers: on is set-and-not-0, int and float fall back on empty or garbage" {
    try testing.expect(!onValue(null));
    try testing.expect(!onValue("0"));
    try testing.expect(!onValue("0x"));
    try testing.expect(onValue(""));
    try testing.expect(onValue("1"));
    try testing.expect(onValue("on"));
    try testing.expectEqual(@as(usize, 7), intValue(usize, null, 7));
    try testing.expectEqual(@as(usize, 7), intValue(usize, "", 7));
    try testing.expectEqual(@as(usize, 7), intValue(usize, "x", 7));
    try testing.expectEqual(@as(usize, 42), intValue(usize, "42", 7));
    try testing.expectEqual(@as(f32, 0.5), floatValue("x", 0.5));
    try testing.expectEqual(@as(f32, 0.5), floatValue("-1", 0.5));
    try testing.expectEqual(@as(f32, 0.5), floatValue("inf", 0.5));
    try testing.expectEqual(@as(f32, 2.5), floatValue("2.5", 0.5));
}

test "MLX_SERVE_DIAG: a bare token reads 1, token=value reads the value, a prefix matches nothing" {
    const list = "step-trace,decode-graph-dump=/tmp/g,empty=";
    var buf: [16]u8 = undefined;
    try testing.expectEqualStrings("1", std.mem.span(diagFind(list, "step-trace", &buf).?));
    try testing.expectEqualStrings("/tmp/g", std.mem.span(diagFind(list, "decode-graph-dump", &buf).?));
    try testing.expectEqualStrings("", std.mem.span(diagFind(list, "empty", &buf).?));
    // A value wider than the caller's buffer is cut to what it holds, never written past it.
    var small: [4]u8 = undefined;
    try testing.expectEqualStrings("/tm", std.mem.span(diagFind(list, "decode-graph-dump", &small).?));
    try testing.expect(diagFind(list, "step", &buf) == null);
    try testing.expect(diagFind(list, "decode-graph", &buf) == null);
    try testing.expect(diagFind("", "step-trace", &buf) == null);
    try testing.expectEqualStrings("qwen4-gdn-check", comptime diagToken("QWEN4_GDN_CHECK"));
}

test "registry: diag tokens are unique and unprefixed, and every entry carries an owner, a release and a doc" {
    comptime {
        @setEvalBranchQuota(10_000_000);
        const names = std.meta.declarations(vars);
        for (names, 0..) |a, i| {
            const v = @field(vars, a);
            if (v.owner.len == 0 or v.since.len == 0 or v.doc.len == 0) @compileError(a ++ ": owner, since and doc are required");
            if (v.kind != .diag) continue;
            if (std.mem.startsWith(u8, a, "MLX_SERVE_")) @compileError(a ++ ": a diag is a token of MLX_SERVE_DIAG, not a variable");
            for (names[i + 1 ..]) |b| {
                if (@field(vars, b).kind == .diag and std.mem.eql(u8, diagToken(a), diagToken(b)))
                    @compileError(a ++ " and " ++ b ++ " share a diag token");
            }
        }
    }
}

test "init snapshots public variables, set refreshes the snapshot, MLX_SERVE_DIAG arms a diag by token" {
    const dump = override(.MLX_SERVE_RAW_DUMP_FILE, "/a");
    const diag = override(.MLX_SERVE_DIAG, "step-trace,qwen4-profile-fwd=0,layer-cap=3");
    defer {
        diag.restore();
        dump.restore();
        snapshot_taken = false;
    }
    try testing.expect(on(.STEP_TRACE)); // before init the list is read on every call
    init();
    try testing.expectEqualStrings("/a", span(.MLX_SERVE_RAW_DUMP_FILE).?);
    set(.MLX_SERVE_RAW_DUMP_FILE, "/b");
    try testing.expectEqualStrings("/b", span(.MLX_SERVE_RAW_DUMP_FILE).?);
    try testing.expect(on(.STEP_TRACE));
    try testing.expectEqual(@as(u32, 3), int(.LAYER_CAP, u32, 0));
    try testing.expect(!diagAny("qwen4-profile-"));
    set(.MLX_SERVE_DIAG, "qwen4-profile-attn");
    try testing.expect(!on(.STEP_TRACE) and diagAny("qwen4-profile-"));
}

test "override restores what was there, set or unset" {
    {
        const o = override(.MLX_SERVE_DSV4_DSPARK, "0");
        try testing.expectEqualStrings("0", span(.MLX_SERVE_DSV4_DSPARK).?);
        const inner = override(.MLX_SERVE_DSV4_DSPARK, null);
        try testing.expect(get(.MLX_SERVE_DSV4_DSPARK) == null);
        inner.restore();
        try testing.expectEqualStrings("0", span(.MLX_SERVE_DSV4_DSPARK).?);
        o.restore();
    }
}
