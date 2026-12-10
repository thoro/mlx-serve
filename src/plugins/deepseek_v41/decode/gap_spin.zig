//! `dsv41-gap-spin`: one GPU thread kept spinning on a second stream while the host works between a lone round's
//! read-back and its next commit. A command buffer committed to an idle GPU starts ~80 us later than one committed to
//! a busy GPU; the spin ends when the next work is committed (the host bumps the word it watches) or at its step cap.
//! No model kernel or input changes. MLX only.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const iou = @import("../../../sdk/util/io_util.zig");
const log = @import("../../../sdk/util/log.zig");

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };

/// A kernel form: `header` at file scope, `body` the loop.
const Form = struct { header: [*:0]const u8, body: [*:0]const u8 };

/// The loop, most likely to see the host's store first: MLX's fence form (a system-coherent word behind a
/// system-scope fence a step; the scope by value, the runtime compiler has no name for it), then a volatile read a
/// step, then an atomic one.
const forms = [_]Form{
    .{
        .header = "#pragma METAL internals : enable\n#include <metal_atomic>\n",
        .body = "volatile coherent(system) device uint* f = (volatile coherent(system) device uint*)flag; const uint w = want[0], n = want[1]; uint i = 0; while (i < n) { metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, static_cast<metal::thread_scope>(3)); if (f[0] != w) break; i++; } y[0] = i;",
    },
    .{ .header = "", .body = "const volatile device uint* f = (const volatile device uint*)flag; const uint w = want[0], n = want[1]; uint i = 0; while (i < n && f[0] == w) i++; y[0] = i;" },
    .{ .header = "", .body = "volatile device atomic_uint* f = (volatile device atomic_uint*)flag; const uint w = want[0], n = want[1]; uint i = 0; while (i < n && atomic_load_explicit(f, memory_order_relaxed) == w) i++; y[0] = i;" },
};

/// The least a spin step takes on an M5 Ultra (the volatile form), for the first step cap; `init` measures the form.
const step_ns = 14;

fn nowUs() i64 {
    return iou.nowUsMonotonic(std.Io.Threaded.global_single_threaded.io());
}

pub const Spin = struct {
    dev: mlx.mlx_device,
    s: mlx.mlx_stream,
    k: mlx.mlx_fast_metal_kernel,
    /// The words the kernel watches (8, so MLX binds the buffer and not a copy): the first is the generation.
    flag: A,
    gen: u32 = 1,
    /// The running launch's output (none: nothing runs).
    out: A = none,
    max_steps: u32,
    /// The form in use (`forms`) and what one of its steps takes, measured at `init`.
    form: usize = 0,
    step_ns: u64 = step_ns,
    starts: u64 = 0,
    failed: bool = false,

    /// A spin of at most `max_us` a launch, on the first kernel form that compiles and ends when told.
    pub fn init(max_us: usize) !Spin {
        const dev = mlx.mlx_device_new_type(.gpu, 0);
        errdefer _ = mlx.mlx_device_free(dev);
        const s = mlx.mlx_stream_new_device(dev);
        errdefer _ = mlx.mlx_stream_free(s);
        const words = [_]u32{ 1, 0, 0, 0, 0, 0, 0, 0 };
        const flag = mlx.mlx_array_new_data(&words, &[_]c_int{words.len}, 1, .uint32);
        errdefer _ = mlx.mlx_array_free(flag);
        try mlx.check(mlx.mlx_array_eval(flag));
        const steps: u32 = @intCast(@min(max_us * 1000 / step_ns, std.math.maxInt(u32)));
        for (forms, 0..) |form, fi| {
            var sp: Spin = .{ .dev = dev, .s = s, .k = try build(form), .flag = flag, .max_steps = steps, .form = fi };
            const ok = sp.endsWhenTold() catch blk: {
                // A form the compiler refuses: MLX's message is dropped, the next form is tried.
                var buf: [512]u8 = undefined;
                _ = mlx.takeError(&buf);
                break :blk false;
            };
            if (ok) {
                sp.max_steps = @intCast(@min(max_us * 1000 / @max(sp.step_ns, 1), std.math.maxInt(u32)));
                sp.starts = 0;
                return sp;
            }
            _ = mlx.mlx_fast_metal_kernel_free(sp.k);
        }
        return error.Dsv41GapSpinKernel;
    }

    fn build(form: Form) !mlx.mlx_fast_metal_kernel {
        const ins = [_][*:0]const u8{ "flag", "want" };
        const outs = [_][*:0]const u8{"y"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("dsv41_gap_spin", iv, ov, form.body, form.header, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        return k;
    }

    pub fn deinit(sp: *Spin) void {
        sp.stop();
        _ = mlx.mlx_fast_metal_kernel_free(sp.k);
        _ = mlx.mlx_array_free(sp.flag);
        _ = mlx.mlx_stream_free(sp.s);
        _ = mlx.mlx_device_free(sp.dev);
    }

    /// Whether a launch stopped ~300 us in took fewer steps than its cap: the kernel sees the host's write. Measures
    /// the form's step first, as the difference of a long and a short launch left alone (the first launch compiles
    /// the kernel, and each pays the GPU's start), so the cap is 20 ms whatever a step costs.
    fn endsWhenTold(sp: *Spin) !bool {
        const cap = sp.max_steps;
        defer sp.max_steps = cap;
        var took: [3]i64 = undefined;
        for ([_]u32{ 1000, 1000, 11000 }, &took) |n, *t| {
            sp.max_steps = n;
            const t0 = nowUs();
            _ = try sp.run(null);
            t.* = nowUs() - t0;
        }
        sp.step_ns = @intCast(std.math.clamp(@divTrunc((took[2] - took[1]) * 1000, 10000), 1, 100_000));
        sp.max_steps = @intCast(@min(20_000_000 / sp.step_ns, std.math.maxInt(u32)));
        return try sp.run(300) < sp.max_steps;
    }

    /// One launch waited for, stopped `stop_us` after it was committed (null: left alone): the steps it took.
    fn run(sp: *Spin, stop_us: ?i64) !u32 {
        try sp.launch();
        var held = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(held);
        try mlx.check(mlx.mlx_array_set(&held, sp.out));
        if (stop_us) |us| {
            const t0 = nowUs();
            while (nowUs() - t0 < us) {}
            sp.stop();
        }
        try mlx.check(mlx.mlx_array_eval(held));
        sp.stop();
        return (mlx.mlx_array_data_uint32(held) orelse return error.NoData)[0];
    }

    fn launch(sp: *Spin) !void {
        const want = [_]u32{ sp.gen, sp.max_steps, 0, 0, 0, 0, 0, 0 };
        const w = mlx.mlx_array_new_data(&want, &[_]c_int{want.len}, 1, .uint32);
        defer _ = mlx.mlx_array_free(w);
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{1}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 1, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 1, 1, 1));
        const av = mlx.mlx_vector_array_new_data(&[_]A{ sp.flag, w }, 2);
        defer _ = mlx.mlx_vector_array_free(av);
        var rv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(rv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&rv, sp.k, av, cfg, sp.s));
        try mlx.check(mlx.mlx_async_eval(rv));
        var o = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(o);
        try mlx.check(mlx.mlx_vector_array_get(&o, rv, 0));
        sp.out = o;
        sp.starts += 1;
    }

    /// The host has read the GPU's work back: spin until `stop`. A launch that fails turns the spin off for good.
    pub fn start(sp: *Spin) void {
        if (sp.failed) return;
        sp.stop();
        sp.launch() catch |e| {
            sp.failed = true;
            log.warn("deepseek_v41: dsv41-gap-spin off: a launch failed ({s})\n", .{@errorName(e)});
        };
    }

    /// The next work is committed: the running launch ends at its next step.
    pub fn stop(sp: *Spin) void {
        if (sp.out.ctx == null) return;
        sp.gen +%= 1;
        if (mlx.mlx_array_data_uint32(sp.flag)) |p| @as([*]u32, @constCast(p))[0] = sp.gen;
        _ = mlx.mlx_array_free(sp.out);
        sp.out = none;
    }
};

fn gpuUnavailable() bool {
    return !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu();
}

test "dsv41 gap spin: a launch spins to its step cap, and ends early once the host stops it" {
    if (gpuUnavailable()) return error.SkipZigTest;
    var sp = try Spin.init(3000);
    defer sp.deinit();
    const alone = try sp.run(null);
    // Stopped once it runs (an idle GPU starts it ~100 us after the commit): some steps, far fewer than the cap.
    const told = try sp.run(600);
    std.debug.print("[gap-spin] form {d}, {d} ns a step: left alone {d} of {d} steps, stopped 600 us in {d}\n", .{ sp.form, sp.step_ns, alone, sp.max_steps, told });
    try std.testing.expectEqual(sp.max_steps, alone);
    try std.testing.expect(told > 0 and told < sp.max_steps / 2);
    try std.testing.expectEqual(@as(u64, 2), sp.starts);
}

test "dsv41 gap spin ubench: a host round trip after a pause, the GPU idle and beside the spin (DSV41_DEC_UBENCH)" {
    if (!@import("decode.zig").ubenchOn() or gpuUnavailable()) return error.SkipZigTest;
    const env = @import("../../../env.zig");
    if (env.get(.MLX_METAL_FAST_SYNCH) == null) env.set(.MLX_METAL_FAST_SYNCH, "1");
    var sp = try Spin.init(8000);
    defer sp.deinit();
    std.debug.print("[gap-spin] form {d}, {d} ns a step\n", .{ sp.form, sp.step_ns });
    const gpu = mlx.gpuStream();
    var row: [16]f32 = undefined;
    for (&row, 0..) |*v, i| v.* = @floatFromInt(i);
    const x0 = mlx.mlx_array_new_data(&row, &[_]c_int{ 1, row.len }, 2, .float32);
    defer _ = mlx.mlx_array_free(x0);
    const one = mlx.mlx_array_new_data(&[_]f32{1}, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(one);
    // A trip as a lone round makes it: the host works for `pause`, commits, then waits and reads.
    for ([_]i64{ 100, 300, 1000, 2500, 5000 }) |pause| for ([_]bool{ false, true, false, true }) |beside| {
        var times: [60]f64 = undefined;
        var starts: [60]f64 = undefined;
        var check: f32 = 0;
        for (0..5 + times.len) |rep| {
            const w0 = nowUs();
            while (nowUs() - w0 < pause) {}
            const t0 = nowUs();
            var y = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_add(&y, x0, one, gpu));
            const yv = mlx.mlx_vector_array_new_data(&[_]A{y}, 1);
            defer _ = mlx.mlx_vector_array_free(yv);
            try mlx.check(mlx.mlx_async_eval(yv));
            sp.stop();
            try mlx.check(mlx.mlx_array_eval(y));
            check += (mlx.mlx_array_data_float32(y) orelse return error.NoData)[1];
            if (rep >= 5) times[rep - 5] = @floatFromInt(nowUs() - t0);
            // The launch is host time inside the gap it serves.
            const s0 = nowUs();
            if (beside) sp.start();
            if (rep >= 5) starts[rep - 5] = @floatFromInt(nowUs() - s0);
        }
        sp.stop();
        std.mem.sort(f64, &times, {}, std.sort.asc(f64));
        std.mem.sort(f64, &starts, {}, std.sort.asc(f64));
        std.debug.print("[gap-spin] host round trip after a {d} us pause, {s}: median {d:.1} us, least {d:.1}, p90 {d:.1}; the spin's launch {d:.1} us of host time (check {d:.0})\n", .{ pause, if (beside) "beside the spin" else "GPU idle", times[times.len / 2], times[0], times[times.len * 9 / 10], starts[starts.len / 2], check });
    };
}
