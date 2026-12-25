const std = @import("std");

pub const FilterType = enum {
    Box,
    Triangle,
    Bell,
    BSpline,
    Sinc,
    Lanczos3,
    CatmullRom,
    Mitchell,
};

fn resizeFilterBox(t: f32) f32 {
    if (t > -0.5 and t <= 0.5) {
        return 1.0;
    }
    return 0.0;
}

fn resizeFilterTriangle(t: f32) f32 {
    const f = @abs(t);
    if (f < 1) return 1 - f;
    return 0;
}

fn resizeFilterBell(t: f32) f32 {
    var f = @abs(t);
    if (f < 0.5) {
        return 0.75 - (f * f);
    }
    if (f < 1.5) {
        f = f - 1.5;
        return 0.5 * (f * f);
    }
    return 0.0;
}

fn resizeFilterBSpline(t: f32) f32 {
    var f = @abs(t);
    if (f < 1) {
        const tt = f * f;
        return ((0.5 * tt * f) - tt + (2.0 / 3.0));
    }
    if (f < 2) {
        f = 2 - f;
        return ((1.0 / 6.0) * (f * f * f));
    }
    return 0.0;
}

fn resizeFilterSinc(t: f32) f32 {
    const f = t * std.math.pi;
    if (f != 0) return @sin(f) / f;
    return 1.0;
}

fn resizeFilterLanczos3(t: f32) f32 {
    const f = @abs(t);
    if (f < 3) {
        return resizeFilterSinc(f) * resizeFilterSinc(f / 3);
    }
    return 0.0;
}

fn resizeFilterCatmullRom(t: f32) f32 {
    const f = @abs(t);
    if (f < 1) {
        return 1 - f * f * (2.5 - (1.5 * f));
    }
    if (f < 2) {
        return 2 - f * (4 + f * (0.5 * f - 2.5));
    }
    return 0.0;
}

fn resizeFilterMitchell(t: f32) f32 {
    const f = @abs(t);
    if (f < 1) {
        return (16 + f * f * (21 * f - 36)) / 18;
    }
    if (f < 2) {
        return (32 + f * (-60 + f * (36 - 7 * f))) / 18;
    }
    return 0.0;
}

const FilterSupport = struct {
    filter: fn (f32) f32,
    support: f32,
};

fn getFilterInfo(filter_type: FilterType) FilterSupport {
    return switch (filter_type) {
        .Box => .{ .filter = resizeFilterBox, .support = 0.5 },
        .Triangle => .{ .filter = resizeFilterTriangle, .support = 1.0 },
        .Bell => .{ .filter = resizeFilterBell, .support = 1.5 },
        .BSpline => .{ .filter = resizeFilterBSpline, .support = 2.0 },
        .Mitchell => .{ .filter = resizeFilterMitchell, .support = 2.0 },
        .CatmullRom => .{ .filter = resizeFilterCatmullRom, .support = 2.0 },
        .Sinc => .{ .filter = resizeFilterSinc, .support = 4.0 },
        .Lanczos3 => .{ .filter = resizeFilterLanczos3, .support = 3.0 },
    };
}

const ContribInfo = struct {
    first: u32,
    n: u32,
};

const ResizeWeights = struct {
    weights: []f32,
    contrib: []ContribInfo,
    width: f32,
    allocator: std.mem.Allocator,

    fn deinit(self: *ResizeWeights) void {
        self.allocator.free(self.weights);
        self.allocator.free(self.contrib);
    }
};

fn makeWeights(
    allocator: std.mem.Allocator,
    from_res: usize,
    to_res: usize,
    comptime filter_fn: fn (f32) f32,
    comptime support: f32,
) !ResizeWeights {
    const scale = @as(f32, @floatFromInt(to_res)) / @as(f32, @floatFromInt(from_res));
    const delta = (0.5 / scale) - 0.5;
    // Downscaling stretches the filter over more source pixels.
    const filter_scale = @min(scale, 1);
    const width = support / filter_scale;

    const weights_step = @as(usize, @intFromFloat(width * 2 + 1 + 1));
    const weights = try allocator.alloc(f32, weights_step * to_res);
    errdefer allocator.free(weights);
    const contrib = try allocator.alloc(ContribInfo, to_res);
    errdefer allocator.free(contrib);

    const min_weight: f32 = @as(f32, 1.0) / (1 << 10);

    var w_idx: usize = 0;
    for (contrib, 0..) |*c, i| {
        const center = @as(f32, @floatFromInt(i)) / scale + delta;
        const end = @min(@as(usize, @intFromFloat(@max(center + width, 0))) + 1, from_res);
        const start = @min(@as(usize, @intFromFloat(@max(center - width + 1, 0))), end);

        var n: u32 = 0;
        var first: usize = 0;
        var total_weight: f32 = 0;

        for (start..end) |j| {
            const w = filter_fn((center - @as(f32, @floatFromInt(j))) * filter_scale);
            if (n == 0) {
                if (@abs(w) < min_weight) continue; // not first!
                first = j;
            }
            weights[w_idx + n] = w;
            n += 1;
            total_weight += w;
        }

        // Trim trailing low weights
        while (n > 1 and @abs(weights[w_idx + n - 1]) < min_weight) {
            n -= 1;
            total_weight -= weights[w_idx + n];
        }

        if (n == 0 or total_weight == 0) {
            // Every output pixel needs a source, so fall back to the nearest one
            first = @min(@as(usize, @intFromFloat(@max(@round(center), 0))), from_res - 1);
            weights[w_idx] = 1;
            n = 1;
        } else {
            for (weights[w_idx..][0..n]) |*w| w.* /= total_weight;
        }

        c.* = .{ .first = @intCast(first), .n = n };
        w_idx += n;
    }

    return .{ .weights = weights, .contrib = contrib, .width = width, .allocator = allocator };
}

/// Generic resize function that works with any image type with
/// width, height, channels and data fields
pub fn resizeImage(
    comptime Image: type,
    allocator: std.mem.Allocator,
    img: Image,
    new_width: usize,
    new_height: usize,
    comptime filter_type: FilterType,
) !Image {
    // Safety checks
    if (img.width == 0 or img.height == 0 or new_width == 0 or new_height == 0) {
        return error.InvalidDimensions;
    }

    // Get filter information
    const filter_info = comptime getFilterInfo(filter_type);
    var wx = try makeWeights(
        allocator,
        img.width,
        new_width,
        filter_info.filter,
        filter_info.support,
    );
    defer wx.deinit();

    var wy = try makeWeights(
        allocator,
        img.height,
        new_height,
        filter_info.filter,
        filter_info.support,
    );
    defer wy.deinit();

    const from_max = @max(img.width, img.height);
    const to_max = @max(new_width, new_height);
    const all_max = @max(from_max, to_max);

    // Allocate temporary buffers
    var ftmp = try allocator.alloc(f32, all_max * img.channels);
    defer allocator.free(ftmp);

    const ring_size = @as(usize, @intFromFloat(wy.width * 2 + 1));
    var ring_buf = try allocator.alloc(f32, new_width * ring_size * img.channels);
    defer allocator.free(ring_buf);

    // Allocate output buffer
    const total_pixels = new_width * new_height;
    const buffer_size = total_pixels * img.channels;
    const output = try allocator.alloc(u8, buffer_size);
    errdefer allocator.free(output);

    var scanline_h: usize = 0;
    var scanline_v: usize = 0;
    var wy_idx: usize = 0;

    while (scanline_v < new_height) {
        if (scanline_h < img.height) {
            // Process horizontal scanline
            for (0..img.width) |x| {
                for (0..img.channels) |c| {
                    ftmp[x * img.channels + c] = @floatFromInt(img.data[(scanline_h * img.width + x) * img.channels + c]);
                }
            }

            var h = ring_buf[(scanline_h % ring_size) * new_width * img.channels ..];
            var w_idx: usize = 0;

            for (0..img.channels) |c| {
                var i: usize = 0;
                var local_w_idx: usize = w_idx;
                while (i < new_width) : (i += 1) {
                    const first = wx.contrib[i].first;
                    const n = wx.contrib[i].n;
                    var val: f32 = 0;
                    var j: usize = 0;
                    while (j < n) : (j += 1) {
                        const src_idx = first + j;
                        val += ftmp[src_idx * img.channels + c] * wx.weights[local_w_idx + j];
                    }
                    h[i * img.channels + c] = val;
                    local_w_idx += n;
                }
            }
            // advance global weight index once per output pixel
            for (0..new_width) |i| {
                w_idx += wx.contrib[i].n;
            }

            scanline_h += 1;
        }

        while (scanline_v < new_height and scanline_h >= (wy.contrib[scanline_v].first + wy.contrib[scanline_v].n)) {
            // Process vertical scanline
            const first = wy.contrib[scanline_v].first;
            const n = wy.contrib[scanline_v].n;

            @memset(ftmp, 0.5);

            for (0..n) |j| {
                const src_idx = (first + j) % ring_size;
                const weight = wy.weights[wy_idx + j];
                const hrow = ring_buf[src_idx * new_width * img.channels ..];
                var i: usize = 0;
                while (i < new_width) : (i += 1) {
                    var c: usize = 0;
                    while (c < img.channels) : (c += 1) {
                        const idx = i * img.channels + c;
                        ftmp[idx] += hrow[idx] * weight;
                    }
                }
            }

            var x_out: usize = 0;
            while (x_out < new_width) : (x_out += 1) {
                var c: usize = 0;
                while (c < img.channels) : (c += 1) {
                    const val = std.math.clamp(ftmp[x_out * img.channels + c], 0, 255);
                    output[(scanline_v * new_width + x_out) * img.channels + c] = @intFromFloat(val);
                }
            }

            wy_idx += n;
            scanline_v += 1;
        }
    }

    return Image{
        .data = output,
        .width = new_width,
        .height = new_height,
        .channels = img.channels,
    };
}

test "makeWeights - weights sum to one and stay in range" {
    const cases = [_][2]usize{
        .{ 1, 1 },     .{ 1, 7 },       .{ 100, 200 }, .{ 100, 50 }, .{ 3000, 20 },
        .{ 1023, 1 },  .{ 1024, 1 },    .{ 6000, 1 },  .{ 6000, 5 }, .{ 70000, 35000 },
        .{ 70000, 1 }, .{ 200000, 97 }, .{ 7, 1200 },
    };
    inline for (comptime std.meta.tags(FilterType)) |filter_type| {
        const info = comptime getFilterInfo(filter_type);
        for (cases) |case| {
            const from, const to = case;
            var w = try makeWeights(std.testing.allocator, from, to, info.filter, info.support);
            defer w.deinit();

            var w_idx: usize = 0;
            for (w.contrib) |c| {
                try std.testing.expect(c.n > 0);
                try std.testing.expect(c.first + c.n <= from);
                var sum: f32 = 0;
                for (w.weights[w_idx..][0..c.n]) |weight| sum += weight;
                try std.testing.expectApproxEqAbs(1, sum, 1e-3);
                w_idx += c.n;
            }
        }
    }
}

test "makeWeights - frees partial results when allocation fails" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn run(allocator: std.mem.Allocator) !void {
            var w = try makeWeights(allocator, 100, 50, resizeFilterLanczos3, 3);
            w.deinit();
        }
    }.run, .{});
}
