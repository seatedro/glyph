const std = @import("std");
pub const bitmap = @import("bitmap.zig");
pub const stb = @import("stb");
const rescale = @import("libglyphrescale");

pub const OutputType = enum {
    Stdout,
    Text,
    Image,
    Video,
};

pub const SymbolType = enum {
    Ascii,
    Block,
};

pub const Image = struct {
    data: []u8,
    width: usize,
    height: usize,
    channels: usize,
};

const SobelFilter = struct {
    magnitude: []f32,
    direction: []f32,
};

pub const EdgeData = struct {
    grayscale: []u8,
    magnitude: []f32,
    direction: []f32,
};

pub const DitherType = enum { FloydSteinberg, Bayer4, Bayer8, Bayer16, None };

pub const RenderType = enum { Ascii, Pixels };

pub const CoreParams = struct {
    input: []const u8,
    output: ?[]const u8,
    color: bool,
    invert_color: bool,
    scale: f32,
    brightness_boost: f32,
    auto_adjust: bool,
    ascii_chars: []const u8,
    ascii_info: []AsciiCharInfo,
    block_size: u8,
    stretched: bool,
    output_type: OutputType,
    detect_edges: bool,
    threshold_disabled: bool,
    sigma1: f32,
    sigma2: f32,
    frame_rate: ?f32,
    ffmpeg_options: std.StringHashMap([]const u8),
    keep_audio: bool,
    codec: ?[]const u8,
    dither: ?DitherType,
    render: RenderType = .Ascii,
    dither_levels: u8 = 2,
    bg_color: ?[3]u8,
    fg_color: ?[3]u8,

    pub fn deinit(self: *CoreParams) void {
        var it = self.ffmpeg_options.iterator();
        while (it.next()) |entry| {
            self.ffmpeg_options.allocator.free(entry.key_ptr.*);
            self.ffmpeg_options.allocator.free(entry.value_ptr.*);
        }
        self.ffmpeg_options.deinit();
    }
};

pub const AsciiCharInfo = struct { start: usize, len: u8 };

const default_bg = [3]u8{ 21, 9, 27 }; // Blackcurrant
const default_fg = [3]u8{ 211, 106, 111 }; // Indian Red

// -----------------------
// CORE GLYPH FUNCTIONS
// -----------------------

pub fn initAsciiChars(allocator: std.mem.Allocator, ascii_chars: []const u8) ![]AsciiCharInfo {
    if (ascii_chars.len == 0) return error.EmptyCharset;

    var char_info = std.ArrayList(AsciiCharInfo).init(allocator);
    defer char_info.deinit();

    var it = (try std.unicode.Utf8View.init(ascii_chars)).iterator();
    while (it.nextCodepointSlice()) |char| {
        try char_info.append(.{ .start = it.i - char.len, .len = @intCast(char.len) });
    }

    return char_info.toOwnedSlice();
}

pub fn selectAsciiChar(block_info: BlockInfo, args: CoreParams) []const u8 {
    if (blockEdgeChar(block_info, args)) |edge_char| return edge_char;

    const brightness = blockBrightness(block_info, args);
    if (brightness == 0 or args.ascii_info.len == 0) return " ";

    const selected_char = args.ascii_info[brightnessToAsciiIndex(brightness, args.ascii_info.len)];
    return args.ascii_chars[selected_char.start .. selected_char.start + selected_char.len];
}

fn brightnessToAsciiIndex(brightness: u8, ascii_count: usize) usize {
    return (@as(usize, brightness) * ascii_count) / 256;
}

fn blockBrightness(block_info: BlockInfo, args: CoreParams) u8 {
    if (block_info.pixel_count == 0) return 0;
    const avg: u8 = @intCast(block_info.sum_brightness / block_info.pixel_count);
    // Color output inverts the cell color instead of the glyph.
    const value = if (args.invert_color and !args.color) 255 - avg else avg;
    const boosted = @as(f32, @floatFromInt(value)) * args.brightness_boost;
    // Written so that NaN also maps to 0.
    if (!(boosted > 0)) return 0;
    return @intFromFloat(@min(boosted, 255));
}

fn blockEdgeChar(block_info: BlockInfo, args: CoreParams) ?[]const u8 {
    if (!args.detect_edges or block_info.pixel_count == 0) return null;
    const avg_mag = block_info.sum_mag / @as(f32, @floatFromInt(block_info.pixel_count));
    const dir = std.math.atan2(block_info.sum_sin2, block_info.sum_cos2) / 2;
    return getEdgeChar(avg_mag, dir, args.threshold_disabled);
}

fn validateChannels(img: Image) !void {
    if (img.channels < 3) return error.UnsupportedChannels;
}

fn validateRender(img: Image, args: CoreParams) !void {
    if (img.width == 0 or img.height == 0) return error.InvalidDimensions;
    try validateChannels(img);
    if (!std.math.isFinite(args.brightness_boost) or args.brightness_boost < 0) {
        return error.InvalidBrightnessBoost;
    }
}

pub fn rgbToGrayScale(allocator: std.mem.Allocator, img: Image) ![]u8 {
    try validateChannels(img);
    const grayscale_img = try allocator.alloc(u8, img.width * img.height);
    errdefer allocator.free(grayscale_img);

    // Integer luma approximation: Y ≈ (77*R + 150*G + 29*B) >> 8
    const total = img.width * img.height;
    var p: usize = 0;
    var o: usize = 0;
    while (o < total and p + 2 < img.data.len) : (o += 1) {
        const r: u32 = img.data[p + 0];
        const g: u32 = img.data[p + 1];
        const b: u32 = img.data[p + 2];
        const y8: u8 = @intCast(((77 * r + 150 * g + 29 * b) >> 8) & 0xFF);
        grayscale_img[o] = y8;
        p += img.channels;
    }

    return grayscale_img;
}

pub fn resizeImage(allocator: std.mem.Allocator, img: Image, new_width: usize, new_height: usize) !Image {
    if (img.width == 0 or img.height == 0 or new_width == 0 or new_height == 0) {
        return error.InvalidDimensions;
    }

    return rescale.resizeImage(
        Image,
        allocator,
        img,
        new_width,
        new_height,
        rescale.FilterType.Lanczos3,
    );
}

pub fn autoBrightnessContrast(
    allocator: std.mem.Allocator,
    img: Image,
    clip_hist_percent: f32,
) ![]u8 {
    const gray = try rgbToGrayScale(allocator, img);
    defer allocator.free(gray);

    var hist = [_]usize{0} ** 256;
    for (gray) |px| {
        hist[px] += 1;
    }

    var accumulator = [_]usize{0} ** 256;
    accumulator[0] = hist[0];
    for (1..256) |i| {
        accumulator[i] = accumulator[i - 1] + hist[i];
    }

    const total = accumulator[255];
    const clip_hist_count = @as(usize, @intFromFloat(@as(f32, @floatFromInt(total)) * clip_hist_percent / 100.0 / 2.0));

    var min_gray: usize = 0;
    while (min_gray < 255 and accumulator[min_gray] <= clip_hist_count) : (min_gray += 1) {}

    var max_gray: usize = 255;
    while (max_gray > 0 and accumulator[max_gray - 1] >= total - clip_hist_count) : (max_gray -= 1) {}

    const data = img.data[0 .. img.width * img.height * img.channels];
    if (max_gray <= min_gray) return allocator.dupe(u8, data);

    const range = max_gray - min_gray;
    var stretched: [256]u8 = undefined;
    for (&stretched, 0..) |*out, level| {
        const offset = std.math.clamp(level, min_gray, max_gray) - min_gray;
        out.* = @intCast((offset * 255 + range / 2) / range);
    }

    const res = try allocator.alloc(u8, data.len);
    for (res, data) |*out, value| out.* = stretched[value];

    return res;
}

/// Keeps the kernel at a few thousand taps, already wider than most images.
const max_sigma: f32 = 1000;

pub fn gaussianKernel(allocator: std.mem.Allocator, sigma: f32) ![]f32 {
    if (!(sigma > 0 and sigma <= max_sigma)) return error.InvalidSigma;

    const size: usize = @intFromFloat(6 * sigma);
    const kernel_size = if (size % 2 == 0) size + 1 else size;
    const half: f32 = @floatFromInt(kernel_size / 2);
    // sigma * sigma underflows to 0 for tiny values, which would make the center tap 0/0.
    const denom = @max(2 * sigma * sigma, std.math.floatMin(f32));

    var kernel = try allocator.alloc(f32, kernel_size);
    var sum: f32 = 0;

    for (0..kernel_size) |i| {
        const x = @as(f32, @floatFromInt(i)) - half;
        kernel[i] = @exp(-(x * x) / denom);
        sum += kernel[i];
    }

    // Normalize the kernel
    for (0..kernel_size) |i| {
        kernel[i] /= sum;
    }

    return kernel;
}

/// Index of the pixel under kernel tap `tap`, repeating the border pixel outside the image.
fn clampedTap(center: usize, tap: usize, half: usize, len: usize) usize {
    return @min((center + tap) -| half, len - 1);
}

pub fn applyGaussianBlur(allocator: std.mem.Allocator, img: Image, sigma: f32) ![]u8 {
    const kernel = try gaussianKernel(allocator, sigma);
    defer allocator.free(kernel);
    const half = kernel.len / 2;

    var temp = try allocator.alloc(u8, img.width * img.height);
    defer allocator.free(temp);
    var res = try allocator.alloc(u8, img.width * img.height);

    // Horizontal pass
    for (0..img.height) |y| {
        for (0..img.width) |x| {
            var sum: f32 = 0;
            for (kernel, 0..) |weight, i| {
                const ix = clampedTap(x, i, half, img.width);
                sum += @as(f32, @floatFromInt(img.data[y * img.width + ix])) * weight;
            }
            temp[y * img.width + x] = @intFromFloat(@round(sum));
        }
    }

    // Vertical pass
    for (0..img.height) |y| {
        for (0..img.width) |x| {
            var sum: f32 = 0;
            for (kernel, 0..) |weight, i| {
                const iy = clampedTap(y, i, half, img.height);
                sum += @as(f32, @floatFromInt(temp[iy * img.width + x])) * weight;
            }
            res[y * img.width + x] = @intFromFloat(@round(sum));
        }
    }

    return res;
}

pub fn differenceOfGaussians(allocator: std.mem.Allocator, img: Image, sigma1: f32, sigma2: f32) ![]u8 {
    const blur1 = try applyGaussianBlur(allocator, img, sigma1);
    defer allocator.free(blur1);
    const blur2 = try applyGaussianBlur(allocator, img, sigma2);
    defer allocator.free(blur2);

    var res = try allocator.alloc(u8, img.width * img.height);
    for (0..img.width * img.height) |i| {
        const diff = @as(i16, blur1[i]) - @as(i16, blur2[i]);
        res[i] = @as(u8, @intCast(std.math.clamp(diff + 128, 0, 255)));
    }

    return res;
}

pub fn applySobelFilter(allocator: std.mem.Allocator, img: Image) !SobelFilter {
    const Gx = [_][3]i32{ .{ -1, 0, 1 }, .{ -2, 0, 2 }, .{ -1, 0, 1 } };
    const Gy = [_][3]i32{ .{ -1, -2, -1 }, .{ 0, 0, 0 }, .{ 1, 2, 1 } };

    var mag = try allocator.alloc(f32, img.width * img.height);
    errdefer allocator.free(mag);

    var dir = try allocator.alloc(f32, img.width * img.height);
    errdefer allocator.free(dir);

    @memset(mag, 0);
    @memset(dir, 0);

    if (img.width < 3 or img.height < 3) {
        return SobelFilter{
            .magnitude = mag,
            .direction = dir,
        };
    }

    const height_max = if (img.height > 0) img.height - 1 else 0;
    const width_max = if (img.width > 0) img.width - 1 else 0;

    var y: usize = 1;
    while (y < height_max) : (y += 1) {
        var x: usize = 1;
        while (x < width_max) : (x += 1) {
            var gx: f32 = 0;
            var gy: f32 = 0;

            for (0..3) |i| {
                for (0..3) |j| {
                    const pixel_idx = (y + i - 1) * img.width + (x + j - 1);
                    if (pixel_idx < img.width * img.height) {
                        const pixel = img.data[pixel_idx];
                        gx += @as(f32, @floatFromInt(Gx[i][j])) * @as(f32, @floatFromInt(pixel));
                        gy += @as(f32, @floatFromInt(Gy[i][j])) * @as(f32, @floatFromInt(pixel));
                    }
                }
            }

            const idx = y * img.width + x;
            if (idx < img.width * img.height) {
                mag[idx] = @sqrt(gx * gx + gy * gy);
                dir[idx] = std.math.atan2(gy, gx);
            }
        }
    }

    return SobelFilter{
        .magnitude = mag,
        .direction = dir,
    };
}

/// `dir` is the gradient direction, which is perpendicular to the edge being drawn.
pub fn getEdgeChar(mag: f32, dir: f32, threshold_disabled: bool) ?[]const u8 {
    const threshold: f32 = 50;
    if (mag < threshold and !threshold_disabled) {
        return null;
    }
    // A flat block has no edge to orient, whatever the threshold.
    if (mag == 0) return null;

    const angle = (dir + std.math.pi) * (@as(f32, 180) / std.math.pi);
    return switch (@as(u8, @intFromFloat(@mod(angle + 22.5, 180) / 45))) {
        0, 4 => "|",
        1 => "/",
        2 => "-",
        3 => "\\",
        else => unreachable,
    };
}

pub fn detectEdges(allocator: std.mem.Allocator, img: Image, detect_edges: bool, sigma1: f32, sigma2: f32) !?EdgeData {
    if (!detect_edges) {
        return null;
    }

    if (img.width == 0 or img.height == 0) {
        const empty_u8 = try allocator.alloc(u8, 0);
        const empty_f32_1 = try allocator.alloc(f32, 0);
        const empty_f32_2 = try allocator.alloc(f32, 0);

        return .{
            .grayscale = empty_u8,
            .magnitude = empty_f32_1,
            .direction = empty_f32_2,
        };
    }

    const grayscale_img = try rgbToGrayScale(allocator, img);
    errdefer allocator.free(grayscale_img);

    if (grayscale_img.len == 0) {
        const empty_f32_1 = try allocator.alloc(f32, 0);
        const empty_f32_2 = try allocator.alloc(f32, 0);

        return .{
            .grayscale = grayscale_img,
            .magnitude = empty_f32_1,
            .direction = empty_f32_2,
        };
    }

    const dog_img = try differenceOfGaussians(allocator, .{
        .data = grayscale_img,
        .width = img.width,
        .height = img.height,
        .channels = 1,
    }, sigma1, sigma2);
    defer allocator.free(dog_img);

    const edge_result = try applySobelFilter(allocator, .{
        .data = dog_img,
        .width = img.width,
        .height = img.height,
        .channels = 1,
    });

    return .{
        .grayscale = grayscale_img,
        .magnitude = edge_result.magnitude,
        .direction = edge_result.direction,
    };
}

const BlockInfo = struct {
    sum_brightness: u64 = 0,
    sum_color: [3]u64 = .{ 0, 0, 0 },
    pixel_count: u64 = 0,
    sum_mag: f32 = 0,
    // Structure tensor: gradients weighted by squared magnitude at twice their angle, so
    // opposite gradients on the two sides of a line add up instead of cancelling.
    sum_cos2: f32 = 0,
    sum_sin2: f32 = 0,

    fn addEdge(self: *BlockInfo, edges: EdgeData, index: usize) void {
        const mag = edges.magnitude[index];
        if (mag == 0) return;
        const double_angle = 2 * edges.direction[index];
        self.sum_mag += mag;
        self.sum_cos2 += mag * mag * @cos(double_angle);
        self.sum_sin2 += mag * mag * @sin(double_angle);
    }
};
pub fn calculateBlockInfo(
    img: Image,
    edge_result: ?EdgeData,
    x: usize,
    y: usize,
    out_w: usize,
    out_h: usize,
    args: CoreParams,
) BlockInfo {
    var info = BlockInfo{};

    const block_w = @min(args.block_size, out_w - x);
    const block_h = @min(args.block_size, out_h - y);

    // Fast integer luma accumulation (fallback when integrals are not available in this scope)
    // Y ≈ (77*R + 150*G + 29*B) >> 8
    for (0..block_h) |dy| {
        const iy = y + dy;
        if (iy >= img.height) break;
        var ix: usize = x;
        var dx: usize = 0;
        while (dx < block_w) : (dx += 1) {
            if (ix >= img.width) break;
            const pixel_index = (iy * img.width + ix) * img.channels;
            if (pixel_index + 2 >= img.width * img.height * img.channels) break;
            const r: u32 = img.data[pixel_index];
            const g: u32 = img.data[pixel_index + 1];
            const b: u32 = img.data[pixel_index + 2];
            const y8: u64 = @intCast(((77 * r + 150 * g + 29 * b) >> 8) & 0xFF);
            info.sum_brightness += y8;
            if (args.color) {
                info.sum_color[0] += r;
                info.sum_color[1] += g;
                info.sum_color[2] += b;
            }
            if (edge_result) |edges| info.addEdge(edges, iy * img.width + ix);
            info.pixel_count += 1;
            ix += 1;
        }
    }

    return info;
}

const IntegralPlanes = struct {
    w: usize,
    h: usize,
    // (w+1)*(h+1) summed area for easy border handling
    y: []u64,
    r: ?[]u64,
    g: ?[]u64,
    b: ?[]u64,
};

fn integralIndex(width: usize, x: usize, y: usize) usize {
    // integral array width is (w+1)
    return (y * (width + 1)) + x;
}

fn buildIntegralPlanes(allocator: std.mem.Allocator, img: Image, need_color: bool) !IntegralPlanes {
    const w = img.width;
    const h = img.height;
    const int_size = (w + 1) * (h + 1);
    var Iy = try allocator.alloc(u64, int_size);
    errdefer allocator.free(Iy);
    @memset(Iy, 0);
    var Ir: ?[]u64 = null;
    errdefer if (Ir) |buf| allocator.free(buf);
    var Ig: ?[]u64 = null;
    errdefer if (Ig) |buf| allocator.free(buf);
    var Ib: ?[]u64 = null;
    if (need_color) {
        Ir = try allocator.alloc(u64, int_size);
        Ig = try allocator.alloc(u64, int_size);
        Ib = try allocator.alloc(u64, int_size);
        @memset(Ir.?, 0);
        @memset(Ig.?, 0);
        @memset(Ib.?, 0);
    }

    var y_row: usize = 1;
    while (y_row <= h) : (y_row += 1) {
        var row_sum_y: u64 = 0;
        var row_sum_r: u64 = 0;
        var row_sum_g: u64 = 0;
        var row_sum_b: u64 = 0;
        var x_col: usize = 1;
        while (x_col <= w) : (x_col += 1) {
            const px = x_col - 1;
            const py = y_row - 1;
            const pidx = (py * w + px) * img.channels;
            const r: u32 = img.data[pidx + 0];
            const g: u32 = img.data[pidx + 1];
            const b: u32 = img.data[pidx + 2];
            const y8: u64 = @intCast(((77 * r + 150 * g + 29 * b) >> 8) & 0xFF);
            row_sum_y += y8;
            const above_y = Iy[integralIndex(w, x_col, y_row - 1)];
            Iy[integralIndex(w, x_col, y_row)] = row_sum_y + above_y;
            if (need_color) {
                row_sum_r += r;
                row_sum_g += g;
                row_sum_b += b;
                const idx = integralIndex(w, x_col, y_row);
                Ir.?[idx] = row_sum_r + Ir.?[integralIndex(w, x_col, y_row - 1)];
                Ig.?[idx] = row_sum_g + Ig.?[integralIndex(w, x_col, y_row - 1)];
                Ib.?[idx] = row_sum_b + Ib.?[integralIndex(w, x_col, y_row - 1)];
            }
        }
    }

    return .{ .w = w, .h = h, .y = Iy, .r = Ir, .g = Ig, .b = Ib };
}

fn freeIntegralPlanes(allocator: std.mem.Allocator, ip: *IntegralPlanes) void {
    allocator.free(ip.y);
    if (ip.r) |buf| allocator.free(buf);
    if (ip.g) |buf| allocator.free(buf);
    if (ip.b) |buf| allocator.free(buf);
}

fn rectSum(intw: usize, I: []const u64, x0: usize, y0: usize, x1: usize, y1: usize) u64 {
    // rectangle [x0,x1) x [y0,y1), coordinates in pixel space
    const ax = x0;
    const ay = y0;
    const bx = x1;
    const by = y1;
    const A = I[integralIndex(intw, ax, ay)];
    const B = I[integralIndex(intw, bx, ay)];
    const C = I[integralIndex(intw, ax, by)];
    const D = I[integralIndex(intw, bx, by)];
    return D + A - B - C; // inclusion-exclusion
}

fn calculateBlockInfoFast(
    ip: *const IntegralPlanes,
    edge_result: ?EdgeData,
    x: usize,
    y: usize,
    block_w: usize,
    block_h: usize,
    use_color: bool,
) BlockInfo {
    var info = BlockInfo{};
    const x1 = @min(x + block_w, ip.w);
    const y1 = @min(y + block_h, ip.h);
    if (x1 <= x or y1 <= y) return info;
    const area: u64 = @intCast((x1 - x) * (y1 - y));
    const sumY = rectSum(ip.w, ip.y, x, y, x1, y1);
    info.sum_brightness = sumY;
    info.pixel_count = area;
    if (use_color) {
        info.sum_color[0] = rectSum(ip.w, ip.r.?, x, y, x1, y1);
        info.sum_color[1] = rectSum(ip.w, ip.g.?, x, y, x1, y1);
        info.sum_color[2] = rectSum(ip.w, ip.b.?, x, y, x1, y1);
    }
    if (edge_result) |edges| {
        for (y..y1) |yy| {
            for (x..x1) |xx| info.addEdge(edges, yy * ip.w + xx);
        }
    }
    return info;
}

fn calculateAverageColor(block_info: BlockInfo, args: CoreParams) [3]u8 {
    if (args.color) {
        var color = [3]u8{
            @intCast(block_info.sum_color[0] / block_info.pixel_count),
            @intCast(block_info.sum_color[1] / block_info.pixel_count),
            @intCast(block_info.sum_color[2] / block_info.pixel_count),
        };

        if (args.invert_color) {
            color[0] = 255 - color[0];
            color[1] = 255 - color[1];
            color[2] = 255 - color[2];
        }

        return color;
    } else {
        return .{ 255, 255, 255 };
    }
}

const blank_glyph = [_]u8{0} ** 8;

/// Range of the 8 glyph rows or columns drawn by output pixel `offset` of a cell. Small cells
/// merge neighbouring rows so thin strokes survive, and large cells repeat them.
fn glyphSpan(offset: usize, block_size: usize) struct { usize, usize } {
    const start = offset * 8 / block_size;
    return .{ start, @max(start + 1, (offset + 1) * 8 / block_size) };
}

const AsciiJob = struct {
    out: []u8,
    out_w: usize,
    out_h: usize,
    planes: *const IntegralPlanes,
    edges: ?EdgeData,
    args: CoreParams,
    glyph_masks: []const [8]u8,
    /// Glyph columns covered by each output column, with the high bit leftmost.
    column_bits: []const u8,

    fn renderRows(self: *const AsciiJob, first_row: usize, row_count: usize, diffusion: ?*ErrorDiffusion) void {
        const block_size: usize = self.args.block_size;
        const levels = self.glyph_masks.len;
        const thresholds = bayerThresholds(self.args.dither orelse .None);

        for (first_row..first_row + row_count) |row| {
            const y = row * block_size;
            var col: usize = 0;
            while (col * block_size < self.out_w) : (col += 1) {
                const x = col * block_size;
                const block_w = @min(block_size, self.out_w - x);
                const block_h = @min(block_size, self.out_h - y);
                const block_info = calculateBlockInfoFast(self.planes, self.edges, x, y, block_w, block_h, self.args.color);

                const brightness = blockBrightness(block_info, self.args);
                const index = if (diffusion) |d|
                    d.quantize(col, brightness, levels)
                else if (thresholds) |map|
                    (@as(usize, brightness) * (levels - 1) + map[row % 16][col % 16]) / 255
                else
                    brightnessToAsciiIndex(brightness, levels);

                const mask = if (blockEdgeChar(block_info, self.args)) |edge_char|
                    &bitmap.font8x8_basic[edge_char[0]]
                else if (brightness == 0 and index == 0)
                    &blank_glyph
                else
                    &self.glyph_masks[index];

                self.drawGlyph(x, y, block_w, block_h, mask, calculateAverageColor(block_info, self.args));
            }
            if (diffusion) |d| d.nextRow();
        }
    }

    fn drawGlyph(self: *const AsciiJob, x: usize, y: usize, block_w: usize, block_h: usize, mask: *const [8]u8, color: [3]u8) void {
        const fg = if (self.args.color) color else self.args.fg_color orelse default_fg;
        const bg = if (self.args.color) [3]u8{ 0, 0, 0 } else self.args.bg_color orelse default_bg;

        for (0..block_h) |dy| {
            const start, const end = glyphSpan(dy, self.args.block_size);
            var row_bits: u8 = 0;
            for (mask[start..end]) |bits| row_bits |= bits;

            const pixels = self.out[((y + dy) * self.out_w + x) * 3 ..][0 .. block_w * 3];
            for (self.column_bits[0..block_w], 0..) |bits, dx| {
                pixels[dx * 3 ..][0..3].* = if (row_bits & bits != 0) fg else bg;
            }
        }
    }
};

pub fn generateAsciiArt(
    allocator: std.mem.Allocator,
    img: Image,
    edge_result: ?EdgeData,
    args: CoreParams,
) ![]u8 {
    try validateRender(img, args);
    if (args.block_size == 0) return error.InvalidBlockSize;
    if (args.ascii_info.len == 0) return error.EmptyCharset;

    const block_size: usize = args.block_size;
    const out_w = @max((img.width / block_size) * block_size, 1);
    const out_h = @max((img.height / block_size) * block_size, 1);
    const block_rows = @max(out_h / block_size, 1);

    const ascii_img = try allocator.alloc(u8, out_w * out_h * 3);
    errdefer allocator.free(ascii_img);

    const glyph_masks = try allocator.alloc([8]u8, args.ascii_info.len);
    defer allocator.free(glyph_masks);
    for (glyph_masks, args.ascii_info) |*mask, info| {
        mask.* = try bitmap.getCharSet(args.ascii_chars[info.start .. info.start + info.len]);
    }

    var column_bits: [255]u8 = undefined;
    for (column_bits[0..block_size], 0..) |*bits, dx| {
        const start, const end = glyphSpan(dx, block_size);
        bits.* = 0;
        for (start..end) |column| bits.* |= @as(u8, 0x80) >> @intCast(column);
    }

    var ip = try buildIntegralPlanes(allocator, img, args.color);
    defer freeIntegralPlanes(allocator, &ip);

    const job = AsciiJob{
        .out = ascii_img,
        .out_w = out_w,
        .out_h = out_h,
        .planes = &ip,
        .edges = edge_result,
        .args = args,
        .glyph_masks = glyph_masks,
        .column_bits = &column_bits,
    };

    // Each row of error diffusion depends on the previous one, so it cannot be split up.
    if ((args.dither orelse .None) == .FloydSteinberg) {
        var diffusion = try ErrorDiffusion.init(allocator, @max(out_w / block_size, 1));
        defer diffusion.deinit(allocator);
        job.renderRows(0, block_rows, &diffusion);
    } else if (block_rows == 1) {
        job.renderRows(0, 1, null);
    } else {
        var pool: std.Thread.Pool = undefined;
        try pool.init(.{ .allocator = allocator, .track_ids = false });
        defer pool.deinit();

        var wg: std.Thread.WaitGroup = .{};

        const n_jobs = @max(1, std.Thread.getCpuCount() catch 1);
        const stripes = @min(n_jobs, block_rows);
        const rows_per_stripe = (block_rows + stripes - 1) / stripes;

        var first_row: usize = 0;
        while (first_row < block_rows) : (first_row += rows_per_stripe) {
            const row_count = @min(rows_per_stripe, block_rows - first_row);
            pool.spawnWg(&wg, AsciiJob.renderRows, .{ &job, first_row, row_count, null });
        }
        pool.waitAndWork(&wg);
    }

    return ascii_img;
}

//-----------------Dithering Functions-----------------------

/// Floyd Steinberg error diffusion for one plane of values
/// _ X 7
/// 3 5 1
///
/// (/16)
const ErrorDiffusion = struct {
    // Errors are kept in sixteenths so that splitting them loses nothing.
    curr: []i32,
    next: []i32,

    fn init(allocator: std.mem.Allocator, width: usize) !ErrorDiffusion {
        const curr = try allocator.alloc(i32, width);
        errdefer allocator.free(curr);
        const next = try allocator.alloc(i32, width);
        @memset(curr, 0);
        @memset(next, 0);
        return .{ .curr = curr, .next = next };
    }

    fn deinit(self: *ErrorDiffusion, allocator: std.mem.Allocator) void {
        allocator.free(self.curr);
        allocator.free(self.next);
    }

    fn nextRow(self: *ErrorDiffusion) void {
        std.mem.swap([]i32, &self.curr, &self.next);
        @memset(self.next, 0);
    }

    /// Returns the nearest of `levels` evenly spaced steps from 0 to 255, and passes the
    /// remainder on to the neighbours of `x`.
    fn quantize(self: *ErrorDiffusion, x: usize, value: u8, levels: usize) usize {
        if (levels < 2) return 0;
        const max_step: i32 = @intCast(levels - 1);
        const wanted = @as(i32, value) + ((self.curr[x] + 8) >> 4);
        const step = std.math.clamp(@divFloor(2 * wanted * max_step + 255, 510), 0, max_step);
        const quant_error = wanted - @divFloor(2 * step * 255 + max_step, 2 * max_step);

        if (x + 1 < self.curr.len) {
            self.curr[x + 1] += quant_error * 7;
            self.next[x + 1] += quant_error;
        }
        if (x > 0) {
            self.next[x - 1] += quant_error * 3;
        }
        self.next[x] += quant_error * 5;

        return @intCast(step);
    }
};

const bayer4: [16]u8 = .{
    0,  8,  2,  10,
    12, 4,  14, 6,
    3,  11, 1,  9,
    15, 7,  13, 5,
};

const bayer8: [64]u8 = .{
    0,  48, 12, 60, 3,  51, 15, 63,
    32, 16, 44, 28, 35, 19, 47, 31,
    8,  56, 4,  52, 11, 59, 7,  55,
    40, 24, 36, 20, 43, 27, 39, 23,
    2,  50, 14, 62, 1,  49, 13, 61,
    34, 18, 46, 30, 33, 17, 45, 29,
    10, 58, 6,  54, 9,  57, 5,  53,
    42, 26, 38, 22, 41, 25, 37, 21,
};

const bayer16: [256]u8 = blk: {
    @setEvalBranchQuota(2000);
    const quadrant_offsets = [2][2]u8{ .{ 0, 3 }, .{ 2, 1 } };
    var ranks: [256]u8 = undefined;
    for (0..16) |y| {
        for (0..16) |x| {
            ranks[y * 16 + x] = 4 * bayer8[(y % 8) * 8 + x % 8] + quadrant_offsets[y / 8][x / 8];
        }
    }
    break :blk ranks;
};

/// Thresholds from 0 to 254, tiled to 16x16 so that every matrix size is indexed the same way.
const ThresholdMap = [16][16]u8;

fn thresholdMap(comptime n: usize, comptime ranks: [n * n]u8) ThresholdMap {
    @setEvalBranchQuota(2000);
    var map: ThresholdMap = undefined;
    for (&map, 0..) |*row, y| {
        for (row, 0..) |*threshold, x| {
            const rank: usize = ranks[(y % n) * n + x % n];
            threshold.* = @intCast((2 * rank + 1) * 255 / (2 * n * n));
        }
    }
    return map;
}

const bayer4_thresholds = thresholdMap(4, bayer4);
const bayer8_thresholds = thresholdMap(8, bayer8);
const bayer16_thresholds = thresholdMap(16, bayer16);

fn bayerThresholds(kind: DitherType) ?*const ThresholdMap {
    return switch (kind) {
        .Bayer4 => &bayer4_thresholds,
        .Bayer8 => &bayer8_thresholds,
        .Bayer16 => &bayer16_thresholds,
        .FloydSteinberg, .None => null,
    };
}

/// Replaces each value in `row` with its dithered step from 0 to `levels - 1`.
fn quantizeOrdered(row: []u16, thresholds: *const [16]u8, levels: u16) void {
    const Lanes = @Vector(16, u16);
    const max_step: Lanes = @splat(levels - 1);
    const full: Lanes = @splat(255);
    const threshold_lanes: Lanes = @as(@Vector(16, u8), thresholds.*);

    var x: usize = 0;
    while (x + 16 <= row.len) : (x += 16) {
        const values: Lanes = row[x..][0..16].*;
        row[x..][0..16].* = (values * max_step + threshold_lanes) / full;
    }

    // Tail scalar for leftover pixels
    while (x < row.len) : (x += 1) {
        row[x] = (row[x] * (levels - 1) + thresholds[x % 16]) / 255;
    }
}

pub fn generatePixelDither(
    allocator: std.mem.Allocator,
    img: Image,
    args: CoreParams,
) ![]u8 {
    try validateRender(img, args);

    const w = img.width;
    const levels: u16 = @max(args.dither_levels, 2);
    const dither = args.dither orelse .None;
    // Any boost from 255 up already saturates every non-zero value.
    const boost_q8_8: u32 = @intFromFloat(@min(args.brightness_boost, 255) * 256.0);

    // Color quantizes each channel on its own; monochrome quantizes the luminance.
    const plane_count: usize = if (args.color) 3 else 1;
    const low = if (args.color) [3]u8{ 0, 0, 0 } else args.bg_color orelse [3]u8{ 0, 0, 0 };
    const high = if (args.color) [3]u8{ 255, 255, 255 } else args.fg_color orelse [3]u8{ 255, 255, 255 };
    var palette: [255][3]u8 = undefined;
    for (palette[0..levels], 0..) |*entry, step| {
        for (entry, low, high) |*channel, from, to| {
            const max_step: usize = levels - 1;
            channel.* = @intCast((from * (max_step - step) + to * step + max_step / 2) / max_step);
        }
    }

    const out = try allocator.alloc(u8, w * img.height * 3);
    errdefer allocator.free(out);
    const planes = try allocator.alloc(u16, w * plane_count);
    defer allocator.free(planes);

    var diffusion: [3]ErrorDiffusion = undefined;
    var diffusion_count: usize = 0;
    defer for (diffusion[0..diffusion_count]) |*d| d.deinit(allocator);
    if (dither == .FloydSteinberg) {
        while (diffusion_count < plane_count) : (diffusion_count += 1) {
            diffusion[diffusion_count] = try ErrorDiffusion.init(allocator, w);
        }
    }

    for (0..img.height) |y| {
        for (0..w) |x| {
            var rgb: [3]u16 = undefined;
            for (&rgb, img.data[(y * w + x) * img.channels ..][0..3]) |*channel, raw| {
                const value: u32 = if (args.invert_color) 255 - raw else raw;
                channel.* = @intCast(@min((value * boost_q8_8) >> 8, 255));
            }
            if (args.color) {
                for (rgb, 0..) |value, plane| planes[plane * w + x] = value;
            } else {
                planes[x] = (77 * rgb[0] + 150 * rgb[1] + 29 * rgb[2]) >> 8;
            }
        }

        for (0..plane_count) |plane| {
            const row = planes[plane * w ..][0..w];
            if (dither == .FloydSteinberg) {
                for (row, 0..) |*value, x| {
                    value.* = @intCast(diffusion[plane].quantize(x, @intCast(value.*), levels));
                }
                diffusion[plane].nextRow();
            } else if (bayerThresholds(dither)) |map| {
                quantizeOrdered(row, &map[y % 16], levels);
            } else {
                for (row) |*value| value.* = @min((value.* * levels) >> 8, levels - 1);
            }
        }

        const out_row = out[y * w * 3 ..][0 .. w * 3];
        if (args.color) {
            for (0..w) |x| {
                for (0..3) |c| out_row[x * 3 + c] = palette[planes[c * w + x]][c];
            }
        } else {
            for (planes, 0..) |step, x| out_row[x * 3 ..][0..3].* = palette[step];
        }
    }

    return out;
}

test {
    _ = bitmap;
}

const testing = std.testing;
const test_ramp = " .:coPO?@#";

fn testParams(ascii_chars: []const u8, ascii_info: []AsciiCharInfo) CoreParams {
    return .{
        .input = "",
        .output = null,
        .color = false,
        .invert_color = false,
        .scale = 1,
        .brightness_boost = 1,
        .auto_adjust = false,
        .ascii_chars = ascii_chars,
        .ascii_info = ascii_info,
        .block_size = 8,
        .stretched = false,
        .output_type = .Image,
        .detect_edges = false,
        .threshold_disabled = false,
        .sigma1 = 0.5,
        .sigma2 = 1.0,
        .frame_rate = null,
        .ffmpeg_options = std.StringHashMap([]const u8).init(testing.allocator),
        .keep_audio = false,
        .codec = null,
        .dither = .None,
        .bg_color = .{ 0, 0, 0 },
        .fg_color = .{ 255, 255, 255 },
    };
}

fn testImage(width: usize, height: usize, context: anytype, comptime gray: fn (@TypeOf(context), usize, usize) u8) !Image {
    const data = try testing.allocator.alloc(u8, width * height * 3);
    for (0..height) |y| {
        for (0..width) |x| @memset(data[(y * width + x) * 3 ..][0..3], gray(context, x, y));
    }
    return .{ .data = data, .width = width, .height = height, .channels = 3 };
}

fn solidImage(width: usize, height: usize, value: u8) !Image {
    return testImage(width, height, value, struct {
        fn gray(v: u8, _: usize, _: usize) u8 {
            return v;
        }
    }.gray);
}

fn gradientImage(width: usize, height: usize) !Image {
    return testImage(width, height, width, struct {
        fn gray(w: usize, x: usize, _: usize) u8 {
            return @intCast(x * 255 / (w - 1));
        }
    }.gray);
}

fn mean(values: []const u8) f64 {
    var sum: u64 = 0;
    for (values) |value| sum += value;
    return @as(f64, @floatFromInt(sum)) / @as(f64, @floatFromInt(values.len));
}

/// Glyph rows of the 8x8 cell at `col`, `row` in a render on a black background.
fn cellGlyph(out: []const u8, width: usize, col: usize, row: usize) [8]u8 {
    var glyph: [8]u8 = undefined;
    for (&glyph, 0..) |*bits, dy| {
        bits.* = 0;
        for (0..8) |dx| {
            const lit = out[((row * 8 + dy) * width + col * 8 + dx) * 3] != 0;
            bits.* = (bits.* << 1) | @intFromBool(lit);
        }
    }
    return glyph;
}

fn expectCell(char: []const u8, out: []const u8, width: usize, col: usize, row: usize) !void {
    try testing.expectEqual(try bitmap.getCharSet(char), cellGlyph(out, width, col, row));
}

fn expectSolidCells(char: []const u8, out: []const u8, width: usize, height: usize) !void {
    for (0..height / 8) |row| {
        for (0..width / 8) |col| try expectCell(char, out, width, col, row);
    }
}

fn renderSolid(value: u8, args: CoreParams) ![]u8 {
    const img = try solidImage(64, 64, value);
    defer testing.allocator.free(img.data);
    return generateAsciiArt(testing.allocator, img, null, args);
}

fn freeEdges(allocator: std.mem.Allocator, edges: EdgeData) void {
    allocator.free(edges.grayscale);
    allocator.free(edges.magnitude);
    allocator.free(edges.direction);
}

test "getEdgeChar - draws perpendicular to the gradient" {
    const pi = std.math.pi;
    for ([_]struct { f32, []const u8 }{
        .{ 0, "|" },               .{ pi, "|" },         .{ -pi, "|" },
        .{ pi / 2.0, "-" },        .{ -pi / 2.0, "-" },  .{ pi / 4.0, "/" },
        .{ -3.0 * pi / 4.0, "/" }, .{ -pi / 4.0, "\\" }, .{ 3.0 * pi / 4.0, "\\" },
    }) |case| {
        try testing.expectEqualStrings(case[1], getEdgeChar(100, case[0], false).?);
    }
    try testing.expectEqual(null, getEdgeChar(49, 0, false));
    try testing.expectEqualStrings("|", getEdgeChar(1, 0, true).?);
    try testing.expectEqual(null, getEdgeChar(0, 0, true));
}

const EdgeShape = enum { vertical, horizontal, slash, backslash };
const EdgePattern = struct {
    shape: EdgeShape,
    line: bool,

    fn gray(self: EdgePattern, x: usize, y: usize) u8 {
        const size = 96;
        const distance: usize, const middle: usize = switch (self.shape) {
            .vertical => .{ x, 44 },
            .horizontal => .{ y, 44 },
            .slash => .{ x + y, size },
            .backslash => .{ x + size - y, size },
        };
        const lit = if (self.line) distance >= middle and distance < middle + 3 else distance >= middle;
        return if (lit) 255 else 0;
    }
};

test "edges - steps and lines use the matching character in raster and text" {
    for (std.enums.values(EdgeShape)) |shape| {
        for ([_]bool{ false, true }) |line| {
            const img = try testImage(96, 96, EdgePattern{ .shape = shape, .line = line }, EdgePattern.gray);
            defer testing.allocator.free(img.data);

            const info = try initAsciiChars(testing.allocator, " .");
            defer testing.allocator.free(info);
            var args = testParams(" .", info);
            args.detect_edges = true;
            args.sigma1 = 1;
            args.sigma2 = 3;

            const edges = (try detectEdges(testing.allocator, img, true, args.sigma1, args.sigma2)).?;
            defer freeEdges(testing.allocator, edges);
            const out = try generateAsciiArt(testing.allocator, img, edges, args);
            defer testing.allocator.free(out);

            const expected: []const u8 = switch (shape) {
                .vertical => "|",
                .horizontal => "-",
                .slash => "/",
                .backslash => "\\",
            };
            var count: usize = 0;
            for (0..12) |row| {
                for (0..12) |col| {
                    const block = calculateBlockInfo(img, edges, col * 8, row * 8, 96, 96, args);
                    const char = selectAsciiChar(block, args);
                    try expectCell(char, out, 96, col, row);
                    if (std.mem.indexOfAny(u8, char, "-|/\\") == null) continue;
                    try testing.expectEqualStrings(expected, char);
                    count += 1;
                }
            }
            try testing.expect(count >= 10);
        }
    }
}

test "edges - drawn only when enabled, including while diffusing errors" {
    const img = try testImage(96, 96, EdgePattern{ .shape = .slash, .line = false }, EdgePattern.gray);
    defer testing.allocator.free(img.data);
    const info = try initAsciiChars(testing.allocator, " .");
    defer testing.allocator.free(info);
    var args = testParams(" .", info);
    const edges = (try detectEdges(testing.allocator, img, true, 1, 3)).?;
    defer freeEdges(testing.allocator, edges);

    const plain = try generateAsciiArt(testing.allocator, img, edges, args);
    defer testing.allocator.free(plain);
    args.detect_edges = true;
    args.dither = .FloydSteinberg;
    const dithered = try generateAsciiArt(testing.allocator, img, edges, args);
    defer testing.allocator.free(dithered);

    var count: usize = 0;
    for (0..12) |row| {
        for (0..12) |col| {
            const char = selectAsciiChar(calculateBlockInfo(img, edges, col * 8, row * 8, 96, 96, args), args);
            if (!std.mem.eql(u8, char, "/")) continue;
            try expectCell("/", dithered, 96, col, row);
            try testing.expect(!std.meta.eql(try bitmap.getCharSet("/"), cellGlyph(plain, 96, col, row)));
            count += 1;
        }
    }
    try testing.expect(count >= 10);
}

test "edges - flat images have none, even with the threshold disabled" {
    for ([_]u8{ 0, 128, 255 }) |value| {
        const img = try solidImage(64, 64, value);
        defer testing.allocator.free(img.data);
        const edges = (try detectEdges(testing.allocator, img, true, 0.5, 3)).?;
        defer freeEdges(testing.allocator, edges);
        for (edges.magnitude) |mag| try testing.expectEqual(0, mag);

        const info = try initAsciiChars(testing.allocator, test_ramp);
        defer testing.allocator.free(info);
        var args = testParams(test_ramp, info);
        args.detect_edges = true;
        args.threshold_disabled = true;
        const char = selectAsciiChar(calculateBlockInfo(img, edges, 0, 0, 64, 64, args), args);
        try testing.expectEqual(null, std.mem.indexOfAny(u8, char, "-|/\\"));
    }
}

test "gaussianKernel - validates sigma" {
    for ([_]f32{ 0, -1, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), 1e10, 1e30 }) |sigma| {
        try testing.expectError(error.InvalidSigma, gaussianKernel(testing.allocator, sigma));
    }
    for ([_]f32{ std.math.floatTrueMin(f32), 1e-30, 1e-3, 0.5, 1, 20, max_sigma }) |sigma| {
        const kernel = try gaussianKernel(testing.allocator, sigma);
        defer testing.allocator.free(kernel);
        var sum: f32 = 0;
        for (kernel) |weight| sum += weight;
        try testing.expectApproxEqAbs(1, sum, 1e-3);
        try testing.expectEqual(1, kernel.len % 2);
    }
}

test "applyGaussianBlur - keeps flat images flat up to the border" {
    const data = try testing.allocator.alloc(u8, 9 * 7);
    defer testing.allocator.free(data);
    for ([_]u8{ 1, 128, 255 }) |value| {
        @memset(data, value);
        for ([_]f32{ 0.5, 1, 3, 40 }) |sigma| {
            const res = try applyGaussianBlur(testing.allocator, .{ .data = data, .width = 9, .height = 7, .channels = 1 }, sigma);
            defer testing.allocator.free(res);
            try testing.expectEqualSlices(u8, data, res);
        }
    }
}

test "initAsciiChars - rejects empty and invalid charsets" {
    const allocator = testing.allocator;
    try testing.expectError(error.EmptyCharset, initAsciiChars(allocator, ""));
    try testing.expectError(error.InvalidUtf8, initAsciiChars(allocator, "ab\xe2\x96"));
    try testing.expectError(error.InvalidUtf8, initAsciiChars(allocator, "\xff"));

    const info = try initAsciiChars(allocator, ".█#");
    defer allocator.free(info);
    try testing.expectEqualSlices(AsciiCharInfo, &.{
        .{ .start = 0, .len = 1 },
        .{ .start = 1, .len = 3 },
        .{ .start = 4, .len = 1 },
    }, info);
}

test "render - rejects inputs it cannot draw" {
    const allocator = testing.allocator;
    const info = try initAsciiChars(allocator, test_ramp);
    defer allocator.free(info);
    const args = testParams(test_ramp, info);
    var pixels = [_]u8{128} ** (16 * 16 * 3);
    const img = Image{ .data = &pixels, .width = 16, .height = 16, .channels = 3 };

    var bad = args;
    bad.block_size = 0;
    try testing.expectError(error.InvalidBlockSize, generateAsciiArt(allocator, img, null, bad));

    bad = args;
    bad.ascii_info = &.{};
    try testing.expectError(error.EmptyCharset, generateAsciiArt(allocator, img, null, bad));

    for ([_]f32{ -1, std.math.nan(f32), std.math.inf(f32) }) |boost| {
        bad = args;
        bad.brightness_boost = boost;
        try testing.expectError(error.InvalidBrightnessBoost, generateAsciiArt(allocator, img, null, bad));
        try testing.expectError(error.InvalidBrightnessBoost, generatePixelDither(allocator, img, bad));
        _ = selectAsciiChar(calculateBlockInfo(img, null, 0, 0, 16, 16, bad), bad);
    }

    for ([_]usize{ 1, 2 }) |channels| {
        const narrow = Image{ .data = pixels[0 .. 16 * 16 * channels], .width = 16, .height = 16, .channels = channels };
        try testing.expectError(error.UnsupportedChannels, rgbToGrayScale(allocator, narrow));
        try testing.expectError(error.UnsupportedChannels, autoBrightnessContrast(allocator, narrow, 1));
        try testing.expectError(error.UnsupportedChannels, detectEdges(allocator, narrow, true, 0.5, 1));
        try testing.expectError(error.UnsupportedChannels, generateAsciiArt(allocator, narrow, null, args));
        try testing.expectError(error.UnsupportedChannels, generatePixelDither(allocator, narrow, args));
    }

    const empty = Image{ .data = &.{}, .width = 0, .height = 0, .channels = 3 };
    try testing.expectError(error.InvalidDimensions, generateAsciiArt(allocator, empty, null, args));
    try testing.expectError(error.InvalidDimensions, generatePixelDither(allocator, empty, args));
    const adjusted = try autoBrightnessContrast(allocator, empty, 1);
    defer allocator.free(adjusted);
    try testing.expectEqual(0, adjusted.len);
}

test "render - a null dither is the same as none" {
    const allocator = testing.allocator;
    const info = try initAsciiChars(allocator, test_ramp);
    defer allocator.free(info);
    const img = try gradientImage(64, 32);
    defer allocator.free(img.data);

    inline for (.{ RenderType.Ascii, RenderType.Pixels }) |mode| {
        var results: [2][]u8 = undefined;
        for (&results, [_]?DitherType{ null, .None }) |*result, dither| {
            var args = testParams(test_ramp, info);
            args.dither = dither;
            result.* = if (mode == .Ascii)
                try generateAsciiArt(allocator, img, null, args)
            else
                try generatePixelDither(allocator, img, args);
        }
        defer for (results) |result| allocator.free(result);
        try testing.expectEqualSlices(u8, results[0], results[1]);
    }
}

test "autoBrightnessContrast - solid images are unchanged" {
    for ([_]usize{ 8, 64 }) |size| {
        for ([_]u8{ 0, 128, 255 }) |value| {
            const img = try solidImage(size, size, value);
            defer testing.allocator.free(img.data);
            const res = try autoBrightnessContrast(testing.allocator, img, 1);
            defer testing.allocator.free(res);
            try testing.expectEqualSlices(u8, img.data, res);
        }
    }
}

test "autoBrightnessContrast - stretches the darkest and lightest levels" {
    for ([_][2]u8{ .{ 50, 51 }, .{ 40, 200 }, .{ 0, 255 } }) |levels| {
        const img = try testImage(64, 64, levels, struct {
            fn gray(pair: [2]u8, x: usize, _: usize) u8 {
                return pair[x % 2];
            }
        }.gray);
        defer testing.allocator.free(img.data);
        const res = try autoBrightnessContrast(testing.allocator, img, 1);
        defer testing.allocator.free(res);
        for (0..64) |x| try testing.expectEqual(@as(u8, if (x % 2 == 0) 0 else 255), res[x * 3]);
    }
}

test "generateAsciiArt - glyphs scale with the block size" {
    const allocator = testing.allocator;
    for ([_][]const u8{ "#", ".", "-", "|", "▌" }) |char| {
        const info = try initAsciiChars(allocator, char);
        defer allocator.free(info);
        const glyph = try bitmap.getCharSet(char);

        for ([_]u8{ 1, 3, 4, 5, 7, 8, 9, 16, 255 }) |block_size| {
            const size = @as(usize, block_size) * 2;
            const img = try solidImage(size, size, 255);
            defer allocator.free(img.data);
            var args = testParams(char, info);
            args.block_size = block_size;
            const out = try generateAsciiArt(allocator, img, null, args);
            defer allocator.free(out);
            try testing.expectEqual(size * size * 3, out.len);

            if (block_size >= 8) {
                for (0..size) |y| {
                    for (0..size) |x| {
                        const row = glyph[(y % block_size) * 8 / block_size];
                        const bit = @as(u8, 0x80) >> @intCast((x % block_size) * 8 / block_size);
                        try testing.expectEqual(row & bit != 0, out[(y * size + x) * 3] != 0);
                    }
                }
            } else {
                try testing.expect(mean(out) > 0);
            }
        }
    }
}

test "generateAsciiArt - Floyd-Steinberg covers wide images" {
    const allocator = testing.allocator;
    const info = try initAsciiChars(allocator, " █");
    defer allocator.free(info);
    var args = testParams(" █", info);
    args.dither = .FloydSteinberg;

    for ([_]usize{ 248, 256, 640, 2048 }) |width| {
        const img = try gradientImage(width, 128);
        defer allocator.free(img.data);
        const out = try generateAsciiArt(allocator, img, null, args);
        defer allocator.free(out);

        // Each quarter of the gradient keeps its average brightness.
        for (0..4) |quarter| {
            var sum_in: f64 = 0;
            var sum_out: f64 = 0;
            for (0..128) |y| {
                const start = (y * width + quarter * width / 4) * 3;
                sum_in += mean(img.data[start..][0 .. width / 4 * 3]);
                sum_out += mean(out[start..][0 .. width / 4 * 3]);
            }
            try testing.expectApproxEqAbs(sum_in / 128, sum_out / 128, 12);
        }
    }
}

test "generateAsciiArt - dithering keeps exact levels and boosts once" {
    const allocator = testing.allocator;
    const chars = " .:oO#";
    const info = try initAsciiChars(allocator, chars);
    defer allocator.free(info);

    for ([_]DitherType{ .FloydSteinberg, .Bayer4, .Bayer8, .Bayer16 }) |dither| {
        var args = testParams(chars, info);
        args.dither = dither;
        // Six glyphs sit exactly 51 levels apart, so these have no error to dither.
        for (0..chars.len) |i| {
            const out = try renderSolid(@intCast(i * 51), args);
            defer allocator.free(out);
            try expectSolidCells(chars[i..][0..1], out, 64, 64);
        }

        args.brightness_boost = 2;
        const boosted = try renderSolid(60, args);
        defer allocator.free(boosted);
        args.brightness_boost = 1;
        const reference = try renderSolid(120, args);
        defer allocator.free(reference);
        try testing.expectEqualSlices(u8, reference, boosted);
    }
}

test "generateAsciiArt - Bayer matrices differ and keep the mean brightness" {
    const allocator = testing.allocator;
    const info = try initAsciiChars(allocator, " █");
    defer allocator.free(info);
    // Not every level needs the extra ranks of a 16x16 matrix, but this one does.
    const img = try solidImage(256, 256, 102);
    defer allocator.free(img.data);

    var outputs: [3][]u8 = undefined;
    var done: usize = 0;
    defer for (outputs[0..done]) |out| allocator.free(out);
    for ([_]DitherType{ .Bayer4, .Bayer8, .Bayer16 }) |dither| {
        var args = testParams(" █", info);
        args.dither = dither;
        outputs[done] = try generateAsciiArt(allocator, img, null, args);
        done += 1;
        try testing.expectApproxEqAbs(102, mean(outputs[done - 1]), 10);
    }
    try testing.expect(!std.mem.eql(u8, outputs[0], outputs[1]));
    try testing.expect(!std.mem.eql(u8, outputs[1], outputs[2]));
}

test "generateAsciiArt - invert flips the glyph only without color" {
    const allocator = testing.allocator;
    const info = try initAsciiChars(allocator, test_ramp);
    defer allocator.free(info);
    var args = testParams(test_ramp, info);
    args.invert_color = true;

    const img = try solidImage(64, 64, 30);
    defer allocator.free(img.data);
    const mono = try generateAsciiArt(allocator, img, null, args);
    defer allocator.free(mono);
    try expectSolidCells("@", mono, 64, 64);
    try testing.expectEqualStrings("@", selectAsciiChar(calculateBlockInfo(img, null, 0, 0, 64, 64, args), args));

    args.color = true;
    const color = try generateAsciiArt(allocator, img, null, args);
    defer allocator.free(color);
    try expectSolidCells(".", color, 64, 64);
    try testing.expectEqual(225, std.mem.max(u8, color));
}

test "generateAsciiArt - zero brightness is blank in raster and text" {
    const allocator = testing.allocator;
    for ([_][]const u8{ ".", ".#", test_ramp }) |chars| {
        const info = try initAsciiChars(allocator, chars);
        defer allocator.free(info);
        for ([_]DitherType{ .None, .FloydSteinberg, .Bayer8 }) |dither| {
            var args = testParams(chars, info);
            args.dither = dither;
            const out = try renderSolid(0, args);
            defer allocator.free(out);
            try expectSolidCells(" ", out, 64, 64);
            const last = try renderSolid(255, args);
            defer allocator.free(last);
            try expectSolidCells(chars[chars.len - 1 ..], last, 64, 64);
        }
        const args = testParams(chars, info);
        const black = try solidImage(8, 8, 0);
        defer allocator.free(black.data);
        try testing.expectEqualStrings(" ", selectAsciiChar(calculateBlockInfo(black, null, 0, 0, 8, 8, args), args));
    }
}

test "bayer16 - has 256 distinct ranks and a period of 16" {
    var seen = [_]bool{false} ** 256;
    for (bayer16) |rank| {
        try testing.expect(!seen[rank]);
        seen[rank] = true;
    }

    var args = testParams("", &.{});
    args.dither = .Bayer16;
    const img = try solidImage(48, 48, 102);
    defer testing.allocator.free(img.data);
    const out = try generatePixelDither(testing.allocator, img, args);
    defer testing.allocator.free(out);
    var shifted_by_8 = false;
    for (0..32) |y| {
        for (0..32) |x| {
            const here = out[(y * 48 + x) * 3];
            try testing.expectEqual(here, out[(y * 48 + x + 16) * 3]);
            try testing.expectEqual(here, out[((y + 16) * 48 + x) * 3]);
            if (here != out[(y * 48 + x + 8) * 3]) shifted_by_8 = true;
        }
    }
    try testing.expect(shifted_by_8);
}

test "generatePixelDither - keeps the mean brightness" {
    for ([_]DitherType{ .FloydSteinberg, .Bayer4, .Bayer8, .Bayer16 }) |dither| {
        for ([_]bool{ false, true }) |color| {
            for ([_]u8{ 2, 3, 4, 16, 255 }) |levels| {
                for ([_]u8{ 0, 1, 32, 64, 96, 128, 192, 254, 255 }) |value| {
                    const img = try solidImage(64, 64, value);
                    defer testing.allocator.free(img.data);
                    var args = testParams("", &.{});
                    args.dither = dither;
                    args.dither_levels = levels;
                    args.color = color;
                    const out = try generatePixelDither(testing.allocator, img, args);
                    defer testing.allocator.free(out);
                    // A 4x4 matrix can only hold 16 steps between two levels.
                    const tolerance: f64 = if (dither == .Bayer4) 9 else 3;
                    try testing.expectApproxEqAbs(@as(f64, @floatFromInt(value)), mean(out), tolerance);
                }
            }
        }
    }
}

test "quantizeOrdered - vector and scalar paths agree" {
    var levels: u16 = 2;
    while (levels <= 255) : (levels += 1) {
        for ([_]DitherType{ .Bayer4, .Bayer8, .Bayer16 }) |kind| {
            for (bayerThresholds(kind).?) |*thresholds| {
                var vector: [256]u16 = undefined;
                for (&vector, 0..) |*value, i| value.* = @intCast(i);
                quantizeOrdered(&vector, thresholds, levels);
                for (vector, 0..) |step, i| {
                    // A single-element row always takes the scalar path.
                    var scalar = [_]u16{@intCast(i)};
                    var threshold = [_]u8{thresholds[i % 16]} ** 16;
                    quantizeOrdered(&scalar, &threshold, levels);
                    try testing.expectEqual(scalar[0], step);
                    try testing.expect(step < levels);
                }
            }
        }
    }
}

test "generatePixelDither - monochrome blends from bg to fg" {
    const allocator = testing.allocator;
    const img = try gradientImage(64, 4);
    defer allocator.free(img.data);
    const red = [3]u8{ 255, 0, 0 };
    const blue = [3]u8{ 0, 0, 255 };

    for ([_]?DitherType{ .None, .Bayer8, .FloydSteinberg }) |dither| {
        var args = testParams("", &.{});
        args.dither = dither;
        args.dither_levels = 3;
        args.fg_color = red;
        args.bg_color = blue;
        const out = try generatePixelDither(allocator, img, args);
        defer allocator.free(out);
        try testing.expectEqual(blue, out[0..3].*);
        try testing.expectEqual(red, out[63 * 3 ..][0..3].*);
        var saw_middle = false;
        for (0..64) |x| {
            const px = out[x * 3 ..][0..3].*;
            if (std.meta.eql(px, .{ 128, 0, 128 })) {
                saw_middle = true;
            } else {
                try testing.expect(std.meta.eql(px, red) or std.meta.eql(px, blue));
            }
        }
        try testing.expect(saw_middle);
    }

    var args = testParams("", &.{});
    args.fg_color = null;
    args.bg_color = null;
    const out = try generatePixelDither(allocator, img, args);
    defer allocator.free(out);
    try testing.expectEqual([3]u8{ 0, 0, 0 }, out[0..3].*);
    try testing.expectEqual([3]u8{ 255, 255, 255 }, out[63 * 3 ..][0..3].*);
}

test "brightness boost - large values saturate" {
    const allocator = testing.allocator;
    const info = try initAsciiChars(allocator, test_ramp);
    defer allocator.free(info);
    for ([_]f32{ 255, 256, 1e10, std.math.floatMax(f32) }) |boost| {
        var args = testParams(test_ramp, info);
        args.brightness_boost = boost;
        const ascii = try renderSolid(1, args);
        defer allocator.free(ascii);
        try expectSolidCells("#", ascii, 64, 64);

        for ([_]u8{ 0, 1 }) |value| {
            const img = try solidImage(20, 2, value);
            defer allocator.free(img.data);
            const out = try generatePixelDither(allocator, img, args);
            defer allocator.free(out);
            for (out) |channel| try testing.expectEqual(value * 255, channel);
        }
    }
}

fn renderEverything(allocator: std.mem.Allocator, img: Image, args: CoreParams) !void {
    const info = try initAsciiChars(allocator, test_ramp);
    defer allocator.free(info);
    var params = args;
    params.ascii_info = info;

    const adjusted = try autoBrightnessContrast(allocator, img, 1);
    defer allocator.free(adjusted);
    const edges = (try detectEdges(allocator, img, true, 0.5, 1)).?;
    defer freeEdges(allocator, edges);
    const ascii = try generateAsciiArt(allocator, img, edges, params);
    defer allocator.free(ascii);
    const pixels = try generatePixelDither(allocator, img, params);
    defer allocator.free(pixels);
}

test "rendering - failed allocations do not leak" {
    // One block row keeps this on the sequential path, so every allocation is counted.
    const img = try gradientImage(32, 8);
    defer testing.allocator.free(img.data);
    for ([_]DitherType{ .None, .FloydSteinberg }) |dither| {
        for ([_]bool{ false, true }) |color| {
            var args = testParams(test_ramp, &.{});
            args.dither = dither;
            args.color = color;
            args.detect_edges = true;
            try testing.checkAllAllocationFailures(testing.allocator, renderEverything, .{ img, args });
        }
    }
}

test "rendering - failed allocations do not leak with a thread pool" {
    const img = try gradientImage(32, 32);
    defer testing.allocator.free(img.data);
    var args = testParams(test_ramp, &.{});
    args.color = true;

    // The pool runs a job inline when it cannot allocate it, so success is also fine here.
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_index });
        renderEverything(failing.allocator(), img, args) catch |err| switch (err) {
            error.OutOfMemory => {},
            else => return err,
        };
        try testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (!failing.has_induced_failure) break;
    }
}

test "generateAsciiArt - an unsupported glyph does not leak" {
    const info = try initAsciiChars(testing.allocator, ".é");
    defer testing.allocator.free(info);
    try testing.expectError(error.InvalidChar, renderSolid(255, testParams(".é", info)));
}
