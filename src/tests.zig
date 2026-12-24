const std = @import("std");
const builtin = @import("builtin");
pub const core = @import("libglyph");
pub const image = @import("libglyphimg");
pub const term = @import("libglyphterm");
const build_options = @import("build_options");
pub const video = if (build_options.av) @import("libglyphav") else struct {};
const stb = core.stb;

test {
    _ = @import("args.zig");
    _ = @import("main.zig");
}

const test_chars = " .:-=+*#@";

fn testParams(
    ascii_info: []core.AsciiCharInfo,
    input: []const u8,
    output: ?[]const u8,
    output_type: core.OutputType,
) core.CoreParams {
    return .{
        .input = input,
        .output = output,
        .color = false,
        .invert_color = false,
        .auto_adjust = false,
        .scale = 1.0,
        .detect_edges = false,
        .sigma1 = 0.5,
        .sigma2 = 1.0,
        .brightness_boost = 1.0,
        .ascii_chars = test_chars,
        .ascii_info = ascii_info,
        .stretched = false,
        .block_size = 8,
        .output_type = output_type,
        .frame_rate = null,
        .ffmpeg_options = std.StringHashMap([]const u8).init(std.testing.allocator),
        .keep_audio = false,
        .codec = null,
        .dither = .None,
        .bg_color = null,
        .fg_color = null,
        .threshold_disabled = false,
    };
}

fn expectFlat(expected: u8, data: []const u8) !void {
    for (data) |value| try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(expected)), @as(f32, @floatFromInt(value)), 1);
}

/// Absolute path of `name` inside a test directory. Caller owns the result.
fn tmpPath(tmp: std.testing.TmpDir, name: []const u8) ![]u8 {
    const dir = try tmp.dir.realpathAlloc(std.testing.allocator, ".");
    defer std.testing.allocator.free(dir);
    return std.fs.path.join(std.testing.allocator, &.{ dir, name });
}

test "loadImage - png" {
    const allocator = std.testing.allocator;
    const test_path = "test_img.png";

    const img = try image.loadImage(allocator, test_path);
    defer allocator.free(img.data);

    try std.testing.expect(img.width > 0);
    try std.testing.expect(img.height > 0);
    try std.testing.expectEqual(3, img.channels);
    try std.testing.expectEqual(img.width * img.height * 3, img.data.len);
}

test "scaleImage - downscaling" {
    const allocator = std.testing.allocator;
    const test_data = try allocator.alloc(u8, 100 * 100 * 3);
    defer allocator.free(test_data);
    @memset(test_data, 128); // fill with mid-gray

    const orig_img = core.Image{
        .data = test_data,
        .width = 100,
        .height = 100,
        .channels = 3,
    };

    const scaled = try image.scaleImage(allocator, orig_img, 2.0);
    defer allocator.free(scaled.data);

    try std.testing.expectEqual(@as(usize, 50), scaled.width);
    try std.testing.expectEqual(@as(usize, 50), scaled.height);
    try expectFlat(128, scaled.data);
}

test "scaleImage - upscaling" {
    const allocator = std.testing.allocator;
    const test_data = try allocator.alloc(u8, 100 * 100 * 3);
    defer allocator.free(test_data);
    @memset(test_data, 128); // fill with mid-gray

    const orig_img = core.Image{
        .data = test_data,
        .width = 100,
        .height = 100,
        .channels = 3,
    };

    const scaled = try image.scaleImage(allocator, orig_img, 0.5);
    defer allocator.free(scaled.data);

    try std.testing.expectEqual(@as(usize, 200), scaled.width);
    try std.testing.expectEqual(@as(usize, 200), scaled.height);
    try expectFlat(128, scaled.data);
}

test "text" {
    const allocator = std.testing.allocator;
    var test_data = try allocator.alloc(u8, 16 * 16 * 3);
    defer allocator.free(test_data);

    // Create gradient
    for (0..16) |y| {
        for (0..16) |x| {
            const idx = (y * 16 + x) * 3;
            test_data[idx] = @intCast(x * 16); // R
            test_data[idx + 1] = @intCast(y * 16); // G
            test_data[idx + 2] = 128; // B
        }
    }

    const img = core.Image{
        .data = test_data,
        .width = 16,
        .height = 16,
        .channels = 3,
    };

    const ascii_info = try core.initAsciiChars(allocator, test_chars);
    defer allocator.free(ascii_info);

    const args = testParams(ascii_info, "test_img.png", null, .Image);

    const ascii_txt = try image.generateAsciiTxt(allocator, img, null, args);
    defer allocator.free(ascii_txt);

    // A 16x16 image in 8x8 blocks is a 2x2 grid, one line per row
    try std.testing.expectEqual(6, ascii_txt.len);
    try std.testing.expectEqual('\n', ascii_txt[2]);
    try std.testing.expectEqual('\n', ascii_txt[5]);
}

test "scaleImage - both axes are filtered the same way" {
    const allocator = std.testing.allocator;
    var ramp: [60]u8 = undefined;
    for (&ramp, 0..) |*value, i| value.* = @intCast(i * 4);

    for ([_]f32{ 1.5, 2, 7, 0.4 }) |scale| {
        const wide = try image.scaleImage(allocator, .{ .data = &ramp, .width = 60, .height = 1, .channels = 1 }, scale);
        defer allocator.free(wide.data);
        const tall = try image.scaleImage(allocator, .{ .data = &ramp, .width = 1, .height = 60, .channels = 1 }, scale);
        defer allocator.free(tall.data);

        try std.testing.expectEqual(wide.width, tall.height);
        // The 1px axis is scaled too, so compare along the ramp only
        for (0..wide.width) |i| {
            try std.testing.expectApproxEqAbs(
                @as(f32, @floatFromInt(wide.data[i])),
                @as(f32, @floatFromInt(tall.data[i * tall.width])),
                1,
            );
        }
    }
}

test "scaleImage - extreme ratios and sizes" {
    const allocator = std.testing.allocator;
    const data = try allocator.alloc(u8, 70000 * 8 * 3);
    defer allocator.free(data);
    @memset(data, 128);

    const square = try image.scaleImage(allocator, .{ .data = data, .width = 1200, .height = 400, .channels = 3 }, 1200);
    defer allocator.free(square.data);
    try std.testing.expectEqual(1, square.width);
    try std.testing.expectEqual(1, square.height);
    try expectFlat(128, square.data);

    // Source columns past 65535 must still be reachable
    for (0..8) |y| @memset(data[(y * 70000 + 69000) * 3 ..][0 .. 1000 * 3], 225);
    const long = try image.scaleImage(allocator, .{ .data = data, .width = 70000, .height = 8, .channels = 3 }, 2);
    defer allocator.free(long.data);
    try std.testing.expectEqual(35000, long.width);
    try expectFlat(225, long.data[long.data.len - 3 ..]);
}

test "scaleImage - rejects scales it cannot honor" {
    const allocator = std.testing.allocator;
    var data = [_]u8{128} ** (4 * 4 * 3);
    const img = core.Image{ .data = &data, .width = 4, .height = 4, .channels = 3 };

    for ([_]f32{ 0, -2, std.math.nan(f32), std.math.inf(f32) }) |scale| {
        try std.testing.expectError(error.InvalidScale, image.scaleImage(allocator, img, scale));
    }
    for ([_]f32{ 1e-4, 1e-30, std.math.floatTrueMin(f32) }) |scale| {
        try std.testing.expectError(error.ScaledImageTooLarge, image.scaleImage(allocator, img, scale));
    }

    const smallest = try image.scaleImage(allocator, img, std.math.floatMax(f32));
    defer allocator.free(smallest.data);
    try std.testing.expectEqual(3, smallest.data.len);
}

test "scaleImage - frees everything when allocation fails" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn run(allocator: std.mem.Allocator, channels: usize) !void {
            var data = [_]u8{128} ** (10 * 10 * 4);
            const scaled = try image.scaleImage(allocator, .{ .data = &data, .width = 10, .height = 10, .channels = channels }, 2);
            allocator.free(scaled.data);
        }
    }.run, .{@as(usize, 4)});
}

test "generateAsciiTxt - frees everything when allocation fails" {
    const ascii_info = try core.initAsciiChars(std.testing.allocator, test_chars);
    defer std.testing.allocator.free(ascii_info);

    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn run(allocator: std.mem.Allocator, args: core.CoreParams) !void {
            var data = [_]u8{200} ** (128 * 128 * 3);
            const txt = try image.generateAsciiTxt(allocator, .{ .data = &data, .width = 128, .height = 128, .channels = 3 }, null, args);
            allocator.free(txt);
        }
    }.run, .{testParams(ascii_info, "", null, .Text)});
}

test "loadImage - every channel count becomes RGB" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const cases = [_]struct { channels: c_int, pixel: []const u8, rgb: [3]u8 }{
        .{ .channels = 1, .pixel = &.{90}, .rgb = .{ 90, 90, 90 } },
        .{ .channels = 2, .pixel = &.{ 90, 10 }, .rgb = .{ 90, 90, 90 } },
        .{ .channels = 3, .pixel = &.{ 10, 20, 30 }, .rgb = .{ 10, 20, 30 } },
        .{ .channels = 4, .pixel = &.{ 10, 20, 30, 40 }, .rgb = .{ 10, 20, 30 } },
    };
    const path = try tmpPath(tmp, "in.png");
    defer allocator.free(path);
    const path_z = try allocator.dupeZ(u8, path);
    defer allocator.free(path_z);
    // The path handed to loadImage is followed by other bytes, not by a NUL
    const padded = try std.mem.concat(allocator, u8, &.{ path, "XYZ" });
    defer allocator.free(padded);

    for (cases) |case| {
        var pixels: [5 * 3 * 4]u8 = undefined;
        for (pixels[0 .. 15 * case.pixel.len], 0..) |*value, i| value.* = case.pixel[i % case.pixel.len];

        try std.testing.expect(stb.stbi_write_png(path_z, 5, 3, case.channels, &pixels, 0) != 0);

        const img = try image.loadImage(allocator, padded[0..path.len]);
        defer allocator.free(img.data);
        try std.testing.expectEqual(5, img.width);
        try std.testing.expectEqual(3, img.height);
        try std.testing.expectEqual(3, img.channels);
        try std.testing.expectEqualSlices(u8, &(case.rgb ** 15), img.data);
    }
}

test "loadImage - missing file" {
    try std.testing.expectError(error.FileNotFound, image.loadImage(std.testing.allocator, "does-not-exist.png"));
}

test "processImage - writes the format the extension asks for" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const ascii_info = try core.initAsciiChars(allocator, test_chars);
    defer allocator.free(ascii_info);

    const png = "\x89PNG";
    const jpg = "\xff\xd8\xff";
    // TGA has no signature; it starts with an empty ID and no color map
    const cases = [_]struct { []const u8, []const u8 }{
        .{ "a.png", png },  .{ "b.JPG", jpg },        .{ "c.jpeg", jpg },
        .{ "d.bmp", "BM" }, .{ "e.tga", "\x00\x00" }, .{ "noext", png },
    };
    for (cases) |case| {
        const name, const magic = case;
        // Trailing bytes that must not end up in the file name
        const padded = try std.fmt.allocPrint(allocator, "{s}XYZ", .{name});
        defer allocator.free(padded);
        const path = try tmpPath(tmp, padded);
        defer allocator.free(path);

        var args = testParams(ascii_info, "test_img.png", path[0 .. path.len - 3], .Image);
        args.scale = 8;
        args.detect_edges = true;
        args.auto_adjust = true;
        try image.processImage(allocator, args);

        const written = try tmp.dir.readFileAlloc(allocator, name, 1 << 24);
        defer allocator.free(written);
        try std.testing.expectStringStartsWith(written, magic);

        const decoded = try image.loadImage(allocator, path[0 .. path.len - 3]);
        defer allocator.free(decoded.data);
        try std.testing.expectEqual(0, decoded.width % args.block_size);
    }

    for ([_][]const u8{ "f.bogus", "g.webp", "dir.png/h.gif" }) |name| {
        try std.testing.expectError(error.UnsupportedImageFormat, image.ImageFormat.fromPath(name));
    }
}

test "encodeImage - rejects dimensions the format cannot store" {
    const rgb = [_]u8{0} ** (65536 * 3);
    for ([_]image.ImageFormat{ .jpg, .tga }) |format| {
        try std.testing.expectError(error.ImageTooLarge, image.encodeImage(std.testing.allocator, format, &rgb, 65536, 1));
    }
    const bmp = try image.encodeImage(std.testing.allocator, .bmp, &rgb, 65536, 1);
    std.testing.allocator.free(bmp);
}

test "encodeImage - frees everything when allocation fails" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn run(allocator: std.mem.Allocator) !void {
            const rgb = [_]u8{200} ** (32 * 32 * 3);
            allocator.free(try image.encodeImage(allocator, .bmp, &rgb, 32, 32));
        }
    }.run, .{});
}

test "processImage - reports a full disk" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const ascii_info = try core.initAsciiChars(std.testing.allocator, test_chars);
    defer std.testing.allocator.free(ascii_info);

    for ([_]core.OutputType{ .Image, .Text }) |output_type| {
        var args = testParams(ascii_info, "test_img.png", "/dev/full", output_type);
        args.scale = 8;
        try std.testing.expectError(error.NoSpaceLeft, image.processImage(std.testing.allocator, args));
    }
}

test "processImage - rejects video output" {
    const args = testParams(&.{}, "test_img.png", "still.gif", .Video);
    try std.testing.expectError(error.UnsupportedOutputType, image.processImage(std.testing.allocator, args));
}

test "processImage - text edges line up with the text grid" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Flat gray on top, vertical stripes on the bottom half
    const size = 256;
    const pixels = try allocator.alloc(u8, size * size * 3);
    defer allocator.free(pixels);
    for (0..size) |y| {
        for (0..size) |x| {
            const value: u8 = if (y < size / 2) 128 else if ((x / 8) % 2 == 0) 0 else 255;
            @memset(pixels[(y * size + x) * 3 ..][0..3], value);
        }
    }
    const png = try image.encodeImage(allocator, .png, pixels, size, size);
    defer allocator.free(png);
    try tmp.dir.writeFile(.{ .sub_path = "in.png", .data = png });

    const in_path = try tmpPath(tmp, "in.png");
    defer allocator.free(in_path);
    const plain_path = try tmpPath(tmp, "plain.txt");
    defer allocator.free(plain_path);
    const edges_path = try tmpPath(tmp, "edges.txt");
    defer allocator.free(edges_path);

    const ascii_info = try core.initAsciiChars(allocator, test_chars);
    defer allocator.free(ascii_info);

    try image.processImage(allocator, testParams(ascii_info, in_path, plain_path, .Text));
    var args = testParams(ascii_info, in_path, edges_path, .Text);
    args.detect_edges = true;
    args.sigma2 = 3;
    try image.processImage(allocator, args);

    const plain = try tmp.dir.readFileAlloc(allocator, "plain.txt", 1 << 16);
    defer allocator.free(plain);
    const edges = try tmp.dir.readFileAlloc(allocator, "edges.txt", 1 << 16);
    defer allocator.free(edges);

    // 32 columns by 16 rows (half of 256 / 8), plus a newline per row
    try std.testing.expectEqual(33 * 16, plain.len);
    try std.testing.expectEqual(plain.len, edges.len);

    for (0..16) |row| {
        const differs = !std.mem.eql(u8, plain[row * 33 ..][0..33], edges[row * 33 ..][0..33]);
        if (row < 7) try std.testing.expect(!differs);
        if (row > 8) try std.testing.expect(differs);
    }
}

test "fitToTerminal - always fits and keeps the aspect ratio" {
    const cases = [_]struct { img: [2]usize, size: term.TermSize, grid: [2]usize }{
        .{ .img = .{ 200, 200 }, .size = .{ .w = 80, .h = 24 }, .grid = .{ 20, 10 } },
        .{ .img = .{ 40, 10 }, .size = .{ .w = 80, .h = 24 }, .grid = .{ 78, 10 } },
        .{ .img = .{ 155, 30 }, .size = .{ .w = 80, .h = 24 }, .grid = .{ 78, 8 } },
        .{ .img = .{ 1, 1 }, .size = .{ .w = 80, .h = 24 }, .grid = .{ 20, 10 } },
        .{ .img = .{ 200, 200 }, .size = .{ .w = 80, .h = 4 }, .grid = .{ 1, 1 } },
        .{ .img = .{ 200, 200 }, .size = .{ .w = 80, .h = 3 }, .grid = .{ 1, 1 } },
        .{ .img = .{ 200, 200 }, .size = .{ .w = 1, .h = 24 }, .grid = .{ 1, 1 } },
        .{ .img = .{ 70000, 1 }, .size = .{ .w = 80, .h = 24 }, .grid = .{ 78, 1 } },
    };
    for (cases) |case| {
        const fit = try image.fitToTerminal(case.img[0], case.img[1], case.size, false);
        try std.testing.expectEqual(case.grid[0], fit.w);
        try std.testing.expectEqual(case.grid[1], fit.h);
    }

    const stretched = try image.fitToTerminal(40, 10, .{ .w = 80, .h = 24 }, true);
    try std.testing.expectEqual(78, stretched.w);
    try std.testing.expectEqual(20, stretched.h);

    for ([_]term.TermSize{ .{ .w = 0, .h = 0 }, .{ .w = 0, .h = 24 }, .{ .w = 80, .h = 1 } }) |size| {
        try std.testing.expectError(error.TerminalTooSmall, image.fitToTerminal(40, 10, size, false));
    }
}

test "downloadImage - response framing" {
    const body = "hello " ** 50;
    var gzipped = std.ArrayList(u8).init(std.testing.allocator);
    defer gzipped.deinit();
    var plain = std.io.fixedBufferStream(body);
    try std.compress.gzip.compress(plain.reader(), gzipped.writer(), .{});

    const gzip_response = try std.fmt.allocPrint(
        std.testing.allocator,
        "HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: {d}\r\n\r\n{s}",
        .{ gzipped.items.len, gzipped.items },
    );
    defer std.testing.allocator.free(gzip_response);

    const length = std.fmt.comptimePrint("Content-Length: {d}\r\n", .{body.len});
    const chunked = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" ++ std.fmt.comptimePrint("{x}\r\n", .{body.len}) ++ body;
    const cases = [_]struct { []const u8, anyerror![]const u8 }{
        .{ "HTTP/1.1 200 OK\r\n" ++ length ++ "\r\n" ++ body, body },
        .{ "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n" ++ body, body },
        .{ chunked ++ "\r\n0\r\n\r\n", body },
        .{ gzip_response, body },
        .{ "HTTP/1.1 200 OK\r\nX-Policy: " ++ "x" ** 5000 ++ "\r\n" ++ length ++ "\r\n" ++ body, body },
        .{ "HTTP/1.1 200 OK\r\n" ++ length ++ "\r\n" ++ body[0..10], error.IncompleteRead },
        .{ chunked, error.IncompleteRead },
        .{ gzip_response[0 .. gzip_response.len - 12], error.DecompressionFailure },
        .{ "HTTP/1.1 200 OK\r\nContent-Length: 99999999999\r\n\r\n", error.DownloadTooLarge },
        .{ "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n", error.HttpRequestFailed },
    };

    for (cases) |case| {
        const response, const expected = case;
        const address = try std.net.Address.parseIp("127.0.0.1", 0);
        var server = try address.listen(.{});
        defer server.deinit();

        // The scheme is uppercase because it is case-insensitive
        const url = try std.fmt.allocPrint(std.testing.allocator, "HTTP://127.0.0.1:{d}/a.png", .{server.listen_address.getPort()});
        defer std.testing.allocator.free(url);
        const thread = try std.Thread.spawn(.{}, serveOnce, .{ &server, response });
        defer thread.join();

        if (expected) |bytes| {
            const downloaded = try image.downloadImage(std.testing.allocator, url);
            defer std.testing.allocator.free(downloaded);
            try std.testing.expectEqualStrings(bytes, downloaded);
        } else |err| {
            // Through loadImage, which must not free a body it never received
            try std.testing.expectError(err, image.loadImage(std.testing.allocator, url));
        }
    }
}

fn serveOnce(server: *std.net.Server, response: []const u8) void {
    const connection = server.accept() catch return;
    defer connection.stream.close();

    var request: [4096]u8 = undefined;
    var len: usize = 0;
    while (std.mem.indexOf(u8, request[0..len], "\r\n\r\n") == null) {
        const n = connection.stream.read(request[len..]) catch return;
        if (n == 0) return;
        len += n;
    }
    connection.stream.writeAll(response) catch {};
}
