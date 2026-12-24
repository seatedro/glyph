const std = @import("std");
const stb = @import("stb");
const core = @import("libglyph");
const bitmap = core.bitmap;
const term = @import("libglyphterm");
const rescale = @import("libglyphrescale");

// -----------------------
// IMAGE PROCESSING FUNCTIONS
// -----------------------

/// Largest response body accepted from a URL, after decompression.
const max_download_size = 256 * 1024 * 1024;

/// Largest width * height `scaleImage` will produce.
const max_scaled_pixels = 1 << 28;

const jpeg_quality = 90;

pub fn downloadImage(allocator: std.mem.Allocator, url: []const u8) ![]u8 {
    var client = std.http.Client{ .allocator = allocator };
    defer client.deinit();

    var uri = try std.Uri.parse(url);
    // Schemes are case-insensitive, but std.http only knows the lowercase names
    uri.scheme = if (std.ascii.eqlIgnoreCase(uri.scheme, "https")) "https" else "http";

    var header_buf: [16 * 1024]u8 = undefined;
    var req = try client.open(.GET, uri, .{ .server_header_buffer = &header_buf });
    defer req.deinit();

    try req.send();
    try req.finish();

    try req.wait();

    if (req.response.status != .ok) {
        return error.HttpRequestFailed;
    }

    const content_len = req.response.content_length;
    if (content_len != null and content_len.? > max_download_size) return error.DownloadTooLarge;

    // The body is decompressed as it is read, so Content-Length is not its size
    const body = req.reader().readAllAlloc(allocator, max_download_size) catch |err| switch (err) {
        error.StreamTooLong => return error.DownloadTooLarge,
        else => return err,
    };
    errdefer allocator.free(body);

    // std ends the body quietly if the connection drops, so check it arrived whole.
    // The decompressors already fail on truncated input.
    if (req.response.compression == .none) {
        const complete = switch (req.response.transfer_encoding) {
            .chunked => req.response.parser.state == .finished,
            .none => content_len == null or body.len == content_len.?,
        };
        if (!complete) return error.IncompleteRead;
    }

    return body;
}

pub fn loadImage(allocator: std.mem.Allocator, path: []const u8) !core.Image {
    const is_url = std.ascii.startsWithIgnoreCase(path, "http://") or std.ascii.startsWithIgnoreCase(path, "https://");

    const file_data = if (is_url)
        try downloadImage(allocator, path)
    else
        try std.fs.cwd().readFileAlloc(allocator, path, std.math.maxInt(c_int));
    defer allocator.free(file_data);

    // Everything downstream reads RGB, so have stb convert grayscale and drop alpha
    const channels = 3;
    var w: c_int = undefined;
    var h: c_int = undefined;
    const data = stb.stbi_load_from_memory(file_data.ptr, @intCast(file_data.len), &w, &h, null, channels);

    if (data == null) {
        std.debug.print("Error loading image: {s}\n", .{path});
        return error.ImageLoadFailed;
    }
    defer stb.stbi_image_free(data);

    if (w <= 0 or h <= 0) {
        std.debug.print("Invalid image dimensions: w={d}, h={d}\n", .{ w, h });
        return error.InvalidImageDimensions;
    }

    const width: usize = @intCast(w);
    const height: usize = @intCast(h);

    return core.Image{
        .data = try allocator.dupe(u8, data[0 .. width * height * channels]),
        .width = width,
        .height = height,
        .channels = channels,
    };
}

pub fn loadAndScaleImage(allocator: std.mem.Allocator, args: core.CoreParams) !core.Image {
    const original_img = loadImage(allocator, args.input) catch |err| {
        std.debug.print("Error loading image: {}\n", .{err});
        return err;
    };

    if (args.scale == 1.0) return original_img;

    defer allocator.free(original_img.data);
    return scaleImage(allocator, original_img, args.scale);
}

pub fn scaleImage(allocator: std.mem.Allocator, img: core.Image, scale: f32) !core.Image {
    if (!std.math.isFinite(scale) or scale <= 0) return error.InvalidScale;

    const scaled_w = @max(@round(@as(f64, @floatFromInt(img.width)) / scale), 1);
    const scaled_h = @max(@round(@as(f64, @floatFromInt(img.height)) / scale), 1);
    if (scaled_w * scaled_h > max_scaled_pixels) return error.ScaledImageTooLarge;

    const img_w: usize = @intFromFloat(scaled_w);
    const img_h: usize = @intFromFloat(scaled_h);

    if (img.channels == 4) {
        const total_pixels = img.width * img.height;
        var rgb_data = try allocator.alloc(u8, total_pixels * 3);
        defer allocator.free(rgb_data);

        var i: usize = 0;
        var j: usize = 0;
        while (i < total_pixels * 4) : (i += 4) {
            rgb_data[j] = img.data[i]; // R
            rgb_data[j + 1] = img.data[i + 1]; // G
            rgb_data[j + 2] = img.data[i + 2]; // B
            j += 3;
        }

        const rgb_img = core.Image{
            .data = rgb_data,
            .width = img.width,
            .height = img.height,
            .channels = 3,
        };

        return rescale.resizeImage(
            core.Image,
            allocator,
            rgb_img,
            img_w,
            img_h,
            rescale.FilterType.Lanczos3,
        );
    }

    return rescale.resizeImage(
        core.Image,
        allocator,
        img,
        img_w,
        img_h,
        rescale.FilterType.Lanczos3,
    );
}

pub fn generateAsciiTxt(
    allocator: std.mem.Allocator,
    img: core.Image,
    edge_result: ?core.EdgeData,
    args: core.CoreParams,
) ![]u8 {
    var out_w = (img.width / args.block_size) * args.block_size;
    var out_h = (img.height / args.block_size) * args.block_size;

    out_w = @max(out_w, 1);
    out_h = @max(out_h, 1);

    var ascii_text = std.ArrayList(u8).init(allocator);
    errdefer ascii_text.deinit();

    var y: usize = 0;
    while (y < out_h) : (y += args.block_size) {
        var x: usize = 0;
        while (x < out_w) : (x += args.block_size) {
            const block_info = core.calculateBlockInfo(img, edge_result, x, y, out_w, out_h, args);
            const ascii_char = core.selectAsciiChar(block_info, args);
            try ascii_text.appendSlice(ascii_char);
        }
        try ascii_text.append('\n');
    }

    return ascii_text.toOwnedSlice();
}

pub const ImageFormat = enum {
    png,
    jpg,
    bmp,
    tga,

    /// Paths without an extension default to PNG.
    pub fn fromPath(path: []const u8) !ImageFormat {
        const extensions = std.StaticStringMapWithEql(ImageFormat, std.ascii.eqlIgnoreCase).initComptime(.{
            .{ "", .png },
            .{ ".png", .png },
            .{ ".jpg", .jpg },
            .{ ".jpeg", .jpg },
            .{ ".bmp", .bmp },
            .{ ".tga", .tga },
        });
        return extensions.get(std.fs.path.extension(path)) orelse error.UnsupportedImageFormat;
    }
};

/// Encodes tightly packed RGB pixels. Caller owns the returned bytes.
pub fn encodeImage(
    allocator: std.mem.Allocator,
    format: ImageFormat,
    rgb: []const u8,
    width: usize,
    height: usize,
) ![]u8 {
    // JPEG and TGA store dimensions as 16 bits, and stb sizes its buffers with a C int
    const max_side: usize = switch (format) {
        .jpg, .tga => std.math.maxInt(u16),
        .png, .bmp => std.math.maxInt(c_int) / 4,
    };
    if (width > max_side or height > max_side or (width * 3 + 4) * height > std.math.maxInt(c_int) - 64) {
        return error.ImageTooLarge;
    }

    const Sink = struct {
        bytes: std.ArrayList(u8),
        failed: bool = false,

        fn write(context: ?*anyopaque, data: ?*anyopaque, size: c_int) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(context.?));
            const chunk = @as([*]const u8, @ptrCast(data.?))[0..@intCast(size)];
            self.bytes.appendSlice(chunk) catch {
                self.failed = true;
            };
        }
    };
    var sink = Sink{ .bytes = std.ArrayList(u8).init(allocator) };
    errdefer sink.bytes.deinit();

    const w: c_int = @intCast(width);
    const h: c_int = @intCast(height);
    const result = switch (format) {
        .png => stb.stbi_write_png_to_func(Sink.write, &sink, w, h, 3, rgb.ptr, w * 3),
        .jpg => stb.stbi_write_jpg_to_func(Sink.write, &sink, w, h, 3, rgb.ptr, jpeg_quality),
        .bmp => stb.stbi_write_bmp_to_func(Sink.write, &sink, w, h, 3, rgb.ptr),
        .tga => stb.stbi_write_tga_to_func(Sink.write, &sink, w, h, 3, rgb.ptr),
    };
    if (sink.failed) return error.OutOfMemory;
    if (result == 0) return error.ImageWriteFailed;

    return sink.bytes.toOwnedSlice();
}

fn saveOutput(path: []const u8, bytes: []const u8) !void {
    try std.fs.cwd().writeFile(.{ .sub_path = path, .data = bytes });
}

fn saveOutputImage(allocator: std.mem.Allocator, ascii_img: []const u8, img: core.Image, args: core.CoreParams) !void {
    var out_w: usize = undefined;
    var out_h: usize = undefined;
    if (args.render == .Pixels) {
        out_w = img.width;
        out_h = img.height;
    } else {
        out_w = (img.width / args.block_size) * args.block_size;
        out_h = (img.height / args.block_size) * args.block_size;
    }

    out_w = @max(out_w, 1);
    out_h = @max(out_h, 1);

    const format = try ImageFormat.fromPath(args.output.?);
    const encoded = try encodeImage(allocator, format, ascii_img, out_w, out_h);
    defer allocator.free(encoded);
    try saveOutput(args.output.?, encoded);
}

/// Picks the character grid for an image in a terminal of the given size.
/// Two columns and four rows are left free for the stats line and padding.
pub fn fitToTerminal(img_w: usize, img_h: usize, size: term.TermSize, stretched: bool) !struct { w: usize, h: usize } {
    if (size.w == 0 or size.h < 2) return error.TerminalTooSmall;

    const max_w = @max(size.w -| 2, 1);
    const max_h = @max(size.h -| 4, 1);
    if (stretched) return .{ .w = max_w, .h = max_h };

    const w: f64 = @floatFromInt(img_w);
    const h: f64 = @floatFromInt(img_h);
    const scale = @min(@as(f64, @floatFromInt(max_w)) / w, @as(f64, @floatFromInt(max_h)) / h);

    // Terminal cells are about twice as tall as they are wide
    return .{
        .w = std.math.clamp(@as(usize, @intFromFloat(@round(w * scale))), 1, max_w),
        .h = std.math.clamp(@as(usize, @intFromFloat(@round(h * scale / 2))), 1, max_h),
    };
}

fn freeEdges(allocator: std.mem.Allocator, edges: core.EdgeData) void {
    allocator.free(edges.grayscale);
    allocator.free(edges.magnitude);
    allocator.free(edges.direction);
}

pub fn processImage(allocator: std.mem.Allocator, args: core.CoreParams) !void {
    // Reject an unsupported extension before doing any work
    if (args.output_type == .Image) _ = ImageFormat.fromPath(args.output.?) catch |err| {
        std.debug.print("Error: Unsupported output format: {s} (use .png, .jpg, .jpeg, .bmp, .tga or .txt)\n", .{args.output.?});
        return err;
    };

    const original_img = try loadAndScaleImage(allocator, args);
    defer allocator.free(original_img.data);

    var adjusted_img = original_img;
    if (args.auto_adjust) adjusted_img.data = try core.autoBrightnessContrast(allocator, original_img, 1.0);
    defer if (args.auto_adjust) allocator.free(adjusted_img.data);

    switch (args.output_type) {
        core.OutputType.Image => {
            const out_img = if (args.render == .Pixels)
                try core.generatePixelDither(allocator, adjusted_img, args)
            else blk: {
                const edge_result = try core.detectEdges(allocator, adjusted_img, args.detect_edges, args.sigma1, args.sigma2);
                defer if (edge_result) |edges| freeEdges(allocator, edges);
                break :blk try core.generateAsciiArt(
                    allocator,
                    adjusted_img,
                    edge_result,
                    args,
                );
            };
            defer allocator.free(out_img);
            try saveOutputImage(allocator, out_img, adjusted_img, args);
        },
        core.OutputType.Stdout => {
            var t = try term.init(allocator, args.ascii_chars);
            defer t.deinit();

            const fit = try fitToTerminal(adjusted_img.width, adjusted_img.height, t.size, args.stretched);
            const img = try core.resizeImage(allocator, adjusted_img, fit.w, fit.h);
            defer allocator.free(img.data);

            t.stats = .{
                .original_w = adjusted_img.width,
                .original_h = adjusted_img.height,
                .new_w = img.width,
                .new_h = img.height,
            };

            const img_len = img.height * img.width * img.channels;

            try t.enableAsciiMode();
            defer t.disableAsciiMode() catch {};
            const params = term.RenderParams{
                .img = img.data[0..img_len],
                .width = img.width,
                .height = img.height,
                .channels = img.channels,
                .color = args.color,
                .invert = args.invert_color,
            };
            try t.renderAsciiArt(params);

            // Wait for user input before exiting
            _ = t.stdin.readByte() catch |err| switch (err) {
                error.EndOfStream => {},
                else => return err,
            };
        },
        core.OutputType.Text => {
            // Characters are about twice as tall as they are wide, so halve the height
            const halved = adjusted_img.height >= 2;
            const img = if (halved)
                try core.resizeImage(allocator, adjusted_img, adjusted_img.width, adjusted_img.height / 2)
            else
                adjusted_img;
            defer if (halved) allocator.free(img.data);

            // Edges are looked up by position, so detect them on the image being drawn
            const edge_result = try core.detectEdges(allocator, img, args.detect_edges, args.sigma1, args.sigma2);
            defer if (edge_result) |edges| freeEdges(allocator, edges);

            const ascii_txt = try generateAsciiTxt(
                allocator,
                img,
                edge_result,
                args,
            );
            defer allocator.free(ascii_txt);
            try saveOutput(args.output.?, ascii_txt);
        },
        core.OutputType.Video => return error.UnsupportedOutputType,
    }
}
