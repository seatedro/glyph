const std = @import("std");
const builtin = @import("builtin");
const args = @import("args.zig");
const core = @import("libglyph");
const image = @import("libglyphimg");
const build_options = @import("build_options");
const term = @import("libglyphterm");
const mime = @import("mime.zig");
const bitmap = core.bitmap;
const version = build_options.version;
const version_string = std.fmt.comptimePrint("{d}.{d}.{d}", .{ version.major, version.minor, version.patch });

const video = if (build_options.av) @import("libglyphav") else struct {
    pub fn processVideo(_: std.mem.Allocator, _: core.CoreParams) !void {
        return error.AVDisabled;
    }
};

const default_block = " .:coPO?@█";
const default_ascii = " .:coPO?@#";
const full_characters = " .-:=+iltIcsv1x%7aejorzfnuCJT3*69LYpqy25SbdgFGOVXkPhmw48AQDEHKUZR@B#NW0M";

const Symbols = enum { ascii, block };
const Mode = enum { ascii, pixels };
const Dither = enum { none, floydstein, bayer4, bayer8, bayer16 };

const Color = struct {
    rgb: [3]u8,

    pub const expected = "a hex color like \"#ffffff\"";

    pub fn parseArg(text: []const u8) ?Color {
        return .{ .rgb = hexToRgb(text) catch return null };
    }
};

const Options = struct {
    help: bool = false,
    version: bool = false,
    input: ?[]const u8 = null,
    output: ?[]const u8 = null,
    color: bool = false,
    invert_color: bool = false,
    auto_adjust: bool = false,
    scale: f32 = 1.0,
    symbols: Symbols = .ascii,
    detect_edges: bool = false,
    sigma1: f32 = 0.5,
    sigma2: f32 = 1.0,
    brightness_boost: f32 = 1.0,
    full_characters: bool = false,
    ascii_chars: ?[]const u8 = null,
    disable_sort: bool = false,
    block_size: u8 = 8,
    threshold_disabled: bool = false,
    codec: ?[]const u8 = null,
    keep_audio: bool = false,
    stretched: bool = false,
    frame_rate: ?f32 = null,
    mode: Mode = .ascii,
    dither: Dither = .none,
    dither_levels: u8 = 2,
    fg: ?Color = null,
    bg: ?Color = null,
};

const flags: args.Flags(Options) = .{
    .help = .{ .short = 'h', .help = "Print this help message and exit" },
    .version = .{ .short = 'v', .help = "Prints the version and exit" },
    .input = .{ .short = 'i', .help = "Input media file (img, video)" },
    .output = .{ .short = 'o', .help = "Output file (img, video, txt)" },
    .color = .{ .short = 'c', .help = "Use color ASCII characters" },
    .invert_color = .{ .short = 'n', .help = "Inverts the color values" },
    .auto_adjust = .{ .short = 'a', .help = "Auto adjusts the brightness and contrast of input media" },
    .scale = .{ .short = 's', .help = "Scale factor (default: 1.0)", .bound = .positive },
    .symbols = .{ .help = "Character set to use: \"ascii\" or \"block\" (default: ascii)" },
    .detect_edges = .{ .short = 'e', .help = "Detect edges" },
    .sigma1 = .{ .help = "Sigma 1 for DoG filter (default: 0.5)", .bound = .positive },
    .sigma2 = .{ .help = "Sigma 2 for DoG filter (default: 1.0)", .bound = .positive },
    .brightness_boost = .{ .short = 'b', .help = "Brightness boost (default: 1.0)", .bound = .non_negative },
    .full_characters = .{ .help = "Uses full spectrum of characters in image." },
    .ascii_chars = .{ .help = "Use what characters you want to use in the image. (default: \"" ++ default_ascii ++ "\")" },
    .disable_sort = .{ .help = "Prevents sorting of the ascii_chars by size." },
    .block_size = .{ .help = "Set the size of the blocks. (default: 8)", .bound = .positive },
    .threshold_disabled = .{ .help = "Disables the threshold." },
    .codec = .{ .help = "Encoder Codec like \"libx264\" or \"hevc_videotoolbox\" (optional)" },
    .keep_audio = .{ .help = "Keeps the audio if input is a video" },
    .stretched = .{ .help = "Resizes media to fit terminal window" },
    .frame_rate = .{ .short = 'f', .help = "Target frame rate for video output (default: matches input fps)", .bound = .positive },
    .mode = .{ .short = 'm', .help = "Render mode: \"ascii\" or \"pixels\" (default: ascii)" },
    .dither = .{ .short = 'd', .help = "Dithering: \"none\", \"floydstein\", \"bayer4\", \"bayer8\", \"bayer16\" (default: none)" },
    .dither_levels = .{ .help = "Levels for ordered dither (default: 2)" },
    .fg = .{ .help = "Enter a hex value like \"#ffffff\" for the foreground color (default: \"#d36a6f\")" },
    .bg = .{ .help = "Enter a hex value like \"#000000\" for the background color (default: \"#15091b\")" },
};

const usage = "Usage: glyph -i <input> [options] [-- <ffmpeg options>]\n\n" ++ args.help(Options, flags);

fn selectChars(allocator: std.mem.Allocator, options: Options) ![]const u8 {
    const custom = options.ascii_chars orelse {
        if (options.full_characters) return full_characters;
        return switch (options.symbols) {
            .ascii => default_ascii,
            .block => default_block,
        };
    };
    if (!std.unicode.utf8ValidateSlice(custom)) return error.InvalidUtf8;
    const chars = if (options.disable_sort) custom else try sortCharsBySize(allocator, custom);
    if (chars.len == 0) return error.NoRenderableChars;
    return chars;
}

fn sortCharsBySize(allocator: std.mem.Allocator, input: []const u8) ![]const u8 {
    const CharInfo = struct {
        char: []const u8,
        size: usize,
    };

    var char_infos = std.ArrayList(CharInfo).init(allocator);
    defer char_infos.deinit();

    var it = std.unicode.Utf8Iterator{ .bytes = input, .i = 0 };
    while (it.nextCodepoint()) |codepoint| {
        const len = std.unicode.utf8CodepointSequenceLength(codepoint) catch continue;
        const char_start = it.i - len;
        const char = input[char_start..it.i];

        const bm = bitmap.getCharSet(char) catch continue;
        var size: usize = 0;

        for (bm) |row| {
            size += @popCount(row);
        }

        if (size == 0 and !std.mem.eql(u8, char, " ")) continue; // Skip zero-size characters except space

        try char_infos.append(.{ .char = char, .size = size });
    }

    // Sort characters by size
    std.mem.sort(CharInfo, char_infos.items, {}, struct {
        fn lessThan(_: void, a: CharInfo, b: CharInfo) bool {
            return a.size < b.size;
        }
    }.lessThan);

    // Create the sorted string
    var result = std.ArrayList(u8).init(allocator);
    errdefer result.deinit();
    for (char_infos.items) |char_info| {
        try result.appendSlice(char_info.char);
    }

    return result.toOwnedSlice();
}

fn hexToRgb(hex: []const u8) ![3]u8 {
    if (hex.len != 7 or hex[0] != '#') return error.InvalidHexString;
    var rgb: [3]u8 = undefined;
    _ = try std.fmt.hexToBytes(&rgb, hex[1..]);
    return rgb;
}

fn isHttpUrl(path: []const u8) bool {
    return std.ascii.startsWithIgnoreCase(path, "http://") or std.ascii.startsWithIgnoreCase(path, "https://");
}

pub fn isVideoFile(file_path: []const u8) bool {
    const path = if (isHttpUrl(file_path)) blk: {
        const uri = std.Uri.parse(file_path) catch return false;
        break :blk uri.path.percent_encoded;
    } else file_path;
    const extension = std.fs.path.extension(path);
    if (mime.extension_map.get(extension)) |mime_type| {
        return switch (mime_type) {
            .@"video/3gpp",
            .@"video/3gpp2",
            .@"video/mp2t",
            .@"video/mp4",
            .@"video/mpeg",
            .@"video/ogg",
            .@"video/quicktime",
            .@"video/webm",
            .@"video/x-flv",
            .@"video/x-matroska",
            .@"video/x-ms-wmv",
            .@"video/x-msvideo",
            .@"image/gif",
            => true,
            else => false,
        };
    }
    return false;
}

fn outputType(input_is_video: bool, output: ?[]const u8) !core.OutputType {
    const path = output orelse return .Stdout;
    if (isVideoFile(path)) {
        if (!input_is_video) return error.ImageToVideo;
        return .Video;
    }
    if (input_is_video) return error.VideoToImageOrText;
    return if (std.ascii.eqlIgnoreCase(std.fs.path.extension(path), ".txt")) .Text else .Image;
}

const FileIdentity = struct {
    device: if (builtin.os.tag == .windows) u32 else std.posix.dev_t,
    inode: u64,
};

fn fileIdentity(dir: std.fs.Dir, path: []const u8) !FileIdentity {
    if (builtin.os.tag == .windows) {
        const win = std.os.windows;
        const api = struct {
            extern "kernel32" fn GetFileInformationByHandle(win.HANDLE, *win.BY_HANDLE_FILE_INFORMATION) callconv(.winapi) win.BOOL;
        };
        const file = try dir.openFile(path, .{});
        defer file.close();
        var info: win.BY_HANDLE_FILE_INFORMATION = undefined;
        if (api.GetFileInformationByHandle(file.handle, &info) == 0) return win.unexpectedError(win.GetLastError());
        return .{
            .device = info.dwVolumeSerialNumber,
            .inode = (@as(u64, info.nFileIndexHigh) << 32) | info.nFileIndexLow,
        };
    }
    const stat = try std.posix.fstatat(dir.fd, path, 0);
    return .{ .device = stat.dev, .inode = stat.ino };
}

fn sameVideoFile(dir: std.fs.Dir, input: []const u8, output: []const u8) !bool {
    if (isHttpUrl(input)) return false;
    const dest = fileIdentity(dir, output) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    const source = try fileIdentity(dir, input);
    return source.device == dest.device and source.inode == dest.inode;
}

// -----------------------
// MAIN ENTRYPOINT AND HELPER FUNCTIONS
// -----------------------

fn fail(comptime format: []const u8, values: anytype) u8 {
    std.debug.print("Error: " ++ format ++ "\n", values);
    return 1;
}

fn failUsage(diag: args.Diagnostic, err: args.Error) u8 {
    const stderr = std.io.getStdErr().writer();
    stderr.writeAll("Error: ") catch {};
    diag.write(err, stderr) catch {};
    stderr.writeAll("\nRun 'glyph --help' for usage.\n") catch {};
    return 1;
}

pub fn main() !u8 {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const cli = arena.allocator();

    const process_args = try std.process.argsAlloc(cli);
    const argv = try cli.alloc([]const u8, process_args.len - 1);
    for (argv, process_args[1..]) |*arg, process_arg| arg.* = process_arg;

    var diag: args.Diagnostic = .{};
    const parsed = args.parse(Options, flags, argv, &diag) catch |err| return failUsage(diag, err);
    const options = parsed.options;

    if (options.help) {
        try std.io.getStdOut().writer().writeAll(usage);
        return 0;
    }

    if (options.version) {
        try std.io.getStdOut().writer().writeAll(version_string ++ "\n");
        return 0;
    }

    const input = options.input orelse return fail("input file must be specified.", .{});
    const input_is_video = isVideoFile(input);
    const output_type = outputType(input_is_video, options.output) catch |err| switch (err) {
        error.ImageToVideo => return fail("Still images cannot be exported to video or GIF. Use .png or .txt instead.", .{}),
        error.VideoToImageOrText => return fail("Video and GIF inputs require a video or GIF output. Use .mp4 or .gif, or omit -o for playback.", .{}),
    };
    if (output_type == .Video) {
        const same = sameVideoFile(std.fs.cwd(), input, options.output.?) catch |err|
            return fail("Cannot check video input and output files: {s}.", .{@errorName(err)});
        if (same) return fail("Video input and output refer to the same file. Choose a different output path.", .{});
    }
    if (input_is_video and !build_options.av) {
        std.debug.print("Error: Video input detected but AV support is disabled. Rebuild with -Dav.\n", .{});
        return 2;
    }

    const params = makeParams(cli, parsed, output_type, &diag) catch |err| switch (err) {
        error.InvalidUtf8 => return fail("--ascii_chars must be valid UTF-8.", .{}),
        error.NoRenderableChars => return fail("--ascii_chars has no characters that can be rendered.", .{}),
        error.UnexpectedArgument, error.MissingValue => return failUsage(diag, @errorCast(err)),
        else => return err,
    };
    if (input_is_video) {
        try video.processVideo(allocator, params);
    } else {
        try image.processImage(allocator, params);
    }
    return 0;
}

fn makeParams(arena: std.mem.Allocator, parsed: args.Parsed(Options), output_type: core.OutputType, diag: *args.Diagnostic) !core.CoreParams {
    const options = parsed.options;
    var ffmpeg_options = std.StringHashMap([]const u8).init(arena);
    if (parsed.rest.len > 0 and output_type != core.OutputType.Video) {
        std.debug.print("Warning: You have passed options not meant for this input/output type, they will be ignored.\n", .{});
    } else {
        var pairs = args.PairIterator{ .argv = parsed.rest, .diag = diag };
        while (try pairs.next()) |pair| {
            try ffmpeg_options.put(try arena.dupeZ(u8, pair.key), pair.value);
        }
    }

    const ascii_chars = try selectChars(arena, options);
    const ascii_info = try core.initAsciiChars(arena, ascii_chars);

    return .{
        .input = options.input.?,
        .output_type = output_type,
        .output = options.output,
        .color = options.color,
        .invert_color = options.invert_color,
        .auto_adjust = options.auto_adjust,
        .scale = options.scale,
        .detect_edges = options.detect_edges,
        .sigma1 = options.sigma1,
        .sigma2 = options.sigma2,
        .brightness_boost = options.brightness_boost,
        .ascii_chars = ascii_chars,
        .ascii_info = ascii_info,
        .block_size = options.block_size,
        .threshold_disabled = options.threshold_disabled,
        .codec = options.codec,
        .keep_audio = options.keep_audio,
        .ffmpeg_options = ffmpeg_options,
        .frame_rate = options.frame_rate,
        .stretched = options.stretched,
        .dither = switch (options.dither) {
            .none => .None,
            .floydstein => .FloydSteinberg,
            .bayer4 => .Bayer4,
            .bayer8 => .Bayer8,
            .bayer16 => .Bayer16,
        },
        .render = switch (options.mode) {
            .ascii => .Ascii,
            .pixels => .Pixels,
        },
        .dither_levels = options.dither_levels,
        .fg_color = if (options.fg) |color| color.rgb else null,
        .bg_color = if (options.bg) |color| color.rgb else null,
    };
}

test "flags - every short name maps to its long flag" {
    var diag: args.Diagnostic = .{};
    const parsed = try args.parse(Options, flags, &.{
        "-hvcnae", "-i",     "in.png", "-o=out.mp4", "-s", "2",    "-b1.5", "-f", "12",
        "-m",      "pixels", "-d",     "bayer8",     "--", "-crf", "20",
    }, &diag);
    try std.testing.expectEqualDeep(Options{
        .help = true,
        .version = true,
        .color = true,
        .invert_color = true,
        .auto_adjust = true,
        .detect_edges = true,
        .input = "in.png",
        .output = "out.mp4",
        .scale = 2,
        .brightness_boost = 1.5,
        .frame_rate = 12,
        .mode = .pixels,
        .dither = .bayer8,
    }, parsed.options);
    try std.testing.expectEqual(2, parsed.rest.len);
}

test "flags - every long-only flag" {
    var diag: args.Diagnostic = .{};
    const parsed = try args.parse(Options, flags, &.{
        "--symbols",            "block",         "--sigma1", "0.7",            "--sigma2",     "1.4",
        "--full_characters",    "--ascii_chars", " .#",      "--disable_sort", "--block_size", "4",
        "--threshold_disabled", "--codec",       "libx264",  "--keep_audio",   "--stretched",  "--dither_levels",
        "0",                    "--fg",          "#AA00bb",  "--bg=#123456",
    }, &diag);
    try std.testing.expectEqualDeep(Options{
        .symbols = .block,
        .sigma1 = 0.7,
        .sigma2 = 1.4,
        .full_characters = true,
        .ascii_chars = " .#",
        .disable_sort = true,
        .block_size = 4,
        .threshold_disabled = true,
        .codec = "libx264",
        .keep_audio = true,
        .stretched = true,
        .dither_levels = 0,
        .fg = .{ .rgb = .{ 0xaa, 0x00, 0xbb } },
        .bg = .{ .rgb = .{ 0x12, 0x34, 0x56 } },
    }, parsed.options);
}

test "flags - rejects values the renderers cannot handle" {
    var diag: args.Diagnostic = .{};
    for ([_][2][]const u8{
        .{ "--symbols", "bogus" },
        .{ "--mode", "typo" },
        .{ "--dither", "bad" },
        .{ "--block_size", "0" },
        .{ "--scale", "0" },
        .{ "--sigma1", "nan" },
        .{ "--sigma2", "-1" },
        .{ "--frame_rate", "inf" },
        .{ "--brightness_boost", "-1" },
        .{ "--fg", "" },
        .{ "--bg", "#+a+0+1" },
    }) |argv| {
        try std.testing.expectError(error.InvalidValue, args.parse(Options, flags, &argv, &diag));
    }
}

test "usage - documents the real default characters" {
    try std.testing.expect(std.mem.indexOf(u8, usage, "(default: \" .:coPO?@#\")") != null);
}

test "hexToRgb" {
    try std.testing.expectEqual([3]u8{ 0xd3, 0x6a, 0x6F }, try hexToRgb("#d36a6F"));
    for ([_][]const u8{ "", "#", "#fff", "ffffff", "ffffff0", "#fffffff", "#+a+0+1", "#-0-0-0", "#xyz123" }) |hex| {
        try std.testing.expect(std.meta.isError(hexToRgb(hex)));
    }
}

test "selectChars" {
    const allocator = std.testing.allocator;
    try std.testing.expectEqualStrings(default_ascii, try selectChars(allocator, .{}));
    try std.testing.expectEqualStrings(default_block, try selectChars(allocator, .{ .symbols = .block }));
    try std.testing.expectEqualStrings(full_characters, try selectChars(allocator, .{ .full_characters = true }));
    try std.testing.expectEqualStrings("# .", try selectChars(allocator, .{ .ascii_chars = "# .", .disable_sort = true }));

    const sorted = try selectChars(allocator, .{ .ascii_chars = "█. " });
    defer allocator.free(sorted);
    try std.testing.expectEqualStrings(" .█", sorted);

    for ([_]bool{ false, true }) |disable_sort| {
        for ([_][]const u8{ "\xff", ".\xe2" }) |chars| {
            try std.testing.expectError(error.InvalidUtf8, selectChars(allocator, .{
                .ascii_chars = chars,
                .disable_sort = disable_sort,
            }));
        }
        try std.testing.expectError(error.NoRenderableChars, selectChars(allocator, .{
            .ascii_chars = "",
            .disable_sort = disable_sort,
        }));
    }
    try std.testing.expectError(error.NoRenderableChars, selectChars(allocator, .{ .ascii_chars = "\n" }));
}

test "video classification recognizes mixed case and container aliases" {
    for ([_][]const u8{
        "clip.MP4", "clip.MoV", "clip.GIF",  "clip.mpg",
        "clip.mkv", "clip.m4v", "clip.wmv",  "clip.flv",
        "clip.qt",  "clip.mts", "clip.m2ts", "clip.WeBm",
    }) |path| try std.testing.expect(isVideoFile(path));
}

test "video classification uses only the URL path but preserves local filename characters" {
    for ([_][]const u8{
        "https://example.org/Clip.MP4?token=1#frame",
        "HTTP://example.org/clip.mpg#t=1",
        "Https://example.org/clip.GiF?file=.png",
        "local.png?token=.mp4",
        "local.png#part.mkv",
    }) |path| try std.testing.expect(isVideoFile(path));
    for ([_][]const u8{
        "https://example.org/Clip.PnG?token=.mp4", "http://example.org/still.jpg#part.gif",
        "https://host.mp4?file=.gif",              "local.mp4?token=1",
        "local.gif#part",                          "clip.mkv/still.png",
    }) |path| try std.testing.expect(!isVideoFile(path));
}

test "output type rejects unsupported conversions before dispatch" {
    try std.testing.expectEqual(core.OutputType.Stdout, try outputType(true, null));
    try std.testing.expectEqual(core.OutputType.Stdout, try outputType(false, null));
    try std.testing.expectEqual(core.OutputType.Text, try outputType(false, "out.TXT"));
    try std.testing.expectEqual(core.OutputType.Image, try outputType(false, "out.PNG"));
    for ([_][]const u8{ "out.MP4", "out.GIF", "out.mkv" }) |output| {
        try std.testing.expectEqual(core.OutputType.Video, try outputType(true, output));
        try std.testing.expectError(error.ImageToVideo, outputType(false, output));
    }
    for ([_][]const u8{ "out.txt", "out.TXT", "out.png", "out.JPG" }) |output| {
        try std.testing.expectError(error.VideoToImageOrText, outputType(true, output));
    }
}

test "video identity follows links and allows new or distinct outputs and HTTP inputs" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = tmp.dir;
    try dir.writeFile(.{ .sub_path = "in.mp4", .data = "sample" });
    try dir.writeFile(.{ .sub_path = "other.mp4", .data = "sample" });
    try std.testing.expect(try sameVideoFile(dir, "in.mp4", "in.mp4"));
    try std.testing.expect(!try sameVideoFile(dir, "in.mp4", "other.mp4"));
    try std.testing.expect(!try sameVideoFile(dir, "in.mp4", "new.mp4"));
    try std.testing.expect(!try sameVideoFile(dir, "HTTPS://example.org/in.mp4", "in.mp4"));
    if (builtin.os.tag != .windows) {
        try dir.symLink("in.mp4", "symlink.mp4", .{});
        try std.posix.linkat(dir.fd, "in.mp4", dir.fd, "hardlink.mp4", 0);
        try std.testing.expect(try sameVideoFile(dir, "in.mp4", "symlink.mp4"));
        try std.testing.expect(try sameVideoFile(dir, "in.mp4", "hardlink.mp4"));
        try std.testing.expect(try sameVideoFile(dir, "symlink.mp4", "hardlink.mp4"));
    }
}

fn checkSortAllocations(allocator: std.mem.Allocator) !void {
    const sorted = try sortCharsBySize(allocator, full_characters);
    defer allocator.free(sorted);
}

test "sorting propagates allocation failures without leaking partial results" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkSortAllocations, .{});
}

fn checkParamAllocations(allocator: std.mem.Allocator) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    var diag: args.Diagnostic = .{};
    const url = "https://example.org/Clip.MP4?token=1#frame";
    const parsed = try args.parse(Options, flags, &.{
        "-i", url, "-o", "Out.GIF", "--ascii_chars", "█. ", "--", "-crf", "10", "--crf=20", "-preset", "fast",
    }, &diag);
    const params = try makeParams(arena.allocator(), parsed, .Video, &diag);
    try std.testing.expectEqualStrings(url, params.input);
    try std.testing.expectEqualStrings("Out.GIF", params.output.?);
    try std.testing.expectEqualStrings(" .█", params.ascii_chars);
    try std.testing.expectEqual(3, params.ascii_info.len);
    try std.testing.expectEqualStrings("20", params.ffmpeg_options.get("crf").?);
    try std.testing.expectEqualStrings("fast", params.ffmpeg_options.get("preset").?);
}

test "CLI arena owns the sorted ramp, character metadata and FFmpeg options" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkParamAllocations, .{});
}
