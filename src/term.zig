const std = @import("std");
const builtin = @import("builtin");
const core = @import("libglyph");

const posix = std.posix;
const windows = std.os.windows;
const is_windows = builtin.os.tag == .windows;

pub const TermSize = struct {
    h: usize,
    w: usize,
};

pub const Stats = struct {
    original_w: usize,
    original_h: usize,
    new_w: usize,
    new_h: usize,
    fps: ?f32 = null,
    frame_delay: ?i64 = null,
    avg_frame_time: ?u128 = null,
    frame_count: ?u64 = null,
    total_time: ?u128 = 0,
};

// ANSI escape codes
const ESC = "\x1B";
const CSI = ESC ++ "[";

const SHOW_CURSOR = CSI ++ "?25h";
const HIDE_CURSOR = CSI ++ "?25l";
const HOME_CURSOR = CSI ++ "1;1H";

const CLEAR_SCREEN = CSI ++ "2J";
const ALT_BUF_ENABLE = CSI ++ "?1049h";
const ALT_BUF_DISABLE = CSI ++ "?1049l";

const RESET_COLOR = CSI ++ "0m";
const SET_FG_COLOR = "38;5";
const SET_BG_COLOR = "48;5";

const WHITE_FG = CSI ++ SET_FG_COLOR ++ ";15m";
const BLACK_BG = CSI ++ SET_BG_COLOR ++ ";0m";
const BLACK_FG = CSI ++ SET_FG_COLOR ++ ";0m";

const ASCII_TERM_ON = ALT_BUF_ENABLE ++ HIDE_CURSOR ++ HOME_CURSOR ++ CLEAR_SCREEN;
const ASCII_TERM_OFF = RESET_COLOR ++ ALT_BUF_DISABLE ++ SHOW_CURSOR ++ "\n";
const FRAME_START = HOME_CURSOR ++ BLACK_BG ++ BLACK_FG;

// RGB ANSI escape codes
const RGB_FG = CSI ++ "38;2;";

const TIOCGWINSZ = std.c.T.IOCGWINSZ;

allocator: std.mem.Allocator,
stdout: std.fs.File.Writer,
stdin: std.fs.File.Reader,
size: TermSize,
ascii_chars: []const u8,
ascii_info: []core.AsciiCharInfo,
stats: Stats,
buf: std.ArrayListUnmanaged(u8),

const Self = @This();

pub fn init(allocator: std.mem.Allocator, ascii_chars: []const u8) !Self {
    return initWithSize(allocator, ascii_chars, try getTermSize(std.io.getStdOut().handle));
}

fn initWithSize(allocator: std.mem.Allocator, ascii_chars: []const u8, size: TermSize) !Self {
    if (ascii_chars.len == 0) return error.NoRenderableChars;
    if (!std.unicode.utf8ValidateSlice(ascii_chars)) return error.InvalidUtf8;

    return .{
        .allocator = allocator,
        .stdout = std.io.getStdOut().writer(),
        .stdin = std.io.getStdIn().reader(),
        .size = size,
        .ascii_chars = ascii_chars,
        .ascii_info = try core.initAsciiChars(allocator, ascii_chars),
        .stats = .{ .original_w = 0, .original_h = 0, .new_w = 0, .new_h = 0 },
        .buf = .empty,
    };
}

pub fn deinit(self: *Self) void {
    self.buf.deinit(self.allocator);
    self.allocator.free(self.ascii_info);
}

pub fn enableAsciiMode(self: *Self) !void {
    try enterScreen(self.stdout.context);
}

pub fn disableAsciiMode(_: *Self) !void {
    try leaveScreen();
}

pub fn clear(self: *Self) !void {
    try self.stdout.writeAll(CLEAR_SCREEN ++ HOME_CURSOR);
}

/// The alternate-screen session. It is global because signal handlers cannot reach anything else.
const screen = struct {
    const signals = [_]u6{ posix.SIG.INT, posix.SIG.TERM };

    var active = std.atomic.Value(bool).init(false);
    var file: std.fs.File = undefined;
    var saved: if (is_windows) windows.DWORD else [signals.len]posix.Sigaction = undefined;

    /// Only makes async-signal-safe calls. SA.RESETHAND and SA.NODEFER make the re-raised signal
    /// fatal, and the poll keeps a terminal that stopped reading from blocking that forever.
    fn onSignal(sig: c_int) callconv(.c) void {
        if (active.load(.acquire)) {
            var fds = [_]posix.pollfd{.{ .fd = file.handle, .events = posix.POLL.OUT, .revents = 0 }};
            if (posix.system.poll(&fds, fds.len, 1000) != 0) {
                _ = posix.system.write(file.handle, ASCII_TERM_OFF, ASCII_TERM_OFF.len);
            }
        }
        posix.raise(@intCast(sig)) catch {};
    }

    fn onConsoleCtrl(_: windows.DWORD) callconv(.winapi) windows.BOOL {
        if (active.load(.acquire)) {
            var written: windows.DWORD = 0;
            _ = windows.kernel32.WriteFile(file.handle, ASCII_TERM_OFF, ASCII_TERM_OFF.len, &written, null);
            _ = windows.kernel32.SetConsoleMode(file.handle, saved);
        }
        return windows.FALSE;
    }

    fn install() !void {
        if (is_windows) {
            const kernel32 = windows.kernel32;
            const ENABLE_PROCESSED_OUTPUT = 0x1;
            if (kernel32.GetConsoleMode(file.handle, &saved) == 0) return error.NotATerminal;
            const mode = saved | ENABLE_PROCESSED_OUTPUT | windows.ENABLE_VIRTUAL_TERMINAL_PROCESSING;
            if (kernel32.SetConsoleMode(file.handle, mode) == 0) return error.AnsiEscapesUnsupported;
            errdefer _ = kernel32.SetConsoleMode(file.handle, saved);
            try windows.SetConsoleCtrlHandler(onConsoleCtrl, true);
        } else {
            const action: posix.Sigaction = .{
                .handler = .{ .handler = onSignal },
                .mask = posix.empty_sigset,
                .flags = posix.SA.RESETHAND | posix.SA.NODEFER,
            };
            for (signals, &saved) |sig, *old| {
                posix.sigaction(sig, &action, old);
                if (old.handler.handler == posix.SIG.IGN) posix.sigaction(sig, old, null);
            }
        }
    }

    fn uninstall() void {
        if (is_windows) {
            windows.SetConsoleCtrlHandler(onConsoleCtrl, false) catch {};
            _ = windows.kernel32.SetConsoleMode(file.handle, saved);
        } else {
            for (signals, &saved) |sig, *old| posix.sigaction(sig, old, null);
        }
    }
};

/// Switches `file` to a cleared alternate screen with the cursor hidden. Until `leaveScreen`,
/// SIGINT and SIGTERM (console control events on Windows) restore the terminal before killing
/// the process. Does nothing when a screen is already active.
pub fn enterScreen(file: std.fs.File) !void {
    if (screen.active.load(.acquire)) return;
    screen.file = file;
    try screen.install();
    screen.active.store(true, .release);
    errdefer leaveScreen() catch {};
    try file.writeAll(ASCII_TERM_ON);
}

/// Undoes `enterScreen`. Does nothing when no screen is active.
pub fn leaveScreen() !void {
    if (!screen.active.load(.acquire)) return;
    defer {
        screen.active.store(false, .release);
        screen.uninstall();
    }
    try screen.file.writeAll(ASCII_TERM_OFF);
}

pub const RenderParams = struct {
    img: []const u8,
    width: usize,
    height: usize,
    channels: usize,
    color: bool,
    invert: bool,
};

/// Draws one frame followed by the stats line in a single write. Images with one or two channels
/// are treated as grayscale, and channels past the third are ignored.
pub fn renderAsciiArt(
    self: *Self,
    params: RenderParams,
) !void {
    if (params.channels == 0) return error.InvalidChannelCount;
    const pixel_count = try std.math.mul(usize, params.width, params.height);
    if (params.img.len < try std.math.mul(usize, pixel_count, params.channels)) return error.ImageDataTooShort;

    var timer = try std.time.Timer.start();
    const v_padding = (self.size.h -| params.height -| 1) / 2; // Account for top and bottom borders

    self.buf.clearRetainingCapacity();
    const out = self.buf.writer(self.allocator);
    try out.writeAll(FRAME_START);
    if (!params.color) try out.writeAll(WHITE_FG);
    try out.writeByteNTimes('\n', v_padding);

    for (0..params.height) |y| {
        for (0..params.width) |x| {
            const rgb = getPixel(params, (y * params.width + x) * params.channels);
            const ascii_char = self.getAsciiChar(luma(rgb));
            if (params.color) {
                try out.print(RGB_FG ++ "{d};{d};{d}m{s}" ++ RESET_COLOR, .{ rgb[0], rgb[1], rgb[2], ascii_char });
            } else {
                try out.writeAll(ascii_char);
            }
        }
        try out.writeByte('\n');
    }
    try out.writeByteNTimes('\n', v_padding);

    self.stats.total_time = (self.stats.total_time orelse 0) + timer.read();
    try self.printStats();
}

fn getPixel(params: RenderParams, idx: usize) [3]u8 {
    var rgb: [3]u8 = if (params.channels < 3)
        @splat(params.img[idx])
    else
        params.img[idx..][0..3].*;
    if (params.invert) {
        for (&rgb) |*c| c.* = 255 - c.*;
    }
    return rgb;
}

/// Same integer approximation as `core.rgbToGrayScale`.
fn luma(rgb: [3]u8) u8 {
    return @intCast((77 * @as(u32, rgb[0]) + 150 * @as(u32, rgb[1]) + 29 * @as(u32, rgb[2])) >> 8);
}

fn getAsciiChar(self: *const Self, brightness: u8) []const u8 {
    const selected_char = self.ascii_info[brightness * self.ascii_info.len / 256];
    return self.ascii_chars[selected_char.start..][0..selected_char.len];
}

fn flushBuffer(self: *Self) !void {
    defer self.buf.clearRetainingCapacity();
    try self.stdout.writeAll(self.buf.items);
}

/// Appends the stats line to whatever is buffered and writes it all out.
pub fn printStats(self: *Self) !void {
    const stats = self.stats;
    const out = self.buf.writer(self.allocator);
    try out.print("\nOriginal: {}x{} (AR: {d:.2}) | New: {}x{} (AR: {d:.2}) | ", .{
        stats.original_w,
        stats.original_h,
        aspectRatio(stats.original_w, stats.original_h),
        stats.new_w,
        stats.new_h,
        aspectRatio(stats.new_w, stats.new_h),
    });
    if (stats.fps) |fps| {
        try out.print("FPS: {d:.2} | Frame Delay: {d}", .{ fps, stats.frame_delay orelse 0 });
    } else {
        try out.print("Term: {}x{} |", .{ self.size.w, self.size.h });
    }
    try self.flushBuffer();
}

fn aspectRatio(w: usize, h: usize) f32 {
    return @as(f32, @floatFromInt(w)) / @as(f32, @floatFromInt(h));
}

/// Returns `error.NotATerminal` when `tty` is a pipe, file, or other non-terminal.
pub fn getTermSize(tty: posix.fd_t) !TermSize {
    if (is_windows) {
        var info: windows.CONSOLE_SCREEN_BUFFER_INFO = undefined;
        if (windows.kernel32.GetConsoleScreenBufferInfo(tty, &info) == 0) {
            return switch (windows.GetLastError()) {
                .INVALID_HANDLE => error.NotATerminal,
                else => |e| windows.unexpectedError(e),
            };
        }
        return .{
            .h = @intCast(info.srWindow.Bottom - info.srWindow.Top + 1),
            .w = @intCast(info.srWindow.Right - info.srWindow.Left + 1),
        };
    }

    var winsize: posix.winsize = .{ .col = 0, .row = 0, .xpixel = 0, .ypixel = 0 };
    return switch (posix.errno(std.c.ioctl(tty, TIOCGWINSZ, @intFromPtr(&winsize)))) {
        .SUCCESS => .{ .h = winsize.row, .w = winsize.col },
        .NOTTY => error.NotATerminal,
        else => |e| posix.unexpectedErrno(e),
    };
}

const testing = std.testing;

/// Renders into a temporary file and returns everything that was written.
fn renderForTest(t: *Self, params: RenderParams) ![]u8 {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile("frame", .{ .read = true });
    defer file.close();
    t.stdout = file.writer();
    try t.renderAsciiArt(params);
    try file.seekTo(0);
    return file.readToEndAlloc(testing.allocator, 64 << 20);
}

fn expectGlyphs(expected: []const u8, params: RenderParams) !void {
    var t = try initWithSize(testing.allocator, " .:#", .{ .w = 80, .h = 1 });
    defer t.deinit();
    const out = try renderForTest(&t, params);
    defer testing.allocator.free(out);
    const start = FRAME_START.len + WHITE_FG.len;
    try testing.expectEqualStrings(expected, out[start..][0..expected.len]);
    try testing.expectEqual('\n', out[start + expected.len]);
}

test "large truecolor frames render every pixel exactly once" {
    inline for (.{ ".", "█" }) |chars| {
        for ([_]TermSize{ .{ .w = 120, .h = 40 }, .{ .w = 300, .h = 100 } }) |size| {
            var t = try initWithSize(testing.allocator, chars, size);
            defer t.deinit();
            const w = size.w - 2;
            const h = size.h - 4;
            const img = try testing.allocator.alloc(u8, w * h * 3);
            defer testing.allocator.free(img);
            @memset(img, 255);

            for (0..2) |_| {
                const out = try renderForTest(&t, .{ .img = img, .width = w, .height = h, .channels = 3, .color = true, .invert = false });
                defer testing.allocator.free(out);
                try testing.expectEqual(w * h, std.mem.count(u8, out, RGB_FG));
                try testing.expectEqual(w * h, std.mem.count(u8, out, "m" ++ chars ++ RESET_COLOR));
                try testing.expectEqual(1, std.mem.count(u8, out, HOME_CURSOR));
                try testing.expectEqual(0, t.buf.items.len);
            }
        }
    }
}

test "glyphs follow luma instead of the red channel" {
    const img = [_]u8{ 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255 };
    try expectGlyphs(".: #", .{ .img = &(img[0..9].* ++ img[12..15].*), .width = 4, .height = 1, .channels = 3, .color = false, .invert = false });
    try expectGlyphs(":.##", .{ .img = img[0..12], .width = 4, .height = 1, .channels = 3, .color = false, .invert = true });
}

test "grayscale and alpha inputs stay in bounds" {
    try expectGlyphs(" :#", .{ .img = &.{ 0, 128, 255 }, .width = 3, .height = 1, .channels = 1, .color = false, .invert = false });
    try expectGlyphs(" :#", .{ .img = &.{ 0, 9, 128, 9, 255, 9 }, .width = 3, .height = 1, .channels = 2, .color = false, .invert = false });
    try expectGlyphs(" #", .{ .img = &.{ 0, 0, 0, 255, 255, 255, 255, 0 }, .width = 2, .height = 1, .channels = 4, .color = false, .invert = false });

    var t = try initWithSize(testing.allocator, "#", .{ .w = 80, .h = 24 });
    defer t.deinit();
    const out = try renderForTest(&t, .{ .img = &.{ 150, 255 }, .width = 1, .height = 1, .channels = 2, .color = true, .invert = false });
    defer testing.allocator.free(out);
    try testing.expect(std.mem.indexOf(u8, out, RGB_FG ++ "150;150;150m#") != null);

    var params: RenderParams = .{ .img = &.{ 1, 2 }, .width = 1, .height = 1, .channels = 3, .color = true, .invert = false };
    try testing.expectError(error.ImageDataTooShort, t.renderAsciiArt(params));
    params.channels = 0;
    try testing.expectError(error.InvalidChannelCount, t.renderAsciiArt(params));
    params.width = std.math.maxInt(usize);
    params.channels = 3;
    try testing.expectError(error.Overflow, t.renderAsciiArt(params));
}

test "invalid ramps are rejected" {
    const size: TermSize = .{ .w = 80, .h = 24 };
    try testing.expectError(error.NoRenderableChars, initWithSize(testing.allocator, "", size));
    try testing.expectError(error.InvalidUtf8, initWithSize(testing.allocator, "\xc3", size));
    try testing.expectError(error.InvalidUtf8, initWithSize(testing.allocator, ".\xe2\x96", size));
}

test "frames as tall as the terminal need no padding" {
    var t = try initWithSize(testing.allocator, "#", .{ .w = 80, .h = 24 });
    defer t.deinit();
    for ([_]usize{ 23, 24, 25 }) |h| {
        const out = try renderForTest(&t, .{ .img = &([_]u8{255} ** 75), .width = 1, .height = h, .channels = 3, .color = false, .invert = false });
        defer testing.allocator.free(out);
        try testing.expect(std.mem.startsWith(u8, out, FRAME_START ++ WHITE_FG ++ "#\n"));
        try testing.expect(std.mem.indexOf(u8, out, "#\n\nOriginal: ") != null);
    }
}

test "stats keep their last byte" {
    var t = try initWithSize(testing.allocator, "#", .{ .w = 80, .h = 24 });
    defer t.deinit();
    const params: RenderParams = .{ .img = &.{ 0, 0, 0 }, .width = 1, .height = 1, .channels = 3, .color = false, .invert = false };

    t.stats = .{ .original_w = 100, .original_h = 50, .new_w = 10, .new_h = 10 };
    const still = try renderForTest(&t, params);
    defer testing.allocator.free(still);
    try testing.expect(std.mem.endsWith(u8, still, "\nOriginal: 100x50 (AR: 2.00) | New: 10x10 (AR: 1.00) | Term: 80x24 |"));

    t.stats.fps = 12;
    t.stats.frame_delay = 12345;
    const video = try renderForTest(&t, params);
    defer testing.allocator.free(video);
    try testing.expect(std.mem.endsWith(u8, video, "| FPS: 12.00 | Frame Delay: 12345"));
}

fn renderWithAllocator(allocator: std.mem.Allocator, file: std.fs.File) !void {
    var t = try initWithSize(allocator, "abcdefgh", .{ .w = 80, .h = 24 });
    defer t.deinit();
    t.stdout = file.writer();
    try t.renderAsciiArt(.{ .img = &([_]u8{255} ** 300), .width = 10, .height = 10, .channels = 3, .color = true, .invert = false });
}

test "allocation failures propagate without leaking" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile("frame", .{});
    defer file.close();
    try testing.checkAllAllocationFailures(testing.allocator, renderWithAllocator, .{file});
}

test "a file is not a terminal" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile("frame", .{});
    defer file.close();
    try testing.expectError(error.NotATerminal, getTermSize(file.handle));
}

test "leaving the screen restores the terminal once" {
    if (is_windows) return error.SkipZigTest;
    const fds = try posix.pipe();
    defer posix.close(fds[0]);
    const out: std.fs.File = .{ .handle = fds[1] };

    try enterScreen(out);
    try enterScreen(out);
    try leaveScreen();
    try leaveScreen();
    out.close();

    var buf: [256]u8 = undefined;
    const len = try (std.fs.File{ .handle = fds[0] }).readAll(&buf);
    try testing.expectEqualStrings(ASCII_TERM_ON ++ ASCII_TERM_OFF, buf[0..len]);
}

test "SIGINT and SIGTERM restore the terminal and still kill the process" {
    if (is_windows) return error.SkipZigTest;
    for (screen.signals) |sig| {
        const fds = try posix.pipe();
        defer posix.close(fds[0]);

        const pid = try posix.fork();
        if (pid == 0) {
            enterScreen(.{ .handle = fds[1] }) catch posix.exit(1);
            posix.raise(sig) catch posix.exit(2);
            posix.exit(3);
        }
        posix.close(fds[1]);

        var buf: [256]u8 = undefined;
        const len = try (std.fs.File{ .handle = fds[0] }).readAll(&buf);
        const status = posix.waitpid(pid, 0).status;
        try testing.expectEqualStrings(ASCII_TERM_ON ++ ASCII_TERM_OFF, buf[0..len]);
        try testing.expect(posix.W.IFSIGNALED(status));
        try testing.expectEqual(sig, posix.W.TERMSIG(status));
    }
}
