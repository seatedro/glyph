const std = @import("std");
const args = @import("args");
const termmod = @import("libglyphterm");

const CSI = "\x1b[";
const CLEAR_SCREEN = CSI ++ "2J";
const HOME_CURSOR = CSI ++ "H";

const UPDATE_INTERVAL_NS: u64 = 15_000_000;
const EMPTY_TERMINAL_POLL_NS: u64 = 100_000_000;

const Raindrop = struct {
    x: f32,
    y: f32,
    speed: f32,
    char: u8,
    wind_x: f32, // Horizontal wind velocity
};

const BoltSegment = struct { y: usize, x: usize, created_ns: u64 };

const LightningBolt = struct {
    segments: std.ArrayList(BoltSegment),
    last_grow_ns: u64,
    target_len: usize,
    growing: bool,
    max_y: usize,
    max_x: usize,

    pub fn init(alloc: std.mem.Allocator, now: u64, start_row: usize, start_col: usize, max_y: usize, max_x: usize) !LightningBolt {
        var segs = std.ArrayList(BoltSegment).init(alloc);
        errdefer segs.deinit();
        try segs.append(.{ .y = start_row, .x = start_col, .created_ns = now });
        return .{
            .segments = segs,
            .last_grow_ns = now,
            .target_len = std.crypto.random.intRangeAtMost(usize, max_y / 2, if (max_y > 2) max_y - 2 else 2),
            .growing = true,
            .max_y = max_y,
            .max_x = max_x,
        };
    }

    pub fn deinit(self: *LightningBolt) void {
        self.segments.deinit();
    }

    /// Applies the current terminal size, dropping segments that no longer fit. Returns whether
    /// any segment is left.
    fn clip(self: *LightningBolt, size: termmod.TermSize) bool {
        self.max_y = size.h;
        self.max_x = size.w;
        var kept: usize = 0;
        for (self.segments.items) |seg| {
            if (seg.y >= size.h or seg.x >= size.w) continue;
            self.segments.items[kept] = seg;
            kept += 1;
        }
        self.segments.shrinkRetainingCapacity(kept);
        return kept > 0;
    }

    pub fn update(self: *LightningBolt, now: u64) !bool {
        const growth_delay_ns: u64 = 2_000_000;
        if (self.growing and (now - self.last_grow_ns >= growth_delay_ns)) {
            self.last_grow_ns = now;
            var added = false;
            const last = self.segments.items[self.segments.items.len - 1];
            if (self.segments.items.len < self.target_len and last.y < self.max_y - 1) {
                var branches: usize = 1;
                if (std.crypto.random.float(f32) < 0.30) {
                    branches = 1 + std.crypto.random.intRangeAtMost(usize, 1, 2);
                }
                var current_x = last.x;
                var next_primary_x = current_x;
                var i: usize = 0;
                while (i < branches) : (i += 1) {
                    const off = std.crypto.random.intRangeAtMost(i32, -2, 2);
                    const nx_u = @as(i32, @intCast(current_x)) + off;
                    const nx = @as(
                        usize,
                        @intCast(@max(0, @min(@as(i32, @intCast(self.max_x - 1)), nx_u))),
                    );
                    const ny = @min(self.max_y - 1, last.y + 1);
                    try self.segments.append(.{ .y = ny, .x = nx, .created_ns = now });
                    if (i == 0) next_primary_x = nx;
                    current_x = nx;
                    added = true;
                }
                if (std.crypto.random.float(f32) < 0.15) {
                    const fork_off = blk: {
                        var o: i32 = 0;
                        while (o == 0) o = std.crypto.random.intRangeAtMost(i32, -3, 3);
                        break :blk o;
                    };
                    const fork_xu = @as(i32, @intCast(last.x)) + fork_off;
                    const fork_x = @as(
                        usize,
                        @intCast(@max(0, @min(@as(i32, @intCast(self.max_x - 1)), fork_xu))),
                    );
                    const fork_y = @min(self.max_y - 1, last.y + 1);
                    if (fork_x != next_primary_x) {
                        try self.segments.append(.{ .y = fork_y, .x = fork_x, .created_ns = now });
                        added = true;
                    }
                }
            }
            if (!added or self.segments.items.len >= self.target_len or last.y >= self.max_y - 1) {
                self.growing = false;
            }
        }

        const lifespan_ns: u64 = 800_000_000; // 0.8s
        var any_alive = false;
        for (self.segments.items) |seg| {
            if (now - seg.created_ns <= lifespan_ns) {
                any_alive = true;
                break;
            }
        }
        return any_alive;
    }
};

/// Moves every drop one step, compacting out the ones that fell off the bottom.
fn advanceDrops(drops: *std.ArrayList(Raindrop), size: termmod.TermSize) void {
    var kept: usize = 0;
    for (drops.items) |d| {
        const ny = d.y + d.speed;
        if (@as(usize, @intFromFloat(ny)) >= size.h) continue;

        const nx = d.x + d.wind_x;
        var moved = d;
        moved.y = ny;
        moved.x = if (nx < 0)
            @floatFromInt(size.w - 1)
        else if (nx >= @as(f32, @floatFromInt(size.w)))
            0
        else
            nx;
        drops.items[kept] = moved;
        kept += 1;
    }
    drops.shrinkRetainingCapacity(kept);
}

fn colorSgrCode(name: []const u8) []const u8 {
    if (std.mem.eql(u8, name, "black")) return CSI ++ "30m";
    if (std.mem.eql(u8, name, "red")) return CSI ++ "31m";
    if (std.mem.eql(u8, name, "green")) return CSI ++ "32m";
    if (std.mem.eql(u8, name, "yellow")) return CSI ++ "33m";
    if (std.mem.eql(u8, name, "blue")) return CSI ++ "34m";
    if (std.mem.eql(u8, name, "magenta")) return CSI ++ "35m";
    if (std.mem.eql(u8, name, "cyan")) return CSI ++ "36m";
    return CSI ++ "37m"; // white default
}

const Options = struct {
    help: bool = false,
    @"rain-color": []const u8 = "cyan",
    @"lightning-color": []const u8 = "yellow",
    mode: enum { rain, snow, storm } = .rain,
};

const flags: args.Flags(Options) = .{
    .help = .{ .short = 'h', .help = "Show help and exit" },
    .@"rain-color" = .{ .help = "Rain color name (default: cyan)" },
    .@"lightning-color" = .{ .help = "Lightning color name (default: yellow)" },
    .mode = .{ .help = "Weather mode: rain, snow, storm (default: rain)" },
};

const usage = "Usage: rain [options]\n\n" ++ args.help(Options, flags);

fn failUsage(diag: args.Diagnostic, err: args.Error) noreturn {
    const stderr = std.io.getStdErr().writer();
    stderr.writeAll("Error: ") catch {};
    diag.write(err, stderr) catch {};
    stderr.writeAll("\nRun 'rain --help' for usage.\n") catch {};
    std.process.exit(1);
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const process_args = try std.process.argsAlloc(arena.allocator());
    const argv = try arena.allocator().alloc([]const u8, process_args.len - 1);
    for (argv, process_args[1..]) |*arg, process_arg| arg.* = process_arg;

    var diag: args.Diagnostic = .{};
    const parsed = args.parse(Options, flags, argv, &diag) catch |err| failUsage(diag, err);
    if (parsed.rest.len > 0) failUsage(.{ .value = parsed.rest[0] }, error.UnexpectedArgument);
    const options = parsed.options;
    if (options.help) {
        try std.io.getStdOut().writer().writeAll(usage);
        return;
    }

    const rain_color = options.@"rain-color";
    const bolt_color = options.@"lightning-color";

    const stdout = std.io.getStdOut();
    var size = termmod.getTermSize(stdout.handle) catch |err| switch (err) {
        error.NotATerminal => {
            std.io.getStdErr().writeAll("Error: rain draws to a terminal, but stdout is not one.\n") catch {};
            std.process.exit(1);
        },
        else => return err,
    };
    try termmod.enterScreen(stdout);
    defer termmod.leaveScreen() catch {};

    var drops = std.ArrayList(Raindrop).init(allocator);
    defer drops.deinit();
    var bolts = std.ArrayList(LightningBolt).init(allocator);
    defer {
        for (bolts.items) |*b| b.deinit();
        bolts.deinit();
    }

    const is_thunderstorm = options.mode == .storm;
    const is_snow = options.mode == .snow;
    const precip_chars = if (is_snow) "*." else "|.`";

    const rng = std.crypto.random;
    var clock = try std.time.Timer.start();
    var last_frame_ns: u64 = 0;

    var global_wind: f32 = 0.0;
    var wind_change_time: u64 = 0;

    while (true) {
        const elapsed = clock.read() - last_frame_ns;
        if (elapsed < UPDATE_INTERVAL_NS) std.time.sleep(UPDATE_INTERVAL_NS - elapsed);
        const now = clock.read();
        last_frame_ns = now;

        size = try termmod.getTermSize(stdout.handle);
        if (size.w == 0 or size.h == 0) {
            std.time.sleep(EMPTY_TERMINAL_POLL_NS);
            continue;
        }

        if (now - wind_change_time > 2_000_000_000 + rng.intRangeAtMost(u64, 0, 3_000_000_000)) {
            wind_change_time = now;
            global_wind = (rng.float(f32) - 0.5) * 0.6;
            if (is_thunderstorm) global_wind *= 2.0;
        }

        if (is_thunderstorm and bolts.items.len < 3 and rng.float(f32) < 0.005) {
            const start_col = rng.intRangeAtMost(usize, size.w / 4, if (size.w > 4) (3 * size.w) / 4 else size.w - 1);
            const start_row = rng.intRangeAtMost(usize, 0, if (size.h > 5) size.h / 5 else 0);
            try bolts.ensureUnusedCapacity(1);
            bolts.appendAssumeCapacity(try LightningBolt.init(allocator, now, start_row, start_col, size.h, size.w));
        }

        var i: usize = 0;
        while (i < bolts.items.len) {
            const bolt = &bolts.items[i];
            if (!bolt.clip(size) or !try bolt.update(now)) {
                bolt.deinit();
                _ = bolts.orderedRemove(i);
            } else i += 1;
        }

        const gen_chance: f32 = if (is_thunderstorm) 0.5 else 0.3;
        const max_new = if (is_thunderstorm) (size.w / 8) else (size.w / 15);
        if (rng.float(f32) < gen_chance) {
            const n = rng.intRangeAtMost(usize, 1, @max(@as(usize, 1), max_new));
            var k: usize = 0;
            while (k < n) : (k += 1) {
                const x = @as(f32, @floatFromInt(rng.uintLessThan(usize, size.w)));
                const speed = if (is_snow) (0.1 + rng.float(f32) * 0.3) else if (is_thunderstorm) (0.3 + rng.float(f32) * 0.7) else (0.3 + rng.float(f32) * 0.3);
                const ch = precip_chars[rng.intRangeAtMost(usize, 0, precip_chars.len - 1)];
                const wind_variation = global_wind + (rng.float(f32) - 0.5) * 0.1;
                try drops.append(.{ .x = x, .y = 0, .speed = speed, .char = ch, .wind_x = wind_variation });
            }
        }

        advanceDrops(&drops, size);

        try stdout.writeAll(CLEAR_SCREEN ++ HOME_CURSOR);

        var render_buffer = std.ArrayList(u8).init(allocator);
        defer render_buffer.deinit();

        const rain_sgr = colorSgrCode(rain_color);
        const bolt_sgr = colorSgrCode(bolt_color);
        const reset = CSI ++ "0m";

        for (bolts.items) |b| {
            for (b.segments.items) |seg| {
                const age = now - seg.created_ns;
                const lifespan_ns: u64 = 800_000_000;
                if (age > lifespan_ns) continue;
                const norm = @as(f32, @floatFromInt(age)) / @as(f32, @floatFromInt(lifespan_ns));
                const ch: u8 = if (norm < 0.33) '#' else if (norm < 0.66) '+' else '*';
                const cursor_str = try std.fmt.allocPrint(allocator, CSI ++ "{d};{d}H{s}{c}{s}", .{
                    seg.y + 1,
                    seg.x + 1,
                    bolt_sgr,
                    ch,
                    reset,
                });
                defer allocator.free(cursor_str);
                try render_buffer.appendSlice(cursor_str);
            }
        }

        for (drops.items) |d| {
            const cursor_str = try std.fmt.allocPrint(allocator, CSI ++ "{d};{d}H{s}{c}{s}", .{
                @as(usize, @intFromFloat(d.y)) + 1,
                @as(usize, @intFromFloat(d.x)) + 1,
                rain_sgr,
                d.char,
                reset,
            });
            defer allocator.free(cursor_str);
            try render_buffer.appendSlice(cursor_str);
        }

        try stdout.writeAll(render_buffer.items);
    }
}

const testing = std.testing;

test "bolt creation fails without publishing an empty bolt" {
    try testing.expectError(error.OutOfMemory, LightningBolt.init(testing.failing_allocator, 0, 0, 0, 24, 80));
}

fn growBolt(allocator: std.mem.Allocator) !void {
    var bolt = try LightningBolt.init(allocator, 0, 0, 40, 100, 80);
    defer bolt.deinit();
    var now: u64 = 0;
    while (bolt.growing) {
        now += 2_000_000;
        try testing.expect(try bolt.update(now));
        for (bolt.segments.items) |seg| try testing.expect(seg.x < 80 and seg.y < 100);
    }
    try testing.expect(bolt.segments.items.len >= bolt.target_len);
    try testing.expect(!try bolt.update(now + 800_000_001));
}

test "bolts grow within bounds and then expire" {
    for (0..100) |_| try growBolt(testing.allocator);
}

test "bolt growth propagates allocation failures" {
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 1, .resize_fail_index = 0 });
    try testing.expectError(error.OutOfMemory, growBolt(failing.allocator()));
}

test "bolts are clipped to a shrunken terminal" {
    for (0..100) |_| {
        var bolt = try LightningBolt.init(testing.allocator, 0, 0, 5, 100, 80);
        defer bolt.deinit();
        var now: u64 = 0;
        while (bolt.segments.items.len < 10) {
            now += 2_000_000;
            _ = try bolt.update(now);
        }

        try testing.expect(bolt.clip(.{ .w = 7, .h = 4 }));
        while (bolt.growing) {
            now += 2_000_000;
            _ = try bolt.update(now);
        }
        for (bolt.segments.items) |seg| try testing.expect(seg.x < 7 and seg.y < 4);
        try testing.expect(!bolt.clip(.{ .w = 1, .h = 1 }));
    }
}

test "drops wrap sideways and disappear at the bottom" {
    var drops = std.ArrayList(Raindrop).init(testing.allocator);
    defer drops.deinit();
    const drop: Raindrop = .{ .x = 0, .y = 0, .speed = 1, .char = '.', .wind_x = 0 };
    for ([_][3]f32{ .{ 0, 0, -0.5 }, .{ 3, 1, 0 }, .{ 9.8, 0, 0.5 }, .{ 50, 0, 0 }, .{ 4, 0, 0.25 } }) |v| {
        var d = drop;
        d.x, d.y, d.wind_x = v;
        try drops.append(d);
    }

    advanceDrops(&drops, .{ .w = 10, .h = 2 });
    try testing.expectEqual(4, drops.items.len);
    for (drops.items, [_]f32{ 9, 0, 0, 4.25 }) |d, x| {
        try testing.expectEqual(x, d.x);
        try testing.expectEqual(1, d.y);
    }

    advanceDrops(&drops, .{ .w = 1, .h = 1 });
    try testing.expectEqual(0, drops.items.len);
}
