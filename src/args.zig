//! Allocation-free, I/O-free command-line parsing over a slice of arguments.
//!
//! The options are a plain struct whose field names are the long flags, whose
//! types decide how each value is parsed, and whose defaults apply when a flag
//! is absent. Values are slices into the arguments, so those must outlive them.
//! A value always runs to the end of its argument, which keeps the terminator of
//! an OS argument in place for callers that hand the value to C.

const std = @import("std");

pub const Error = error{
    UnknownFlag,
    UnexpectedArgument,
    UnexpectedValue,
    MissingValue,
    InvalidValue,
};

pub const Bound = enum { any, non_negative, positive };

pub const Flag = struct {
    short: ?u8 = null,
    help: []const u8,
    /// Range accepted by a numeric flag. Floats must always be finite.
    bound: Bound = .any,
};

/// A struct holding one Flag per field of Options.
pub fn Flags(comptime Options: type) type {
    return std.enums.EnumFieldStruct(std.meta.FieldEnum(Options), Flag, null);
}

pub fn Parsed(comptime Options: type) type {
    return struct {
        options: Options,
        /// Everything after "--", untouched.
        rest: []const []const u8,
    };
}

/// Describes the argument that made parsing fail.
pub const Diagnostic = struct {
    dashes: []const u8 = "",
    name: []const u8 = "",
    value: []const u8 = "",
    expected: []const u8 = "",

    pub fn write(self: Diagnostic, err: Error, writer: anytype) !void {
        switch (err) {
            error.UnknownFlag => try writer.print("unknown flag '{s}{s}'", .{ self.dashes, self.name }),
            error.UnexpectedArgument => try writer.print("unexpected argument '{s}'", .{self.value}),
            error.UnexpectedValue => try writer.print("'{s}{s}' does not take a value", .{ self.dashes, self.name }),
            error.MissingValue => try writer.print("'{s}{s}' requires a value", .{ self.dashes, self.name }),
            error.InvalidValue => try writer.print("invalid value '{s}' for '{s}{s}': expected {s}", .{
                self.value,
                self.dashes,
                self.name,
                self.expected,
            }),
        }
    }
};

/// Parses arguments (without the program name) up to the end or a "--".
/// Repeated flags keep the last value. On error, diag names the culprit.
pub fn parse(
    comptime Options: type,
    comptime flags: Flags(Options),
    argv: []const []const u8,
    diag: *Diagnostic,
) Error!Parsed(Options) {
    var parser = Parser(Options, flags){ .argv = argv, .diag = diag };
    return parser.run();
}

fn Parser(comptime Options: type, comptime flags: Flags(Options)) type {
    return struct {
        argv: []const []const u8,
        diag: *Diagnostic,
        index: usize = 0,
        options: Options = .{},

        const Self = @This();
        const Field = std.meta.FieldEnum(Options);

        fn run(self: *Self) Error!Parsed(Options) {
            while (self.next()) |arg| {
                if (std.mem.eql(u8, arg, "--")) break;
                if (std.mem.startsWith(u8, arg, "--")) {
                    try self.parseLong(arg[2..]);
                } else if (arg.len > 1 and arg[0] == '-') {
                    try self.parseShort(arg[1..]);
                } else {
                    self.diag.* = .{ .value = arg };
                    return error.UnexpectedArgument;
                }
            }
            return .{ .options = self.options, .rest = self.argv[self.index..] };
        }

        fn next(self: *Self) ?[]const u8 {
            if (self.index == self.argv.len) return null;
            defer self.index += 1;
            return self.argv[self.index];
        }

        fn parseLong(self: *Self, body: []const u8) Error!void {
            const name, const attached = splitValue(body);
            const field = std.meta.stringToEnum(Field, name) orelse {
                self.diag.* = .{ .dashes = "--", .name = name };
                return error.UnknownFlag;
            };
            try self.assign(field, attached);
        }

        /// Handles "-c", "-ce", "-s2", "-s=2" and "-ces2".
        fn parseShort(self: *Self, body: []const u8) Error!void {
            var rest = body;
            while (rest.len > 0) {
                const field = findShort(rest[0]) orelse {
                    self.diag.* = .{ .dashes = "-", .name = rest };
                    return error.UnknownFlag;
                };
                rest = rest[1..];
                const attached: ?[]const u8 = if (rest.len == 0)
                    null
                else if (rest[0] == '=')
                    rest[1..]
                else if (isSwitch(field))
                    null
                else
                    rest;
                try self.assign(field, attached);
                if (attached != null) return;
            }
        }

        fn assign(self: *Self, field: Field, attached: ?[]const u8) Error!void {
            self.diag.* = .{ .dashes = "--", .name = @tagName(field) };
            switch (field) {
                inline else => |tag| {
                    const target = &@field(self.options, @tagName(tag));
                    if (@TypeOf(target.*) == bool) {
                        if (attached != null) return error.UnexpectedValue;
                        target.* = true;
                    } else {
                        const Value = Unwrap(@TypeOf(target.*));
                        const bound = @field(flags, @tagName(tag)).bound;
                        const text = attached orelse self.next() orelse return error.MissingValue;
                        target.* = parseValue(Value, bound, text) orelse {
                            self.diag.value = text;
                            self.diag.expected = comptime describe(Value, bound);
                            return error.InvalidValue;
                        };
                    }
                },
            }
        }

        fn findShort(char: u8) ?Field {
            inline for (comptime std.meta.fieldNames(Options)) |name| {
                if (@field(flags, name).short == char) return @field(Field, name);
            }
            return null;
        }

        fn isSwitch(field: Field) bool {
            return switch (field) {
                inline else => |tag| @FieldType(Options, @tagName(tag)) == bool,
            };
        }
    };
}

pub const Pair = struct { key: []const u8, value: []const u8 };

/// Reads "-key value", "--key value" and "--key=value" pairs whose keys are not
/// known ahead of time. Keys come back without their hyphens and, unlike values,
/// may stop short of their argument's terminator.
pub const PairIterator = struct {
    argv: []const []const u8,
    diag: *Diagnostic,
    index: usize = 0,

    pub fn next(self: *PairIterator) Error!?Pair {
        if (self.index == self.argv.len) return null;
        const arg = self.argv[self.index];
        const dashes = if (std.mem.startsWith(u8, arg, "--")) arg[0..2] else arg[0..@min(arg.len, 1)];
        const key, const attached = splitValue(arg[dashes.len..]);
        if (!std.mem.startsWith(u8, dashes, "-") or key.len == 0 or key[0] == '-') {
            self.diag.* = .{ .value = arg };
            return error.UnexpectedArgument;
        }
        self.index += 1;
        if (attached) |value| return .{ .key = key, .value = value };

        if (self.index == self.argv.len) {
            self.diag.* = .{ .dashes = dashes, .name = key };
            return error.MissingValue;
        }
        defer self.index += 1;
        return .{ .key = key, .value = self.argv[self.index] };
    }
};

/// Renders one aligned line per flag, in field order. Must be called at comptime.
pub fn help(comptime Options: type, comptime flags: Flags(Options)) []const u8 {
    @setEvalBranchQuota(100_000);
    const names = std.meta.fieldNames(Options);
    var usages: [names.len][]const u8 = undefined;
    var width: usize = 0;
    for (names, &usages) |name, *usage| {
        const Value = Unwrap(@FieldType(Options, name));
        const short = if (@field(flags, name).short) |char| [_]u8{ '-', char, ',' } else "   ";
        usage.* = "  " ++ short ++ " --" ++ name ++ switch (@typeInfo(Value)) {
            .bool => "",
            .int, .float => " <" ++ @typeName(Value) ++ ">",
            else => " <str>",
        };
        width = @max(width, usage.len);
    }

    var text: []const u8 = "";
    for (names, usages) |name, usage| {
        const padding = [_]u8{' '} ** (width - usage.len + 2);
        text = text ++ usage ++ padding ++ @field(flags, name).help ++ "\n";
    }
    return text;
}

fn splitValue(body: []const u8) struct { []const u8, ?[]const u8 } {
    const eq = std.mem.indexOfScalar(u8, body, '=') orelse return .{ body, null };
    return .{ body[0..eq], body[eq + 1 ..] };
}

fn Unwrap(comptime T: type) type {
    return switch (@typeInfo(T)) {
        .optional => |info| info.child,
        else => T,
    };
}

/// Structs supply their own parseArg function and expected description.
fn parseValue(comptime T: type, comptime bound: Bound, text: []const u8) ?T {
    if (T == []const u8) return text;
    const value = switch (@typeInfo(T)) {
        .@"enum" => return std.meta.stringToEnum(T, text),
        .@"struct" => return T.parseArg(text),
        .int => std.fmt.parseInt(T, text, 0) catch return null,
        .float => std.fmt.parseFloat(T, text) catch return null,
        else => @compileError("unsupported option type " ++ @typeName(T)),
    };
    if (@typeInfo(T) == .float and !std.math.isFinite(value)) return null;
    const in_range = switch (bound) {
        .any => true,
        .non_negative => value >= 0,
        .positive => value > 0,
    };
    return if (in_range) value else null;
}

fn describe(comptime T: type, comptime bound: Bound) []const u8 {
    if (T == []const u8) return "a string";
    switch (@typeInfo(T)) {
        .@"enum" => {
            var text: []const u8 = "one of ";
            for (std.meta.fieldNames(T), 0..) |name, i| {
                text = text ++ (if (i == 0) "" else ", ") ++ name;
            }
            return text;
        },
        .@"struct" => return T.expected,
        .int => return std.fmt.comptimePrint("an integer from {d} to {d}", .{
            switch (bound) {
                .any => std.math.minInt(T),
                .non_negative => 0,
                .positive => 1,
            },
            std.math.maxInt(T),
        }),
        else => return "a finite number" ++ switch (bound) {
            .any => "",
            .non_negative => " of at least 0",
            .positive => " greater than 0",
        },
    }
}

const TestOptions = struct {
    help: bool = false,
    color: bool = false,
    edges: bool = false,
    input: ?[]const u8 = null,
    scale: f32 = 1.0,
    boost: ?f32 = null,
    offset: f32 = 0,
    size: u8 = 8,
    levels: u8 = 2,
    mode: enum { ascii, pixels } = .ascii,
    @"rain-color": []const u8 = "cyan",
};

const test_flags: Flags(TestOptions) = .{
    .help = .{ .short = 'h', .help = "Show help" },
    .color = .{ .short = 'c', .help = "Use color" },
    .edges = .{ .short = 'e', .help = "Detect edges" },
    .input = .{ .short = 'i', .help = "Input file" },
    .scale = .{ .short = 's', .help = "Scale", .bound = .positive },
    .boost = .{ .short = 'b', .help = "Boost", .bound = .non_negative },
    .offset = .{ .help = "Offset" },
    .size = .{ .help = "Size", .bound = .positive },
    .levels = .{ .help = "Levels" },
    .mode = .{ .short = 'm', .help = "Mode" },
    .@"rain-color" = .{ .help = "Rain color" },
};

fn testParse(argv: []const []const u8) Error!Parsed(TestOptions) {
    var diag: Diagnostic = .{};
    return parse(TestOptions, test_flags, argv, &diag);
}

fn expectFailure(argv: []const []const u8, expected_err: Error, expected_message: []const u8) !void {
    var diag: Diagnostic = .{};
    try std.testing.expectError(expected_err, parse(TestOptions, test_flags, argv, &diag));
    try expectMessage(diag, expected_err, expected_message);
}

fn expectMessage(diag: Diagnostic, err: Error, expected: []const u8) !void {
    var message = std.ArrayList(u8).init(std.testing.allocator);
    defer message.deinit();
    try diag.write(err, message.writer());
    try std.testing.expectEqualStrings(expected, message.items);
}

test "parse - no arguments keeps defaults" {
    const parsed = try testParse(&.{});
    try std.testing.expectEqualDeep(TestOptions{}, parsed.options);
    try std.testing.expectEqual(0, parsed.rest.len);
}

test "parse - every value syntax" {
    const forms = [_][]const []const u8{
        &.{ "--scale", "2.5" },
        &.{"--scale=2.5"},
        &.{ "-s", "2.5" },
        &.{"-s=2.5"},
        &.{"-s2.5"},
        &.{"-ces2.5"},
        &.{ "-ces", "2.5" },
        &.{"-ces=2.5"},
    };
    for (forms, 0..) |argv, i| {
        const options = (try testParse(argv)).options;
        try std.testing.expectEqual(2.5, options.scale);
        try std.testing.expectEqual(i >= 5, options.color);
        try std.testing.expectEqual(i >= 5, options.edges);
    }
}

test "parse - switches, enums, optionals and hyphenated names" {
    const options = (try testParse(&.{
        "-h", "--color", "--mode", "pixels", "-b0", "--size=0x10", "--rain-color", "red",
    })).options;
    try std.testing.expect(options.help and options.color and !options.edges);
    try std.testing.expectEqual(.pixels, options.mode);
    try std.testing.expectEqual(0, options.boost.?);
    try std.testing.expectEqual(16, options.size);
    try std.testing.expectEqualStrings("red", options.@"rain-color");
}

test "parse - values may be empty, start with hyphens or contain equals signs" {
    try std.testing.expectEqualStrings("", (try testParse(&.{ "-i", "" })).options.input.?);
    try std.testing.expectEqualStrings("", (try testParse(&.{"--input="})).options.input.?);
    try std.testing.expectEqualStrings("-c", (try testParse(&.{ "-i", "-c" })).options.input.?);
    try std.testing.expectEqualStrings("a=b", (try testParse(&.{"--input=a=b"})).options.input.?);
    try std.testing.expectEqual(-1.5, (try testParse(&.{ "--offset", "-1.5" })).options.offset);
}

test "parse - values run to the end of their argument" {
    for ([_][:0]const u8{ "--input=in.png", "-iin.png", "-i=in.png", "-ci=in.png" }) |arg| {
        const input = (try testParse(&.{arg})).options.input.?;
        try std.testing.expectEqualStrings("in.png", input);
        try std.testing.expectEqual(arg.ptr + arg.len, input.ptr + input.len);
    }
}

test "parse - repeated flags keep the last value" {
    const options = (try testParse(&.{ "-s", "2", "-c", "--scale=3", "-c" })).options;
    try std.testing.expectEqual(3, options.scale);
    try std.testing.expect(options.color);
}

test "parse - double hyphen ends the flags" {
    const parsed = try testParse(&.{ "-c", "--", "--crf", "20", "--" });
    try std.testing.expect(parsed.options.color);
    try std.testing.expectEqualDeep(@as([]const []const u8, &.{ "--crf", "20", "--" }), parsed.rest);
    try std.testing.expectEqual(0, (try testParse(&.{"--"})).rest.len);
}

test "parse - unknown flags" {
    try expectFailure(&.{"--nope"}, error.UnknownFlag, "unknown flag '--nope'");
    try expectFailure(&.{"--nope=1"}, error.UnknownFlag, "unknown flag '--nope'");
    try expectFailure(&.{"--colo"}, error.UnknownFlag, "unknown flag '--colo'");
    try expectFailure(&.{"--=1"}, error.UnknownFlag, "unknown flag '--'");
    try expectFailure(&.{"-z"}, error.UnknownFlag, "unknown flag '-z'");
    try expectFailure(&.{"-cé"}, error.UnknownFlag, "unknown flag '-é'");
}

test "parse - stray arguments" {
    try expectFailure(&.{"in.png"}, error.UnexpectedArgument, "unexpected argument 'in.png'");
    try expectFailure(&.{"-"}, error.UnexpectedArgument, "unexpected argument '-'");
    try expectFailure(&.{""}, error.UnexpectedArgument, "unexpected argument ''");
}

test "parse - missing and unwanted values" {
    try expectFailure(&.{"--input"}, error.MissingValue, "'--input' requires a value");
    try expectFailure(&.{"-ci"}, error.MissingValue, "'--input' requires a value");
    try expectFailure(&.{"--color=1"}, error.UnexpectedValue, "'--color' does not take a value");
    try expectFailure(&.{"-c="}, error.UnexpectedValue, "'--color' does not take a value");
}

test "parse - invalid values" {
    try expectFailure(
        &.{ "--mode", "typo" },
        error.InvalidValue,
        "invalid value 'typo' for '--mode': expected one of ascii, pixels",
    );
    try expectFailure(
        &.{ "--levels", "256" },
        error.InvalidValue,
        "invalid value '256' for '--levels': expected an integer from 0 to 255",
    );
    for ([_][]const u8{ "0", "-1", "256", "1.5", "x", "" }) |text| {
        try std.testing.expectError(error.InvalidValue, testParse(&.{ "--size", text }));
    }
    for ([_][]const u8{ "0", "-1", "nan", "inf", "1e999", "x", "" }) |text| {
        try std.testing.expectError(error.InvalidValue, testParse(&.{ "--scale", text }));
    }
    for ([_][]const u8{ "-0.1", "nan", "inf" }) |text| {
        try std.testing.expectError(error.InvalidValue, testParse(&.{ "--boost", text }));
    }
    for ([_][]const u8{ "nan", "-inf" }) |text| {
        try std.testing.expectError(error.InvalidValue, testParse(&.{ "--offset", text }));
    }
}

test "PairIterator - normalizes one or two hyphens" {
    var diag: Diagnostic = .{};
    var pairs = PairIterator{
        .argv = &.{ "--preset", "fast", "-crf", "20", "--b:v=5M", "-qp", "-1" },
        .diag = &diag,
    };
    for ([_]Pair{
        .{ .key = "preset", .value = "fast" },
        .{ .key = "crf", .value = "20" },
        .{ .key = "b:v", .value = "5M" },
        .{ .key = "qp", .value = "-1" },
    }) |expected| {
        try std.testing.expectEqualDeep(expected, (try pairs.next()).?);
    }
    try std.testing.expectEqual(null, try pairs.next());
}

test "PairIterator - rejects malformed tokens" {
    var diag: Diagnostic = .{};
    for ([_][]const u8{ "preset", "", "-", "--", "---crf", "--=20" }) |token| {
        var pairs = PairIterator{ .argv = &.{ token, "20" }, .diag = &diag };
        try std.testing.expectError(error.UnexpectedArgument, pairs.next());
        try std.testing.expectEqualStrings(token, diag.value);
    }

    var pairs = PairIterator{ .argv = &.{ "--preset", "fast", "--crf" }, .diag = &diag };
    _ = try pairs.next();
    try std.testing.expectError(error.MissingValue, pairs.next());
    try expectMessage(diag, error.MissingValue, "'--crf' requires a value");
}

test "help - aligns flags and names value types" {
    const Options = struct { color: bool = false, scale: ?f32 = null, mode: enum { a } = .a };
    try std.testing.expectEqualStrings(
        \\  -c, --color        Use color
        \\  -s, --scale <f32>  Scale
        \\      --mode <str>   Mode
        \\
    , comptime help(Options, .{
        .color = .{ .short = 'c', .help = "Use color" },
        .scale = .{ .short = 's', .help = "Scale" },
        .mode = .{ .help = "Mode" },
    }));
}
