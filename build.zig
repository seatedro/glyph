const std = @import("std");
const Module = std.Build.Module;

pub fn build(b: *std.Build) !void {
    const optimize = b.standardOptimizeOption(.{});
    const strip = b.option(bool, "strip", "Omit debug information") orelse false;
    const av_enabled = b.option(bool, "av", "Enable FFmpeg/AV support") orelse true;
    const host = b.graph.host.result;
    const x265_sve = av_enabled and host.cpu.arch == .aarch64 and std.Target.aarch64.featureSetHas(host.cpu.features, .sve);
    const target = b.standardTargetOptions(.{
        .default_target = if (x265_sve) .{ .cpu_model = .baseline } else .{},
    });
    const dep_stb = b.dependency("stb", .{});

    const manifest = try std.zon.parse.fromSlice(struct { version: []const u8 }, b.allocator, @embedFile("build.zig.zon"), null, .{ .ignore_unknown_fields = true });
    const version = try std.SemanticVersion.parse(manifest.version);

    const stb_module = b.addModule("stb", .{
        .root_source_file = b.path("vendor/stb.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    stb_module.addIncludePath(dep_stb.path(""));
    stb_module.addCSourceFile(.{ .file = b.path("vendor/stb.c") });

    var av_module: ?*Module = null;
    if (av_enabled) {
        b.build_root.handle.access("vendor/ffmpeg/build.zig", .{}) catch |err| {
            std.log.err("Cannot read vendor/ffmpeg/build.zig ({s}). Run `git submodule update --init --recursive` or build with `-Dav=false`.", .{@errorName(err)});
            return err;
        };
        const ffmpeg_dep = b.lazyDependency("ffmpeg", .{ .target = target, .optimize = optimize }) orelse return;
        av_module = ffmpeg_dep.module("av");
        switch (target.result.os.tag) {
            .macos => {
                const ffmpeg = ffmpeg_dep.artifact("ffmpeg");
                for (ffmpeg.root_module.include_dirs.items) |dir| {
                    if (dir != .config_header_step) continue;
                    const header = dir.config_header_step;
                    if (header.values.contains("CONFIG_PIC")) header.addValues(.{ .CONFIG_PIC = true });
                }
                for ([_][]const u8{ "CoreFoundation", "CoreMedia", "CoreVideo", "VideoToolbox" }) |framework| {
                    av_module.?.linkFramework(framework, .{});
                }
            },
            .linux => av_module.?.linkSystemLibrary("va", .{}),
            .windows => {
                av_module.?.linkSystemLibrary("ws2_32", .{});
                const x264 = ffmpeg_dep.builder.dependency("libx264", .{ .target = target, .optimize = optimize });
                x264.artifact("x264").addCSourceFile(.{ .file = x264.path("common/win32thread.c") });
            },
            else => {},
        }
    }
    const rescale_module = b.addModule("libglyphrescale", .{
        .root_source_file = b.path("src/rescale.zig"),
        .target = target,
        .optimize = optimize,
    });

    const libglyph = b.addModule("libglyph", .{
        .root_source_file = b.path("src/core.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "stb", .module = stb_module },
            .{ .name = "libglyphrescale", .module = rescale_module },
        },
    });

    const term_module = b.addModule("libglyphterm", .{
        .root_source_file = b.path("src/term.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "libglyph", .module = libglyph },
        },
    });

    var video_module: ?*Module = null;
    if (av_enabled) {
        video_module = b.addModule("libglyphav", .{
            .root_source_file = b.path("src/video.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "stb", .module = stb_module },
                .{ .name = "av", .module = av_module.? },
                .{ .name = "libglyph", .module = libglyph },
                .{ .name = "libglyphterm", .module = term_module },
            },
        });
    }

    const image_module = b.addModule("libglyphimg", .{
        .root_source_file = b.path("src/image.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "stb", .module = stb_module },
            .{ .name = "libglyph", .module = libglyph },
            .{ .name = "libglyphterm", .module = term_module },
            .{ .name = "libglyphrescale", .module = rescale_module },
        },
    });
    if (av_enabled) {
        image_module.addImport("av", av_module.?);
    }

    const opts = b.addOptions();
    opts.addOption(std.SemanticVersion, "version", version);
    opts.addOption(bool, "av", av_enabled);
    const build_options = opts.createModule();

    const main = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
    });
    const tests = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    for ([_]*Module{ main, tests }) |root| {
        root.addImport("build_options", build_options);
        root.addImport("libglyph", libglyph);
        root.addImport("libglyphimg", image_module);
        root.addImport("libglyphterm", term_module);
        if (video_module) |video| root.addImport("libglyphav", video);
    }

    const exe = b.addExecutable(.{ .name = "glyph", .root_module = main });
    b.installArtifact(exe);

    const exe_check = b.addExecutable(.{ .name = "glyph-check", .root_module = main });
    const check_step = b.step("check", "Check the glyph executable");
    check_step.dependOn(&exe_check.step);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_cmd.addArgs(args);
    const run_step = b.step("run", "Run the app");
    run_step.dependOn(&run_cmd.step);

    const args = b.createModule(.{
        .root_source_file = b.path("src/args.zig"),
        .target = target,
        .optimize = optimize,
    });
    const mime = b.createModule(.{
        .root_source_file = b.path("src/mime.zig"),
        .target = target,
        .optimize = optimize,
    });
    const rain = b.addExecutable(.{
        .name = "rain",
        .root_source_file = b.path("bin/rain.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
    });
    rain.root_module.addImport("libglyphterm", term_module);
    rain.root_module.addImport("args", args);
    const install_rain = b.addInstallArtifact(rain, .{});
    b.getInstallStep().dependOn(&install_rain.step);
    const rain_step = b.step("rain", "Build the rain demo executable");
    rain_step.dependOn(&install_rain.step);

    const test_step = b.step("test", "Run unit tests");
    for ([_]?*Module{
        tests, libglyph, image_module, rescale_module,   term_module,
        main,  mime,     args,         rain.root_module, video_module,
    }) |maybe_root| {
        const root = maybe_root orelse continue;
        const unit_tests = b.addTest(.{ .root_module = root });
        test_step.dependOn(&b.addRunArtifact(unit_tests).step);
    }
}
