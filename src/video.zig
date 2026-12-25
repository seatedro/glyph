const std = @import("std");
const builtin = @import("builtin");
const core = @import("libglyph");
const term = @import("libglyphterm");
const ffmpeg = @import("av");
const av = ffmpeg.c;
const Thread = std.Thread;
const Mutex = Thread.Mutex;
const Condition = Thread.Condition;
const log = std.log.scoped(.video);

/// Playback buffers this many seconds of frames, up to max_buffered_frames.
const buffer_seconds = 2;
const max_buffered_frames = 240;

/// Terminal rows playback leaves free for the stats line.
const reserved_rows = 4;

/// Bounded queue between the decoding thread and the rendering thread.
/// Queued frames own a `data` slice allocated with the buffer's allocator.
pub fn FrameBuffer(comptime T: type) type {
    return struct {
        const Self = @This();
        frames: std.ArrayList(T),
        w: usize = 0,
        h: usize = 0,
        channels: usize = 3,
        mutex: Mutex,
        cond: Condition,
        max_size: usize,
        is_finished: bool,
        closed: bool,
        allocator: std.mem.Allocator,
        ready: bool,

        pub fn init(allocator: std.mem.Allocator, max_size: usize) Self {
            return .{
                .frames = std.ArrayList(T).init(allocator),
                .mutex = Mutex{},
                .cond = Condition{},
                .max_size = @max(max_size, 1),
                .is_finished = false,
                .closed = false,
                .allocator = allocator,
                .ready = false,
            };
        }

        /// Frees every frame that was never popped. Both threads must be done with the buffer.
        pub fn deinit(self: *Self) void {
            for (self.frames.items) |frame| {
                self.allocator.free(frame.data);
            }
            self.frames.deinit();
        }

        /// Blocks while the buffer is full. The caller keeps ownership of the frame on error.
        pub fn push(self: *Self, frame: T) error{ Closed, OutOfMemory }!void {
            self.mutex.lock();
            defer self.mutex.unlock();

            while (self.frames.items.len >= self.max_size and !self.closed) {
                self.cond.wait(&self.mutex);
            }
            if (self.closed) return error.Closed;

            try self.frames.append(frame);
            if (self.frames.items.len == self.max_size) {
                self.ready = true;
            }
            self.cond.broadcast();
        }

        /// Blocks while the buffer is empty. Returns null once the buffer is closed, or finished and drained.
        pub fn pop(self: *Self) ?T {
            self.mutex.lock();
            defer self.mutex.unlock();

            while (self.frames.items.len == 0 and !self.is_finished and !self.closed) {
                self.cond.wait(&self.mutex);
            }

            if (self.closed or self.frames.items.len == 0) {
                return null;
            }

            const frame = self.frames.orderedRemove(0);
            self.cond.broadcast();
            return frame;
        }

        /// Producer side: no more frames are coming. Frames already queued can still be popped.
        pub fn setFinished(self: *Self) void {
            self.mutex.lock();
            defer self.mutex.unlock();
            self.is_finished = true;
            self.ready = true;
            self.cond.broadcast();
        }

        /// Cancels both sides: blocked and later calls to push fail, and pop returns null.
        pub fn close(self: *Self) void {
            self.mutex.lock();
            defer self.mutex.unlock();
            self.closed = true;
            self.cond.broadcast();
        }

        /// Blocks until the buffer has filled once, or no more frames are coming.
        pub fn waitUntilReady(self: *Self) void {
            self.mutex.lock();
            defer self.mutex.unlock();
            while (!self.ready and !self.closed) {
                self.cond.wait(&self.mutex);
            }
        }
    };
}

/// Export frame rates above this are rejected instead of duplicating frames without end.
const max_frame_rate = 1000;

/// Largest width or height an export may have. It is also libx264's limit.
const max_dimension = 16384;

/// Browsers slow a GIF down when a frame lasts less than two hundredths of a second.
const min_gif_delay = 2;

/// A jump this long in a stream with discontinuous timestamps is a splice, not a pause.
const max_splice_gap_seconds = 10;

const averror_eof = averrorTag("EOF ");
const averror_invalid_data = averrorTag("INDA");
const averror_again = -@as(c_int, av.EAGAIN);

fn averrorTag(tag: *const [4]u8) c_int {
    return -@as(c_int, @intCast(std.mem.readInt(u32, tag, .little)));
}

/// Logs FFmpeg's reason for a negative return code and turns it into `err`.
fn checkAv(ret: c_int, err: anytype) @TypeOf(err)!void {
    if (ret >= 0) return;
    var buf: [av.AV_ERROR_MAX_STRING_SIZE]u8 = undefined;
    _ = av.av_strerror(ret, &buf, buf.len);
    log.err("{s}: {s}", .{ @errorName(err), std.mem.sliceTo(&buf, 0) });
    return err;
}

fn allocFrame() error{OutOfMemory}!*av.AVFrame {
    return av.av_frame_alloc() orelse error.OutOfMemory;
}

fn freeFrame(frame: *av.AVFrame) void {
    var ptr: ?*av.AVFrame = frame;
    av.av_frame_free(@ptrCast(&ptr));
}

fn isValidRate(rate: av.AVRational) bool {
    return rate.num > 0 and rate.den > 0;
}

fn invert(rate: av.AVRational) av.AVRational {
    return .{ .num = rate.den, .den = rate.num };
}

/// Containers may report an unknown rate as 0/0.
fn streamRate(stream: *const av.AVStream) av.AVRational {
    if (isValidRate(stream.r_frame_rate)) return stream.r_frame_rate;
    if (isValidRate(stream.avg_frame_rate)) return stream.avg_frame_rate;
    return .{ .num = 25, .den = 1 };
}

fn streamFrameRate(stream: *const av.AVStream) f64 {
    const rate = streamRate(stream);
    return @as(f64, @floatFromInt(rate.num)) / @as(f64, @floatFromInt(rate.den));
}

fn validateFrameRate(rate: f64) !f64 {
    if (!std.math.isFinite(rate) or rate <= 0) return error.InvalidFrameRate;
    return rate;
}

/// The nearest fraction in thousandths, or null when the rate is above max_frame_rate.
fn rateToRational(rate: f64) ?av.AVRational {
    if (rate > max_frame_rate) return null;
    const num: u32 = @intFromFloat(@max(@round(rate * 1000), 1));
    const divisor = std.math.gcd(num, 1000);
    return .{ .num = @intCast(num / divisor), .den = @intCast(1000 / divisor) };
}

fn bufferCapacity(frame_rate: f64) usize {
    return @intFromFloat(std.math.clamp(frame_rate * buffer_seconds, 1, max_buffered_frames));
}

fn hasGifExtension(path: []const u8) bool {
    return std.ascii.eqlIgnoreCase(std.fs.path.extension(path), ".gif");
}

fn estimateRemainingSeconds(total_frames: usize, done_frames: usize, elapsed_seconds: f64) usize {
    if (done_frames == 0) return 0;
    const seconds_per_frame = elapsed_seconds / @as(f64, @floatFromInt(done_frames));
    return std.math.lossyCast(usize, seconds_per_frame * @as(f64, @floatFromInt(total_frames -| done_frames)));
}

const Size = struct {
    w: c_int,
    h: c_int,

    /// The frame the ASCII renderer works on: the scaled source, cut to whole blocks.
    fn forRendering(src: Size, scale: f32, block_size: u8) !Size {
        if (block_size == 0) return error.InvalidBlockSize;
        if (!std.math.isFinite(scale) or scale <= 0) return error.InvalidScale;
        return .{
            .w = try scaleToBlocks(src.w, scale, block_size),
            .h = try scaleToBlocks(src.h, scale, block_size),
        };
    }

    /// The encoded frame: the source size, or the rendered size once scaled.
    /// 4:2:0 formats need even dimensions.
    fn forEncoding(src: Size, rendered: Size, scale: f32, even: bool) !Size {
        const base = if (scale == 1.0) src else rendered;
        if (!even) return base;
        if (base.w < 2 or base.h < 2) return error.OutputTooSmall;
        return .{ .w = base.w & ~@as(c_int, 1), .h = base.h & ~@as(c_int, 1) };
    }

    fn scaleToBlocks(len: c_int, scale: f32, block_size: u8) !c_int {
        const scaled = @round(@as(f64, @floatFromInt(len)) / scale);
        if (scaled > max_dimension) return error.OutputTooLarge;
        const blocks = @divFloor(@as(c_int, @intFromFloat(scaled)), block_size);
        if (blocks == 0) return error.OutputTooSmall;
        return blocks * block_size;
    }
};

/// Copies `rows` rows of `row_len` bytes between buffers whose rows may be padded.
fn copyRows(dst: []u8, dst_stride: usize, src: []const u8, src_stride: usize, row_len: usize, rows: usize) void {
    for (0..rows) |y| {
        @memcpy(dst[y * dst_stride ..][0..row_len], src[y * src_stride ..][0..row_len]);
    }
}

fn frameBytes(frame: *const av.AVFrame) []u8 {
    const stride: usize = @intCast(frame.linesize[0]);
    return frame.data[0][0 .. stride * @as(usize, @intCast(frame.height))];
}

/// A tightly packed copy of an RGB24 frame, whose own rows may be padded.
fn packRgb(allocator: std.mem.Allocator, frame: *const av.AVFrame) !core.Image {
    const w: usize = @intCast(frame.width);
    const h: usize = @intCast(frame.height);
    const data = try allocator.alloc(u8, w * h * 3);
    copyRows(data, w * 3, frameBytes(frame), @intCast(frame.linesize[0]), w * 3, h);
    return .{ .data = data, .width = w, .height = h, .channels = 3 };
}

/// Maps source timestamps to output ticks.
const Timeline = struct {
    src_tb: av.AVRational,
    /// One output tick: a frame period when resampling, otherwise the output's time base.
    out_tb: av.AVRational,
    /// Used for frames that carry no duration, in source ticks.
    frame_duration: i64,
    /// Longer jumps are replaced by one frame duration, in source ticks.
    max_gap: i64 = std.math.maxInt(i64),
    start_at_zero: bool,
    first: ?i64 = null,
    last: i64 = 0,
    last_duration: i64 = 0,

    /// Records a decoded frame and returns its source timestamp, which always increases.
    fn stamp(self: *Timeline, pts: i64, duration: i64) i64 {
        const missing = pts == av.AV_NOPTS_VALUE;
        if (self.first == null) {
            self.last = if (missing) 0 else pts;
            self.first = self.last;
        } else if (missing or pts <= self.last or pts -| self.last > self.max_gap) {
            self.last += self.last_duration;
        } else {
            self.last = pts;
        }
        self.last_duration = if (duration > 0) duration else self.frame_duration;
        return self.last;
    }

    fn tick(self: *const Timeline, pts: i64) i64 {
        const first = self.first orelse return 0;
        const base = if (self.start_at_zero) 0 else av.av_rescale_q(first, self.src_tb, self.out_tb);
        return base + av.av_rescale_q(pts - first, self.src_tb, self.out_tb);
    }

    fn endTick(self: *const Timeline) i64 {
        return self.tick(self.last + self.last_duration);
    }
};

/// AVCOL_SPC_* and SWS_CS_* share values. Untagged video follows the usual SD/HD split.
fn swsColorspace(colorspace: av.enum_AVColorSpace, height: c_int) c_int {
    return switch (colorspace) {
        av.AVCOL_SPC_BT709 => av.SWS_CS_ITU709,
        av.AVCOL_SPC_FCC => av.SWS_CS_FCC,
        av.AVCOL_SPC_BT470BG, av.AVCOL_SPC_SMPTE170M => av.SWS_CS_ITU601,
        av.AVCOL_SPC_SMPTE240M => av.SWS_CS_SMPTE240M,
        av.AVCOL_SPC_BT2020_NCL, av.AVCOL_SPC_BT2020_CL => av.SWS_CS_BT2020,
        else => if (height > 576) av.SWS_CS_ITU709 else av.SWS_CS_ITU601,
    };
}

fn isFullRange(frame: *const av.AVFrame) bool {
    return switch (frame.format) {
        av.AV_PIX_FMT_YUVJ420P, av.AV_PIX_FMT_YUVJ422P, av.AV_PIX_FMT_YUVJ444P, av.AV_PIX_FMT_YUVJ440P, av.AV_PIX_FMT_YUVJ411P => true,
        else => frame.color_range == av.AVCOL_RANGE_JPEG,
    };
}

/// Converts between frames, rebuilding the conversion when the source format changes mid-stream.
const Scaler = struct {
    const Source = struct { w: c_int, h: c_int, format: c_int, colorspace: c_int, full_range: bool };

    ctx: ?*av.struct_SwsContext = null,
    source: ?Source = null,

    fn deinit(self: *Scaler) void {
        av.sws_freeContext(self.ctx);
    }

    fn convert(self: *Scaler, src: *const av.AVFrame, dst: *av.AVFrame) !void {
        // Encoders and filters may still hold a reference to the last picture.
        try checkAv(av.av_frame_make_writable(dst), error.FailedToAllocFrameBuf);

        const source: Source = .{
            .w = src.width,
            .h = src.height,
            .format = src.format,
            .colorspace = swsColorspace(src.colorspace, src.height),
            .full_range = isFullRange(src),
        };
        if (self.source == null or !std.meta.eql(self.source.?, source)) {
            self.source = null;
            self.ctx = av.sws_getCachedContext(
                self.ctx,
                src.width,
                src.height,
                src.format,
                dst.width,
                dst.height,
                dst.format,
                av.SWS_BILINEAR,
                null,
                null,
                null,
            ) orelse return error.FailedToCreateScaler;
            // Fails harmlessly when neither side is YUV.
            _ = av.sws_setColorspaceDetails(
                self.ctx,
                av.sws_getCoefficients(source.colorspace),
                @intFromBool(source.full_range),
                av.sws_getCoefficients(swsColorspace(dst.colorspace, dst.height)),
                @intFromBool(isFullRange(dst)),
                0,
                1 << 16,
                1 << 16,
            );
            self.source = source;
        }

        try checkAv(av.sws_scale(
            self.ctx,
            &src.data,
            &src.linesize,
            0,
            src.height,
            &dst.data,
            &dst.linesize,
        ), error.FailedToScaleFrame);
    }
};

const GifFilter = struct {
    graph: *av.AVFilterGraph,
    src: *av.AVFilterContext,
    sink: *av.AVFilterContext,

    fn init(src_w: c_int, src_h: c_int, dst_w: c_int, dst_h: c_int) !GifFilter {
        const graph = av.avfilter_graph_alloc();
        if (graph == null) return error.FailedToCreateOutputCtx;

        const buffersrc = av.avfilter_get_by_name("buffer");
        const buffersink = av.avfilter_get_by_name("buffersink");
        if (buffersrc == null or buffersink == null) return error.FailedToCreateOutputCtx;

        var args_buf: [128]u8 = undefined;
        const args_str = try std.fmt.bufPrintZ(
            &args_buf,
            "video_size={d}x{d}:pix_fmt={d}:time_base=1/100:pixel_aspect=1/1",
            .{ src_w, src_h, @as(c_int, av.AV_PIX_FMT_RGB24) },
        );

        var src_ctx_ptr: ?*av.AVFilterContext = null;
        if (av.avfilter_graph_create_filter(&src_ctx_ptr, buffersrc, "in", args_str.ptr, null, graph) < 0) {
            av.avfilter_graph_free(@constCast(@ptrCast(&graph)));
            return error.FailedToCreateOutputCtx;
        }

        var sink_ctx_ptr: ?*av.AVFilterContext = null;
        if (av.avfilter_graph_create_filter(&sink_ctx_ptr, buffersink, "out", null, null, graph) < 0) {
            av.avfilter_graph_free(@constCast(@ptrCast(&graph)));
            return error.FailedToCreateOutputCtx;
        }

        var graph_desc_buf: [256]u8 = undefined;
        const graph_desc = try std.fmt.bufPrintZ(
            &graph_desc_buf,
            "[in]scale={d}:{d}:flags=lanczos,split[s0][s1];[s0]palettegen=stats_mode=single[p];[s1][p]paletteuse=dither=sierra2_4a:new=1[out]",
            .{ dst_w, dst_h },
        );

        const inputs = av.avfilter_inout_alloc();
        const outputs = av.avfilter_inout_alloc();
        if (inputs == null or outputs == null) {
            av.avfilter_inout_free(@constCast(@ptrCast(&inputs)));
            av.avfilter_inout_free(@constCast(@ptrCast(&outputs)));
            av.avfilter_graph_free(@constCast(@ptrCast(&graph)));
            return error.FailedToCreateOutputCtx;
        }
        defer av.avfilter_inout_free(@constCast(@ptrCast(&inputs)));
        defer av.avfilter_inout_free(@constCast(@ptrCast(&outputs)));

        outputs.*.name = av.av_strdup("in");
        outputs.*.filter_ctx = src_ctx_ptr;
        outputs.*.pad_idx = 0;
        outputs.*.next = null;

        inputs.*.name = av.av_strdup("out");
        inputs.*.filter_ctx = sink_ctx_ptr;
        inputs.*.pad_idx = 0;
        inputs.*.next = null;

        if (av.avfilter_graph_parse_ptr(graph, graph_desc.ptr, @constCast(@ptrCast(&inputs)), @constCast(@ptrCast(&outputs)), null) < 0) {
            av.avfilter_graph_free(@constCast(@ptrCast(&graph)));
            return error.FailedToCreateOutputCtx;
        }
        if (av.avfilter_graph_config(graph, null) < 0) {
            av.avfilter_graph_free(@constCast(@ptrCast(&graph)));
            return error.FailedToCreateOutputCtx;
        }

        return .{ .graph = graph, .src = src_ctx_ptr.?, .sink = sink_ctx_ptr.? };
    }

    fn deinit(self: *GifFilter) void {
        var g: ?*av.AVFilterGraph = self.graph;
        av.avfilter_graph_free(@constCast(@ptrCast(&g)));
        self.* = undefined;
    }
};

fn openInputVideo(path: []const u8) !*av.AVFormatContext {
    var fmt_ctx: ?*av.AVFormatContext = null;
    if (av.avformat_open_input(
        &fmt_ctx,
        path.ptr,
        null,
        null,
    ) < 0) {
        return error.FailedToOpenInputVideo;
    }
    if (av.avformat_find_stream_info(fmt_ctx, null) < 0) {
        return error.FailedToFindStreamInfo;
    }
    return fmt_ctx.?;
}

const AVStream = struct {
    stream: *av.AVStream,
    index: c_int,
};
fn openVideoStream(fmt_ctx: *av.AVFormatContext) !AVStream {
    const index = av.av_find_best_stream(
        fmt_ctx,
        av.AVMEDIA_TYPE_VIDEO,
        -1,
        -1,
        null,
        0,
    );
    if (index < 0) {
        return error.VideoStreamNotFound;
    }

    return .{
        .stream = fmt_ctx.streams[@intCast(index)],
        .index = index,
    };
}

fn createDecoder(stream: *av.AVStream) !*av.AVCodecContext {
    const decoder = av.avcodec_find_decoder(
        stream.codecpar.*.codec_id,
    ) orelse {
        return error.DecoderNotFound;
    };
    const codex_ctx = av.avcodec_alloc_context3(decoder);
    if (codex_ctx == null) {
        return error.FailedToAllocCodecCtx;
    }
    if (av.avcodec_parameters_to_context(
        codex_ctx,
        stream.codecpar,
    ) < 0) {
        return error.FailedToSetCodecParams;
    }
    codex_ctx.*.pkt_timebase = stream.time_base;
    if (av.avcodec_open2(
        codex_ctx,
        decoder,
        null,
    ) < 0) {
        return error.FailedToOpenEncoder;
    }

    return codex_ctx;
}

fn setEncoderOption(enc_ctx: *av.AVCodecContext, key: []const u8, value: []const u8) bool {
    var opt: ?*const av.AVOption = null;

    opt = av.av_opt_find(@ptrCast(enc_ctx), key.ptr, null, 0, 0);
    if (opt != null) {
        if (av.av_opt_set(enc_ctx, key.ptr, value.ptr, 0) >= 0) {
            return true;
        }
    }

    if (enc_ctx.*.priv_data != null) {
        opt = av.av_opt_find(enc_ctx.*.priv_data, key.ptr, null, 0, 0);
        if (opt != null) {
            if (av.av_opt_set(enc_ctx.*.priv_data, key.ptr, value.ptr, 0) >= 0) {
                return true;
            }
        }
    }

    return false;
}

/// Used when the container takes them, best first.
const preferred_encoders = [_][:0]const u8{ "libx265", "libx264", "h264_nvenc", "h264_videotoolbox", "mpeg4" };

fn hasName(name: [*c]const u8, comptime names: []const []const u8) bool {
    if (name == null) return false;
    inline for (names) |n| {
        if (std.mem.eql(u8, std.mem.span(name), n)) return true;
    }
    return false;
}

fn outputFormat(path: []const u8) !*const av.AVOutputFormat {
    const format = av.av_guess_format(null, path.ptr, null) orelse {
        log.err("no video container matches {s}", .{path});
        return error.UnsupportedOutputFormat;
    };
    if (hasName(format.*.name, &.{ "image2", "ico", "webp" })) {
        log.err("{s} is a still image; video needs a video or .gif output", .{path});
        return error.StillImageOutput;
    }
    return format;
}

const EncoderChoice = struct {
    codec: *const av.AVCodec,
    /// Picked for the container, so its default bitrate is ours to improve.
    is_container_default: bool = false,
};

fn chooseEncoder(format: *const av.AVOutputFormat, args: core.CoreParams) !EncoderChoice {
    if (args.codec) |name| {
        if (std.mem.endsWith(u8, name, "_vaapi")) {
            log.err("{s} needs a hardware frames context, which glyph does not set up", .{name});
            return error.VaapiNotSupported;
        }
        const codec = av.avcodec_find_encoder_by_name(name.ptr) orelse return error.EncoderNotFound;
        if (av.avformat_query_codec(format, codec.*.id, av.FF_COMPLIANCE_NORMAL) == 0) {
            log.err("{s} files cannot hold {s} video", .{ format.name, name });
            return error.CodecNotSupportedByContainer;
        }
        return .{ .codec = codec };
    }

    // The AVI muxer accepts H.264 and H.265, but few players can read the result.
    if (!hasName(format.name, &.{"avi"})) {
        for (preferred_encoders) |name| {
            const codec = av.avcodec_find_encoder_by_name(name.ptr) orelse continue;
            // The MPEG-TS muxer publishes no codec list.
            if (hasName(format.name, &.{"mpegts"}) or
                av.avformat_query_codec(format, codec.*.id, av.FF_COMPLIANCE_NORMAL) == 1)
            {
                return .{ .codec = codec };
            }
        }
    }

    const id = av.av_guess_codec(format, null, args.output.?.ptr, null, av.AVMEDIA_TYPE_VIDEO);
    const codec: ?*const av.AVCodec = av.avcodec_find_encoder(id);
    // Without a software encoder FFmpeg offers hardware ones, which need a device glyph does not set up.
    if (codec == null or (codec.?.capabilities & av.AV_CODEC_CAP_HARDWARE) != 0) {
        log.err("this build has no {s} encoder for {s} files", .{ av.avcodec_get_name(id), format.name });
        return error.EncoderNotFound;
    }
    return .{ .codec = codec.?, .is_container_default = true };
}

const OutputRate = struct {
    rate: av.AVRational,
    /// Resample to exactly `rate`, dropping and repeating frames.
    fixed: bool,
};

fn chooseOutputRate(
    stream: *const av.AVStream,
    format: *const av.AVOutputFormat,
    codec: *const av.AVCodec,
    requested: ?f32,
) !OutputRate {
    const is_gif = codec.id == av.AV_CODEC_ID_GIF;
    var rate = streamRate(stream);
    if (requested) |r| {
        rate = rateToRational(try validateFrameRate(r)) orelse {
            log.err("--frame_rate {d} is above the export limit of {d}", .{ r, max_frame_rate });
            return error.InvalidFrameRate;
        };
        if (is_gif and rate.num > rate.den * (100 / min_gif_delay)) {
            std.debug.print("warning: GIF output is limited to {d} fps\n", .{100 / min_gif_delay});
            rate = .{ .num = 100 / min_gif_delay, .den = 1 };
        }
    }

    // AVI and Ogg count frames instead of storing timestamps, and MPEG-1/2 only allow certain rates.
    const needs_fixed_rate = codec.supported_framerates != null or hasName(format.name, &.{ "avi", "ogg", "ogv" });
    if (requested == null and needs_fixed_rate and
        rate.num > rate.den *| 120 and isValidRate(stream.avg_frame_rate))
    {
        // Variable-rate streams report their timestamp resolution as r_frame_rate.
        rate = stream.avg_frame_rate;
    }
    if (codec.supported_framerates != null) {
        // The list also holds slower rates that the encoder only opens in a nonstandard mode.
        if (@as(i64, rate.num) * 1001 < @as(i64, rate.den) * 24000) rate = .{ .num = 24000, .den = 1001 };
        rate = codec.supported_framerates[@intCast(av.av_find_nearest_q_idx(rate, codec.supported_framerates))];
    }
    return .{ .rate = rate, .fixed = requested != null or needs_fixed_rate };
}

fn createEncoder(
    stream: *const av.AVStream,
    format: *const av.AVOutputFormat,
    choice: EncoderChoice,
    size: Size,
    output_rate: OutputRate,
    args: core.CoreParams,
) !*av.AVCodecContext {
    var enc_ctx: *av.AVCodecContext = av.avcodec_alloc_context3(choice.codec) orelse return error.FailedToAllocCodecCtx;
    errdefer av.avcodec_free_context(@ptrCast(&enc_ctx));

    enc_ctx.width = size.w;
    enc_ctx.height = size.h;
    enc_ctx.framerate = output_rate.rate;
    enc_ctx.flags |= av.AV_CODEC_FLAG_FRAME_DURATION;

    if (choice.codec.id == av.AV_CODEC_ID_GIF) {
        // Use PAL8 (palettized) for gif encoder together with paletteuse filter output.
        enc_ctx.pix_fmt = av.AV_PIX_FMT_PAL8;
        enc_ctx.time_base = .{ .num = 1, .den = 100 };
    } else {
        enc_ctx.pix_fmt = av.AV_PIX_FMT_YUV420P;
        enc_ctx.colorspace = @intCast(swsColorspace(av.AVCOL_SPC_UNSPECIFIED, size.h));
        enc_ctx.color_range = av.AVCOL_RANGE_MPEG;
        enc_ctx.gop_size = 10;
        enc_ctx.max_b_frames = if (hasName(format.name, &.{"avi"})) 0 else 1;
        if ((format.flags & av.AVFMT_GLOBALHEADER) != 0) {
            enc_ctx.flags |= av.AV_CODEC_FLAG_GLOBAL_HEADER;
        }

        enc_ctx.time_base = stream.time_base;
        if (hasName(choice.codec.name, &.{"mpeg4"})) {
            enc_ctx.time_base = .{ .num = 1, .den = 25000 };
        } else if (hasName(choice.codec.name, &.{ "h264_nvenc", "hevc_nvenc" })) {
            enc_ctx.time_base = .{ .num = 1, .den = 90000 };
            enc_ctx.max_b_frames = 0;
            const low_latency = [_][2][:0]const u8{
                .{ "preset", "p7" }, .{ "tune", "ll" }, .{ "delay", "0" }, .{ "zerolatency", "1" },
            };
            for (low_latency) |opt| {
                if (!setEncoderOption(enc_ctx, opt[0], opt[1])) log.warn("NVENC rejected {s}={s}", .{ opt[0], opt[1] });
            }
        }
        if (output_rate.fixed) enc_ctx.time_base = invert(output_rate.rate);

        // These encoders default to 200 kb/s, which is unreadable for ASCII art.
        if (choice.is_container_default and !args.ffmpeg_options.contains("b")) {
            const quality: ?c_int = switch (choice.codec.id) {
                av.AV_CODEC_ID_MPEG4, av.AV_CODEC_ID_MPEG1VIDEO, av.AV_CODEC_ID_MPEG2VIDEO => 3,
                av.AV_CODEC_ID_THEORA => 7,
                else => null,
            };
            if (quality) |q| {
                enc_ctx.flags |= av.AV_CODEC_FLAG_QSCALE;
                enc_ctx.global_quality = q * av.FF_QP2LAMBDA;
            }
        }
    }

    var it = args.ffmpeg_options.iterator();
    while (it.next()) |entry| {
        const k = entry.key_ptr.*;
        const v = entry.value_ptr.*;
        if (!setEncoderOption(enc_ctx, k, v)) {
            log.warn("Failed to set FFmpeg option: {s}={s}", .{ k, v });
        }
    }

    try checkAv(av.avcodec_open2(enc_ctx, choice.codec, null), error.FailedToOpenEncoder);
    return enc_ctx;
}

const OutputContext = struct {
    ctx: *av.AVFormatContext,
    enc_ctx: *av.AVCodecContext,
    video_stream: *av.AVStream,
    audio_stream: ?*av.AVStream,

    /// Sends one frame, or null to flush, and writes every packet that is ready.
    fn encode(self: *const OutputContext, frame: ?*av.AVFrame) !void {
        try checkAv(av.avcodec_send_frame(self.enc_ctx, frame), error.FailedToEncodeFrame);

        var packet = av.av_packet_alloc() orelse return error.OutOfMemory;
        defer av.av_packet_free(@ptrCast(&packet));
        while (true) {
            const ret = av.avcodec_receive_packet(self.enc_ctx, packet);
            if (ret == averror_again or ret == averror_eof) return;
            try checkAv(ret, error.FailedToEncodeFrame);

            packet.*.stream_index = self.video_stream.index;
            av.av_packet_rescale_ts(packet, self.enc_ctx.time_base, self.video_stream.time_base);
            try checkAv(av.av_interleaved_write_frame(self.ctx, packet), error.FailedToWriteVideoPacket);
        }
    }

    fn writeAudio(self: *const OutputContext, packet: *av.AVPacket, src_tb: av.AVRational) !void {
        const stream = self.audio_stream.?;
        packet.stream_index = stream.index;
        av.av_packet_rescale_ts(packet, src_tb, stream.time_base);
        try checkAv(av.av_interleaved_write_frame(self.ctx, packet), error.FailedToWriteAudioPacket);
    }

    /// Writes the trailer and releases the file, even when one of the steps fails.
    fn finish(self: *const OutputContext) !void {
        defer av.avformat_free_context(self.ctx);
        const trailer = av.av_write_trailer(self.ctx);
        const closed = av.avio_closep(&self.ctx.pb);
        try checkAv(trailer, error.FailedToWriteTrailer);
        try checkAv(closed, error.FailedToCloseOutputFile);
    }
};

fn createOutputCtx(
    output_path: []const u8,
    format: *const av.AVOutputFormat,
    enc_ctx: *av.AVCodecContext,
    audio_stream: ?*av.AVStream,
) !OutputContext {
    var maybe_ctx: ?*av.AVFormatContext = null;
    try checkAv(av.avformat_alloc_output_context2(&maybe_ctx, format, null, output_path.ptr), error.FailedToCreateOutputCtx);
    const ctx = maybe_ctx.?;
    errdefer av.avformat_free_context(ctx);

    const video_stream: *av.AVStream = av.avformat_new_stream(ctx, null) orelse return error.FailedToCreateNewStream;
    try checkAv(av.avcodec_parameters_from_context(video_stream.codecpar, enc_ctx), error.FailedToSetCodecParams);
    video_stream.time_base = enc_ctx.time_base;
    video_stream.avg_frame_rate = enc_ctx.framerate;

    var audio_out_stream: ?*av.AVStream = null;
    if (audio_stream) |as| {
        const out: *av.AVStream = av.avformat_new_stream(ctx, null) orelse return error.FailedToCreateAudioStream;
        try checkAv(av.avcodec_parameters_copy(out.codecpar, as.codecpar), error.FailedToCopyAudioCodecParams);
        // The tag belongs to the input container. Zero lets the muxer choose its own.
        out.codecpar.*.codec_tag = 0;
        out.time_base = as.time_base;
        audio_out_stream = out;
    }

    try checkAv(av.avio_open(&ctx.pb, output_path.ptr, av.AVIO_FLAG_WRITE), error.FailedToOpenOutputFile);
    errdefer _ = av.avio_closep(&ctx.pb);
    try checkAv(av.avformat_write_header(ctx, null), error.FailedToWriteHeader);

    return .{ .ctx = ctx, .enc_ctx = enc_ctx, .video_stream = video_stream, .audio_stream = audio_out_stream };
}

fn openAudioStream(fmt_ctx: *av.AVFormatContext) !AVStream {
    const index = av.av_find_best_stream(
        fmt_ctx,
        av.AVMEDIA_TYPE_AUDIO,
        -1,
        -1,
        null,
        0,
    );
    if (index < 0) {
        return error.AudioStreamNotFound;
    }

    return .{
        .stream = fmt_ctx.streams[@intCast(index)],
        .index = index,
    };
}

/// A decoded frame waiting to be drawn, with its place on the playback clock.
const PlaybackFrame = struct {
    data: []u8,
    width: usize,
    height: usize,
    start_ns: i64,
    end_ns: i64,
};

pub fn processVideo(allocator: std.mem.Allocator, args: core.CoreParams) !void {
    var input_ctx = try openInputVideo(args.input);
    defer av.avformat_close_input(@ptrCast(&input_ctx));

    const stream_info = try openVideoStream(input_ctx);
    var dec_ctx = try createDecoder(stream_info.stream);
    defer av.avcodec_free_context(@ptrCast(&dec_ctx));
    if (dec_ctx.width <= 0 or dec_ctx.height <= 0) return error.InvalidVideoDimensions;

    const input_frame_rate = streamFrameRate(stream_info.stream);
    const target_frame_rate = try validateFrameRate(args.frame_rate orelse input_frame_rate);
    log.info("fps_in={d:.2} fps_out={d:.2}", .{ input_frame_rate, target_frame_rate });

    const input: Input = .{ .ctx = input_ctx, .video = stream_info, .dec_ctx = dec_ctx };
    if (args.output) |output_path| {
        try exportVideo(allocator, input, output_path, args);
    } else {
        try playVideo(allocator, input, target_frame_rate, args);
    }
}

fn exportVideo(allocator: std.mem.Allocator, source: Input, output_path: []const u8, args: core.CoreParams) !void {
    var input = source;
    const stream = input.video.stream;
    const format = try outputFormat(output_path);
    const is_gif = hasGifExtension(output_path);

    const src_size: Size = .{ .w = input.dec_ctx.width, .h = input.dec_ctx.height };
    const render_size, const encoded_size = exportSizes(src_size, args, !is_gif) catch |err| {
        log.err("a {d}x{d} video at --scale {d} must fill at least one {d}-pixel block and stay within {d} pixels per side", .{ src_size.w, src_size.h, args.scale, args.block_size, max_dimension });
        return err;
    };

    const choice = try chooseEncoder(format, args);
    const output_rate = try chooseOutputRate(stream, format, choice.codec, args.frame_rate);
    var enc_ctx = try createEncoder(stream, format, choice, encoded_size, output_rate, args);
    defer av.avcodec_free_context(@ptrCast(&enc_ctx));

    if (args.keep_audio) {
        if (is_gif) {
            std.debug.print("warning: GIF cannot hold audio, ignoring --keep_audio\n", .{});
        } else {
            input.audio = openAudioStream(input.ctx) catch |err| switch (err) {
                error.AudioStreamNotFound => blk: {
                    log.info("No audio stream; continue without audio", .{});
                    break :blk null;
                },
            };
        }
    }

    const output = try createOutputCtx(output_path, format, enc_ctx, if (input.audio) |audio| audio.stream else null);
    const exported = exportFrames(allocator, input, &output, render_size, output_rate, args);
    // Finish even after an error, so that whatever was written stays playable.
    const finished = output.finish();
    try exported;
    try finished;
}

fn exportSizes(src: Size, args: core.CoreParams, even: bool) !struct { Size, Size } {
    const rendered = try src.forRendering(args.scale, args.block_size);
    return .{ rendered, try src.forEncoding(rendered, args.scale, even) };
}

fn exportFrames(
    allocator: std.mem.Allocator,
    input: Input,
    output: *const OutputContext,
    render_size: Size,
    output_rate: OutputRate,
    args: core.CoreParams,
) !void {
    const enc_ctx = output.enc_ctx;
    const is_gif = enc_ctx.codec_id == av.AV_CODEC_ID_GIF;

    var target: FileTarget = .{
        .allocator = allocator,
        .args = args,
        .output = output,
        .tick_tb = if (output_rate.fixed) invert(output_rate.rate) else enc_ctx.time_base,
        // A GIF frame can simply last longer.
        .repeat = output_rate.fixed and !is_gif,
        .frame = try allocFrame(),
    };
    defer target.deinit();
    if (is_gif) {
        target.gif = try GifFilter.init(render_size.w, render_size.h, enc_ctx.width, enc_ctx.height);
    } else {
        target.frame.format = enc_ctx.pix_fmt;
        target.frame.width = enc_ctx.width;
        target.frame.height = enc_ctx.height;
        target.frame.colorspace = enc_ctx.colorspace;
        target.frame.color_range = enc_ctx.color_range;
        try checkAv(av.av_frame_get_buffer(target.frame, 0), error.FailedToAllocFrameBuf);
    }

    try producerTask(input, .{ .file = &target }, render_size, .{
        .src_tb = input.video.stream.time_base,
        .out_tb = target.tick_tb,
        .frame_duration = frameDuration(input.video.stream),
        .start_at_zero = is_gif,
    }, if (is_gif and !output_rate.fixed) min_gif_delay else 1);
    try target.flush();
}

fn playVideo(allocator: std.mem.Allocator, input: Input, frame_rate: f64, args: core.CoreParams) !void {
    var t = try term.init(allocator, args.ascii_chars);
    defer t.deinit();

    const view: term.TermSize = .{ .w = t.size.w, .h = t.size.h -| reserved_rows };
    if (view.w == 0 or view.h == 0) {
        log.err("terminal is {d}x{d}, video playback needs at least 1 column and {d} rows", .{ t.size.w, t.size.h, reserved_rows + 1 });
        return error.TerminalTooSmall;
    }

    var frame_buf = FrameBuffer(PlaybackFrame).init(allocator, bufferCapacity(frame_rate));
    defer frame_buf.deinit();

    const stream = input.video.stream;
    var timeline: Timeline = .{
        .src_tb = stream.time_base,
        .out_tb = stream.time_base,
        .frame_duration = frameDuration(stream),
        .start_at_zero = true,
    };
    if ((input.ctx.iformat.*.flags & av.AVFMT_TS_DISCONT) != 0) {
        timeline.max_gap = av.av_rescale_q(max_splice_gap_seconds, .{ .num = 1, .den = 1 }, stream.time_base);
    }
    if (args.frame_rate != null) {
        if (rateToRational(frame_rate)) |rate| timeline.out_tb = invert(rate);
    }

    var producer_error: ?anyerror = null;
    const target: TerminalTarget = .{ .allocator = allocator, .frame_buf = &frame_buf, .view = view, .tick_tb = timeline.out_tb };
    const producer = try std.Thread.spawn(.{}, playbackTask, .{ input, target, timeline, &producer_error });

    const played = renderFrames(allocator, &frame_buf, &t, input.dec_ctx, view, args);
    // Closing unblocks the producer before it is joined.
    frame_buf.close();
    producer.join();
    try played;
    if (producer_error) |err| return err;
}

fn playbackTask(input: Input, target: TerminalTarget, timeline: Timeline, result: *?anyerror) void {
    defer target.frame_buf.setFinished();
    const size: Size = .{ .w = input.dec_ctx.width, .h = input.dec_ctx.height };
    producerTask(input, .{ .terminal = target }, size, timeline, 1) catch |err| {
        // Closed means the consumer has stopped, so there is nothing left to do.
        if (err != error.Closed) result.* = err;
    };
}

/// Draws queued frames on time until the queue ends.
fn renderFrames(
    allocator: std.mem.Allocator,
    frame_buf: *FrameBuffer(PlaybackFrame),
    t: *term,
    dec_ctx: *const av.AVCodecContext,
    view: term.TermSize,
    args: core.CoreParams,
) !void {
    frame_buf.waitUntilReady();

    var processed_frames: usize = 0;
    const start_time = std.time.nanoTimestamp();
    var end_time = start_time;
    t.stats = .{
        .original_w = @intCast(dec_ctx.width),
        .original_h = @intCast(dec_ctx.height),
        .new_w = view.w,
        .new_h = view.h,
    };
    try t.enableAsciiMode();
    defer t.disableAsciiMode() catch {};

    while (frame_buf.pop()) |f| {
        defer allocator.free(f.data);

        // When rendering lags behind, frames are drawn as soon as they are ready.
        const target_time = start_time + f.start_ns;
        end_time = start_time + f.end_ns;
        sleepUntil(target_time);

        const post_sleep_time = std.time.nanoTimestamp();
        // Count the time this frame stays on screen, so the first frame has a rate too.
        const elapsed_seconds = @as(f32, @floatFromInt(post_sleep_time - start_time + f.end_ns - f.start_ns)) / 1e9;
        processed_frames += 1;
        t.stats.frame_count = processed_frames;
        t.stats.fps = @as(f32, @floatFromInt(processed_frames)) / elapsed_seconds;
        t.stats.frame_delay = @as(i64, @intCast(post_sleep_time - target_time));

        const img: core.Image = .{ .data = f.data, .width = f.width, .height = f.height, .channels = 3 };
        const adjusted_data = if (args.auto_adjust) try core.autoBrightnessContrast(allocator, img, 1.0) else f.data;
        defer if (args.auto_adjust) allocator.free(adjusted_data);

        try t.renderAsciiArt(.{
            .img = adjusted_data,
            .width = f.width,
            .height = f.height,
            .channels = 3,
            .color = args.color,
            .invert = args.invert_color,
        });
    }
    sleepUntil(end_time);

    const frame_count = t.stats.frame_count orelse {
        log.warn("no video frames were decoded", .{});
        return;
    };
    const avg_time = t.stats.total_time.? / @as(u128, frame_count);
    t.stats.avg_frame_time = avg_time;
    std.debug.print("Average time for loop: {d}ms\n", .{t.stats.avg_frame_time.? / 1_000_000});
    std.debug.print("Total Time rendering: {d}ms\n", .{@divFloor((std.time.nanoTimestamp() - start_time), 1_000_000)});
}

fn sleepUntil(time: i128) void {
    const remaining = time - std.time.nanoTimestamp();
    if (remaining > 0) std.time.sleep(@intCast(remaining));
}

const Input = struct {
    ctx: *av.AVFormatContext,
    video: AVStream,
    audio: ?AVStream = null,
    dec_ctx: *av.AVCodecContext,
};

/// One frame period in the stream's time base.
fn frameDuration(stream: *const av.AVStream) i64 {
    return @max(av.av_rescale_q(1, invert(streamRate(stream)), stream.time_base), 1);
}

const Target = union(enum) {
    file: *FileTarget,
    terminal: TerminalTarget,

    fn write(self: Target, rgb: *av.AVFrame, start: i64, end: i64) !void {
        switch (self) {
            .file => |file| try file.write(rgb, start, end),
            .terminal => |terminal| try terminal.write(rgb, start, end),
        }
    }
};

const TerminalTarget = struct {
    allocator: std.mem.Allocator,
    frame_buf: *FrameBuffer(PlaybackFrame),
    view: term.TermSize,
    tick_tb: av.AVRational,

    fn write(self: TerminalTarget, rgb: *av.AVFrame, start: i64, end: i64) !void {
        const img = try packRgb(self.allocator, rgb);
        defer self.allocator.free(img.data);
        const resized = try core.resizeImage(self.allocator, img, self.view.w, self.view.h);
        errdefer self.allocator.free(resized.data);

        const ns: av.AVRational = .{ .num = 1, .den = 1_000_000_000 };
        try self.frame_buf.push(.{
            .data = resized.data,
            .width = resized.width,
            .height = resized.height,
            .start_ns = av.av_rescale_q(start, self.tick_tb, ns),
            .end_ns = av.av_rescale_q(end, self.tick_tb, ns),
        });
    }
};

const FileTarget = struct {
    allocator: std.mem.Allocator,
    args: core.CoreParams,
    output: *const OutputContext,
    tick_tb: av.AVRational,
    /// Encode a picture once per tick instead of once with a longer duration.
    repeat: bool,
    /// The picture in the encoder's format, or a paletted one from the GIF filter.
    frame: *av.AVFrame,
    scaler: Scaler = .{},
    gif: ?GifFilter = null,

    fn deinit(self: *FileTarget) void {
        if (self.gif) |*gif| gif.deinit();
        self.scaler.deinit();
        freeFrame(self.frame);
    }

    fn write(self: *FileTarget, rgb: *av.AVFrame, start: i64, end: i64) !void {
        const enc_ctx = self.output.enc_ctx;
        try convertFrameToAscii(self.allocator, rgb, self.args);

        if (self.gif) |gif| {
            rgb.pts = av.av_rescale_q(start, self.tick_tb, enc_ctx.time_base);
            const delay = av.av_rescale_q(end, self.tick_tb, enc_ctx.time_base) - rgb.pts;
            // The muxer times each frame by the next one, so only the last delay needs setting.
            _ = av.av_opt_set_int(self.output.ctx.priv_data, "final_delay", std.math.clamp(delay, min_gif_delay, std.math.maxInt(u16)), 0);
            try checkAv(av.av_buffersrc_write_frame(gif.src, rgb), error.FailedToFeedFilterGraph);
            return self.encodeFiltered(gif);
        }

        try self.scaler.convert(rgb, self.frame);
        self.frame.duration = if (self.repeat) 1 else end - start;
        self.frame.pts = start;
        while (self.frame.pts < end) : (self.frame.pts += self.frame.duration) {
            try self.output.encode(self.frame);
        }
    }

    fn encodeFiltered(self: *FileTarget, gif: GifFilter) !void {
        while (true) {
            const ret = av.av_buffersink_get_frame(gif.sink, self.frame);
            if (ret == averror_again or ret == averror_eof) return;
            try checkAv(ret, error.FailedToFilterFrame);
            defer av.av_frame_unref(self.frame);
            self.frame.pts = av.av_rescale_q(self.frame.pts, av.av_buffersink_get_time_base(gif.sink), self.output.enc_ctx.time_base);
            try self.output.encode(self.frame);
        }
    }

    /// Drains the filter and the encoder once every frame is written.
    fn flush(self: *FileTarget) !void {
        if (self.gif) |gif| {
            try checkAv(av.av_buffersrc_write_frame(gif.src, null), error.FailedToFeedFilterGraph);
            try self.encodeFiltered(gif);
        }
        try self.output.encode(null);
    }
};

/// Puts decoded frames on the output timeline. Each frame is held until the next one arrives,
/// because only then is it known how long it lasts.
const FramePacer = struct {
    target: Target,
    timeline: Timeline,
    /// Frames that start sooner than this after the previous one are dropped.
    min_ticks: i64,
    rgb: *av.AVFrame,
    scaler: Scaler = .{},
    held: *av.AVFrame,
    held_tick: ?i64 = null,
    shown: usize = 0,

    fn init(target: Target, size: Size, timeline: Timeline, min_ticks: i64) !FramePacer {
        const rgb = try allocFrame();
        errdefer freeFrame(rgb);
        rgb.format = av.AV_PIX_FMT_RGB24;
        rgb.width = size.w;
        rgb.height = size.h;
        rgb.color_range = av.AVCOL_RANGE_JPEG;
        try checkAv(av.av_frame_get_buffer(rgb, 0), error.FailedToAllocFrameBuf);
        return .{ .target = target, .timeline = timeline, .min_ticks = min_ticks, .rgb = rgb, .held = try allocFrame() };
    }

    fn deinit(self: *FramePacer) void {
        self.scaler.deinit();
        freeFrame(self.rgb);
        freeFrame(self.held);
    }

    /// Takes over the frame's contents.
    fn add(self: *FramePacer, frame: *av.AVFrame) !void {
        const tick = self.timeline.tick(self.timeline.stamp(frame.best_effort_timestamp, frame.duration));
        if (self.held_tick) |held_tick| {
            if (tick - held_tick < self.min_ticks) return av.av_frame_unref(frame);
            try self.show(held_tick, tick);
        }
        av.av_frame_unref(self.held);
        av.av_frame_move_ref(self.held, frame);
        self.held_tick = tick;
    }

    fn finish(self: *FramePacer) !void {
        const held_tick = self.held_tick orelse return;
        const end = self.timeline.endTick();
        // When resampling, the last frame may start on the tick where the video ends.
        if (end <= held_tick and self.shown > 0) return;
        try self.show(held_tick, @max(end, held_tick + self.min_ticks));
    }

    fn show(self: *FramePacer, start: i64, end: i64) !void {
        try self.scaler.convert(self.held, self.rgb);
        try self.target.write(self.rgb, start, end);
        self.shown += 1;
    }
};

const ExportProgress = struct {
    total_frames: usize,
    done_frames: usize = 0,
    start_ms: i64,
    last_update_ms: i64,
    root: std.Progress.Node,
    frames: std.Progress.Node,
    eta: std.Progress.Node,

    fn init(input: Input) ExportProgress {
        const total_frames = std.math.lossyCast(usize, getTotalFrames(input.ctx, input.video));
        const root = std.Progress.start(.{});
        const now = std.time.milliTimestamp();
        return .{
            .total_frames = total_frames,
            .start_ms = now,
            .last_update_ms = now,
            .root = root,
            .frames = root.start("Processing video", total_frames),
            .eta = root.start("(time elapsed (s)/time remaining(s))", 100),
        };
    }

    fn deinit(self: *ExportProgress) void {
        self.eta.end();
        self.frames.end();
        self.root.end();
    }

    fn completeFrame(self: *ExportProgress) void {
        self.done_frames += 1;
        self.frames.completeOne();

        const now = std.time.milliTimestamp();
        if (now - self.last_update_ms < 1000) return;
        self.last_update_ms = now;
        const elapsed_seconds = @as(f64, @floatFromInt(now - self.start_ms)) / 1000.0;
        self.eta.setCompletedItems(std.math.lossyCast(usize, elapsed_seconds));
        self.eta.setEstimatedTotalItems(estimateRemainingSeconds(self.total_frames, self.done_frames, elapsed_seconds));
    }
};

/// Decodes the whole input and hands every frame to the target.
fn producerTask(input: Input, target: Target, size: Size, timeline: Timeline, min_ticks: i64) !void {
    var progress: ?ExportProgress = if (target == .file) ExportProgress.init(input) else null;
    defer if (progress) |*p| p.deinit();

    var pacer = try FramePacer.init(target, size, timeline, min_ticks);
    defer pacer.deinit();
    const frame = try allocFrame();
    defer freeFrame(frame);
    var packet = av.av_packet_alloc() orelse return error.OutOfMemory;
    defer av.av_packet_free(@ptrCast(&packet));

    var read_ret: c_int = 0;
    while (true) {
        read_ret = av.av_read_frame(input.ctx, packet);
        if (read_ret < 0) break;
        defer av.av_packet_unref(packet);

        if (packet.*.stream_index == input.video.index) {
            try decodePacket(input.dec_ctx, packet, frame, &pacer, &progress);
        } else if (input.audio) |audio| {
            if (packet.*.stream_index == audio.index) try target.file.output.writeAudio(packet, audio.stream.time_base);
        }
    }

    // Decoders hold frames back for reordering until they are told the stream is over.
    try decodePacket(input.dec_ctx, null, frame, &pacer, &progress);
    try pacer.finish();

    if (read_ret != averror_eof) try checkAv(read_ret, error.FailedToReadInput);
    if (target == .file and pacer.shown == 0) {
        log.err("no video frames were decoded", .{});
        return error.NoFramesDecoded;
    }
}

/// Decodes one packet, or drains the decoder when it is null. Corrupt data is skipped.
fn decodePacket(
    dec_ctx: *av.AVCodecContext,
    packet: ?*av.AVPacket,
    frame: *av.AVFrame,
    pacer: *FramePacer,
    progress: *?ExportProgress,
) !void {
    const send_ret = av.avcodec_send_packet(dec_ctx, packet);
    if (send_ret != averror_invalid_data) try checkAv(send_ret, error.FailedToDecodeFrame);

    while (true) {
        const ret = av.avcodec_receive_frame(dec_ctx, frame);
        if (ret == averror_again or ret == averror_eof) return;
        if (ret == averror_invalid_data) continue;
        try checkAv(ret, error.FailedToDecodeFrame);

        try pacer.add(frame);
        if (progress.*) |*p| p.completeFrame();
    }
}

fn convertFrameToAscii(allocator: std.mem.Allocator, frame: *av.AVFrame, args: core.CoreParams) !void {
    const img = try packRgb(allocator, frame);
    defer allocator.free(img.data);

    const adjusted_data = if (args.auto_adjust) try core.autoBrightnessContrast(allocator, img, 1.0) else img.data;
    defer if (args.auto_adjust) allocator.free(adjusted_data);
    const adjusted_img: core.Image = .{ .data = adjusted_data, .width = img.width, .height = img.height, .channels = 3 };

    const edges = try core.detectEdges(allocator, adjusted_img, args.detect_edges, args.sigma1, args.sigma2);
    defer if (edges) |e| {
        allocator.free(e.grayscale);
        allocator.free(e.magnitude);
        allocator.free(e.direction);
    };

    const ascii_img = if (args.render == .Pixels)
        try core.generatePixelDither(allocator, adjusted_img, args)
    else
        try core.generateAsciiArt(allocator, adjusted_img, edges, args);
    defer allocator.free(ascii_img);

    const row_len = img.width * 3;
    copyRows(frameBytes(frame), @intCast(frame.linesize[0]), ascii_img, row_len, row_len, img.height);
}

fn getTotalFrames(fmt_ctx: *av.AVFormatContext, stream_info: AVStream) i64 {
    if (stream_info.stream.nb_frames > 0) {
        return stream_info.stream.nb_frames;
    }

    var total_frames: i64 = 0;
    var pkt: av.AVPacket = undefined;
    while (av.av_read_frame(fmt_ctx, &pkt) >= 0) {
        defer av.av_packet_unref(&pkt);
        if (pkt.stream_index == stream_info.index) {
            total_frames += 1;
        }
    }

    // Reset the file position indicator
    _ = av.avio_seek(fmt_ctx.*.pb, 0, av.SEEK_SET);
    _ = av.avformat_seek_file(
        fmt_ctx,
        stream_info.index,
        std.math.minInt(i64),
        0,
        std.math.maxInt(i64),
        0,
    );

    return total_frames;
}

const TestFrame = struct { data: []u8 };

fn testFrame(id: u8) !TestFrame {
    const data = try std.testing.allocator.alloc(u8, 4);
    @memset(data, id);
    return .{ .data = data };
}

fn expectFrame(id: u8, frame: ?TestFrame) !void {
    const f = frame orelse return error.TestExpectedFrame;
    defer std.testing.allocator.free(f.data);
    try std.testing.expectEqual(id, f.data[0]);
}

fn testProducer(buf: *FrameBuffer(TestFrame), count: u8, pushed: *usize) !void {
    defer buf.setFinished();
    for (0..count) |id| {
        const frame = try testFrame(@intCast(id));
        buf.push(frame) catch |err| {
            std.testing.allocator.free(frame.data);
            if (err == error.Closed) return;
            return err;
        };
        pushed.* += 1;
    }
}

test "FrameBuffer - drains queued frames in order after the producer finishes" {
    var buf = FrameBuffer(TestFrame).init(std.testing.allocator, 4);
    defer buf.deinit();

    for (0..3) |id| try buf.push(try testFrame(@intCast(id)));
    buf.setFinished();

    for (0..3) |id| try expectFrame(@intCast(id), buf.pop());
    try std.testing.expect(buf.pop() == null);
    try std.testing.expect(buf.pop() == null);
}

test "FrameBuffer - a stream shorter than the buffer still becomes ready" {
    var buf = FrameBuffer(TestFrame).init(std.testing.allocator, 60);
    defer buf.deinit();

    var pushed: usize = 0;
    const producer = try Thread.spawn(.{}, testProducer, .{ &buf, 3, &pushed });
    defer producer.join();
    defer buf.close();

    buf.waitUntilReady();
    for (0..3) |id| try expectFrame(@intCast(id), buf.pop());
    try std.testing.expect(buf.pop() == null);
}

test "FrameBuffer - an empty stream becomes ready and ends" {
    var buf = FrameBuffer(TestFrame).init(std.testing.allocator, 60);
    defer buf.deinit();

    var pushed: usize = 0;
    const producer = try Thread.spawn(.{}, testProducer, .{ &buf, 0, &pushed });
    defer producer.join();
    defer buf.close();

    buf.waitUntilReady();
    try std.testing.expect(buf.pop() == null);
}

test "FrameBuffer - becomes ready once full" {
    var buf = FrameBuffer(TestFrame).init(std.testing.allocator, 2);
    defer buf.deinit();

    try buf.push(try testFrame(0));
    try std.testing.expect(!buf.ready);
    try buf.push(try testFrame(1));
    try std.testing.expect(buf.ready);
    buf.waitUntilReady();
}

test "FrameBuffer - closing unblocks a full producer and frees queued frames" {
    var buf = FrameBuffer(TestFrame).init(std.testing.allocator, 2);
    defer buf.deinit();

    var pushed: usize = 0;
    const producer = try Thread.spawn(.{}, testProducer, .{ &buf, 100, &pushed });

    buf.waitUntilReady();
    try expectFrame(0, buf.pop());
    buf.close();
    producer.join();

    try std.testing.expect(pushed < 100);
    try std.testing.expect(buf.frames.items.len > 0);
    try std.testing.expect(buf.pop() == null);
}

test "FrameBuffer - closing unblocks a consumer waiting for frames" {
    var buf = FrameBuffer(TestFrame).init(std.testing.allocator, 2);
    defer buf.deinit();

    const Consumer = struct {
        fn run(b: *FrameBuffer(TestFrame), got_frame: *bool) void {
            b.waitUntilReady();
            got_frame.* = b.pop() != null;
        }
    };
    var got_frame = true;
    const consumer = try Thread.spawn(.{}, Consumer.run, .{ &buf, &got_frame });
    buf.close();
    consumer.join();

    try std.testing.expect(!got_frame);
}

test "FrameBuffer - push after close leaves the frame with the caller" {
    var buf = FrameBuffer(TestFrame).init(std.testing.allocator, 2);
    defer buf.deinit();

    buf.close();
    const frame = try testFrame(0);
    defer std.testing.allocator.free(frame.data);
    try std.testing.expectError(error.Closed, buf.push(frame));
}

test "FrameBuffer - a capacity of one or zero passes every frame through" {
    for ([_]usize{ 0, 1 }) |max_size| {
        var buf = FrameBuffer(TestFrame).init(std.testing.allocator, max_size);
        defer buf.deinit();
        try std.testing.expectEqual(@as(usize, 1), buf.max_size);

        var pushed: usize = 0;
        const producer = try Thread.spawn(.{}, testProducer, .{ &buf, 50, &pushed });
        defer producer.join();
        defer buf.close();

        buf.waitUntilReady();
        for (0..50) |id| try expectFrame(@intCast(id), buf.pop());
        try std.testing.expect(buf.pop() == null);
    }
}

test "frame rate - unusable values are rejected or replaced" {
    for ([_]f64{ 0, -1, std.math.nan(f64), std.math.inf(f64) }) |rate| {
        try std.testing.expectError(error.InvalidFrameRate, validateFrameRate(rate));
    }
    try std.testing.expectEqual(@as(f64, 0.25), try validateFrameRate(0.25));

    var stream = std.mem.zeroes(av.AVStream);
    try std.testing.expectEqual(@as(f64, 25), streamFrameRate(&stream));
    stream.avg_frame_rate = .{ .num = 12, .den = 1 };
    try std.testing.expectEqual(@as(f64, 12), streamFrameRate(&stream));
    stream.r_frame_rate = .{ .num = 30, .den = 1 };
    try std.testing.expectEqual(@as(f64, 30), streamFrameRate(&stream));
}

test "frame rate - buffer capacity stays within bounds" {
    try std.testing.expectEqual(@as(usize, 1), bufferCapacity(0.25));
    try std.testing.expectEqual(@as(usize, 60), bufferCapacity(30));
    try std.testing.expectEqual(@as(usize, max_buffered_frames), bufferCapacity(1e30));
}

test "export size - scaling keeps whole blocks" {
    const src: Size = .{ .w = 640, .h = 360 };
    try std.testing.expectEqual(Size{ .w = 640, .h = 360 }, try src.forRendering(1, 8));
    try std.testing.expectEqual(Size{ .w = 320, .h = 176 }, try src.forRendering(2, 8));
    try std.testing.expectEqual(Size{ .w = 1280, .h = 720 }, try src.forRendering(0.5, 8));
    try std.testing.expectEqual(Size{ .w = 848, .h = 480 }, try (Size{ .w = 854, .h = 480 }).forRendering(1, 8));
}

test "export size - unusable scales and blocks are rejected" {
    const src: Size = .{ .w = 640, .h = 360 };
    try std.testing.expectError(error.InvalidBlockSize, src.forRendering(1, 0));
    for ([_]f32{ 0, -1, std.math.nan(f32), std.math.inf(f32) }) |scale| {
        try std.testing.expectError(error.InvalidScale, src.forRendering(scale, 8));
    }
    try std.testing.expectError(error.OutputTooLarge, src.forRendering(0.0001, 8));
    try std.testing.expectError(error.OutputTooLarge, src.forRendering(std.math.floatMin(f32), 8));
    try std.testing.expectError(error.OutputTooSmall, src.forRendering(1000, 8));
}

test "export size - subsampled formats get even dimensions" {
    const odd: Size = .{ .w = 321, .h = 241 };
    const rendered: Size = .{ .w = 105, .h = 75 };
    try std.testing.expectEqual(Size{ .w = 320, .h = 240 }, try odd.forEncoding(rendered, 1, true));
    try std.testing.expectEqual(odd, try odd.forEncoding(rendered, 1, false));
    try std.testing.expectEqual(Size{ .w = 104, .h = 74 }, try odd.forEncoding(rendered, 3, true));
    try std.testing.expectError(error.OutputTooSmall, odd.forEncoding(.{ .w = 1, .h = 75 }, 300, true));
}

test "copyRows - removes and restores row padding" {
    const padded = [_]u8{ 1, 2, 3, 0, 4, 5, 6, 0 };
    var tight: [6]u8 = undefined;
    copyRows(&tight, 3, &padded, 4, 3, 2);
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3, 4, 5, 6 }, &tight);

    var restored = [_]u8{0} ** 8;
    copyRows(&restored, 4, &tight, 3, 3, 2);
    try std.testing.expectEqualSlices(u8, &padded, &restored);
}

test "gif extension - ignores case" {
    for ([_][]const u8{ "a.gif", "a.GIF", "dir.x/a.Gif" }) |path| try std.testing.expect(hasGifExtension(path));
    for ([_][]const u8{ "a.mp4", "gif", "a.gif.mp4", "" }) |path| try std.testing.expect(!hasGifExtension(path));
}

test "remaining time - never negative" {
    try std.testing.expectEqual(@as(usize, 0), estimateRemainingSeconds(5, 240, 8));
    try std.testing.expectEqual(@as(usize, 0), estimateRemainingSeconds(100, 0, 1));
    try std.testing.expectEqual(@as(usize, 30), estimateRemainingSeconds(400, 100, 10));
}

test "frame rate - converts to a whole fraction" {
    try std.testing.expectEqual(av.AVRational{ .num = 10, .den = 1 }, rateToRational(10).?);
    try std.testing.expectEqual(av.AVRational{ .num = 2997, .den = 100 }, rateToRational(@as(f32, 29.97)).?);
    try std.testing.expectEqual(av.AVRational{ .num = 1, .den = 1000 }, rateToRational(1e-9).?);
    try std.testing.expect(rateToRational(1e30) == null);

    var stream = std.mem.zeroes(av.AVStream);
    stream.r_frame_rate = .{ .num = 0, .den = 1 };
    stream.avg_frame_rate = .{ .num = 30000, .den = 1001 };
    try std.testing.expectEqual(av.AVRational{ .num = 30000, .den = 1001 }, streamRate(&stream));
}

fn testTimeline(src_den: c_int, out_den: c_int, frame_duration: i64) Timeline {
    return .{
        .src_tb = .{ .num = 1, .den = src_den },
        .out_tb = .{ .num = 1, .den = out_den },
        .frame_duration = frame_duration,
        .start_at_zero = true,
    };
}

test "Timeline - missing, repeated and spliced timestamps advance by one frame" {
    var timeline = testTimeline(1000, 1000, 40);
    timeline.max_gap = 10_000;
    try std.testing.expectEqual(@as(i64, 500), timeline.stamp(500, 0));
    try std.testing.expectEqual(@as(i64, 540), timeline.stamp(av.AV_NOPTS_VALUE, 0));
    try std.testing.expectEqual(@as(i64, 580), timeline.stamp(540, 0));
    try std.testing.expectEqual(@as(i64, 700), timeline.stamp(700, 90));
    try std.testing.expectEqual(@as(i64, 790), timeline.stamp(90_000_000, 0));
    try std.testing.expectEqual(@as(i64, 330), timeline.endTick());
}

test "Timeline - centiseconds do not drift" {
    var timeline = testTimeline(60, 100, 1);
    var last: i64 = 0;
    for (0..120) |i| last = timeline.tick(timeline.stamp(@intCast(i), 1));
    try std.testing.expectEqual(@as(i64, 198), last);
    try std.testing.expectEqual(@as(i64, 200), timeline.endTick());
}
