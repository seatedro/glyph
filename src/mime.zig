const std = @import("std");
/// Author: andrewrk
/// Source: https://github.com/andrewrk/mime/blob/2.0.0/mime.zig
/// The integer values backing these enum tags are not protected by the
/// semantic version of this package but the backing integer type is.
/// The tags are guaranteed to be sorted by name.
pub const Type = enum(u16) {
    @"image/bmp",
    @"image/gif",
    @"image/jpeg",
    @"image/png",
    @"image/svg+xml",
    @"image/tiff",
    @"image/vnd.microsoft.icon",
    @"image/webp",
    @"video/3gpp",
    @"video/3gpp2",
    @"video/mp2t",
    @"video/mp4",
    @"video/mpeg",
    @"video/ogg",
    @"video/quicktime",
    @"video/webm",
    @"video/x-flv",
    @"video/x-matroska",
    @"video/x-ms-wmv",
    @"video/x-msvideo",
};

/// Maps file extension to mime type.
pub const extension_map = std.StaticStringMapWithEql(Type, std.ascii.eqlIgnoreCase).initComptime(.{
    .{ ".bmp", .@"image/bmp" },
    .{ ".gif", .@"image/gif" },
    .{ ".ico", .@"image/vnd.microsoft.icon" },
    .{ ".jpg", .@"image/jpeg" },
    .{ ".jpeg", .@"image/jpeg" },
    .{ ".png", .@"image/png" },
    .{ ".svg", .@"image/svg+xml" },
    .{ ".tiff", .@"image/tiff" },
    .{ ".webp", .@"image/webp" },
    .{ ".avi", .@"video/x-msvideo" },
    .{ ".flv", .@"video/x-flv" },
    .{ ".mkv", .@"video/x-matroska" },
    .{ ".mov", .@"video/quicktime" },
    .{ ".qt", .@"video/quicktime" },
    .{ ".mp4", .@"video/mp4" },
    .{ ".m4v", .@"video/mp4" },
    .{ ".mpeg", .@"video/mpeg" },
    .{ ".mpg", .@"video/mpeg" },
    .{ ".ogv", .@"video/ogg" },
    .{ ".ts", .@"video/mp2t" },
    .{ ".m2ts", .@"video/mp2t" },
    .{ ".mts", .@"video/mp2t" },
    .{ ".webm", .@"video/webm" },
    .{ ".wmv", .@"video/x-ms-wmv" },
    .{ ".3gp", .@"video/3gpp" },
    .{ ".3g2", .@"video/3gpp2" },
});

test "extension lookup ignores ASCII case and recognizes video aliases" {
    try std.testing.expectEqual(Type.@"image/png", extension_map.get(".PnG").?);
    try std.testing.expectEqual(Type.@"image/gif", extension_map.get(".GIF").?);
    try std.testing.expectEqual(Type.@"video/mpeg", extension_map.get(".MPG").?);
    try std.testing.expectEqual(Type.@"video/mp4", extension_map.get(".m4V").?);
    try std.testing.expectEqual(Type.@"video/x-matroska", extension_map.get(".MkV").?);
    try std.testing.expect(extension_map.get(".unknown") == null);
}
