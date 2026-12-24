#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image.h"
// The JPEG writer shifts already written bits out of a signed int, which traps
// under the undefined behavior sanitizer Zig enables in safe builds.
#pragma clang attribute push(__attribute__((no_sanitize("shift-base"))), apply_to = function)
#include "stb_image_write.h"
#pragma clang attribute pop
#include "stb_image_resize2.h"
