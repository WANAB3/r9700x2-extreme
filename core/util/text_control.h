#pragma once
#include <cstddef>
#include <cstdint>

namespace rad {
/* A real control token's byte range in decoded UTF-8. Literal spellings encoded
 * with ordinary tokens never have a range. Offsets are not token indices. */
struct TextControl {
    size_t at = 0, size = 0;
    int32_t id = -1;
};
}
