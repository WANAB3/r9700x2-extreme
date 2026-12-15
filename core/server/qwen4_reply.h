#pragma once
#include "server/iface.h"

namespace rad::server {
/* Uses decoded control provenance, never special-looking ordinary text. */
std::shared_ptr<IReplyParser> qwen4_reply_parser(bool starts_open, bool extract_reasoning,
                                               bool parse_calls, bool body_includes_prefill = false);
}
