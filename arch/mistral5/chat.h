/* Mistral 5 Nano (NemoChonk) reply format:
 *   [THINK]...[/THINK]
 *   [TOOL_CALLS]<name>[ARGS]<json> */
#pragma once
#include "rad_builder.h"

namespace mistral5 {

inline const RadChatFormat* mistral5_chat_format() {
    static const char* const triggers[] = { "[TOOL_CALLS]" };
    static const RadChatFormat f = [] {
        RadChatFormat x{};
        x.struct_size        = sizeof(x);
        x.name               = "plugin:mistral5";
        x.reasoning_open     = "[THINK]";
        x.reasoning_close    = "[/THINK]";
        x.reasoning_breaks   = triggers;
        x.n_reasoning_breaks = 1;
        x.reasoning_in_prompt = RAD_CHAT_THINK_NEVER;
        x.name_prefix        = "[TOOL_CALLS]";
        x.name_suffix        = "[ARGS]";
        x.triggers           = triggers;
        x.n_triggers         = 1;
        x.args_form          = RAD_CHAT_ARGS_OBJECT;
        return x;
    }();
    return &f;
}

}  /* namespace mistral5 */
