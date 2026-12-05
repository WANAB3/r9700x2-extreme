#pragma once
#include "text/chat.h"
#include "text/chatfmt.h"
#include "text/tokenizer.h"

namespace rad {

/* A versioned, data-only dispatch marker baked into the vocabulary. Never
 * Python or Jinja. */
inline constexpr const char *kQwen4Chat = "radiance:chat:qwen4:v1";
int qwen4_vocab(VocabBuild &vocab);
int qwen4_chat(const Json &messages, const Json &tools, const ChatOptions &opt,
               ChatPrompt *out);
ChatFormat qwen4_chat_format();

} // namespace rad
