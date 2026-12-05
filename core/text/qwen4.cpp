/* Qwen4 protocol, ported from encoding_qwen4.py at checkpoint revision
 * 7e689cc8aa1658cac9c3186dacd502852f312385. Segment boundaries are part of the
 * encoding: even adjacent data parts must not be merged before BPE. */
#include "text/qwen4.h"
#include "llama/src/unicode.h"
#include <algorithm>
#include <stdexcept>

namespace rad {
namespace {
using Segments = std::vector<ChatPrompt::Segment>;
void add(Segments& s, std::string text, bool control = false, int64_t media_index = -1) {
    if (!text.empty()) s.push_back({std::move(text), control, media_index});
}
/* Python json.dumps(ensure_ascii=False), including its default separators. */
std::string pyjson(const Json& j) {
    if (!j.is_structured()) return j.dump();
    std::string out = j.is_array() ? "[" : "{";
    bool first = true;
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (!first) out += ", ";
        first = false;
        if (j.is_object()) out += Json(it.key()).dump() + ": ";
        out += pyjson(*it);
    }
    return out + (j.is_array() ? "]" : "}");
}
std::string as_text(const Json& j) { return j.is_string() ? j.get<std::string>() : pyjson(j); }
std::string strip(std::string text, bool left = true, bool right = true) {
    /* Only decode the outer whitespace; an assistant's long answer needs no
     * codepoint array or second copy merely to trim its boundaries. */
    auto space = [](uint32_t cp) { return unicode_cpt_flags_from_cpt(cp).is_whitespace ||
                                         (cp >= 0x1c && cp <= 0x1f); };
    size_t a = 0, b = text.size();
    if (left) while (a < b) {
        size_t next = a;
        if (!space(unicode_cpt_from_utf8(text, next))) break;
        a = next;
    }
    if (right) while (b > a) {
        size_t start = b - 1;
        while (start > a && ((unsigned char)text[start] & 0xc0) == 0x80) --start;
        size_t next = start;
        if (!space(unicode_cpt_from_utf8(text, next))) break;
        b = start;
    }
    if (b < text.size()) text.resize(b);
    if (a) text.erase(0, a);
    return text;
}
void content(Segments& s, const Json& c) {
    if (c.is_null()) return;
    if (!c.is_array()) { add(s, as_text(c)); return; }
    for (const auto& part : c) {
        if (part.is_string()) { add(s, part.get<std::string>()); continue; }
        const std::string type = part.value("type", "");
        if (type == "text") add(s, part.value("text", ""));
        else if (type == "media_marker") {
            /* lower_content_parts refuses this type on the wire, then creates it
             * after decoding a real media part. Its index survives tool-result sorting. */
            const int64_t index = part.at("media_index").get<int64_t>();
            if (index < 0) throw std::runtime_error("invalid lowered Qwen4 media index");
            const bool video = part.at("media_kind") == "video";
            /* The native reference expands only the video pad ID: retain the clip's
             * outer vision pair around the processor's timestamped frame runs.
             * The image processor already includes the image's single vision pair. */
            if (video) add(s, "<|vision_start|>", true);
            add(s, part.at("text").get<std::string>(), true, index);
            if (video) add(s, "<|vision_end|>", true);
        }
        else if (type == "image" || type == "image_url")
            add(s, "<|vision_start|><|image_pad|><|vision_end|>", true);
        else if (type == "video" || type == "video_url")
            add(s, "<|vision_start|><|video_pad|><|vision_end|>", true);
        else if (type == "audio" || type == "audio_url")
            add(s, "<|audio_start|><|audio_pad|><|audio_end|>", true);
        else throw std::runtime_error("unsupported Qwen4 content part type: " + type);
    }
}
std::string reasoning(const Json& c) {
    if (c.is_null()) return {};
    if (!c.is_array()) return as_text(c);
    std::string s;
    for (const auto& p : c) {
        if (p.is_string()) s += p.get<std::string>();
        else if (p.is_object() && (!p.contains("type") || p["type"].is_null() || p["type"] == "text"))
            s += p.value("text", "");
        else s += as_text(p);
    }
    return s;
}
void tool_call(Segments& s, const Json& tc) {
    const Json& fn = tc.contains("function") && tc["function"].is_object() ? tc["function"] : tc;
    Json args = fn.value("arguments", Json());
    if (args.is_string()) {
        const std::string text = strip(args.get<std::string>());
        if (text.empty()) args = Json();
        else {
            bool over = false, deep = false;
            args = Json::parse_bounded(text, 1LL << 20, 512, &over, &deep);
            if (over || deep || args.is_discarded()) throw std::runtime_error("tool arguments not valid bounded JSON");
        }
    }
    std::string body = "<function=" + fn.value("name", "") + ">\n";
    auto pairs = [&](const Json& obj) {
        if (!obj.is_object()) throw std::runtime_error("Qwen4 tool arguments must be an object or list of objects");
        for (auto it = obj.begin(); it != obj.end(); ++it)
            body += "<parameter=" + it.key() + ">\n" + as_text(*it) + "\n</parameter>\n";
    };
    if (args.is_array()) { for (const auto& obj : args) pairs(obj); }
    else if (!args.is_null()) pairs(args);
    body += "</function>\n";
    add(s, "<tool_call>\n", true);
    add(s, std::move(body));
    add(s, "</tool_call>", true);
}
void tools_block(Segments& s, const Json& tools) {
    add(s, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n", true);
    for (const auto& t : tools) {
        if (!t.is_object()) throw std::runtime_error("unsupported Qwen4 tool spec");
        if (t.value("type", "") == "function" && t.contains("function")) add(s, pyjson(t));
        else add(s, pyjson(Json{{"type", "function"}, {"function", t.contains("function") ? t["function"] : t}}));
        add(s, "\n", true);
    }
    add(s, "</tools>\n\nIf you choose to call a function, use exactly this format:\n", true);
    add(s, "<tool_call>\n", true);
    add(s, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
    add(s, "</tool_call>", true);
}
Json kwarg(const ChatOptions& opt, const char* name) {
    const auto it = opt.template_kwargs.find(name);
    if (it == opt.template_kwargs.end()) return {};
    const Json v = Json::parse(it->second, nullptr, false);
    if (v.is_discarded()) throw std::runtime_error(std::string(name) + " must be JSON");
    return v;
}
} // namespace

int qwen4_vocab(VocabBuild& v) {
    if (v.kind != RAD_TOK_BPE || v.tokens.size() < 248077 || v.tokens.size() > 248320 ||
        v.tokens[248044] != "<|endoftext|>" || v.tokens[248045] != "<|im_start|>" ||
        v.tokens[248046] != "<|im_end|>" || v.tokens[248058] != "<tool_call>" ||
        v.tokens[248059] != "</tool_call>" || v.tokens[248068] != "<think>" ||
        v.tokens[248069] != "</think>") {
        RAD_ERR("Qwen4: expected the released 248044-base-token vocabulary and control IDs");
        return RAD_E_FORMAT;
    }
    v.tokens.resize(248320);
    v.types.resize(248320, RAD_TT_NORMAL);
    for (int32_t i = 248044; i < 248320; ++i) {
        if (v.tokens[i].empty()) v.tokens[i] = "<|reserved_token_" + std::to_string(i) + "|>";
        /* Native tiktoken treats every reserved slot as special, including FIM slots. */
        v.types[i] = RAD_TT_CONTROL;
    }
    v.bos = v.unk = v.sep = -1;
    v.eos = v.eot = 248046;
    v.pad = 248044;
    v.add_bos = v.add_eos = false;
    v.chat_template = kQwen4Chat;
    return RAD_OK;
}

ChatFormat qwen4_chat_format() {
    ChatFormat f;
    f.name = "qwen4";
    f.reasoning_open = "<think>";
    f.reasoning_close = "</think>";
    f.call_open = "<tool_call>\n";
    f.call_close = "</tool_call>";
    f.name_prefix = "<function=";
    f.name_suffix = ">\n";
    f.call_end = "</function>\n";
    f.arg_prefix = "<parameter=";
    f.arg_name_suffix = ">\n";
    f.arg_value_suffix = "\n</parameter>\n";
    f.string_value = ChatValue::Raw;
    f.triggers = {"<tool_call>"};
    return f;
}

int qwen4_chat(const Json& messages, const Json& tools, const ChatOptions& opt, ChatPrompt* out) {
    *out = ChatPrompt{};
    try {
        if (!messages.is_array()) throw std::runtime_error("messages must be an array");
        if (!opt.continue_final.empty()) throw std::runtime_error("Qwen4's reference protocol does not support continue_final_message");
        Json effort = kwarg(opt, "reasoning_effort");
        Json enabled = kwarg(opt, "enable_thinking");
        if (!enabled.is_null() && !enabled.is_boolean()) throw std::runtime_error("enable_thinking must be boolean or null");
        const bool explicit_enabled = !enabled.is_null();
        const bool thinking = explicit_enabled ? enabled.get<bool>() : opt.enable_thinking;
        std::string level = effort.is_null() ? (thinking ? "high" : "off") : effort.get<std::string>();
        if (level != "off" && level != "low" && level != "high" && level != "xhigh")
            throw std::runtime_error("Qwen4 reasoning_effort must be off, low, high or xhigh");
        if ((!thinking && level != "off") || (explicit_enabled && thinking && level == "off"))
            throw std::runtime_error("conflicting enable_thinking and reasoning_effort");
        Json preserve = kwarg(opt, "preserve_thinking");
        if (!preserve.is_null() && !preserve.is_boolean()) throw std::runtime_error("preserve_thinking must be boolean or null");
        const bool keep = preserve.is_null() || preserve.get<bool>();
        size_t last_user = 0;
        std::vector<const Json*> order;
        order.reserve(messages.size());
        std::unordered_map<std::string, size_t> call_ids;
        for (size_t i = 0; i < messages.size();) {
            const Json& m = messages[i];
            const std::string role = m.at("role").get<std::string>();
            if (role == "user") last_user = i;
            if (role == "assistant") {
                call_ids.clear();
                if (auto calls = m.find("tool_calls"); calls != m.end() && calls->is_array())
                    for (size_t j = 0; j < calls->size(); ++j) {
                        const auto& c = (*calls)[j];
                        if (c.contains("id") && !c["id"].is_null()) call_ids.emplace(as_text(c["id"]), j);
                    }
            }
            if (role != "tool") { order.push_back(&m); ++i; continue; }
            const size_t start = order.size();
            bool resolved = true;
            auto id = [](const Json& t) {
                const Json value = t.value("tool_call_id", t.value("id", Json()));
                return value.is_null() ? std::string() : as_text(value);
            };
            while (i < messages.size() && messages[i].value("role", "") == "tool") {
                const std::string key = id(messages[i]);
                resolved = resolved && !key.empty() && call_ids.count(key);
                order.push_back(&messages[i++]);
            }
            if (resolved) std::stable_sort(order.begin() + start, order.end(), [&](const Json* a, const Json* b) {
                return call_ids.at(id(*a)) < call_ids.at(id(*b));
            });
        }
        auto& s = out->segments;
        add(s, "<|im_start|>system\n", true);
        add(s, "Reasoning effort is set to " + level + ".");
        if (!tools.is_null() && !tools.empty()) {
            if (!tools.is_array()) throw std::runtime_error("tools must be an array");
            add(s, "\n\n", true);
            tools_block(s, tools);
        }
        add(s, "<|im_end|>\n", true);
        for (const Json* p : order) {
            const auto& m = *p;
            std::string role = m.at("role").get<std::string>();
            if (role == "developer") role = "system";
            if (role != "system" && role != "user" && role != "assistant" && role != "tool")
                throw std::runtime_error("unsupported Qwen4 message role: " + role);
            add(s, "<|im_start|>" + role + "\n", true);
            static const Json null;
            const Json& c = m.contains("content") ? m["content"] : null;
            if (role == "assistant") {
                const bool older = !keep && p < &messages[last_user];
                const Json& r = m.contains("reasoning_content") ? m["reasoning_content"]
                              : m.contains("reasoning") ? m["reasoning"] : null;
                add(s, "<think>", true);
                if (!older) add(s, strip(reasoning(r)));
                add(s, "</think>", true);
                Segments body;
                content(body, c);
                for (auto& b : body) {
                    if (b.control) break;
                    b.text = strip(std::move(b.text), true, false);
                    if (!b.text.empty()) break;
                }
                for (auto it = body.rbegin(); it != body.rend(); ++it) {
                    if (it->control) break;
                    it->text = strip(std::move(it->text), false, true);
                    if (!it->text.empty()) break;
                }
                for (auto& b : body) add(s, std::move(b.text), b.control, b.media_index);
                if (auto calls = m.find("tool_calls"); calls != m.end() && !calls->is_null()) {
                    if (!calls->is_array()) throw std::runtime_error("tool_calls must be an array");
                    for (const auto& tc : *calls) tool_call(s, tc);
                }
                add(s, "<|im_end|>", true);
                add(s, "\n", true);
            } else {
                content(s, c);
                add(s, role == "tool" ? "\n<|im_end|>\n" : "<|im_end|>\n", true);
            }
        }
        if (opt.add_generation_prompt) {
            out->generation_prompt = "<|im_start|>assistant\n<think>";
            add(s, "<|im_start|>assistant\n", true);
            add(s, "<think>", true);
            if (level == "off") { add(s, "</think>", true); out->generation_prompt += "</think>"; }
        }
        for (const auto& seg : s) out->prompt += seg.text;
        out->grammar = opt.grammar;
        out->supports_thinking = true;
        out->thinking_start_tag = "<think>";
        out->thinking_end_tag = "</think>";
        out->preserved_tokens = {"<think>", "</think>", "<tool_call>", "</tool_call>"};
        return RAD_OK;
    } catch (const std::exception& e) {
        out->error = e.what();
        return RAD_E_INVAL;
    }
}
} // namespace rad
