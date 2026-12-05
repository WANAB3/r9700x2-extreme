#include "server/qwen4_reply.h"

namespace rad::server {
namespace {
/* Parse only the text enclosed by real tool-call control IDs. The XML-ish
 * parameter boundaries themselves are ordinary text in the reference protocol. */
bool parse_call(std::string_view body, ToolCall* call) {
    auto newline = [&](size_t& at) {
        if (at < body.size() && body[at] == '\r') ++at;
        if (at == body.size() || body[at] != '\n') return false;
        ++at;
        return true;
    };
    size_t pos = 0;
    if (!newline(pos) || body.substr(pos, 10) != "<function=") return false;
    pos += 10;
    const size_t end_name = body.find('>', pos);
    if (end_name == std::string_view::npos) return false;
    call->name = std::string(body.substr(pos, end_name - pos));
    pos = end_name + 1;
    if (!newline(pos)) return false;
    const size_t close = body.rfind("</function>");
    if (close == std::string_view::npos || close < pos) return false;
    size_t end = close + 11;
    if (!newline(end) || end != body.size()) return false;
    json args = json::object();
    while (pos < close) {
        const size_t begin = body.find("<parameter=", pos);
        if (begin == std::string_view::npos || begin >= close) break;
        if (begin != pos && body[begin - 1] != '\n') { pos = begin + 11; continue; }
        const size_t key_end = body.find('>', begin + 11);
        if (key_end == std::string_view::npos || key_end >= close) break;
        pos = key_end + 1;
        if (!newline(pos)) continue;
        const size_t value_end = body.find("\n</parameter>", pos);
        if (value_end == std::string_view::npos || value_end >= close) break;
        size_t value_size = value_end - pos;
        if (value_size && body[pos + value_size - 1] == '\r') --value_size;
        const std::string value(body.substr(pos, value_size));
        bool over = false, deep = false;
        json parsed = json::parse_bounded(value, 1LL << 20, 512, &over, &deep);
        args[std::string(body.substr(begin + 11, key_end - begin - 11))] =
            over || deep || parsed.is_discarded() ? json(value) : std::move(parsed);
        pos = value_end + 13;
    }
    call->arguments = args.dump();
    return true;
}

class Reader final : public IReplyReader {
public:
    Reader(bool starts_open, bool extract, bool calls, bool body_includes_prefill)
        : thinking_(starts_open), extract_(extract), calls_(calls), initial_think_(body_includes_prefill) {
        if (starts_open && !extract) prefix_ = "<think>";
    }
    void feed(std::string_view text, std::vector<ReplyDelta>* out) override {
        feed_controls(text, {}, out);
    }
    void feed_controls(std::string_view text, std::span<const TextControl> controls,
                       std::vector<ReplyDelta>* out) override {
        if (finished_) return;
        if (!prefix_.empty()) { data(prefix_, out); prefix_.clear(); }
        size_t pos = 0;
        while (next_control_ < controls.size()) {
            const auto& c = controls[next_control_];
            if (c.at >= offset_ + text.size()) break;
            ++next_control_;
            if (c.at < offset_ || c.at + c.size > offset_ + text.size()) continue;
            const size_t at = c.at - offset_;
            data(text.substr(pos, at - pos), out);
            control(c.id, text.substr(at, c.size), c.at == 0, out);
            pos = at + c.size;
        }
        data(text.substr(pos), out);
        offset_ += text.size();
    }
    void finish(std::vector<ReplyDelta>* out) override {
        if (finished_) return;
        if (in_call_) {
            /* No incomplete call is executable. Return its original bytes as content. */
            in_call_ = false;
            seen_call_ = false;
            data("<tool_call>", out);
            data(body_, out);
            body_.clear();
        }
        finished_ = true;
    }
    ParsedMessage message() const override { return message_; }
    std::string content_with_open_call(std::string_view) const override { return message_.content; }
private:
    void emit(ReplyDelta::Kind kind, std::string_view text, std::vector<ReplyDelta>* out,
              uint32_t call = 0) {
        if (out) out->push_back({kind, call, std::string(text)});
    }
    void data(std::string_view text, std::vector<ReplyDelta>* out) {
        if (text.empty() || ended_) return;
        if (in_call_) { body_.append(text); return; }
        if (thinking_ && extract_) {
            message_.reasoning.append(text);
            emit(ReplyDelta::Reasoning, text, out);
        } else if (!seen_call_) {
            message_.content.append(text);
            emit(ReplyDelta::Content, text, out);
        }
    }
    void control(int32_t id, std::string_view spelling, bool at_start, std::vector<ReplyDelta>* out) {
        if (ended_) return;
        if (id == 248046 || id == 248044) { ended_ = true; return; }
        if (in_call_) {
            if (id != 248059) { body_.append(spelling); return; }
            ToolCall call;
            in_call_ = false;
            if (parse_call(body_, &call)) {
                const uint32_t index = (uint32_t)message_.tool_calls.size();
                emit(ReplyDelta::CallBegin, call.name, out, index);
                emit(ReplyDelta::CallArgs, call.arguments, out, index);
                emit(ReplyDelta::CallEnd, {}, out, index);
                message_.tool_calls.push_back(std::move(call));
                seen_call_ = true;
            } else {
                data("<tool_call>", out);
                data(body_, out);
                data(spelling, out);
            }
            body_.clear();
        } else if (thinking_ && id == 248069) {
            thinking_ = false;
            if (!extract_) data(spelling, out);
        } else if (id == 248068 && initial_think_ && at_start) {
            thinking_ = true;
            if (!extract_) data(spelling, out);
        } else if (!thinking_ && calls_ && id == 248058) {
            in_call_ = true;
        } else data(spelling, out);
    }
    ParsedMessage message_;
    bool thinking_, extract_, calls_, initial_think_;
    bool in_call_ = false, seen_call_ = false, ended_ = false, finished_ = false;
    size_t offset_ = 0, next_control_ = 0;
    std::string body_, prefix_;
};

class Parser final : public IReplyParser {
public:
    Parser(bool starts_open, bool extract, bool calls, bool body_includes_prefill)
        : starts_open_(starts_open), extract_(extract), calls_(calls), initial_think_(body_includes_prefill) {}
    std::unique_ptr<IReplyReader> open() const override {
        return std::make_unique<Reader>(starts_open_, extract_, calls_, initial_think_);
    }
private:
    bool starts_open_, extract_, calls_, initial_think_;
};
} // namespace
std::shared_ptr<IReplyParser> qwen4_reply_parser(bool starts_open, bool extract_reasoning, bool parse_calls,
                                               bool body_includes_prefill) {
    return std::make_shared<Parser>(starts_open, extract_reasoning, parse_calls, body_includes_prefill);
}
} // namespace rad::server
