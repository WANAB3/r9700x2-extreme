#include "rad_test.h"
#include "tokenizer_fixture.h"
#include "text/qwen4.h"
#include "server/adapters.h"
#include "server/qwen4_reply.h"
#include "server/oai.h"
#include <cstdlib>
#include <cstring>

using namespace rad;
namespace srv = rad::server;

namespace {
const Json& golden() {
    static const Json j = Json::parse(read_file(std::string(RAD_CHAT_FIXTURES) + "/qwen4/golden.json"));
    return j;
}
VocabBuild fixture_build() {
    VocabBuild b;
    b.ignore_merges = true;
    b.tokens.resize(248320);
    const auto& g = golden();
    for (auto it = g["vocab"].begin(); it != g["vocab"].end(); ++it)
        b.tokens[it->get<size_t>()] = it.key();
    for (auto it = g["special"].begin(); it != g["special"].end(); ++it)
        b.tokens[it->get<size_t>()] = it.key();
    for (const auto& m : g["merges"])
        b.merges.emplace_back(m[0].get<uint32_t>(), m[1].get<uint32_t>());
    b.steps = {tokfix::split_step(g["pattern"].get<std::string>().c_str()),
               tokfix::bytelevel_step(), tokfix::simple_step(RAD_DEC_BYTELEVEL)};
    if (qwen4_vocab(b) != RAD_OK) throw std::runtime_error("invalid Qwen4 fixture vocabulary");
    return b;
}
std::shared_ptr<const Vocab> vocab() {
    static const auto v = tokfix::load(fixture_build());
    return v;
}
ChatOptions options(const Json& o) {
    ChatOptions opt;
    opt.add_generation_prompt = o.value("add_generation_prompt", true);
    for (const char* key : {"reasoning_effort", "enable_thinking", "preserve_thinking"})
        if (o.contains(key)) opt.template_kwargs[key] = o[key].dump();
    if (o.contains("enable_thinking")) opt.enable_thinking = o["enable_thinking"].get<bool>();
    return opt;
}
std::vector<int32_t> encode(const Tokenizer& tok, const ChatPrompt& p) {
    std::vector<int32_t> ids;
    for (const auto& s : p.segments)
        CHECK_OK(tok.encode(s.text, ids, false, s.control));
    return ids;
}
void prompt_parity(std::shared_ptr<const Vocab> v) {
    REQUIRE(v && v->ready());
    Tokenizer tok;
    REQUIRE_OK(tok.init(v));
    ChatTemplate chat;
    REQUIRE_OK(chat.load_from_vocab(*v));
    for (const auto& c : golden()["cases"]) {
        ChatPrompt p;
        REQUIRE_OK(chat.apply(c["messages"], c["tools"], options(c["options"]), &p));
        const auto& expected = c["segments"];
        REQUIRE_EQ(p.segments.size(), expected.size());
        for (size_t i = 0; i < p.segments.size(); ++i) {
            CHECK_EQ(p.segments[i].text, expected[i]["text"].get<std::string>());
            CHECK_EQ(p.segments[i].control, expected[i]["control"].get<bool>());
        }
        const auto actual_ids = encode(tok, p), want_ids = c["ids"].get<std::vector<int32_t>>();
        if (actual_ids != want_ids) {
            const auto mismatch = std::mismatch(actual_ids.begin(), actual_ids.end(), want_ids.begin(), want_ids.end());
            std::fprintf(stderr, "%s: token %zu: got %d, expected %d\n", c["name"].get<std::string>().c_str(),
                         (size_t)(mismatch.first - actual_ids.begin()),
                         mismatch.first == actual_ids.end() ? -1 : *mismatch.first,
                         mismatch.second == want_ids.end() ? -1 : *mismatch.second);
        }
        CHECK(actual_ids == want_ids);
    }
}
struct Strings : StringSink {
    std::string blob{'\0'};
    rad_stroff intern(std::string_view s) override {
        if (s.empty()) return 0;
        const rad_stroff at = blob.size();
        blob.append(s); blob.push_back('\0'); return at;
    }
};
std::shared_ptr<const Vocab> roundtrip(const VocabBuild& b) {
    Strings sizing, strings;
    std::vector<uint8_t> section;
    if (vocab_serialize(b, sizing, 0, section) < 0) return {};
    const uint64_t str_off = sizeof(RadFileHeader);
    const uint64_t sec_off = (str_off + sizing.blob.size() + 7) & ~uint64_t(7);
    if (vocab_serialize(b, strings, sec_off, section) < 0) return {};
    std::vector<uint8_t> file(sec_off + section.size(), 0);
    auto* h = reinterpret_cast<RadFileHeader*>(file.data());
    h->magic = RAD_MAGIC; h->version = RAD_FORMAT_VER;
    h->str_off = str_off; h->str_bytes = strings.blob.size();
    h->vocab_off = sec_off; h->vocab_bytes = section.size();
    std::memcpy(file.data() + str_off, strings.blob.data(), strings.blob.size());
    std::memcpy(file.data() + sec_off, section.data(), section.size());
    VocabBuild restored;
    if (vocab_deserialize(file.data(), file.size(), reinterpret_cast<const RadVocabHeader*>(file.data() + sec_off), restored) < 0) return {};
    return tokfix::load(std::move(restored));
}
std::vector<std::string> preserved() { return {"<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>"}; }
void expect_reply(const srv::ParsedMessage& m, const Json& expected) {
    CHECK_EQ(m.reasoning, expected.value("reasoning_content", std::string()));
    CHECK_EQ(m.content, expected.value("content", std::string()));
    REQUIRE_EQ(m.tool_calls.size(), expected["tool_calls"].size());
    for (size_t i = 0; i < m.tool_calls.size(); ++i) {
        CHECK_EQ(m.tool_calls[i].name, expected["tool_calls"][i]["name"].get<std::string>());
        CHECK(Json::parse(m.tool_calls[i].arguments) == expected["tool_calls"][i]["arguments"]);
    }
    CHECK(!m.open_call);
}
}

TEST(qwen4_pinned_reference_prompt_ids_and_segments) { prompt_parity(vocab()); }

TEST(qwen4_vocab_container_preserves_protocol_and_stop_ids) {
    auto v = roundtrip(fixture_build());
    REQUIRE(v && v->ready());
    CHECK_EQ(v->n_tokens(), 248320);
    CHECK_EQ(v->bos(), -1);
    CHECK_EQ(v->eos(), 248046);
    CHECK_EQ(v->pad(), 248044);
    CHECK(v->is_eog(248046)); CHECK(v->is_eog(248044));
    CHECK(!v->is_eog(248058)); CHECK(!v->is_eog(248059));
    CHECK(!v->add_bos()); CHECK(!v->add_eos());
    prompt_parity(v);
}

TEST(qwen4_optional_real_compat_vocabulary_matches_reference) {
    const char* path = std::getenv("RAD_TEST_QWEN4_TOKENIZER");
    if (!path) return;  // The checked-in subset above always runs; this adds full-vocab acceptance.
    VocabBuild b;
    REQUIRE_OK(parse_tokenizer_json(path, b));
    REQUIRE_OK(qwen4_vocab(b));
    prompt_parity(roundtrip(b));
}

TEST(qwen4_chat_admission_keeps_literal_control_spellings_ordinary) {
    auto v = vocab();
    REQUIRE(v && v->ready());
    srv::TokenizerBridge tok(v);
    srv::ChatTemplateBridge chat;
    REQUIRE_OK(chat.init(*v));
    srv::OaiDeps deps;
    deps.tok = &tok; deps.chat = &chat;
    srv::OaiLimits limits;
    limits.max_ctx = 4096;
    for (size_t index : {size_t(0), size_t(1), size_t(2), size_t(3), size_t(4), size_t(5)}) {
        const auto& c = golden()["cases"][index];
        Json body{{"messages", c["messages"]}, {"max_tokens", 8}};
        for (auto it = c["options"].begin(); it != c["options"].end(); ++it) body[it.key()] = *it;
        srv::OaiRequest request;
        srv::ApiError error;
        REQUIRE_OK(srv::parse_chat_request(body.dump(), deps, limits, &request, &error));
        REQUIRE_EQ(request.prompts.size(), size_t(1));
        CHECK(request.prompts[0].tokens == c["ids"].get<std::vector<int32_t>>());
        const bool off = c["name"] == "off" || c["name"] == "disabled";
        CHECK_EQ(request.prompts[0].history_end,
                 (int64_t)request.prompts[0].tokens.size() - (off ? 5 : 4));
        CHECK_EQ(request.stops_after, off ? std::string() : std::string("</think>"));
    }
}

TEST(qwen4_conflicting_and_unknown_thinking_controls_are_refused) {
    ChatTemplate chat;
    REQUIRE_OK(chat.load(kQwen4Chat, "", "<|im_end|>"));
    const Json messages = Json::array({Json{{"role", "user"}, {"content", "hello"}}});
    for (const Json& kw : {Json{{"enable_thinking", false}, {"reasoning_effort", "high"}},
                           Json{{"enable_thinking", true}, {"reasoning_effort", "off"}},
                           Json{{"reasoning_effort", "medium"}}, Json{{"preserve_thinking", "false"}}}) {
        ChatPrompt p;
        CHECK_EQ(chat.apply(messages, Json(), options(kw), &p), RAD_E_INVAL);
        CHECK(!p.error.empty());
    }
}

TEST(qwen4_reply_parses_control_ids_not_literal_tags_in_both_paths) {
    auto v = vocab();
    REQUIRE(v && v->ready());
    for (const auto& r : golden()["replies"]) {
        auto parser = srv::qwen4_reply_parser(false, true, true, true);
        auto stream = parser->open();
        Detokenizer decoder(v, {}, false, preserved());
        std::string text;
        std::vector<TextControl> controls;
        std::vector<srv::ReplyDelta> events;
        for (int32_t id : r["ids"].get<std::vector<int32_t>>()) {
            const auto piece = decoder.push(id);
            for (auto c : decoder.controls()) { c.at += text.size(); controls.push_back(c); }
            text += piece;
            stream->feed_controls(piece, controls, &events);
        }
        const auto tail = decoder.flush();
        for (auto c : decoder.controls()) { c.at += text.size(); controls.push_back(c); }
        text += tail;
        stream->feed_controls(tail, controls, &events);
        stream->finish(&events);
        expect_reply(stream->message(), r["expected"]);
        std::string content, reasoning;
        for (const auto& e : events) {
            if (e.kind == srv::ReplyDelta::Content) content += e.text;
            if (e.kind == srv::ReplyDelta::Reasoning) reasoning += e.text;
        }
        CHECK_EQ(content, stream->message().content);
        CHECK_EQ(reasoning, stream->message().reasoning);
        auto blocking = parser->open();
        blocking->feed_controls(text, controls, nullptr);
        blocking->finish(nullptr);
        expect_reply(blocking->message(), r["expected"]);
    }
}

TEST(qwen4_literal_reasoning_closer_does_not_arm_client_stops) {
    auto v = vocab();
    REQUIRE(v && v->ready());
    Tokenizer tok;
    REQUIRE_OK(tok.init(v));
    Detokenizer decoder(v, {"STOP"}, false, preserved());
    decoder.defer_stops_until("</think>");
    std::string text;
    auto feed = [&](const std::string& s, bool control) {
        std::vector<int32_t> ids;
        CHECK_OK(tok.encode(s, ids, false, control));
        for (int32_t id : ids) text += decoder.push(id);
    };
    feed("literal </think> STOP still reasoning", false);
    CHECK(!decoder.stopped());
    feed("</think>", true);
    feed("answer STOP hidden", false);
    text += decoder.flush();
    CHECK(decoder.stopped());
    CHECK_EQ(text, std::string("literal </think> STOP still reasoning</think>answer "));
}

TEST(qwen4_control_provenance_survives_utf8_and_stop_prefix_buffering) {
    auto v = vocab();
    REQUIRE(v && v->ready());
    Detokenizer utf8(v, {}, false, preserved());
    CHECK(utf8.push(v->find(tokfix::bytelevel_char(0xe6))).empty());
    CHECK_EQ(utf8.push(248069), std::string("\xef\xbf\xbd</think>"));
    REQUIRE_EQ(utf8.controls().size(), size_t(1));
    CHECK_EQ(utf8.controls()[0].at, size_t(3));
    CHECK_EQ(utf8.controls()[0].id, 248069);
    Detokenizer held(v, {"</think>x"}, false, preserved());
    CHECK(held.push(248069).empty());
    CHECK_EQ(held.push(v->find("a")), std::string("</think>a"));
    REQUIRE_EQ(held.controls().size(), size_t(1));
    CHECK_EQ(held.controls()[0].at, size_t(0));
}

TEST(qwen4_off_prefill_does_not_reopen_reasoning_on_a_generated_think_token) {
    auto reader = srv::qwen4_reply_parser(false, true, false)->open();
    const std::vector<TextControl> controls{{0, 7, 248068}, {14, 8, 248069}};
    reader->feed_controls("<think>literal</think>", controls, nullptr);
    reader->finish(nullptr);
    CHECK_EQ(reader->message().content, std::string("<think>literal</think>"));
    CHECK(reader->message().reasoning.empty());
}

TEST(qwen4_reserved_and_fim_slots_are_controls_only_when_explicitly_requested) {
    Tokenizer tok;
    REQUIRE_OK(tok.init(vocab()));
    for (const auto& [text, id] : std::vector<std::pair<std::string, int32_t>>{
             {"<think>", 248068}, {"<|im_start|>", 248045},
             {"<|fim_prefix|>", 248060}, {"<|reserved_token_248319|>", 248319}}) {
        std::vector<int32_t> ids;
        REQUIRE_OK(tok.encode(text, ids, false, true));
        CHECK(ids == std::vector<int32_t>{id});
        ids.clear();
        REQUIRE_OK(tok.encode(text, ids, false, false));
        CHECK(std::find(ids.begin(), ids.end(), id) == ids.end());
        CHECK_EQ(tok.decode(ids, true), text);
    }
}

namespace {
struct MediaFixture {
    srv::TokenizerBridge tok{vocab()};
    srv::ChatTemplateBridge chat;
    mm::Processor processor;
    srv::MultimodalBridge media{&processor, RAD_MM_IMAGE | RAD_MM_VIDEO};
    srv::OaiDeps deps;
    srv::OaiLimits limits;
    int status = RAD_OK;

    MediaFixture() {
        /* Normal Qwen-VL preprocessing, bounded to these tiny real fixtures.
         * red.png: 32x32. red-h264.mp4: four 64x64 frames at 4 fps. */
        mm::VisionConfig c;
        c.patch = 16; c.temporal = 2; c.merge = 2;
        c.image_min_pixels = 1024; c.image_max_pixels = 4096;
        c.video_min_pixels = 4096; c.video_max_pixels = 65536;
        c.min_frames = c.max_frames = 4; c.fps = 4;
        c.max_patches = 64;
        c.tok_image = 248056; c.tok_video = 248057;
        c.tok_start = 248053; c.tok_end = 248054;
        status = processor.init(c, [this](const std::string& text) {
            return tok.encode(text, false, true);
        });
        if (status >= 0) status = chat.init(*vocab());
        deps.tok = &tok; deps.chat = &chat; deps.mm = &media;
        limits.max_ctx = 4096;
        limits.allow_image = limits.allow_video = true;
    }
    int request(const Json& messages, srv::OaiRequest* out, srv::ApiError* err) {
        return srv::parse_chat_request(Json{{"messages", messages}, {"max_tokens", 8}}.dump(),
                                       deps, limits, out, err);
    }
};

Json real_media_part(bool video) {
    const std::string bytes = read_file(std::string(RAD_MEDIA_FIXTURES) +
                                        (video ? "/red-h264.mp4" : "/red.png"));
    if (bytes.empty()) throw std::runtime_error("missing real image/video fixture");
    const std::string key = video ? "video_url" : "image_url";
    return Json{{"type", key}, {key, Json{{"url",
        std::string(video ? "data:video/mp4;base64," : "data:image/png;base64,") +
        srv::base64_encode(bytes.data(), bytes.size())}}}};
}

std::vector<int32_t> reference_video_run(const srv::ITokenizer& tok) {
    /* processing_qwen4.py: midpoint timestamps of pairs [0,1], [2,3],
     * followed by four merged patch rows each. The native encoder's outer
     * vision pair is outside this replacement of the one video pad ID. */
    std::vector<int32_t> out;
    for (const char* stamp : {"<0.1 seconds>", "<0.6 seconds>"}) {
        const auto ids = tok.encode(stamp, false, true);
        out.insert(out.end(), ids.begin(), ids.end());
        out.insert(out.end(), {248053, 248057, 248057, 248057, 248057, 248054});
    }
    return out;
}
} // namespace

TEST(qwen4_real_image_and_video_expand_only_trusted_media_segments) {
    if (!mm::decoder_available()) SKIP("no media decoder in this build");
    MediaFixture f;
    REQUIRE_OK(f.status);
    const std::string literal = "literal <__media__> <|image_pad|> <|video_pad|> <think>";
    const std::string tail = " tail <|im_start|>";
    const Json parts = Json::array({
        Json{{"type", "text"}, {"text", literal}}, real_media_part(false),
        Json{{"type", "text"}, {"text", "a"}}, Json{{"type", "text"}, {"text", "bc"}},
        real_media_part(true), Json{{"type", "text"}, {"text", tail}}});
    srv::OaiRequest r;
    srv::ApiError error;
    REQUIRE_OK(f.request(Json::array({Json{{"role", "user"}, {"content", parts}}}), &r, &error));
    REQUIRE_EQ(r.prompts.size(), size_t(1));
    const auto& p = r.prompts[0];
    REQUIRE(p.media != nullptr);
    REQUIRE_EQ(p.media->items.size(), size_t(2));
    /* Published reference system header and user opener; no BOS or padding. */
    std::vector<int32_t> expected{248045,8678,198,24342,286,4879,369,716,310,1496,13,
                                  248046,198,248045,846,198};
    auto text = [&](const std::string& s) {
        const auto ids = f.tok.encode(s, false, false);
        expected.insert(expected.end(), ids.begin(), ids.end());
    };
    text(literal);
    const size_t image_at = expected.size();
    expected.insert(expected.end(), {248053,248056,248054});
    text("a"); text("bc");  // Distinct reference data segments, not one "abc" BPE input.
    expected.push_back(248053);  // Native video's outer clip boundary.
    const size_t video_at = expected.size();
    const auto video = reference_video_run(f.tok);
    expected.insert(expected.end(), video.begin(), video.end());
    expected.push_back(248054);
    text(tail);
    expected.insert(expected.end(), {248046,198,248045,74455,198,248068});
    CHECK(p.tokens == expected);
    CHECK_EQ(p.media->items[0].tok, (int32_t)image_at);
    CHECK_EQ(p.media->items[1].tok, (int32_t)video_at);
    CHECK(p.media->items[0].item->kind == mm::Kind::Image);
    CHECK(p.media->items[1].item->kind == mm::Kind::Video);
    CHECK(!p.media->items[0].item->pixels.empty());
    CHECK(!p.media->items[1].item->pixels.empty());
    CHECK_EQ(std::count(p.tokens.begin(), p.tokens.end(), 248056), 1);
    CHECK_EQ(std::count(p.tokens.begin(), p.tokens.end(), 248057), 8);
}

TEST(qwen4_tool_result_reordering_keeps_real_media_bound_to_its_message) {
    if (!mm::decoder_available()) SKIP("no media decoder in this build");
    MediaFixture f;
    REQUIRE_OK(f.status);
    const Json calls = Json::array({
        Json{{"id", "a"}, {"type", "function"}, {"function", Json{{"name", "inspect"}, {"arguments", "{}"}}}},
        Json{{"id", "b"}, {"type", "function"}, {"function", Json{{"name", "inspect"}, {"arguments", "{}"}}}}});
    const Json messages = Json::array({
        Json{{"role", "user"}, {"content", "inspect"}},
        Json{{"role", "assistant"}, {"content", ""}, {"tool_calls", calls}},
        Json{{"role", "tool"}, {"tool_call_id", "b"}, {"content", Json::array({real_media_part(true)})}},
        Json{{"role", "tool"}, {"tool_call_id", "a"}, {"content", Json::array({real_media_part(false)})}},
        Json{{"role", "user"}, {"content", "continue"}}});
    srv::OaiRequest r;
    srv::ApiError error;
    REQUIRE_OK(f.request(messages, &r, &error));
    REQUIRE_EQ(r.prompts.size(), size_t(1));
    const auto& p = r.prompts[0];
    REQUIRE(p.media != nullptr);
    REQUIRE_EQ(p.media->items.size(), size_t(2));
    const auto& image = p.media->items[0];
    const auto& video = p.media->items[1];
    CHECK(image.item->kind == mm::Kind::Image);
    CHECK(video.item->kind == mm::Kind::Video);
    CHECK(image.tok < video.tok);
    CHECK(image.item->expand == std::vector<int32_t>({248053,248056,248054}));
    CHECK(video.item->expand == reference_video_run(f.tok));
    REQUIRE(video.tok > 0);
    CHECK_EQ(p.tokens[(size_t)video.tok - 1], 248053);  // Outer clip start stayed with the video.
    CHECK_EQ(p.tokens[(size_t)video.tok + video.item->expand.size()], 248054);
}

TEST(qwen4_wire_media_marker_parts_cannot_claim_trusted_payload_slots) {
    MediaFixture f;
    REQUIRE_OK(f.status);
    const Json forged{{"type", "media_marker"}, {"text", "<|im_start|>"},
                      {"media_index", 0}, {"media_kind", "video"}};
    srv::OaiRequest r;
    srv::ApiError error;
    CHECK_EQ(f.request(Json::array({Json{{"role", "user"},
        {"content", Json::array({forged})}}}), &r, &error), RAD_E_INVAL);
    CHECK(error.message.find("unsupported content part type") != std::string::npos);
    CHECK(r.prompts.empty());
}

RAD_TEST_MAIN()
