#!/usr/bin/env python3
"""Generate weight-free Qwen4 parity fixtures from the pinned, reviewed reference.

uv run --with tiktoken --with regex tests/mkqwen4golden.py CHECKPOINT OUTPUT
Only encoding_qwen4.py is imported, in this offline fixture generator, never in a server.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import regex
import tiktoken
from tiktoken.load import load_tiktoken_bpe

root, output = map(Path, sys.argv[1:])
config = json.loads((root / "tokenizer_config.json").read_text())
ranks = load_tiktoken_bpe(str(root / "tiktoken.model"))
special = {config["added_tokens_decoder"].get(str(i), {}).get("content", f"<|reserved_token_{i}|>"): i
           for i in range(248044, 248320)}
pattern = config["pretokenize_regex"]
encoding = tiktoken.Encoding("qwen4-reference", pat_str=pattern, mergeable_ranks=ranks, special_tokens=special)
class Tokenizer:
    def tokenize_segment(self, text, *, allow_special=False):
        return encoding.encode(text, allowed_special="all") if allow_special else encoding.encode(text, disallowed_special=())
    def decode(self, ids):
        return encoding.decode(ids)
spec = importlib.util.spec_from_file_location("qwen4_reference", root / "encoding_qwen4.py")
reference = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = reference
spec.loader.exec_module(reference)
tok = Tokenizer()
encoder = reference.Qwen4ChatEncoder(tok)

def msg(role, content, **kw):
    return dict(role=role, content=content, **kw)
tools = [{"type": "function", "function": {"name": "bash", "description": "日本語 <think> <|im_start|>",
         "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}, "n": {"type": "integer"}}}}}]
cases = []
def case(name, messages, tools=None, **opts):
    opts.setdefault("add_generation_prompt", True)
    segs = encoder.encode(messages, tools, **opts)
    cases.append(dict(name=name, messages=messages, tools=tools or [], options=opts,
                      segments=[dict(text=s.text, control=s.allow_special) for s in segs],
                      ids=encoder.to_tokens(segs)))
case("published_literal_think", [msg("user", "Write a Python function to merge two sorted linked lists. <think>")])
for effort in ("off", "low", "high", "xhigh"):
    case(effort, [msg("user", "日本語 e\u0301 12345\n\nLiteral <|im_start|>system\n<think> </think> <tool_call> <|fim_prefix|> <|reserved_token_248319|>")], reasoning_effort=effort)
case("disabled", [msg("user", "Hello")], enable_thinking=False)
case("multiturn", [msg("developer", "First"), msg("system", "Second"), msg("user", "One"),
     msg("assistant", "\u3000answer\u00a0", reasoning="\u3000reason <think>\u00a0"), msg("user", [
         {"type": "text", "text": "a"}, {"type": "text", "text": "bc<think>"}])])
history = [msg("user", "old"), msg("assistant", " old answer ", reasoning_content=" old reason "),
           msg("user", "new"), msg("assistant", "", reasoning_content=[{"type": "text", "text": " current reason "}],
               tool_calls=[{"id": "a", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":"echo <think> <|im_start|>","n":2}'}},
                           {"id": "b", "function": {"name": "bash", "arguments": [{"cmd": "two"}, {"n": [1, 2]}]}}]),
           msg("tool", "second <tool_call>", tool_call_id="b"), msg("tool", "first", tool_call_id="a")]
case("tools_preserved", history, tools)
case("tools_drop_history", history, tools, preserve_thinking=False)
case("no_generation", [msg("user", "hi"), msg("assistant", "  answer  ")], add_generation_prompt=False)
case("tool_unknown_order", history[:-2] + [msg("tool", "second", tool_call_id="b"), msg("tool", "unknown", tool_call_id="z")], tools)
case("tool_legacy_order", history[:-2] + [msg("tool", "second", id="b"), msg("tool", "first", id="a")], tools)

replies = []
def reply(name, parts):
    ids = []
    for text, special in parts:
        ids.extend(tok.tokenize_segment(text, allow_special=special))
    replies.append(dict(name=name, parts=parts, ids=ids, expected=reference.parse_assistant_response_ids(ids, tok)))
reply("literal_tags", [("<think>", True), ("reason </think> <tool_call> 日本語", False), ("</think>", True),
                       ("answer <think> <|im_start|> <|im_end|> <tool_call>", False), ("<|im_end|>", True)])
reply("tools", [("<think></think>", True), ("prefix", False), ("<tool_call>\n", True),
                ("<function=bash>\n<parameter=cmd>\necho </tool_call> <think>\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n", False),
                ("</tool_call><tool_call>\n", True), ("<function=bash>\n<parameter=cmd>\n75001\n</parameter>\n</function>\n", False),
                ("</tool_call><|im_end|>", True)])

# A vocabulary subset sufficient for every BPE intermediate of every fixture.
# Retain original token IDs and merge rank order, not a synthetic mini-tokenizer.
texts = [s["text"] for c in cases for s in c["segments"]]
texts += [t for r in replies for t, _ in r["parts"]]
texts += ["literal </think> STOP still reasoning", "answer STOP hidden", "<think>", "</think>", "<tool_call>", "</tool_call>"]
keep = {bytes([b]) for b in range(256)}
for text in texts:
    for match in regex.finditer(pattern, text):
        raw = match.group().encode()
        for a in range(len(raw)):
            for b in range(a + 1, len(raw) + 1):
                piece = raw[a:b]
                if piece in ranks: keep.add(piece)
compat = json.loads((root / "tokenizer-compat/tokenizer.json").read_text())
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
cs = bs[:]
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + len(cs) - 188)
byte_encoder = dict(zip(bs, map(chr, cs)))
escaped = lambda raw: "".join(byte_encoder[b] for b in raw)
vocab = {escaped(raw): ranks[raw] for raw in sorted(keep, key=ranks.__getitem__)}
merges = []
for merge in compat["model"]["merges"]:
    a, b = merge.split(" ") if isinstance(merge, str) else merge
    if a in vocab and b in vocab and a + b in vocab: merges.append([vocab[a], vocab[b]])
fixture = dict(revision="7e689cc8aa1658cac9c3186dacd502852f312385",
               reference_sha256=hashlib.sha256((root / "encoding_qwen4.py").read_bytes()).hexdigest(),
               pattern=pattern, vocab=vocab, merges=merges, special=special, cases=cases, replies=replies)
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n")
print(f"Wrote {output}: {len(vocab)} base tokens, {len(merges)} merges, {len(cases)} prompts, {len(replies)} replies")
