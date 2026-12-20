#include "src/models/nemochonk/text/tool_dialect.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <gufo/ext/json.hpp>
#include <gufo/ext/text.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::nemochonk {
namespace {

std::string_view TrimAscii(std::string_view value) {
  while (!value.empty() && static_cast<unsigned char>(value.front()) <= 0x20 &&
         value.front() != '\0')
    value.remove_prefix(1);
  while (!value.empty() && static_cast<unsigned char>(value.back()) <= 0x20 &&
         value.back() != '\0')
    value.remove_suffix(1);
  return value;
}

// Finds the end of the JSON value beginning at `start` (balanced strings and
// containers). Returns npos when incomplete.
std::size_t JsonValueEnd(std::string_view text, std::size_t start) {
  std::size_t i = start;
  while (i < text.size() && (text[i] == ' ' || text[i] == '\n' ||
                             text[i] == '\r' || text[i] == '\t'))
    ++i;
  if (i >= text.size())
    return std::string_view::npos;
  const char first = text[i];
  if (first == '{' || first == '[') {
    int depth = 0;
    bool in_string = false, escaped = false;
    for (std::size_t j = i; j < text.size(); ++j) {
      const char c = text[j];
      if (in_string) {
        if (escaped)
          escaped = false;
        else if (c == '\\')
          escaped = true;
        else if (c == '"')
          in_string = false;
        continue;
      }
      if (c == '"') {
        in_string = true;
      } else if (c == '{' || c == '[') {
        ++depth;
      } else if (c == '}' || c == ']') {
        if (--depth == 0)
          return j + 1;
      }
    }
    return std::string_view::npos;
  }
  if (first == '"') {
    bool escaped = false;
    for (std::size_t j = i + 1; j < text.size(); ++j) {
      const char c = text[j];
      if (escaped)
        escaped = false;
      else if (c == '\\')
        escaped = true;
      else if (c == '"')
        return j + 1;
    }
    return std::string_view::npos;
  }
  std::size_t j = i + 1;
  while (j < text.size() && text[j] != ',' && text[j] != '}' &&
         text[j] != ']' && text[j] != ' ' && text[j] != '\n' &&
         text[j] != '\r' && text[j] != '\t')
    ++j;
  return j;
}

void AppendJsonArguments(const gufo::json::Value& value,
                         std::vector<ext::ScannedToolArgument>* arguments) {
  if (!value.is_object())
    return;
  for (const auto& entry : value.members()) {
    const auto& name = entry.first;
    const auto& field = entry.second;
    ext::ScannedToolArgument arg;
    arg.name = name;
    if (field.is_string()) {
      arg.value = field.str();
      arg.is_string = true;
    } else {
      arg.value = field.dump();
      arg.is_string = false;
    }
    arguments->push_back(std::move(arg));
  }
}

// Decodes a (possibly truncated) JSON string body, holding back an
// incomplete trailing escape.
std::string DecodePartialString(std::string_view body) {
  std::string out;
  for (std::size_t i = 0; i < body.size();) {
    const char c = body[i];
    if (c != '\\') {
      out.push_back(c);
      ++i;
      continue;
    }
    if (i + 1 >= body.size())
      break;
    const char e = body[i + 1];
    if (e == 'u') {
      if (i + 6 > body.size())
        break;
      const auto decode_unit = [](std::string_view quoted,
                                  std::string* value) {
        try {
          const auto parsed = gufo::json::parse(quoted);
          if (!parsed.is_string())
            return false;
          *value = parsed.str();
          return true;
        } catch (...) {
          return false;
        }
      };
      std::string decoded;
      if (decode_unit("\"" + std::string(body.substr(i, 6)) + "\"",
                      &decoded)) {
        out += decoded;
      } else if (i + 12 <= body.size() &&
                 decode_unit("\"" + std::string(body.substr(i, 12)) + "\"",
                             &decoded)) {
        out += decoded;
        i += 12;
        continue;
      } else {
        break;
      }
      i += 6;
      continue;
    }
    switch (e) {
      case 'n':
        out.push_back('\n');
        break;
      case 't':
        out.push_back('\t');
        break;
      case 'r':
        out.push_back('\r');
        break;
      case 'b':
        out.push_back('\b');
        break;
      case 'f':
        out.push_back('\f');
        break;
      default:
        out.push_back(e);
        break;
    }
    i += 2;
  }
  return out;
}

std::optional<std::string> PartialStringArgument(std::string_view text,
                                                 std::size_t start,
                                                 std::string* name) {
  const std::size_t limit = text.size();
  // Only an unterminated string that is a property value can be streamed.
  // Track the currently open string: a key such as `"timeout` after a comma
  // is not a value, even though an earlier value string exists.
  bool in_string = false, escaped = false;
  std::size_t open_quote = std::string_view::npos;
  for (std::size_t i = start; i < limit; ++i) {
    const char c = text[i];
    if (in_string) {
      if (escaped)
        escaped = false;
      else if (c == '\\')
        escaped = true;
      else if (c == '"') {
        in_string = false;
        open_quote = std::string_view::npos;
      }
    } else if (c == '"') {
      in_string = true;
      open_quote = i;
    }
  }
  if (!in_string || open_quote == std::string_view::npos)
    return std::nullopt;
  std::size_t colon = open_quote;
  while (colon > start && (text[colon - 1] == ' ' || text[colon - 1] == '\t' ||
                           text[colon - 1] == '\n' || text[colon - 1] == '\r'))
    --colon;
  if (colon == start || text[colon - 1] != ':')
    return std::nullopt;
  --colon;  // at ':'
  std::size_t name_end = colon;
  while (name_end > start &&
         (text[name_end - 1] == ' ' || text[name_end - 1] == '\t' ||
          text[name_end - 1] == '\n' || text[name_end - 1] == '\r'))
    --name_end;
  if (name_end <= start || text[name_end - 1] != '"')
    return std::nullopt;
  const std::size_t key_close = name_end - 1;
  std::size_t key_open = key_close;
  while (key_open > start) {
    --key_open;
    if (text[key_open] == '"' && (key_open == start || text[key_open - 1] != '\\'))
      break;
  }
  if (text[key_open] != '"' || key_open == key_close)
    return std::nullopt;
  try {
    const auto parsed =
        gufo::json::parse(text.substr(key_open, name_end - key_open));
    if (!parsed.is_string())
      return std::nullopt;
    *name = parsed.str();
  } catch (...) {
    return std::nullopt;
  }
  return DecodePartialString(
      text.substr(open_quote + 1, limit - open_quote - 1));
}

}  // namespace

const sampling::JsonConstraint::ToolSyntax& NemoToolSyntax() {
  static const sampling::JsonConstraint::ToolSyntax syntax{
      .open = "[TOOL_CALLS]",
      .name_prefix = "",
      .name_suffix = "[ARGS]",
      .close = "",
      .name_delimiters = "[",
      .reasoning_header = false,
  };
  return syntax;
}

void ScanNemoToolCalls(std::string_view text,
                       std::span<const std::string_view> markers,
                       std::vector<ext::ScannedToolCall>* calls,
                       std::vector<std::pair<std::size_t, std::size_t>>* spans,
                       bool partial) {
  const std::string_view marker = "[TOOL_CALLS]";
  std::size_t cursor = 0;
  while (cursor < text.size()) {
    const std::size_t call_start = text.find(marker, cursor);
    if (call_start == std::string_view::npos)
      break;
    std::size_t name_start = call_start + marker.size();
    const std::size_t args = text.find("[ARGS]", name_start);
    if (args == std::string_view::npos) {
      if (partial && name_start < text.size()) {
        // A call header is still arriving; emit a partial with its name so
        // the streamed parser can show progress.
        ext::ScannedToolCall call;
        call.complete = false;
        call.name = std::string(text.substr(name_start));
        calls->push_back(std::move(call));
      }
      break;
    }
    const std::size_t json_start = args + 6;
    const std::size_t json_end = JsonValueEnd(text, json_start);
    ext::ScannedToolCall call;
    call.name = std::string(text.substr(name_start, args - name_start));
    bool valid = !call.name.empty() && call.name.find('[') == std::string::npos;
    std::size_t complete_end = json_end;
    if (json_end == std::string_view::npos) {
      if (partial && json_start < text.size()) {
        std::string pending_name;
        const auto pending =
            PartialStringArgument(text, json_start, &pending_name);
        if (pending) {
          call.unfinished = ext::ScannedToolArgument{
              .name = pending_name,
              .value = *pending,
              .is_string = true,
          };
        }
        call.valid = valid;
        call.complete = false;
        if (!call.name.empty()) {
          calls->push_back(std::move(call));
        }
      }
      break;
    }
    try {
      const auto parsed =
          gufo::json::parse(text.substr(json_start, complete_end - json_start));
      if (!parsed.is_object())
        valid = false;
      else
        AppendJsonArguments(parsed, &call.arguments);
    } catch (...) {
      valid = false;
    }
    call.valid = valid;
    call.complete = valid;
    if (!valid) {
      if (partial && !call.name.empty())
        calls->push_back(std::move(call));
      cursor = complete_end;
      continue;
    }
    if (spans != nullptr)
      spans->emplace_back(call_start, complete_end);
    calls->push_back(std::move(call));
    cursor = complete_end;
  }
  (void)markers;
}

ext::ToolDialect NemoToolDialect() {
  return {
      .format = sampling::JsonConstraint::ToolFormat::kJson,
      .markers = {"[TOOL_CALLS]"},
      .reasoning_markers = {"[TOOL_CALLS]"},
      .closers = {},
      .scan_tool_calls = &ScanNemoToolCalls,
      .id = std::string(kNemoToolDialectId),
      .syntax = NemoToolSyntax(),
  };
}

}  // namespace gufo::models::nemochonk
