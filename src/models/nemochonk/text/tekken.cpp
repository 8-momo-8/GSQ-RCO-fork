#include <algorithm>
#include <cstdint>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/models/nemochonk/text/tokenizer.hpp"

namespace gufo::models::nemochonk::text {
namespace {

struct StringViewHash {
  std::size_t operator()(std::string_view s) const noexcept {
    return std::hash<std::string_view>{}(s);
  }
};

bool DecodeBase64(std::string_view input, std::string* output) {
  static constexpr int8_t kInvalid = -1;
  int8_t table[256];
  std::fill(std::begin(table), std::end(table), kInvalid);
  const char* alphabet =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  for (int i = 0; i < 64; ++i)
    table[static_cast<unsigned char>(alphabet[i])] = static_cast<int8_t>(i);
  output->clear();
  output->reserve(input.size() / 4 * 3);
  uint32_t accumulator = 0;
  int bits = 0;
  for (const char c : input) {
    if (c == '=')
      break;
    const int8_t value = table[static_cast<unsigned char>(c)];
    if (value < 0)
      return false;
    accumulator = (accumulator << 6) | static_cast<uint32_t>(value);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      output->push_back(static_cast<char>((accumulator >> bits) & 0xffu));
    }
  }
  return true;
}

void AppendUtf8(std::string* out, char32_t cp) {
  if (cp < 0x80) {
    out->push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

std::string ByteEncode(std::string_view bytes) {
  char32_t cp[256];
  int next = 0;
  for (int b = 0; b < 256; ++b) {
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
                        (b >= 174 && b <= 255);
    cp[b] =
        direct ? static_cast<char32_t>(b) : static_cast<char32_t>(256 + next++);
  }
  std::string out;
  out.reserve(bytes.size() * 2);
  for (const unsigned char b : bytes)
    AppendUtf8(&out, cp[b]);
  return out;
}

struct VocabEntry {
  std::uint32_t rank{0};
  std::string raw;
};

bool ReadText(const std::string& path, std::string* out, std::string* error) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    if (error != nullptr)
      *error = "cannot open " + path;
    return false;
  }
  out->assign(std::istreambuf_iterator<char>(input),
              std::istreambuf_iterator<char>());
  if (input.bad()) {
    if (error != nullptr)
      *error = "cannot read " + path;
    return false;
  }
  return true;
}

}  // namespace

std::unique_ptr<Tokenizer> Tokenizer::CreateFromTekkenJson(
    const std::string& path, std::string* error) {
  const auto fail = [&](std::string message) -> std::unique_ptr<Tokenizer> {
    if (error != nullptr)
      *error = std::move(message);
    return nullptr;
  };
  std::string text;
  if (!ReadText(path, &text, error))
    return nullptr;
  json::Value root;
  try {
    root = json::parse(text);
  } catch (const std::exception& failure) {
    return fail(std::string("cannot parse tekken.json: ") + failure.what());
  }
  if (!root.is_object())
    return fail("tekken.json is not an object");
  const auto* config = root.find("config");
  const auto* vocab_value = root.find("vocab");
  const auto* special_value = root.find("special_tokens");
  if (config == nullptr || !config->is_object() || vocab_value == nullptr ||
      !vocab_value->is_array() || special_value == nullptr ||
      !special_value->is_array()) {
    return fail("tekken.json is missing config, vocab or special_tokens");
  }
  TokenizerData data;
  data.model = "gpt2";
  const std::string pattern = config->member_str("pattern");
  data.pre = pattern.find("\\p{N}{1,3}") != std::string::npos ? "tekken-num3"
                                                              : "tekken";
  data.add_bos = false;
  data.add_eos = false;

  struct Special {
    std::uint32_t rank;
    std::string text;
  };
  std::vector<Special> specials;
  specials.reserve(special_value->size());
  for (const auto& item : special_value->items()) {
    if (!item.is_object())
      return fail("tekken special token is not an object");
    const auto* token_str = item.find("token_str");
    const auto* rank = item.find("rank");
    if (token_str == nullptr || !token_str->is_string() || rank == nullptr ||
        !rank->is_number())
      return fail("tekken special token lacks token_str or rank");
    specials.push_back(
        {static_cast<std::uint32_t>(rank->as_size()), token_str->str()});
  }
  std::sort(specials.begin(), specials.end(),
            [](const Special& a, const Special& b) { return a.rank < b.rank; });
  for (std::size_t i = 0; i < specials.size(); ++i) {
    if (specials[i].rank != i)
      return fail("tekken special token ranks are not contiguous");
    data.tokens.push_back(specials[i].text);
    data.token_types.push_back(3);
    if (specials[i].text == "</s>")
      data.eos_id = static_cast<std::uint32_t>(i);
    if (specials[i].text == "<s>")
      data.bos_id = static_cast<std::uint32_t>(i);
    if (specials[i].text == "<pad>")
      data.pad_id = static_cast<std::uint32_t>(i);
  }

  std::vector<VocabEntry> vocab;
  vocab.reserve(vocab_value->size());
  for (const auto& item : vocab_value->items()) {
    if (!item.is_object())
      return fail("tekken vocab entry is not an object");
    const auto* bytes = item.find("token_bytes");
    const auto* rank = item.find("rank");
    if (bytes == nullptr || !bytes->is_string() || rank == nullptr ||
        !rank->is_number())
      return fail("tekken vocab entry lacks token_bytes or rank");
    VocabEntry entry;
    entry.rank = static_cast<std::uint32_t>(rank->as_size());
    if (!DecodeBase64(bytes->str(), &entry.raw))
      return fail("tekken token_bytes is not valid base64");
    vocab.push_back(std::move(entry));
  }
  std::sort(
      vocab.begin(), vocab.end(),
      [](const VocabEntry& a, const VocabEntry& b) { return a.rank < b.rank; });
  for (std::size_t i = 0; i < vocab.size(); ++i) {
    if (vocab[i].rank != i)
      return fail("tekken vocab ranks are not contiguous");
  }
  std::unordered_map<std::string_view, std::uint32_t, StringViewHash> ranks;
  ranks.reserve(vocab.size() * 2);
  for (const auto& entry : vocab)
    ranks[entry.raw] = entry.rank;

  data.tokens.reserve(data.tokens.size() + vocab.size());
  data.token_types.reserve(data.tokens.size() + vocab.size());
  for (const auto& entry : vocab) {
    data.tokens.push_back(ByteEncode(entry.raw));
    data.token_types.push_back(1);
  }

  data.merges.reserve(532391);
  struct Split {
    std::uint32_t left;
    std::uint32_t right;
  };
  std::vector<Split> local;
  for (std::size_t i = 256; i < vocab.size(); ++i) {
    const std::string_view token = vocab[i].raw;
    local.clear();
    for (std::size_t j = 1; j < token.size(); ++j) {
      const auto left = ranks.find(token.substr(0, j));
      if (left == ranks.end())
        continue;
      const auto right = ranks.find(token.substr(j));
      if (right == ranks.end())
        continue;
      local.push_back({left->second, right->second});
    }
    if (local.empty())
      return fail("no merge split for tekken rank " + std::to_string(i));
    std::sort(local.begin(), local.end(), [](const Split& a, const Split& b) {
      return a.left != b.left ? a.left < b.left : a.right < b.right;
    });
    for (const auto& split : local) {
      data.merges.push_back(ByteEncode(vocab[split.left].raw) + " " +
                            ByteEncode(vocab[split.right].raw));
    }
  }
  return Create(data, error);
}

}  // namespace gufo::models::nemochonk::text
