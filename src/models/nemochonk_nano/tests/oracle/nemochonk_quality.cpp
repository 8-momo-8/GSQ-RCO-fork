// Full-vocabulary quality evaluator for the NemoChonk engine.
//
//   nemochonk_nano_quality --model GGUF --generate PROMPTS.tsv --corpus OUT
//                          [--mtp MTP]
//   nemochonk_nano_quality --model GGUF --corpus CORPUS --write-ref REF
//                          [--mtp MTP] [--rows K]
//   nemochonk_nano_quality --model GGUF --corpus CORPUS --ref REF
//                          [--mtp MTP] [--rows K]
//
// A PROMPTS.tsv line is: domain <TAB> effort <TAB> style <TAB> max_new <TAB>
// text, with effort low|high|max and style short|long|longctx. Prompts are
// rendered through the model's chat template with that reasoning effort and a
// greedy continuation of at most max_new tokens is recorded in a corpus file
// (prompt and response token ids, domain/effort/style labels).
//
// The reference mode teacher-forces every response token through Decode
// (one token at a time) and writes the full-vocabulary fp16 logits predicting
// each response token, in corpus order. The comparison mode runs the same
// teacher forcing through Verify batches of `rows` rows (whose rows equal
// one-token Decode bit for bit) and reports full-vocabulary KL(reference ||
// candidate), top-1 agreement and selected-logit agreement overall and by
// domain, effort and style.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_engine.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_chat_template.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tokenizer.hpp"

namespace {

using namespace gufo::models::nemochonk;
namespace nt = nemochonk::text;

constexpr std::uint32_t kMagic = 0x5243514e;  // NQCR little endian
constexpr std::uint32_t kVersion = 1;

std::uint16_t FloatToHalf(float f) {
  std::uint32_t bits;
  std::memcpy(&bits, &f, 4);
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  int exp = static_cast<int>((bits >> 23) & 0xffu) - 127;
  std::uint32_t mant = bits & 0x7fffffu;
  if (exp > 15)
    return static_cast<std::uint16_t>(sign | 0x7c00u);
  if (exp < -24)
    return static_cast<std::uint16_t>(sign);
  if (exp < -14) {
    mant |= 0x800000u;
    const int shift = -14 - exp;
    std::uint32_t half = mant >> (13 + shift);
    half += (mant >> (12 + shift)) & 1u;
    return static_cast<std::uint16_t>(sign | half);
  }
  std::uint32_t half = sign | (static_cast<std::uint32_t>(exp + 15) << 10) |
                       (mant >> 13);
  half += (mant >> 12) & 1u;
  return static_cast<std::uint16_t>(half);
}

float HalfToFloat(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  std::uint32_t exp = (h >> 10) & 0x1fu;
  std::uint32_t mant = h & 0x3ffu;
  std::uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      exp += 1;
      mant &= 0x3ffu;
      bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

struct Record {
  std::string domain;
  std::uint8_t effort{0};  // 0 low, 1 high, 2 max
  std::uint8_t style{0};   // 0 short, 1 long, 2 longctx
  std::vector<std::int32_t> prompt;
  std::vector<std::int32_t> response;
};

const char* EffortName(std::uint8_t e) {
  return e == 0 ? "low" : e == 1 ? "high" : "max";
}
const char* StyleName(std::uint8_t s) {
  return s == 0 ? "short" : s == 1 ? "long" : "longctx";
}
std::uint8_t ParseEffort(std::string_view s) {
  if (s == "low") return 0;
  if (s == "high") return 1;
  if (s == "max") return 2;
  std::fprintf(stderr, "bad effort %.*s\n", int(s.size()), s.data());
  std::exit(2);
}
std::uint8_t ParseStyle(std::string_view s) {
  if (s == "short") return 0;
  if (s == "long") return 1;
  if (s == "longctx") return 2;
  std::fprintf(stderr, "bad style %.*s\n", int(s.size()), s.data());
  std::exit(2);
}

void PutU32(std::ofstream& f, std::uint32_t v) {
  f.write(reinterpret_cast<const char*>(&v), 4);
}
bool GetU32(std::ifstream& f, std::uint32_t* v) {
  return static_cast<bool>(f.read(reinterpret_cast<char*>(v), 4));
}

void SaveCorpus(const std::string& path, const std::vector<Record>& records) {
  std::ofstream f(path, std::ios::binary);
  PutU32(f, kMagic);
  PutU32(f, kVersion);
  PutU32(f, static_cast<std::uint32_t>(records.size()));
  for (const auto& r : records) {
    PutU32(f, static_cast<std::uint32_t>(r.domain.size()));
    f.write(r.domain.data(), r.domain.size());
    PutU32(f, r.effort);
    PutU32(f, r.style);
    PutU32(f, static_cast<std::uint32_t>(r.prompt.size()));
    PutU32(f, static_cast<std::uint32_t>(r.response.size()));
    f.write(reinterpret_cast<const char*>(r.prompt.data()), r.prompt.size() * 4);
    f.write(reinterpret_cast<const char*>(r.response.data()),
            r.response.size() * 4);
  }
  if (!f)
    throw std::runtime_error("cannot write corpus " + path);
}

std::vector<Record> LoadCorpus(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot read corpus " + path);
  std::uint32_t magic = 0, version = 0, n = 0;
  if (!GetU32(f, &magic) || magic != kMagic || !GetU32(f, &version) ||
      version != kVersion || !GetU32(f, &n))
    throw std::runtime_error("bad corpus header");
  std::vector<Record> out(n);
  for (auto& r : out) {
    std::uint32_t dlen = 0;
    if (!GetU32(f, &dlen))
      throw std::runtime_error("truncated corpus");
    r.domain.resize(dlen);
    if (!f.read(r.domain.data(), dlen))
      throw std::runtime_error("truncated corpus");
    std::uint32_t effort = 0, style = 0, plen = 0, rlen = 0;
    if (!GetU32(f, &effort) || !GetU32(f, &style) || !GetU32(f, &plen) ||
        !GetU32(f, &rlen))
      throw std::runtime_error("truncated corpus");
    r.effort = static_cast<std::uint8_t>(effort);
    r.style = static_cast<std::uint8_t>(style);
    r.prompt.resize(plen);
    r.response.resize(rlen);
    if (!f.read(reinterpret_cast<char*>(r.prompt.data()), plen * 4) ||
        !f.read(reinterpret_cast<char*>(r.response.data()), rlen * 4))
      throw std::runtime_error("truncated corpus");
  }
  return out;
}

struct PromptLine {
  std::string domain;
  std::uint8_t effort{0};
  std::uint8_t style{0};
  std::uint32_t max_new{0};
  std::string text;
};

std::vector<PromptLine> LoadPrompts(const std::string& path) {
  std::ifstream f(path);
  if (!f)
    throw std::runtime_error("cannot read prompts " + path);
  std::vector<PromptLine> out;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    PromptLine p;
    {
      std::string_view v(line);
      std::string_view cols[4];
      std::size_t at = 0;
      bool ok = true;
      for (int c = 0; c < 4; ++c) {
        const auto tab = v.find('\t', at);
        if (tab == std::string_view::npos) {
          ok = false;
          break;
        }
        cols[c] = v.substr(at, tab - at);
        at = tab + 1;
      }
      if (!ok) {
        std::fprintf(stderr, "bad prompt line: %s\n", line.c_str());
        return {};
      }
      p.domain = std::string(cols[0]);
      p.effort = ParseEffort(cols[1]);
      p.style = ParseStyle(cols[2]);
      p.max_new = static_cast<std::uint32_t>(std::strtoul(
          std::string(cols[3]).c_str(), nullptr, 10));
      p.text = std::string(v.substr(at));
    }
    out.push_back(std::move(p));
  }
  return out;
}

template <typename T>
T* DevAlloc(std::size_t n) {
  T* p = nullptr;
  if (hipMalloc(&p, n * sizeof(T)) != hipSuccess)
    throw std::runtime_error("hipMalloc failed");
  return p;
}

bool RenderPrompt(const nt::Tokenizer& tok, const PromptLine& line,
                  std::vector<std::int32_t>* ids, std::string* error) {
  nt::Message m = nt::Message::Text("user", line.text);
  nt::RenderOptions opts;
  opts.reasoning_effort = EffortName(line.effort);
  nt::Rendered rendered;
  if (!nt::RenderChat({m}, {}, opts, &rendered, error))
    return false;
  nt::PromptTokens pt;
  if (!nt::Tokenize(tok, rendered, {}, &pt, error))
    return false;
  ids->assign(pt.ids.begin(), pt.ids.end());
  return true;
}

struct EngineHolder {
  std::unique_ptr<Engine> engine;
};

std::unique_ptr<Engine> LoadEngine(const std::string& model,
                                   const std::string& mtp,
                                   std::size_t context) {
  std::string err;
  auto e = Engine::Load(model, context, &err, mtp);
  if (!e) {
    std::fprintf(stderr, "load: %s\n", err.c_str());
    std::exit(1);
  }
  return e;
}

bool WriteF16Row(std::ofstream& f, const float* row, int V) {
  static thread_local std::vector<std::uint16_t> buf;
  buf.resize(static_cast<std::size_t>(V));
  for (int i = 0; i < V; ++i)
    buf[static_cast<std::size_t>(i)] = FloatToHalf(row[i]);
  f.write(reinterpret_cast<const char*>(buf.data()),
          static_cast<std::size_t>(V) * 2);
  return static_cast<bool>(f);
}

std::uint16_t ReadU16(std::ifstream& f, bool* ok) {
  std::uint16_t v = 0;
  if (!f.read(reinterpret_cast<char*>(&v), 2)) {
    *ok = false;
    return 0;
  }
  return v;
}

struct Stats {
  std::uint64_t n{0};
  double kl_sum{0}, kl_max{0};
  std::uint64_t top1{0};
  std::uint64_t nll_better{0};
  double ref_nll_sum{0}, cand_nll_sum{0};
};

void AddRow(Stats* s, const std::uint16_t* ref_bits, const float* cand,
            int V) {
  static thread_local std::vector<float> ref;
  ref.resize(static_cast<std::size_t>(V));
  float mx = -1e30f;
  int ref_arg = 0, cand_arg = 0;
  float ref_best = -1e30f, cand_best = -1e30f;
  for (int i = 0; i < V; ++i) {
    const float r = HalfToFloat(ref_bits[i]);
    ref[static_cast<std::size_t>(i)] = r;
    if (r > ref_best) {
      ref_best = r;
      ref_arg = i;
    }
    const float c = cand[i];
    if (c > cand_best) {
      cand_best = c;
      cand_arg = i;
    }
    mx = std::max(mx, std::max(r, c));
  }
  double zr = 0, zc = 0;
  for (int i = 0; i < V; ++i) {
    zr += std::exp(static_cast<double>(ref[static_cast<std::size_t>(i)] - mx));
    zc += std::exp(static_cast<double>(cand[i] - mx));
  }
  const double lzr = std::log(zr) + mx;
  const double lzc = std::log(zc) + mx;
  double kl = 0;
  const double inv_zr = 1.0 / zr;
  for (int i = 0; i < V; ++i) {
    const float r = ref[static_cast<std::size_t>(i)];
    const float c = cand[i];
    const double p = std::exp(static_cast<double>(r - mx)) * inv_zr;
    if (p > 0.0)
      kl += p * ((static_cast<double>(r) - lzr) -
                 (static_cast<double>(c) - lzc));
  }
  Stats& st = *s;
  st.n += 1;
  st.kl_sum += kl;
  if (kl > st.kl_max)
    st.kl_max = kl;
  if (ref_arg == cand_arg)
    st.top1 += 1;
}

void PrintStats(const char* label, const Stats& s) {
  if (s.n == 0)
    return;
  const double inv = 1.0 / static_cast<double>(s.n);
  std::printf("%-18s n=%5llu meanKL=%9.3e maxKL=%9.3e top1=%7.3f%%\n", label,
              static_cast<unsigned long long>(s.n), s.kl_sum * inv, s.kl_max,
              100.0 * static_cast<double>(s.top1) * inv);
}

// Runs the response teacher forcing of one corpus record and hands each
// prediction row (in response-token order) to `sink(step, row)` as fp32 host
// logits. The prompt's post-prefill logits predict response[0]; every other
// response token is predicted by a Decode (rows=1) or Verify batch.
template <typename Sink>
void TeacherForceRecord(Engine& e, Session& s, const Record& r,
                        float* dlog, std::vector<float>& host, int rows_hint,
                        Sink&& sink) {
  using namespace gufo::models::nemochonk;
  const int V = static_cast<int>(Config::kVocab);
  e.Prefill(s, r.prompt, true);
  e.Synchronize("quality prefill");
  (void)hipMemcpy(host.data(), s.logits(), static_cast<std::size_t>(V) * 4,
                  hipMemcpyDeviceToHost);
  sink(0, host.data());
  const int L = static_cast<int>(r.response.size());
  if (L <= 1)
    return;
  if (rows_hint <= 1) {
    for (int j = 0; j + 1 < L; ++j) {
      const std::int32_t tok = r.response[static_cast<std::size_t>(j)];
      e.Decode(s, std::span<const std::int32_t>(&tok, 1), dlog);
      e.Synchronize("quality decode");
      (void)hipMemcpy(host.data(), dlog,
                      static_cast<std::size_t>(V) * 4, hipMemcpyDeviceToHost);
      sink(static_cast<std::size_t>(j + 1), host.data());
    }
    return;
  }
  const int kRows = rows_hint;
  const int feed = L - 1;  // tokens that must be fed to predict the rest
  for (int off = 0; off < feed; off += kRows) {
    const int k = std::min(kRows, feed - off);
    e.Verify(s, std::span<const std::int32_t>(
                     r.response.data() + off, static_cast<std::size_t>(k)),
             dlog);
    e.Synchronize("quality verify");
    (void)hipMemcpy(host.data(), dlog,
                    static_cast<std::size_t>(k) * V * 4,
                    hipMemcpyDeviceToHost);
    for (int i = 0; i < k; ++i)
      sink(static_cast<std::size_t>(off + i + 1),
           host.data() + static_cast<std::size_t>(i) * V);
    e.Accept(s, k);
  }
}

int Generate(const std::string& model, const std::string& mtp,
             const std::string& prompts_path, const std::string& corpus_path) {
  const auto lines = LoadPrompts(prompts_path);
  std::string err;
  auto tok = nt::Tokenizer::CreateFromGguf(model, &err);
  if (!tok) {
    std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
    return 1;
  }
  std::vector<Record> records;
  std::size_t max_ctx = 2048;
  for (const auto& line : lines) {
    Record r;
    r.domain = line.domain;
    r.effort = line.effort;
    r.style = line.style;
    if (!RenderPrompt(*tok, line, &r.prompt, &err)) {
      std::fprintf(stderr, "render %s: %s\n", line.domain.c_str(), err.c_str());
      return 1;
    }
    // Response placeholder filled below; size determined by max_new.
    r.response.assign(line.max_new, 0);
    max_ctx = std::max<std::size_t>(
        max_ctx, r.prompt.size() + line.max_new + 32);
    records.push_back(std::move(r));
  }
  auto engine = LoadEngine(model, mtp, max_ctx);
  const int V = static_cast<int>(Config::kVocab);
  float* dlog = DevAlloc<float>(static_cast<std::size_t>(V));
  std::vector<float> host(static_cast<std::size_t>(V));
  const auto t_all = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < records.size(); ++i) {
    Record& r = records[i];
    auto s = engine->NewSession();
    const auto t0 = std::chrono::steady_clock::now();
    engine->Prefill(*s, r.prompt, true);
    const int max_new = static_cast<int>(r.response.size());
    r.response.clear();
    const float* cur = s->logits();
    for (int j = 0; j < max_new; ++j) {
      std::int32_t id = 0;
      engine->ArgmaxHost(cur, 1, &id);
      if (id == static_cast<std::int32_t>(tok->eos_id()))
        break;
      r.response.push_back(id);
      if (j + 1 == max_new)
        break;
      const std::int32_t tok_id = id;
      engine->Decode(*s, std::span<const std::int32_t>(&tok_id, 1), dlog);
      cur = dlog;
    }
    const double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    std::fprintf(stderr, "[%2zu/%zu] %-14s %-4s %-7s prompt=%4zu gen=%4zu %.2fs\n",
                 i + 1, records.size(), r.domain.c_str(), EffortName(r.effort),
                 StyleName(r.style), r.prompt.size(), r.response.size(), sec);
  }
  const double all_sec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all)
          .count();
  std::fprintf(stderr, "generated %zu records in %.1fs\n", records.size(),
               all_sec);
  SaveCorpus(corpus_path, records);
  (void)hipFree(dlog);
  return 0;
}

int Evaluate(const std::string& model, const std::string& mtp,
             const std::string& corpus_path, const std::string& out_path,
             const std::string& ref_path, int rows) {
  const auto records = LoadCorpus(corpus_path);
  std::size_t max_ctx = 2048;
  for (const auto& r : records)
    max_ctx = std::max<std::size_t>(
        max_ctx, r.prompt.size() + r.response.size() + 32);
  const int V = static_cast<int>(Config::kVocab);
  std::ifstream ref;
  if (!ref_path.empty()) {
    ref.open(ref_path, std::ios::binary);
    if (!ref)
      throw std::runtime_error("cannot read reference " + ref_path);
  }
  std::ofstream out;
  if (!out_path.empty()) {
    out.open(out_path, std::ios::binary);
    if (!out)
      throw std::runtime_error("cannot write reference " + out_path);
  }
  auto engine = LoadEngine(model, mtp, max_ctx);
  const int kRows = std::max(1, rows);
  float* dlog = DevAlloc<float>(
      static_cast<std::size_t>(kRows) * static_cast<std::size_t>(V));
  std::vector<float> host(static_cast<std::size_t>(kRows) *
                          static_cast<std::size_t>(V));
  std::vector<std::uint16_t> ref_buf(static_cast<std::size_t>(V));
  std::map<std::string, Stats> by_domain, by_effort, by_style;
  Stats all;
  const auto t_all = std::chrono::steady_clock::now();
  const auto slice_threads = std::max<unsigned>(1u, std::thread::hardware_concurrency());
  for (std::size_t ri = 0; ri < records.size(); ++ri) {
    const Record& r = records[ri];
    if (r.response.empty())
      continue;
    auto s = engine->NewSession();
    std::vector<Stats> row_stats;  // per row results accumulated via thread
    std::vector<std::pair<double, bool>> results(static_cast<std::size_t>(r.response.size()));
    TeacherForceRecord(*engine, *s, r, dlog, host, kRows,
                       [&](std::size_t pos, const float* logits_row) {
                         if (!out_path.empty()) {
                           if (!WriteF16Row(out, logits_row, V))
                             throw std::runtime_error("write failed");
                           return;
                         }
                         bool ok = true;
                         for (int i = 0; i < V; ++i)
                           ref_buf[static_cast<std::size_t>(i)] =
                               ReadU16(ref, &ok);
                         if (!ok)
                           throw std::runtime_error("reference truncated");
                         // KL row computed with parallelism over vocabulary
                         // chunks by a small helper below (single-thread here
                         // for simplicity and deterministic sums).
                         Stats row_st;
                         AddRow(&row_st, ref_buf.data(), logits_row, V);
                         results[pos] = {row_st.kl_sum, row_st.top1 != 0};
                       });
    if (ref_path.empty())
      continue;
    for (std::size_t pos = 0; pos < results.size(); ++pos) {
      Stats one;
      one.n = 1;
      one.kl_sum = results[pos].first;
      one.kl_max = results[pos].first;
      one.top1 = results[pos].second ? 1 : 0;
      // Aggregate into all/domain/effort/style.
      for (Stats* dst :
           {&all, &by_domain[r.domain], &by_effort[EffortName(r.effort)],
            &by_style[StyleName(r.style)]}) {
        dst->n += 1;
        dst->kl_sum += one.kl_sum;
        dst->kl_max = std::max(dst->kl_max, one.kl_max);
        dst->top1 += one.top1;
      }
    }
    const double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all)
            .count();
    std::fprintf(stderr,
                 "[%2zu/%zu] %-14s %-4s %-7s resp=%4zu elapsed=%.1fs\n", ri + 1,
                 records.size(), r.domain.c_str(), EffortName(r.effort),
                 StyleName(r.style), r.response.size(), sec);
  }
  if (!out_path.empty()) {
    out.flush();
    std::fprintf(stderr, "wrote reference %s\n", out_path.c_str());
  }
  if (!ref_path.empty()) {
    std::printf("\n== full-vocabulary KL(reference || candidate), reference "
                "top-1 agreement ==\n");
    PrintStats("all", all);
    for (const auto& [name, st] : by_domain)
      PrintStats(("domain:" + name).c_str(), st);
    for (const auto& [name, st] : by_effort)
      PrintStats(("effort:" + name).c_str(), st);
    for (const auto& [name, st] : by_style)
      PrintStats(("style:" + name).c_str(), st);
  }
  (void)slice_threads;
  (void)hipFree(dlog);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, mtp, prompts, corpus, write_ref, ref;
  int rows = 1;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--model")
      model = next();
    else if (a == "--mtp")
      mtp = next();
    else if (a == "--generate")
      prompts = next();
    else if (a == "--corpus")
      corpus = next();
    else if (a == "--write-ref")
      write_ref = next();
    else if (a == "--ref")
      ref = next();
    else if (a == "--rows")
      rows = std::atoi(next().c_str());
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (model.empty()) {
    std::fprintf(stderr, "--model is required\n");
    return 2;
  }
  try {
    if (!prompts.empty()) {
      if (corpus.empty()) {
        std::fprintf(stderr, "--generate needs --corpus OUTPUT\n");
        return 2;
      }
      return Generate(model, mtp, prompts, corpus);
    }
    if (corpus.empty()) {
      std::fprintf(stderr, "--corpus is required\n");
      return 2;
    }
    if (write_ref.empty() && ref.empty() && false) {
    }
    if (write_ref.empty() && ref.empty()) {
      std::fprintf(stderr, "--write-ref or --ref is required\n");
      return 2;
    }
    return Evaluate(model, mtp, corpus, write_ref, ref, rows);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
}
