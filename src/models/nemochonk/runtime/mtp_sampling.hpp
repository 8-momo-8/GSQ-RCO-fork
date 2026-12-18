// Exact speculative proposal and verification helpers for the native
// NemoChonk MTP head. The proposal distribution is a bounded top-k support;
// target verification keeps the full target distribution and uses residual
// sampling on rejection.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/sampling.hpp>
#include <span>
#include <stdexcept>

namespace gufo::models::nemochonk {

inline constexpr std::size_t kNemoMtpCandidates = 64;

struct NemoMtpCandidateLogits {
  std::array<sampling::TokenId, kNemoMtpCandidates> ids{};
  std::array<float, kNemoMtpCandidates> logits{};
  std::size_t size{0};
};

struct NemoMtpProposal {
  std::array<sampling::TokenId, kNemoMtpCandidates> ids{};
  std::array<float, kNemoMtpCandidates> probabilities{};
  std::size_t size{0};
  sampling::TokenId token{0};
  float probability{0.0F};
};

struct NemoMtpVerification {
  sampling::TokenId token{0};
  bool accepted{false};
};

inline NemoMtpProposal SampleNemoMtpProposal(
    const NemoMtpCandidateLogits& candidates,
    const sampling::SamplerState& sampler, std::uint64_t* rng) {
  if (candidates.size == 0 || candidates.size > kNemoMtpCandidates)
    throw std::invalid_argument("invalid MTP candidate count");
  const auto distribution =
      sampler.Distribution(std::span(candidates.logits).first(candidates.size),
                           std::span(candidates.ids).first(candidates.size));
  constexpr std::uint32_t kUnits = 1U << 24;
  std::array<std::uint32_t, kNemoMtpCandidates> mass{};
  NemoMtpProposal proposal;
  proposal.size = distribution.entries().size();
  std::uint32_t total = 0;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    const auto& entry = distribution.entries()[i];
    proposal.ids[i] = candidates.ids[entry.token];
    mass[i] = static_cast<std::uint32_t>(std::floor(entry.value * kUnits));
    total += mass[i];
  }
  if (proposal.size == 0)
    throw std::invalid_argument("MTP proposal distribution is empty");
  mass[0] += kUnits - total;
  const auto draw = static_cast<std::uint32_t>(sampling::Uniform(rng) * kUnits);
  std::uint32_t cumulative = 0;
  bool selected = false;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    proposal.probabilities[i] =
        static_cast<float>(mass[i]) / static_cast<float>(kUnits);
    cumulative += mass[i];
    if (!selected && draw < cumulative) {
      proposal.token = proposal.ids[i];
      proposal.probability = proposal.probabilities[i];
      selected = true;
    }
  }
  if (!selected) {
    proposal.token = proposal.ids[proposal.size - 1];
    proposal.probability = proposal.probabilities[proposal.size - 1];
  }
  return proposal;
}

inline NemoMtpVerification VerifyNemoMtpProposal(
    std::span<const float> logits, const NemoMtpProposal& proposal,
    sampling::SamplerState& sampler) {
  const std::size_t vocab = logits.size();
  if (proposal.size == 0 || proposal.size > kNemoMtpCandidates ||
      proposal.token >= vocab || !std::isfinite(proposal.probability) ||
      proposal.probability <= 0.0F || proposal.probability > 1.0F)
    throw std::invalid_argument("invalid MTP proposal");
  double total = 0.0;
  double selected = 0.0;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    if (proposal.ids[i] >= vocab || !std::isfinite(proposal.probabilities[i]) ||
        proposal.probabilities[i] < 0.0F)
      throw std::invalid_argument("invalid MTP proposal mass");
    total += proposal.probabilities[i];
    if (proposal.ids[i] == proposal.token)
      selected += proposal.probabilities[i];
  }
  if (total != 1.0 || selected != proposal.probability)
    throw std::invalid_argument("MTP proposal masses do not match the draw");
  const auto target = sampler.Distribution(logits);
  if (sampler.Uniform() * proposal.probability <
      target.probability(proposal.token))
    return {proposal.token, true};
  return {target.SampleResidual(
              std::span(proposal.ids).first(proposal.size),
              std::span(proposal.probabilities).first(proposal.size),
              sampler.mutable_rng_state()),
          false};
}

}  // namespace gufo::models::nemochonk
