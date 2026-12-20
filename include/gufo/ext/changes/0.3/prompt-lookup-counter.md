# Prompt lookup counter extrapolation

Additive: `speculative::PromptLookup` (`src/runtime/speculative/prompt_lookup.hpp`)
adds `FindCounter`, which proposes the next increment of a recurring decimal
identifier or line number from two earlier occurrences anchored by unchanged
context, including two-token carry, and the constants `kCounterMinAnchor`,
`kCounterAnchorAfter` and `kCounterMaxDigits`. Existing lookup methods, gating,
trust and resume behavior are unchanged; the target verifies every proposal.

Migration: none.
