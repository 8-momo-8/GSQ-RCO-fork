#include <gufo/ext/generated/nemochonk_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/nemochonk/probe.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include "src/models/nemochonk/runner.hpp"
#endif

void nemochonk_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_nemochonk::kProvider_nemochonk);
#if defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = "nemochonk",
      .probe = &gufo::models::nemochonk::ProbeNemoChonkNative,
      .probe_gguf = &gufo::models::nemochonk::ProbeNemoChonkNativeGguf,
      .create = &gufo::models::nemochonk::CreateNemoChonkRunner,
      .sampling_defaults = &gufo::models::nemochonk::NemoChonkSamplingDefaults,
      // MXFP4 (GGML type 39) is sized by core now, but keep the provider
      // tolerant of extension-only unsized tensors during probing.
      .accepts_unsized_tensors = true,
      .speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 2,
                                .min_draft_tokens = 1}},
  });
#endif
}
