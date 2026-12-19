#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "gufo/ext/gguf_reader.hpp"
#include "gufo/ext/text.hpp"

namespace gufo::models::nemochonk {

[[nodiscard]] bool ProbeNemoChonkNative(std::string_view model_root);
[[nodiscard]] bool ProbeNemoChonkNativeGguf(const core::GgufReader& reader);
[[nodiscard]] std::optional<sampling::TextSamplingDefaults>
NemoChonkSamplingDefaults();
[[nodiscard]] std::optional<sampling::TextSamplingDefaults>
NemoChonkSamplingDefaults(const core::GgufReader& reader);

}  // namespace gufo::models::nemochonk
