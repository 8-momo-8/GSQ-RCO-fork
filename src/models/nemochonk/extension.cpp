#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/nemochonk/text/tool_dialect.hpp"

void nemochonk_register(gufo::ext::Registry& registry) {
  gufo::ext::RegisterToolDialect(gufo::models::nemochonk::NemoToolDialect());
  (void)registry;
}
