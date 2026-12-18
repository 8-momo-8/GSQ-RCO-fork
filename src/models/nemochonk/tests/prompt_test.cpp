#include <gufo/ext/text.hpp>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/nemochonk/runner.hpp"

using gufo::ReasoningEffort;
using gufo::ext::ChatMessage;
using gufo::ext::ChatRequest;
using gufo::ext::ChatRole;
using gufo::ext::ChatTool;

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: nemochonk_prompt_test <model-dir>\n";
    return 2;
  }
  gufo::ext::TextRunnerOptions options;
  options.model_path = argv[1];
  options.max_context = 4096;
  std::string error;
  auto runner = gufo::models::nemochonk::CreateNemoChonkRunner(options, &error);
  if (!runner) {
    std::cerr << "load failed: " << error << "\n";
    return 1;
  }
  auto print = [&](const ChatRequest& request, const char* name) {
    auto prepared = runner->PreparePrompt(request);
    std::cout << name << ":";
    for (const auto token : prepared->tokens)
      std::cout << ' ' << token;
    std::cout << "\n";
    auto rendered = runner->RenderPrompt(request);
    if (rendered)
      std::cout << name << "_text: " << *rendered << "\n";
  };

  ChatRequest simple;
  simple.messages.emplace_back(ChatRole::kUser, "Hello");
  print(simple, "simple");

  ChatRequest system;
  system.reasoning.effort = ReasoningEffort::kLow;
  system.messages.emplace_back(ChatRole::kSystem, "You are helpful.");
  system.messages.emplace_back(ChatRole::kUser, "Hi");
  print(system, "system");

  ChatRequest tools;
  tools.reasoning.effort = ReasoningEffort::kMax;
  ChatTool weather;
  weather.name = "get_weather";
  weather.description = "Get weather";
  weather.parameters_json =
      R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";
  tools.tools.push_back(weather);
  tools.messages.emplace_back(ChatRole::kUser, "What's the weather in Paris?");
  ChatMessage assistant(ChatRole::kAssistant, "");
  assistant.thought = "Let me check.";
  ChatMessage::ToolCall call;
  call.name = "get_weather";
  call.arguments.push_back(
      {.name = "city", .value = "Paris", .is_string = true});
  assistant.tool_calls.push_back(std::move(call));
  tools.messages.push_back(std::move(assistant));
  tools.messages.emplace_back(ChatRole::kTool, R"({"temp": 21})");
  tools.messages.emplace_back(ChatRole::kUser, "Thanks");
  print(tools, "tools");

  // Literal special-token text in user content must stay text.
  ChatRequest literal;
  literal.messages.emplace_back(ChatRole::kUser,
                                "Show me [INST] and [TOOL_CALLS] text");
  print(literal, "literal");
  return 0;
}
