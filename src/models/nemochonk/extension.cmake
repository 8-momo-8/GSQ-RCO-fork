# NemoChonk Nano support: direct safetensors/GGUF loading and native HIP
# kernels for the Mistral 5 Nano architecture.

gufo_extension_target(
  NAME gufo_nemochonk
  SOURCES
    extension.cpp
    probe.cpp
    text/gguf_meta.cpp
    text/pretokenizer.cpp
    text/tekken.cpp
    text/tokenizer.cpp
    text/tool_dialect.cpp
    text/unicode.cpp
    text/unicode_tables.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
    gufo_core
)

if(TARGET gufo_nemochonk)
  target_include_directories(gufo_nemochonk PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

gufo_extension_target(
  NAME gufo_nemochonk_hip
  SOURCES
    provider.cpp
    runner.cpp
    runtime/model.cpp
    runtime/session.cpp
    runtime/workspace.cpp
    runtime/safetensors.cpp
    runtime/source_index.cpp
    runtime/dense_npu.cpp
    vision/image.cpp
    vision/encoder.cpp
  LINK_LIBRARIES
    gufo_nemochonk
    gufo_ext_runtime
    gufo_ext_core
    gufo_core
    gufo_ext_hip
    gufo_qwen_dflash2
    hip::host
    Threads::Threads
)

if(TARGET gufo_nemochonk_hip)
  gufo_extension_hip_sources(gufo_nemochonk_hip
    SOURCES
      kernels/rocm/kernels.hip.cpp
      kernels/rocm/nc_kernels.hip.cpp
      kernels/rocm/nc_prefill.hip.cpp
  )
  target_include_directories(gufo_nemochonk_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
  target_compile_options(gufo_nemochonk_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>)
endif()

gufo_extension_target(
  NAME nemochonk_probe_test
  SOURCES tests/probe_test.cpp
  LINK_LIBRARIES gufo_nemochonk
)
if(TARGET nemochonk_probe_test)
  add_test(NAME nemochonk.probe COMMAND nemochonk_probe_test)
  set_tests_properties(nemochonk.probe PROPERTIES
    LABELS "cpu;nemochonk")
endif()

gufo_extension_target(
  NAME nemochonk_tokenizer_dump
  SOURCES tests/tokenizer_dump_test.cpp
  LINK_LIBRARIES gufo_nemochonk gufo_core
)
if(TARGET nemochonk_tokenizer_dump)
  set_target_properties(nemochonk_tokenizer_dump PROPERTIES
    EXCLUDE_FROM_ALL TRUE)
endif()

if(ENGINE_ENABLE_HIP)
  gufo_extension_target(
    NAME nemochonk_engine_test
    SOURCES tests/engine_test.cpp
    LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_hip
  )
  if(TARGET nemochonk_engine_test)
    set_target_properties(nemochonk_engine_test PROPERTIES
      EXCLUDE_FROM_ALL TRUE)
  endif()
  gufo_extension_target(
    NAME nemochonk_mtp_test
    SOURCES tests/mtp_test.cpp
    LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_hip
  )
  if(TARGET nemochonk_mtp_test)
    set_target_properties(nemochonk_mtp_test PROPERTIES
      EXCLUDE_FROM_ALL TRUE)
  endif()
  gufo_extension_target(
    NAME nemochonk_vision_test
    SOURCES tests/vision_test.cpp
    LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_hip gufo_core
  )
  if(TARGET nemochonk_vision_test)
    set_target_properties(nemochonk_vision_test PROPERTIES
      EXCLUDE_FROM_ALL TRUE)
  endif()
  gufo_extension_target(
    NAME nemochonk_prompt_test
    SOURCES tests/prompt_test.cpp
    LINK_LIBRARIES gufo_nemochonk_hip gufo_nemochonk gufo_ext_hip gufo_core
                   gufo_cache gufo_cache_hip
  )
  if(TARGET nemochonk_prompt_test)
    set_target_properties(nemochonk_prompt_test PROPERTIES
      EXCLUDE_FROM_ALL TRUE)
  endif()
endif()
