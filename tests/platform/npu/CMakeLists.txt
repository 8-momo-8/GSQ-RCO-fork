add_library(npu_dispatch_fixture SHARED npu_dispatch_fixture.cpp)
set_target_properties(npu_dispatch_fixture PROPERTIES
  WINDOWS_EXPORT_ALL_SYMBOLS ON
  LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/tests/platform/npu"
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/tests/platform/npu")
gufo_add_test(npu_test
  SOURCES npu_test.cpp
  LIBS gufo_npu
  LABELS cpu npu
  ARGS "$<TARGET_FILE:npu_dispatch_fixture>" "${PROJECT_BINARY_DIR}/tests/platform/npu/npu-sysfs")
add_dependencies(npu_test npu_dispatch_fixture)
gufo_add_test(npu_host_ops_test
  SOURCES npu_host_ops_test.cpp
  LIBS gufo_npu
  LABELS cpu npu)

# On-device NPU checks of the in-tree designs (compiled with IRON when
# available, see gufo_npu_design in cmake/GufoNpuDesignList.cmake) against
# double references; skipped without an NPU.
if(GUFO_NPU_DESIGNS_AVAILABLE)
  gufo_add_test(npu_device_test
    SOURCES npu_device_test.cpp
    LIBS gufo_npu
    LABELS cpu npu
    ARGS "${q8gemm_NPU_DIR}"
    SKIP_RETURN_CODE 77)
  add_dependencies(npu_device_test npu_design_q8gemm)
  gufo_add_test(npu_bfp_device_test
    SOURCES npu_bfp_device_test.cpp
    LIBS gufo_npu
    LABELS cpu npu
    ARGS "${bfpgemm_NPU_DIR}"
    SKIP_RETURN_CODE 77)
  add_dependencies(npu_bfp_device_test npu_design_bfpgemm)
endif()

# The qwen4 hybrid plan hands rows between GPU kernels and NPU dispatches;
# this checks a mapped xrt::bo from a HIP kernel in both memory groups.
if(GUFO_NPU_DESIGNS_AVAILABLE AND ENGINE_ENABLE_HIP)
  add_executable(npu_gpu_visibility_test
    npu_gpu_visibility.hip)
  target_include_directories(npu_gpu_visibility_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(npu_gpu_visibility_test PRIVATE gufo_npu hip::host)
  add_dependencies(npu_gpu_visibility_test npu_design_q8gemm)
  add_test(NAME npu_gpu_visibility_test
    COMMAND npu_gpu_visibility_test "${q8gemm_NPU_DIR}" host_only memcpy)
  set_tests_properties(npu_gpu_visibility_test PROPERTIES LABELS "hip;npu;rdna35" SKIP_RETURN_CODE 77)
  add_test(NAME npu_gpu_visibility_cacheable_test
    COMMAND npu_gpu_visibility_test "${q8gemm_NPU_DIR}" cacheable memcpy)
  set_tests_properties(npu_gpu_visibility_cacheable_test PROPERTIES LABELS "hip;npu;rdna35" SKIP_RETURN_CODE 77)
endif()
