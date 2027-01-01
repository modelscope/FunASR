# Copyright FunASR (https://github.com/alibaba-damo-academy/FunASR). All Rights
# Reserved. MIT License  (https://opensource.org/licenses/MIT)
#
# 2023 by burkliu(刘柏基) liubaiji@xverse.cn

cmake_minimum_required(VERSION 3.16)

project(ASR C CXX)

set(CMAKE_CXX_STANDARD 17 CACHE STRING "The C++ version to be used.")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(WITH_GFLAGS OFF CACHE BOOL "Build the bundled glog without external gflags")
set(BUILD_TESTING OFF)

include(common.cmake)

# Proto file
get_filename_component(rg_proto ../python/grpc/proto/paraformer.proto ABSOLUTE)
get_filename_component(rg_proto_path ${rg_proto} PATH)

# Generated sources
set(rg_proto_srcs ${CMAKE_CURRENT_BINARY_DIR}/paraformer.pb.cc)
set(rg_proto_hdrs ${CMAKE_CURRENT_BINARY_DIR}/paraformer.pb.h)
set(rg_grpc_srcs ${CMAKE_CURRENT_BINARY_DIR}/paraformer.grpc.pb.cc)
set(rg_grpc_hdrs ${CMAKE_CURRENT_BINARY_DIR}/paraformer.grpc.pb.h)
add_custom_command(
  OUTPUT ${rg_proto_srcs} ${rg_proto_hdrs} ${rg_grpc_srcs} ${rg_grpc_hdrs}
  COMMAND ${_PROTOBUF_PROTOC}
  ARGS --grpc_out ${CMAKE_CURRENT_BINARY_DIR}
    --cpp_out ${CMAKE_CURRENT_BINARY_DIR}
    -I ${rg_proto_path}
    --plugin=protoc-gen-grpc=${_GRPC_CPP_PLUGIN_EXECUTABLE}
    ${rg_proto}
  DEPENDS ${rg_proto})

# Include generated *.pb.h files
include_directories(${CMAKE_CURRENT_BINARY_DIR})

# Reuse the same decoder, Kaldi, OpenFst and logging targets as the native runtime.
if(NOT EXISTS "${ONNXRUNTIME_DIR}/include/onnxruntime_cxx_api.h")
  message(FATAL_ERROR "Set ONNXRUNTIME_DIR to the extracted ONNX Runtime C/C++ package")
endif()
set(runtime "${CMAKE_CURRENT_SOURCE_DIR}/../onnxruntime")
find_package(nlohmann_json CONFIG QUIET)
include_directories("${runtime}/include" "${runtime}/src" "${runtime}/third_party")
add_subdirectory("${runtime}" onnxruntime EXCLUDE_FROM_ALL)
if(TARGET nlohmann_json::nlohmann_json)
  target_link_libraries(funasr PRIVATE nlohmann_json::nlohmann_json)
endif()

# rg_grpc_proto
add_library(rg_grpc_proto ${rg_grpc_srcs} ${rg_grpc_hdrs} ${rg_proto_srcs} ${rg_proto_hdrs})

target_link_libraries(rg_grpc_proto ${_REFLECTION} ${_GRPC_GRPCPP} ${_PROTOBUF_LIBPROTOBUF})

add_executable(paraformer-server paraformer-server.cc)
target_link_directories(paraformer-server PRIVATE "${ONNXRUNTIME_DIR}/lib")
target_link_libraries(paraformer-server PRIVATE rg_grpc_proto funasr)
