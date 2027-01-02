include_directories(${CMAKE_SOURCE_DIR}/include)

if(WIN32)
add_compile_options("$<$<CXX_COMPILER_ID:MSVC>:/execution-charset:utf-8>")
add_compile_options("$<$<CXX_COMPILER_ID:MSVC>:/source-charset:utf-8>")
include_directories(${ONNXRUNTIME_DIR}/include)
if(ENABLE_FFMPEG)
include_directories(${FFMPEG_DIR}/include)
endif()
include_directories(${PROJECT_SOURCE_DIR}/third_party)
SET(RELATION_SOURCE "../src/resample.cpp" "../src/util.cpp" "../src/alignedmem.cpp" "../src/encode_converter.cpp")
endif()

add_library(funasr-result-json STATIC "result-json.cpp")
target_include_directories(funasr-result-json PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(funasr-onnx-offline "funasr-onnx-offline.cpp" ${RELATION_SOURCE})
target_link_options(funasr-onnx-offline PRIVATE "-Wl,--no-as-needed")
target_link_libraries(funasr-onnx-offline PUBLIC funasr funasr-result-json)

add_executable(funasr-onnx-offline-vad "funasr-onnx-offline-vad.cpp" ${RELATION_SOURCE})
target_link_options(funasr-onnx-offline-vad PRIVATE "-Wl,--no-as-needed")
target_link_libraries(funasr-onnx-offline-vad PUBLIC funasr)

add_executable(funasr-onnx-online-vad "funasr-onnx-online-vad.cpp" ${RELATION_SOURCE})
target_link_options(funasr-onnx-online-vad PRIVATE "-Wl,--no-as-needed")
target_link_libraries(funasr-onnx-online-vad PUBLIC funasr)

add_executable(funasr-onnx-online-asr "funasr-onnx-online-asr.cpp" ${RELATION_SOURCE})
target_link_options(funasr-onnx-online-asr PRIVATE "-Wl,--no-as-needed")
target_link_libraries(funasr-onnx-online-asr PUBLIC funasr)

add_executable(funasr-onnx-offline-punc "funasr-onnx-offline-punc.cpp" ${RELATION_SOURCE})
target_link_options(funasr-onnx-offline-punc PRIVATE "-Wl,--no-as-needed")
target_link_libraries(funasr-onnx-offline-punc PUBLIC funasr)

add_executable(funasr-onnx-online-punc "funasr-onnx-online-punc.cpp" ${RELATION_SOURCE})
target_link_options(funasr-onnx-online-punc PRIVATE "-Wl,--no-as-needed")
target_link_libraries(funasr-onnx-online-punc PUBLIC funasr)

add_executable(funasr-onnx-offline-rtf "funasr-onnx-offline-rtf.cpp" ${RELATION_SOURCE})
target_link_options(funasr-onnx-offline-rtf PRIVATE "-Wl,--no-as-needed")
target_link_libraries(funasr-onnx-offline-rtf PUBLIC funasr funasr-result-json)

add_executable(funasr-onnx-2pass "funasr-onnx-2pass.cpp" ${RELATION_SOURCE})
target_link_options(funasr-onnx-2pass PRIVATE "-Wl,--no-as-needed")
target_link_libraries(funasr-onnx-2pass PUBLIC funasr funasr-result-json)

add_executable(funasr-onnx-2pass-rtf "funasr-onnx-2pass-rtf.cpp" ${RELATION_SOURCE})
target_link_options(funasr-onnx-2pass-rtf PRIVATE "-Wl,--no-as-needed")
target_link_libraries(funasr-onnx-2pass-rtf PUBLIC funasr funasr-result-json)

add_executable(funasr-onnx-online-rtf "funasr-onnx-online-rtf.cpp" ${RELATION_SOURCE})
target_link_options(funasr-onnx-online-rtf PRIVATE "-Wl,--no-as-needed")
target_link_libraries(funasr-onnx-online-rtf PUBLIC funasr)

if(FUNASR_BUILD_TESTS)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_executable(funasr-result-json-test "tests/result-json-test.cpp")
    target_link_libraries(funasr-result-json-test PRIVATE funasr-result-json)
    add_test(NAME funasr-result-json-test COMMAND funasr-result-json-test)
    add_executable(funasr-resample-test "tests/resample-test.cpp" "../src/resample.cpp")
    add_test(NAME funasr-resample-test COMMAND funasr-resample-test)
    add_executable(funasr-audio-split-test "tests/audio-split-test.cpp")
    target_link_libraries(funasr-audio-split-test PRIVATE funasr)
    add_test(NAME funasr-audio-split-test COMMAND funasr-audio-split-test)
    add_executable(funasr-sensevoice-tokens-test "tests/sensevoice-tokens-test.cpp")
    target_include_directories(funasr-sensevoice-tokens-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
    add_test(NAME funasr-sensevoice-tokens-test COMMAND funasr-sensevoice-tokens-test)
    add_executable(funasr-vad-reset-test "tests/vad-reset-test.cpp")
    target_include_directories(funasr-vad-reset-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
    add_test(NAME funasr-vad-reset-test COMMAND funasr-vad-reset-test)
    set_tests_properties(funasr-vad-reset-test PROPERTIES TIMEOUT 120)
    add_test(
        NAME funasr-cli-output-format-test
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli-output-format-test.py
                --bin-dir ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
    )
endif()

# include_directories(${FFMPEG_DIR}/include)
# add_executable(ff "ffmpeg.cpp")
# target_link_libraries(ff PUBLIC avutil avcodec avformat swresample)
