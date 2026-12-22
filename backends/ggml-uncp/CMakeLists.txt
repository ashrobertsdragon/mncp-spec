cmake_minimum_required(VERSION 3.16)
project(ggml-uncp C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED LLAMA_CPP_DIR)
    set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../external/llama.cpp")
endif()
if(NOT DEFINED GGML_BUILD_DIR)
    set(GGML_BUILD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../external/build-dl")
endif()
set(UNCP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

add_library(ggml-uncp SHARED
    ggml-uncp.cpp
    "${UNCP_ROOT}/runtime/libuncp.c"
    "${UNCP_ROOT}/runtime/uncp_transport_ipc.c"
    "${UNCP_ROOT}/runtime/uncp_transport_drm.c"
)

target_compile_definitions(ggml-uncp PRIVATE
    GGML_BACKEND_DL
    GGML_BACKEND_BUILD
    GGML_BACKEND_SHARED
    GGML_SHARED
)

target_include_directories(ggml-uncp PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${LLAMA_CPP_DIR}/ggml/include"
    "${LLAMA_CPP_DIR}/ggml/src"
    "${UNCP_ROOT}/include"
    "${UNCP_ROOT}/include/uapi"
    "${UNCP_ROOT}/device"
    "${UNCP_ROOT}/runtime"
)

target_compile_options(ggml-uncp PRIVATE
    -O2 -Wall -Wextra -Werror
)

target_link_directories(ggml-uncp PRIVATE
    "${GGML_BUILD_DIR}/bin"
    "${GGML_BUILD_DIR}/ggml/src"
)

target_link_libraries(ggml-uncp PRIVATE
    ggml-base
    m
    pthread
)

set_target_properties(ggml-uncp PROPERTIES
    OUTPUT_NAME "ggml-uncp"
    BUILD_RPATH "${GGML_BUILD_DIR}/bin;${GGML_BUILD_DIR}/ggml/src"
    INSTALL_RPATH "$ORIGIN"
)
