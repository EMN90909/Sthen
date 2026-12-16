cmake_minimum_required(VERSION 3.14)
project(sthen LANGUAGES C CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if (NOT XCODE AND NOT MSVC AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(THREADS_PREFER_PTHREAD_FLAG ON)

find_package(Threads REQUIRED)
find_program(NOQERI_COMPILER NAMES noqeri HINTS "${CMAKE_CURRENT_SOURCE_DIR}/../Noqeri/build" REQUIRED)
set(STHEN_NOQERI_C "${CMAKE_CURRENT_BINARY_DIR}/sthen_noqeri.c")

add_custom_command(
    OUTPUT "${STHEN_NOQERI_C}"
    COMMAND "${NOQERI_COMPILER}" emit-c "${CMAKE_CURRENT_SOURCE_DIR}/src/sthen_core.noqeri" "${STHEN_NOQERI_C}" -O3
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sthen_core.noqeri"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sha256.noqeri"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/stack.noqeri"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/formats.noqeri"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels.noqeri"
    COMMENT "Compiling Sthen Noqeri core -> C11"
)

add_library(sthen_noqeri_obj OBJECT "${STHEN_NOQERI_C}")
set_target_properties(sthen_noqeri_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(sthen_noqeri_obj PRIVATE NOQERI_NO_MAIN)

set(STHEN_HOST_SOURCES src/host_abi.c src/host_formats.c)

add_library(sthen_static STATIC $<TARGET_OBJECTS:sthen_noqeri_obj> ${STHEN_HOST_SOURCES})
target_include_directories(sthen_static PUBLIC include)
set_target_properties(sthen_static PROPERTIES POSITION_INDEPENDENT_CODE ON OUTPUT_NAME sthen)
target_link_libraries(sthen_static PUBLIC m brotlienc brotlidec ${CMAKE_DL_LIBS} Threads::Threads)

add_library(sthen SHARED $<TARGET_OBJECTS:sthen_noqeri_obj> ${STHEN_HOST_SOURCES})
target_include_directories(sthen PUBLIC include)
set_target_properties(sthen PROPERTIES POSITION_INDEPENDENT_CODE ON WINDOWS_EXPORT_ALL_SYMBOLS ON OUTPUT_NAME sthen)
target_link_libraries(sthen PRIVATE m brotlienc brotlidec ${CMAKE_DL_LIBS} Threads::Threads)

add_executable(sthen_cli src/sthen_cli.c)
set_target_properties(sthen_cli PROPERTIES OUTPUT_NAME sthen)
target_link_libraries(sthen_cli PRIVATE sthen_static)

enable_testing()

add_executable(sthen_c_test tests/sthen_c_test.c)
target_link_libraries(sthen_c_test PRIVATE sthen_static)
add_test(NAME sthen_c_test COMMAND sthen_c_test)

add_executable(sthen_test tests/sthen_test.cpp)
target_link_libraries(sthen_test PRIVATE sthen_static)
add_test(NAME sthen_test COMMAND sthen_test)

add_executable(noqeri_parity_test tests/noqeri_parity_test.cpp)
target_link_libraries(noqeri_parity_test PRIVATE sthen_static)
add_test(NAME noqeri_parity_test COMMAND noqeri_parity_test)
