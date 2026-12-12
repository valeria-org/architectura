# CMake integration for the archsem C/C++ API.
#
# Builds the library with Cargo and exposes it as `archsem::archsem`, carrying
# the include directory (archsem.h, archsem.hpp) and the system libraries the
# Rust standard library needs:
#
#   add_subdirectory(path/to/architectura/archsem-capi archsem)
#   target_link_libraries(my_tool PRIVATE archsem::archsem)
#
# Options:
#   ARCHSEM_SHARED            link the shared library instead of the static one
#   ARCHSEM_SYMEX             build bounded symbolic execution (default: ON)
#   ARCHSEM_CARGO_PROFILE     Cargo profile to build (default: release)
#   ARCHSEM_CARGO_TARGET_DIR  Cargo target directory (default: in the build tree)
#   ARCHSEM_BUILD_EXAMPLES    build the examples and the ctest smoke test
cmake_minimum_required(VERSION 3.19)
project(archsem LANGUAGES C CXX)

option(ARCHSEM_SHARED "Link archsem as a shared library" OFF)
option(ARCHSEM_SYMEX "Build bounded symbolic execution" ON)
set(ARCHSEM_CARGO_PROFILE "release" CACHE STRING "Cargo profile used to build archsem")
set(ARCHSEM_CARGO_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/cargo" CACHE PATH
    "Cargo target directory for the archsem build")
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    option(ARCHSEM_BUILD_EXAMPLES "Build the archsem examples and smoke test" ON)
else()
    option(ARCHSEM_BUILD_EXAMPLES "Build the archsem examples and smoke test" OFF)
endif()

find_program(ARCHSEM_CARGO cargo REQUIRED)
find_package(Threads REQUIRED)

# Cargo names the dev profile's output directory `debug`.
if(ARCHSEM_CARGO_PROFILE STREQUAL "dev")
    set(_archsem_profile_dir "debug")
else()
    set(_archsem_profile_dir "${ARCHSEM_CARGO_PROFILE}")
endif()
set(_archsem_out "${ARCHSEM_CARGO_TARGET_DIR}/${_archsem_profile_dir}")

if(WIN32)
    set(_archsem_static "${_archsem_out}/archsem.lib")
    set(_archsem_shared "${_archsem_out}/archsem.dll")
    set(_archsem_implib "${_archsem_out}/archsem.dll.lib")
elseif(APPLE)
    set(_archsem_static "${_archsem_out}/libarchsem.a")
    set(_archsem_shared "${_archsem_out}/libarchsem.dylib")
else()
    set(_archsem_static "${_archsem_out}/libarchsem.a")
    set(_archsem_shared "${_archsem_out}/libarchsem.so")
endif()

# Select the C API feature explicitly in both modes, independently of Cargo defaults.
set(_archsem_features --no-default-features)
if(ARCHSEM_SYMEX)
    list(APPEND _archsem_features --features symex)
endif()

set(_archsem_byproducts "${_archsem_static}" "${_archsem_shared}")
if(WIN32 AND ARCHSEM_SHARED)
    list(APPEND _archsem_byproducts "${_archsem_implib}")
endif()

add_custom_target(archsem_cargo_build
    COMMAND "${ARCHSEM_CARGO}" build ${_archsem_features}
            --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
            --package archsem-capi
            --profile "${ARCHSEM_CARGO_PROFILE}"
            --target-dir "${ARCHSEM_CARGO_TARGET_DIR}"
    BYPRODUCTS ${_archsem_byproducts}
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Building archsem with Cargo (${ARCHSEM_CARGO_PROFILE})"
    USES_TERMINAL
    VERBATIM)

if(ARCHSEM_SHARED)
    add_library(archsem_native SHARED IMPORTED GLOBAL)
    set_target_properties(archsem_native PROPERTIES IMPORTED_LOCATION "${_archsem_shared}")
    if(WIN32)
        set_target_properties(archsem_native PROPERTIES IMPORTED_IMPLIB "${_archsem_implib}")
    endif()
else()
    add_library(archsem_native STATIC IMPORTED GLOBAL)
    set_target_properties(archsem_native PROPERTIES IMPORTED_LOCATION "${_archsem_static}")
endif()

add_library(archsem INTERFACE)
add_library(archsem::archsem ALIAS archsem)
add_dependencies(archsem archsem_cargo_build)
target_include_directories(archsem INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(archsem INTERFACE cxx_std_17)
target_link_libraries(archsem INTERFACE archsem_native)
if(NOT ARCHSEM_SHARED)
    # System libraries a Rust staticlib needs (`rustc --print native-static-libs`).
    if(WIN32)
        target_link_libraries(archsem INTERFACE
            kernel32 advapi32 ntdll userenv ws2_32 bcrypt dbghelp)
        # The Rust MSVC standard library uses WaitOnAddress and WakeByAddress*.
        if(MSVC OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
            target_link_libraries(archsem INTERFACE synchronization)
        endif()
    elseif(APPLE)
        target_link_libraries(archsem INTERFACE
            Threads::Threads "-framework CoreFoundation" iconv m)
    else()
        target_link_libraries(archsem INTERFACE Threads::Threads ${CMAKE_DL_LIBS} m rt util)
    endif()
endif()

if(ARCHSEM_BUILD_EXAMPLES)
    enable_testing()
    add_executable(archsem-lift examples/lift.cpp)
    target_link_libraries(archsem-lift PRIVATE archsem::archsem)
    add_executable(archsem-cfg examples/cfg.cpp)
    target_link_libraries(archsem-cfg PRIVATE archsem::archsem)
    add_executable(archsem-emulate examples/emulate.cpp)
    target_link_libraries(archsem-emulate PRIVATE archsem::archsem)
    add_executable(archsem-smoke tests/cpp/smoke.cpp)
    target_compile_definitions(archsem-smoke PRIVATE
        ARCHSEM_EXPECT_SYMEX=$<BOOL:${ARCHSEM_SYMEX}>
        ARCHSEM_CIL_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/../architectura/tests/cil/fixtures/Features.dll")
    target_link_libraries(archsem-smoke PRIVATE archsem::archsem Threads::Threads)

    add_test(NAME archsem.smoke COMMAND archsem-smoke)
    add_test(NAME archsem.lift COMMAND archsem-lift x86-64 48 01 d8)
    set_tests_properties(archsem.lift PROPERTIES PASS_REGULAR_EXPRESSION "writes: rax")
    add_test(NAME archsem.emulate COMMAND archsem-emulate)
    set_tests_properties(archsem.emulate PROPERTIES PASS_REGULAR_EXPRESSION "fib\\(10\\) = 55")
    add_test(NAME archsem.cfg COMMAND archsem-cfg)
    set_tests_properties(archsem.cfg PROPERTIES PASS_REGULAR_EXPRESSION "complete: yes")
    if(ARCHSEM_SHARED AND WIN32)
        set_tests_properties(archsem.smoke archsem.lift archsem.emulate archsem.cfg PROPERTIES
            ENVIRONMENT "PATH=${_archsem_out}\\;$ENV{PATH}")
    endif()
endif()
