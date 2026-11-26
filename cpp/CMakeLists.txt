# The header-only C++ SDK over the C interface: `cpp/forkunion/*.hpp` include the C header `forkunion::abi` carries, the
# vocabulary of `include/forkunion/types.hpp` and the standard library, so a consumer linking `forkunion::cpp` gets the
# archive, whose public interface carries that vocabulary, and dispatches on the compiled pools.
add_library(forkunion_cpp INTERFACE)
add_library(forkunion::cpp ALIAS forkunion_cpp)
set_target_properties(forkunion_cpp PROPERTIES EXPORT_NAME cpp)
target_include_directories(
    forkunion_cpp INTERFACE $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/cpp>
                            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(forkunion_cpp INTERFACE forkunion::abi forkunion::static)
target_compile_features(forkunion_cpp INTERFACE cxx_std_20)

# The smoke test of the SDK, against the compiled pools a `forkunion::cpp` consumer links, never the native header.
if (BUILD_TESTING AND FORKUNION_BUILD_TEST)
    add_executable(forkunion_test_cpp test.cpp)
    target_link_libraries(forkunion_test_cpp PRIVATE forkunion::cpp forkunion_warnings)
    add_test(NAME forkunion_test_cpp COMMAND forkunion_test_cpp)
endif ()
