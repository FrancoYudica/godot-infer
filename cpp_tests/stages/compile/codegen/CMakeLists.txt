add_executable(codegen_test codegen_test.cpp)

target_compile_definitions(codegen_test PRIVATE
    CODEGEN_ADDON_DIR="${GD_INFER_PROJECT_ROOT}/demo/addons/godot_infer"
    CODEGEN_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/expected")

target_link_libraries(codegen_test PRIVATE
    gdinfer::stage_codegen
    gdinfer::test_common
    GTest::gtest_main
)

add_test(NAME codegen_test COMMAND codegen_test)
