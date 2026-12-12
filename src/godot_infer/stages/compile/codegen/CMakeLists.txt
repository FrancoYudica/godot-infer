# gdinfer_stage_codegen: Expression IR, symbol table, IR validation and GLSL emission for fused
# kernels, plus per-operator definitions under ops/. Pure C++ with no RenderingDevice dependency;
# compiling the emitted source into a pipeline is the execute stage's job.

file(GLOB_RECURSE GD_INFER_STAGE_CODEGEN_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")

get_filename_component(GD_INFER_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

add_library(gdinfer_stage_codegen STATIC ${GD_INFER_STAGE_CODEGEN_SOURCES})
add_library(gdinfer::stage_codegen ALIAS gdinfer_stage_codegen)

target_include_directories(gdinfer_stage_codegen PUBLIC "${GD_INFER_ROOT_DIR}")

# Fusion groups are made of Physical::Node, and epilogue admission uses classify_operator(), both
# from stage_lowering.
target_link_libraries(gdinfer_stage_codegen PUBLIC gdinfer::core gdinfer::stage_lowering)
