#pragma once
#include "registry.hpp"

// Each operator family's codegen entries, one source file per family. registry.cpp wires them up.
namespace gdinfer::compile::codegen::ops {

// gemm.cpp
const KernelDefinition& gemm_kernel();

// elementwise.cpp
ExprPtr build_relu(ExprPtr input, const Physical::Node& node, SymbolTable& symbols);
ExprPtr build_sigmoid(ExprPtr input, const Physical::Node& node, SymbolTable& symbols);

} // namespace gdinfer::compile::codegen::ops
