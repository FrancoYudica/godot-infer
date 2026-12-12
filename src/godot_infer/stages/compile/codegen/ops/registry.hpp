#pragma once
#include "stages/compile/codegen/expr.hpp"
#include "stages/compile/codegen/symbol_table.hpp"
#include "stages/compile/lowering/types.hpp"

#include <array>

namespace gdinfer::compile::codegen {

namespace Physical = lowering::Physical;

// An operator that owns a kernel template, which epilogues get fused onto.
struct KernelDefinition {
    std::string template_path; // addon-relative, like every other shader path
    std::array<uint32_t, 3> local_size;
    // Declares everything the template body references: input buffers, push constants, attribute
    // constants, template variables, the kernel output and the index roles epilogues may use.
    void (*declare)(const Physical::Node& node, SymbolTable& symbols);
};

// An elementwise operator fused after a kernel: wraps `input`, the value computed so far. Extra
// tensors are declared with symbols.declare_input(); attributes become literals.
using EpilogueBuilder = ExprPtr (*)(ExprPtr input, const Physical::Node& node, SymbolTable& symbols);

// Null when the operator can't be a kernel base / an epilogue.
const KernelDefinition* find_kernel_definition(Physical::Operator op);
EpilogueBuilder find_epilogue_builder(Physical::Operator op);

} // namespace gdinfer::compile::codegen
