#pragma once
#include "expr.hpp"
#include "symbol_table.hpp"

namespace gdinfer::compile::codegen {

// Checks an epilogue tree against the symbol table before any GLSL exists:
//   R1  exactly one KernelOutput leaf, stored to the output buffer
//   R2  every name resolves: index variables to symbols, loads to readable buffers
//   R4  literals are finite (they're emitted verbatim into the source)
//   R5  index expressions only use uint symbols
// R3 is enforced by IndexExpr's alternatives and R6 by check_fusion_group(), so neither is
// re-checked here. Errors name the rule.
OperationResult validate_epilogue(const StoreExpr& store, const SymbolTable& symbols);

} // namespace gdinfer::compile::codegen
