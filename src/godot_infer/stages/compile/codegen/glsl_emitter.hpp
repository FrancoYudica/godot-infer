#pragma once
#include "expr.hpp"
#include "symbol_table.hpp"

#include <array>
#include <string_view>

namespace gdinfer::compile::codegen {

// GLSL float literal that round-trips exactly (always has a '.' or exponent).
std::string format_float(float value);

std::string emit_index(const IndexExprPtr& expr);

// Everything the template body references, from the symbol table: the workgroup size, buffers in
// slot order, the push-constant block and the baked constants.
std::string emit_declarations(
    const SymbolTable& symbols,
    const std::array<uint32_t, 3>& local_size);

// Post-order: one `float tmp_N = ...;` per Load/Unary/Binary node, then the store. Expects a
// tree that already passed validate_epilogue().
std::string emit_epilogue(
    const StoreExpr& store,
    const SymbolTable& symbols,
    uint32_t indent_level);

// Replaces the whole line containing `marker` (which must appear exactly once) with `replacement`.
OperationResult inject_hook(
    std::string& source,
    std::string_view marker,
    std::string_view replacement);

} // namespace gdinfer::compile::codegen
