#pragma once
#include "core/core_types.hpp"

#include <cstdint>

namespace gdinfer::compile::codegen {

enum class Unary : uint8_t {
    ReLU,
    Sigmoid,
    Tanh,
    Exp,
    Neg,
    Clamp
};

enum class Binary : uint8_t {
    Add,
    Mul,
    Sub,
    Max,
    Min
};

enum class IOp : uint8_t {
    IAdd,
    IMul,
    IMod,
    IDiv
};

struct ValueExpr;
struct IndexExpr;
using ExprPtr = std::shared_ptr<const ValueExpr>;
using IndexExprPtr = std::shared_ptr<const IndexExpr>;

// Index sort (uint): only what a thread can derive from its own state, so a non-thread-local
// index (R3) can't be written down at all.

// A uint symbol by name (template variable, push constant or constant); the symbol table says which.
struct VarNode {
    std::string name;
};

struct IConstNode {
    uint32_t value;
};

struct IBinaryNode {
    IOp op;
    IndexExprPtr lhs;
    IndexExprPtr rhs;
};

struct IndexExpr {
    std::variant<VarNode, IConstNode, IBinaryNode> node;
};

// Value sort (float).
struct KernelOutputNode {};

struct LiteralNode {
    float value;
};

struct LoadNode {
    std::string buffer;
    IndexExprPtr index;
};

struct UnaryNode {
    Unary op;
    ExprPtr operand;
    // Clamp bounds; ignored by every other op.
    float lo = 0.0F;
    float hi = 0.0F;
};

struct BinaryNode {
    Binary op;
    ExprPtr lhs;
    ExprPtr rhs;
};

struct ValueExpr {
    std::variant<KernelOutputNode, LiteralNode, LoadNode, UnaryNode, BinaryNode> node;
};

// Root of an epilogue chain. Not a ValueExpr alternative, so a Store can never end up nested.
struct StoreExpr {
    std::string buffer;
    IndexExprPtr index;
    ExprPtr value;
};

namespace Expr {
ExprPtr kernel_output();
ExprPtr literal(float value);
ExprPtr load(std::string buffer, IndexExprPtr index);
// Use clamp() for Unary::Clamp, which needs bounds.
ExprPtr unary(Unary op, ExprPtr operand);
ExprPtr clamp(ExprPtr operand, float lo, float hi);
ExprPtr binary(Binary op, ExprPtr lhs, ExprPtr rhs);
StoreExpr store(std::string buffer, IndexExprPtr index, ExprPtr value);
} // namespace Expr

namespace Idx {
IndexExprPtr var(std::string name);
IndexExprPtr iconst(uint32_t value);
IndexExprPtr ibinary(IOp op, IndexExprPtr lhs, IndexExprPtr rhs);
IndexExprPtr iadd(IndexExprPtr lhs, IndexExprPtr rhs);
IndexExprPtr imul(IndexExprPtr lhs, IndexExprPtr rhs);
IndexExprPtr imod(IndexExprPtr lhs, IndexExprPtr rhs);
IndexExprPtr idiv(IndexExprPtr lhs, IndexExprPtr rhs);
} // namespace Idx

} // namespace gdinfer::compile::codegen
