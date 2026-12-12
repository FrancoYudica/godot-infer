#include "expr.hpp"

namespace gdinfer::compile::codegen {

namespace Expr {

ExprPtr kernel_output() {
    return std::make_shared<const ValueExpr>(
        ValueExpr{
            KernelOutputNode{}});
}

ExprPtr literal(float value) {
    return std::make_shared<const ValueExpr>(
        ValueExpr{
            LiteralNode{
                .value = value}});
}

ExprPtr load(std::string buffer, IndexExprPtr index) {
    return std::make_shared<const ValueExpr>(
        ValueExpr{
            LoadNode{
                .buffer = std::move(buffer),
                .index = std::move(index)}});
}

ExprPtr unary(Unary op, ExprPtr operand) {
    return std::make_shared<const ValueExpr>(
        ValueExpr{
            UnaryNode{
                .op = op,
                .operand = std::move(operand)}});
}

ExprPtr clamp(ExprPtr operand, float lo, float hi) {
    return std::make_shared<const ValueExpr>(
        ValueExpr{
            UnaryNode{
                .op = Unary::Clamp,
                .operand = std::move(operand),
                .lo = lo,
                .hi = hi}});
}

ExprPtr binary(Binary op, ExprPtr lhs, ExprPtr rhs) {
    return std::make_shared<const ValueExpr>(
        ValueExpr{
            BinaryNode{
                .op = op,
                .lhs = std::move(lhs),
                .rhs = std::move(rhs)}});
}

StoreExpr store(std::string buffer, IndexExprPtr index, ExprPtr value) {
    return StoreExpr{
        .buffer = std::move(buffer),
        .index = std::move(index),
        .value = std::move(value)};
}

} // namespace Expr

namespace Idx {

IndexExprPtr var(std::string name) {
    return std::make_shared<const IndexExpr>(
        IndexExpr{
            VarNode{
                .name = std::move(name)}});
}

IndexExprPtr iconst(uint32_t value) {
    return std::make_shared<const IndexExpr>(
        IndexExpr{
            IConstNode{
                .value = value}});
}

IndexExprPtr ibinary(IOp op, IndexExprPtr lhs, IndexExprPtr rhs) {
    return std::make_shared<const IndexExpr>(
        IndexExpr{
            IBinaryNode{
                .op = op,
                .lhs = std::move(lhs),
                .rhs = std::move(rhs)}});
}

IndexExprPtr iadd(IndexExprPtr lhs, IndexExprPtr rhs) {
    return ibinary(IOp::IAdd, std::move(lhs), std::move(rhs));
}

IndexExprPtr imul(IndexExprPtr lhs, IndexExprPtr rhs) {
    return ibinary(IOp::IMul, std::move(lhs), std::move(rhs));
}

IndexExprPtr imod(IndexExprPtr lhs, IndexExprPtr rhs) {
    return ibinary(IOp::IMod, std::move(lhs), std::move(rhs));
}

IndexExprPtr idiv(IndexExprPtr lhs, IndexExprPtr rhs) {
    return ibinary(IOp::IDiv, std::move(lhs), std::move(rhs));
}

} // namespace Idx

} // namespace gdinfer::compile::codegen
