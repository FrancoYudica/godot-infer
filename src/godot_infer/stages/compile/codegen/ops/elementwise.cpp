#include "ops.hpp"

namespace gdinfer::compile::codegen::ops {

ExprPtr build_relu(ExprPtr input, const Physical::Node& /*node*/, SymbolTable& /*symbols*/) {
    return Expr::unary(Unary::ReLU, std::move(input));
}

ExprPtr build_sigmoid(ExprPtr input, const Physical::Node& /*node*/, SymbolTable& /*symbols*/) {
    return Expr::unary(Unary::Sigmoid, std::move(input));
}

} // namespace gdinfer::compile::codegen::ops
