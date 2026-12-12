#include "ops.hpp"

namespace gdinfer::compile::codegen::ops {

namespace {

// Y = alpha * A x B^T + beta * C. Lowering guarantees three inputs and GemmAttrs.
void declare_gemm(const Physical::Node& node, SymbolTable& symbols) {
    const auto& attrs = std::get<Physical::GemmAttrs>(node.attributes);

    symbols.declare_input(node.inputs[0], "A");
    symbols.declare_input(node.inputs[1], "B");
    symbols.declare_input(node.inputs[2], "C");

    symbols.declare_push_constant("M", ScalarType::UInt);
    symbols.declare_push_constant("N", ScalarType::UInt);
    symbols.declare_push_constant("K", ScalarType::UInt);

    symbols.declare_constant("alpha", attrs.alpha);
    symbols.declare_constant("beta", attrs.beta);

    symbols.declare_variable("m", ScalarType::UInt);
    symbols.declare_variable("n", ScalarType::UInt);
    symbols.declare_kernel_output("accumulator");

    auto m = Idx::var("m");
    auto n = Idx::var("n");
    symbols.define_role(IndexRole::OutputFlatIndex, Idx::iadd(Idx::imul(m, Idx::var("N")), n));
    symbols.define_role(IndexRole::OutputChannel, n);
}

} // namespace

const KernelDefinition& gemm_kernel() {
    static const KernelDefinition definition{
        .template_path = "shaders/templates/gemm.glsl.template",
        .local_size = {8, 8, 1},
        .declare = &declare_gemm};
    return definition;
}

} // namespace gdinfer::compile::codegen::ops
