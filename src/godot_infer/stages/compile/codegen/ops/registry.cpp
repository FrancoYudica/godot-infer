#include "registry.hpp"

#include "ops.hpp"

namespace gdinfer::compile::codegen {

// Both switches list every operator without a default, so adding one to Physical::Operator makes
// the compiler point here to decide whether it gets codegen support.

const KernelDefinition* find_kernel_definition(Physical::Operator op) {
    switch (op) {
    case Physical::Operator::Gemm:
        return &ops::gemm_kernel();
    case Physical::Operator::ReLU:
    case Physical::Operator::Sigmoid:
    case Physical::Operator::Im2Col:
    case Physical::Operator::Col2Im:
    case Physical::Operator::MaxPool2D:
    case Physical::Operator::Reshape:
    case Physical::Operator::MatrixTranspose:
    case Physical::Operator::Unknown:
        return nullptr;
    }
    return nullptr;
}

EpilogueBuilder find_epilogue_builder(Physical::Operator op) {
    switch (op) {
    case Physical::Operator::ReLU:
        return &ops::build_relu;
    case Physical::Operator::Sigmoid:
        return &ops::build_sigmoid;
    case Physical::Operator::Gemm:
    case Physical::Operator::Im2Col:
    case Physical::Operator::Col2Im:
    case Physical::Operator::MaxPool2D:
    case Physical::Operator::Reshape:
    case Physical::Operator::MatrixTranspose:
    case Physical::Operator::Unknown:
        return nullptr;
    }
    return nullptr;
}

} // namespace gdinfer::compile::codegen
