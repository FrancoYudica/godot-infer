#include "fusion_group.hpp"

#include "ops/registry.hpp"
#include "stages/compile/lowering/operator_classification.hpp"
#include "stages/compile/lowering/utils.hpp"

namespace gdinfer::compile::codegen {

namespace {

OperationResult error(const std::string& message) {
    return {.success = false, .error = message};
}

} // namespace

const std::string& FusionGroup::output_tensor() const {
    // The output tensor is the last epilogue's output, or the base's if there are no epilogues.
    return epilogues.empty() ? base->outputs[0] : epilogues.back()->outputs[0];
}

OperationResult check_fusion_group(const FusionGroup& group) {
    if (group.base == nullptr) {
        return error("fusion group has no base node");
    }

    // Ensure kernel definition exists for this base op
    if (find_kernel_definition(group.base->op) == nullptr) {
        return error(lowering::utils::op_name(group.base->op) + " has no kernel definition and can't be a fusion base");
    }

    // Goes through all the epilogues, making sure each is elementwise, has a builder and consumes the previous output
    const std::string* previous_output = &group.base->outputs[0];
    for (size_t i = 0; i < group.epilogues.size(); ++i) {
        const Physical::Node& node = *group.epilogues[i];
        const std::string label = "epilogue " + std::to_string(i) + " (" + lowering::utils::op_name(node.op) + ")";

        if (lowering::classify_operator(node.op) != lowering::OperatorClassification::Elementwise) {
            return error(label + " is not elementwise and can't be fused");
        }
        if (find_epilogue_builder(node.op) == nullptr) {
            return error(label + " has no epilogue builder");
        }
        if (node.inputs.empty() || node.inputs[0] != *previous_output) {
            return error("R6 violation: " + label + " must consume '" + *previous_output + "' as its first input");
        }
        previous_output = &node.outputs[0];
    }
    return OPERATION_OK;
}

} // namespace gdinfer::compile::codegen
