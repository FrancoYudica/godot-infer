#pragma once
#include "stages/compile/lowering/types.hpp"

namespace gdinfer::compile::codegen {

namespace Physical = lowering::Physical;

// One kernel to generate: a base operator plus the elementwise operators fused after it, in
// dataflow order (each consumes the previous one's output).
struct FusionGroup {
    const Physical::Node* base = nullptr;
    std::vector<const Physical::Node*> epilogues;

    // The tensor the fused kernel writes: the last epilogue's output, or the base's.
    const std::string& output_tensor() const;
};

// Semantic checks on a group before anything is built: the base has a kernel definition, and every
// epilogue is elementwise, has a builder, and consumes the previous output (R6).
OperationResult check_fusion_group(const FusionGroup& group);

} // namespace gdinfer::compile::codegen
