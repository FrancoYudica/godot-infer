#pragma once
#include "fusion_group.hpp"

#include <array>
#include <functional>
#include <optional>

namespace gdinfer::compile::codegen {

struct GeneratedKernel {
    // GLSL compute source, ready for RDShaderSource. Also the pipeline cache key: it holds every
    // baked attribute and no tensor names, so structurally identical fusions produce the same text.
    std::string source;
    std::vector<std::string> input_tensors;  // bound to slots 0..n-1, in order
    std::string output_tensor;               // bound to the last slot
    std::vector<std::string> push_constants; // block order == byte order; values come from shapes
    std::array<uint32_t, 3> local_size{1, 1, 1};
};

struct CodegenResult {
    OperationResult status;
    GeneratedKernel kernel;
};

// Returns the text of an addon-relative template path, or nullopt if it can't be read.
using TemplateLoader = std::function<std::optional<std::string>(const std::string& path)>;

// The same pipeline for every operator: check the group, declare symbols, build the epilogue tree,
// validate it, then emit it into the base operator's template.
CodegenResult generate_kernel(const FusionGroup& group, const TemplateLoader& load_template);

} // namespace gdinfer::compile::codegen
