#include "codegen.hpp"

#include "glsl_emitter.hpp"
#include "ir_validator.hpp"
#include "ops/registry.hpp"
#include "stages/compile/lowering/utils.hpp"

namespace gdinfer::compile::codegen {

namespace {

constexpr std::string_view DECLARATIONS_HOOK = "@@DECLARATIONS@@";
constexpr std::string_view EPILOGUE_HOOK = "@@EPILOGUE@@";
constexpr uint32_t EPILOGUE_INDENT = 1; // inside main()

// The binding layout and push-constant order the dispatcher needs, read back from the symbols.
void describe_interface(const SymbolTable& symbols, GeneratedKernel& kernel) {
    for (const Symbol& symbol : symbols.symbols()) {
        if (const auto* buffer = std::get_if<BufferSymbol>(&symbol)) {
            if (buffer->access == BufferAccess::Read) {
                kernel.input_tensors.push_back(buffer->tensor);
            } else {
                kernel.output_tensor = buffer->tensor;
            }
        } else if (const auto* push_constant = std::get_if<PushConstantSymbol>(&symbol)) {
            kernel.push_constants.push_back(push_constant->name);
        }
    }
}

} // namespace

CodegenResult generate_kernel(const FusionGroup& group, const TemplateLoader& load_template) {
    auto fail = [&](const OperationResult& status) {
        const std::string base = group.base == nullptr ? "?" : lowering::utils::op_name(group.base->op);
        return CodegenResult{.status = {.success = false, .error = "codegen (" + base + "): " + status.error}, .kernel = {}};
    };

    // 1. Semantic checks on the group.
    OperationResult checked = check_fusion_group(group);
    if (!checked.success) {
        return fail(checked);
    }
    const KernelDefinition& definition = *find_kernel_definition(group.base->op);

    // 2. Construction: the base declares its symbols, each epilogue wraps the value so far, and the
    //    result is stored to the output, declared last so it takes the last slot.
    SymbolTable symbols;
    definition.declare(*group.base, symbols);

    ExprPtr value = Expr::kernel_output();
    for (const Physical::Node* node : group.epilogues) {
        const auto& builder = find_epilogue_builder(node->op);
        if (builder == nullptr) {
            return fail({.success = false, .error = "epilogue " + lowering::utils::op_name(node->op) + " has no builder"});
        }
        value = builder(value, *node, symbols);
    }

    // Gets tensor output name and constructs the final store expression
    const std::string output = symbols.declare_output(group.output_tensor());
    const StoreExpr store = Expr::store(output, symbols.require_role(IndexRole::OutputFlatIndex), value);
    if (!symbols.status().success) {
        return fail(symbols.status());
    }

    // 3. IR validation.
    OperationResult valid = validate_epilogue(store, symbols);
    if (!valid.success) {
        return fail(valid);
    }

    // 4. Emission into the template.
    std::optional<std::string> source = load_template(definition.template_path);
    if (!source) {
        return fail({.success = false, .error = "could not load template '" + definition.template_path + "'"});
    }

    // 5. Inject the declarations and epilogue into the template hook
    const std::string& declarations_str = emit_declarations(symbols, definition.local_size);
    OperationResult injected = inject_hook(*source, DECLARATIONS_HOOK, declarations_str);
    if (!injected.success) {
        return fail(injected);
    }

    // 6. Inject the epilogue into the template hook
    const std::string& epilogue_str = emit_epilogue(store, symbols, EPILOGUE_INDENT);
    injected = inject_hook(*source, EPILOGUE_HOOK, epilogue_str);
    if (!injected.success) {
        return fail(injected);
    }

    // 7. Return the generated kernel
    GeneratedKernel kernel{.source = std::move(*source), .local_size = definition.local_size};
    describe_interface(symbols, kernel);
    return {.status = OPERATION_OK, .kernel = std::move(kernel)};
}

} // namespace gdinfer::compile::codegen
