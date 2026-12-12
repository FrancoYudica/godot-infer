#include "ir_validator.hpp"

#include <cmath>

namespace gdinfer::compile::codegen {

namespace {

struct Context {
    const SymbolTable& symbols;
    size_t kernel_outputs = 0;
};

OperationResult violation(const std::string& rule, const std::string& detail) {
    return {.success = false, .error = rule + " violation: " + detail};
}

const BufferSymbol* find_buffer(const SymbolTable& symbols, const std::string& name) {
    const Symbol* symbol = symbols.find(name);
    return symbol == nullptr ? nullptr : std::get_if<BufferSymbol>(symbol);
}

OperationResult validate_index(const IndexExprPtr& expr, Context& ctx);
OperationResult validate_value(const ExprPtr& expr, Context& ctx);

struct IndexValidator {
    Context& ctx;

    OperationResult operator()(const VarNode& node) const {
        const Symbol* symbol = ctx.symbols.find(node.name);
        if (symbol == nullptr) {
            return violation("R2", "'" + node.name + "' is not declared");
        }
        if (symbol_type(*symbol) != ScalarType::UInt) {
            return violation("R5", "'" + node.name + "' is not a uint and can't be used in an index");
        }
        return OPERATION_OK;
    }

    OperationResult operator()(const IConstNode& /*node*/) const {
        return OPERATION_OK;
    }

    OperationResult operator()(const IBinaryNode& node) const {
        OperationResult lhs = validate_index(node.lhs, ctx);
        if (!lhs.success) {
            return lhs;
        }
        return validate_index(node.rhs, ctx);
    }
};

struct ValueValidator {
    Context& ctx;

    OperationResult operator()(const KernelOutputNode& /*node*/) const {
        ++ctx.kernel_outputs;
        return OPERATION_OK;
    }

    OperationResult operator()(const LiteralNode& node) const {
        if (!std::isfinite(node.value)) {
            return violation("R4", "literal is not a finite value");
        }
        return OPERATION_OK;
    }

    OperationResult operator()(const LoadNode& node) const {
        const BufferSymbol* buffer = find_buffer(ctx.symbols, node.buffer);
        if (buffer == nullptr || buffer->access != BufferAccess::Read) {
            return violation("R2", "load from '" + node.buffer + "', which is not a declared input buffer");
        }
        return validate_index(node.index, ctx);
    }

    OperationResult operator()(const UnaryNode& node) const {
        if (node.op == Unary::Clamp && !(std::isfinite(node.lo) && std::isfinite(node.hi) && node.lo <= node.hi)) {
            return violation("R4", "clamp bounds must be finite with lo <= hi");
        }
        return validate_value(node.operand, ctx);
    }

    OperationResult operator()(const BinaryNode& node) const {
        OperationResult lhs = validate_value(node.lhs, ctx);
        if (!lhs.success) {
            return lhs;
        }
        return validate_value(node.rhs, ctx);
    }
};

OperationResult validate_index(const IndexExprPtr& expr, Context& ctx) {
    if (!expr) {
        return violation("IR", "null index expression");
    }
    return std::visit(IndexValidator{ctx}, expr->node);
}

OperationResult validate_value(const ExprPtr& expr, Context& ctx) {
    if (!expr) {
        return violation("IR", "null value expression");
    }
    return std::visit(ValueValidator{ctx}, expr->node);
}

} // namespace

OperationResult validate_epilogue(const StoreExpr& store, const SymbolTable& symbols) {
    Context ctx{.symbols = symbols};

    if (symbols.kernel_output().empty()) {
        return violation("R1", "the kernel declares no output variable");
    }

    const BufferSymbol* target = find_buffer(symbols, store.buffer);
    if (target == nullptr || target->access != BufferAccess::Write) {
        return violation("R1", "store targets '" + store.buffer + "', which is not the output buffer");
    }

    OperationResult index = validate_index(store.index, ctx);
    if (!index.success) {
        return index;
    }

    OperationResult value = validate_value(store.value, ctx);
    if (!value.success) {
        return value;
    }

    if (ctx.kernel_outputs != 1) {
        return violation("R1", "expected exactly one KernelOutput leaf, found " + std::to_string(ctx.kernel_outputs));
    }
    return OPERATION_OK;
}

} // namespace gdinfer::compile::codegen
