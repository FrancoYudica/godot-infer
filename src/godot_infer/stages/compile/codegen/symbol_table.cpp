#include "symbol_table.hpp"

namespace gdinfer::compile::codegen {

namespace {

constexpr const char* OUTPUT_BUFFER = "out_data";

const char* role_name(IndexRole role) {
    switch (role) {
    case IndexRole::OutputFlatIndex:
        return "OutputFlatIndex";
    case IndexRole::OutputChannel:
        return "OutputChannel";
    case IndexRole::OutputSpatial:
        return "OutputSpatial";
    case IndexRole::BatchIndex:
        return "BatchIndex";
    }
    return "?";
}

} // namespace

const std::string& symbol_name(const Symbol& symbol) {
    return std::visit([](const auto& s) -> const std::string& { return s.name; }, symbol);
}

std::optional<ScalarType> symbol_type(const Symbol& symbol) {
    if (const auto* push_constant = std::get_if<PushConstantSymbol>(&symbol)) {
        return push_constant->type;
    }
    if (const auto* constant = std::get_if<ConstantSymbol>(&symbol)) {
        return std::holds_alternative<float>(constant->value) ? ScalarType::Float : ScalarType::UInt;
    }
    if (const auto* variable = std::get_if<VariableSymbol>(&symbol)) {
        return variable->type;
    }
    return std::nullopt;
}

std::string SymbolTable::declare_input(const std::string& tensor, const std::string& name) {
    if (_has_output) {
        error("input '" + name + "' declared after the output; the output must take the last slot");
    }

    const uint32_t slot = _next_slot++;
    std::string unique_name = find(name) == nullptr ? name : name + "_" + std::to_string(slot);
    add(BufferSymbol{.name = unique_name, .tensor = tensor, .slot = slot, .access = BufferAccess::Read});
    return unique_name;
}

std::string SymbolTable::declare_output(const std::string& tensor) {
    if (_has_output) {
        error("output declared twice");
    }
    _has_output = true;
    add(BufferSymbol{.name = OUTPUT_BUFFER, .tensor = tensor, .slot = _next_slot++, .access = BufferAccess::Write});
    return OUTPUT_BUFFER;
}

void SymbolTable::declare_push_constant(const std::string& name, ScalarType type) {
    add(PushConstantSymbol{.name = name, .type = type});
}

void SymbolTable::declare_constant(const std::string& name, ConstantValue value) {
    add(ConstantSymbol{.name = name, .value = value});
}

void SymbolTable::declare_variable(const std::string& name, ScalarType type) {
    add(VariableSymbol{.name = name, .type = type});
}

void SymbolTable::declare_kernel_output(const std::string& name) {
    if (!_kernel_output.empty()) {
        error("kernel output declared twice ('" + _kernel_output + "' and '" + name + "')");
    }
    _kernel_output = name;
    declare_variable(name, ScalarType::Float);
}

void SymbolTable::define_role(IndexRole role, IndexExprPtr expr) {
    if (!_roles.emplace(role, std::move(expr)).second) {
        error(std::string("role ") + role_name(role) + " defined twice");
    }
}

const Symbol* SymbolTable::find(const std::string& name) const {
    for (const Symbol& symbol : _symbols) {
        if (symbol_name(symbol) == name) {
            return &symbol;
        }
    }
    return nullptr;
}

const std::vector<Symbol>& SymbolTable::symbols() const {
    return _symbols;
}

const std::string& SymbolTable::kernel_output() const {
    return _kernel_output;
}

IndexExprPtr SymbolTable::require_role(IndexRole role) {
    auto it = _roles.find(role);
    if (it == _roles.end()) {
        error(std::string("kernel does not define role ") + role_name(role));
        return nullptr;
    }
    return it->second;
}

const OperationResult& SymbolTable::status() const {
    return _status;
}

void SymbolTable::add(Symbol symbol) {
    // One namespace for every kind: a push constant and a buffer can't share a name either.
    if (find(symbol_name(symbol)) != nullptr) {
        error("symbol '" + symbol_name(symbol) + "' declared twice");
        return;
    }
    _symbols.push_back(std::move(symbol));
}

void SymbolTable::error(const std::string& message) {
    if (_status.success) {
        _status = {.success = false, .error = message};
    }
}

} // namespace gdinfer::compile::codegen
