#include "glsl_emitter.hpp"

#include "code_writer.hpp"

#include <charconv>

namespace gdinfer::compile::codegen {

namespace {

const char* iop_symbol(IOp op) {
    switch (op) {
    case IOp::IAdd:
        return "+";
    case IOp::IMul:
        return "*";
    case IOp::IMod:
        return "%";
    case IOp::IDiv:
        return "/";
    }
    return "?";
}

const char* glsl_type(ScalarType type) {
    switch (type) {
    case ScalarType::UInt:
        return "uint";
    case ScalarType::Float:
        return "float";
    }
    return "?";
}

std::string format_constant(const ConstantValue& value) {
    if (const auto* f = std::get_if<float>(&value)) {
        return format_float(*f);
    }
    return std::to_string(std::get<uint32_t>(value)) + "u";
}

struct IndexEmitter {
    std::string operator()(const VarNode& node) const {
        return node.name;
    }

    std::string operator()(const IConstNode& node) const {
        return std::to_string(node.value) + "u";
    }

    std::string operator()(const IBinaryNode& node) const {
        return "(" + emit_index(node.lhs) + " " + iop_symbol(node.op) + " " + emit_index(node.rhs) + ")";
    }
};

class ValueEmitter {
  public:
    ValueEmitter(CodeWriter& writer, const SymbolTable& symbols)
        : _writer(writer),
          _symbols(symbols) {}

    std::string emit(const ExprPtr& expr) {
        return std::visit(*this, expr->node);
    }

    std::string operator()(const KernelOutputNode& /*node*/) {
        return _symbols.kernel_output();
    }

    std::string operator()(const LiteralNode& node) {
        return format_float(node.value);
    }

    std::string operator()(const LoadNode& node) {
        return temp(node.buffer + "[" + emit_index(node.index) + "]");
    }

    std::string operator()(const UnaryNode& node) {
        const std::string x = emit(node.operand);
        switch (node.op) {
        case Unary::ReLU:
            return temp("max(0.0, " + x + ")");
        case Unary::Sigmoid:
            return temp("1.0 / (1.0 + exp(-(" + x + ")))");
        case Unary::Tanh:
            return temp("tanh(" + x + ")");
        case Unary::Exp:
            return temp("exp(" + x + ")");
        case Unary::Neg:
            // Parenthesized so a negative literal operand can't form a `--` token.
            return temp("-(" + x + ")");
        case Unary::Clamp:
            return temp("clamp(" + x + ", " + format_float(node.lo) + ", " + format_float(node.hi) + ")");
        }
        return x;
    }

    std::string operator()(const BinaryNode& node) {
        const std::string a = emit(node.lhs);
        const std::string b = emit(node.rhs);
        switch (node.op) {
        case Binary::Add:
            return temp(a + " + " + b);
        case Binary::Mul:
            return temp(a + " * " + b);
        case Binary::Sub:
            return temp(a + " - " + b);
        case Binary::Max:
            return temp("max(" + a + ", " + b + ")");
        case Binary::Min:
            return temp("min(" + a + ", " + b + ")");
        }
        return a;
    }

  private:
    std::string temp(const std::string& rhs) {
        std::string name = "tmp_" + std::to_string(_next_temp++);
        _writer.line("float " + name + " = " + rhs + ";");
        return name;
    }

    CodeWriter& _writer;
    const SymbolTable& _symbols;
    uint32_t _next_temp = 0;
};

// Sorts each symbol into its section of the declarations.
struct DeclarationEmitter {
    CodeWriter& buffers;
    CodeWriter& push_constants;
    CodeWriter& constants;

    void operator()(const BufferSymbol& symbol) const {
        const bool is_read = symbol.access == BufferAccess::Read;
        const std::string slot = std::to_string(symbol.slot);
        buffers.line(
            "layout(set = 0, binding = " + slot + ", std430) restrict " +
            (is_read ? "readonly" : "writeonly") + " buffer Buffer" + slot + " {");
        buffers.indent();
        buffers.line("float " + symbol.name + "[];");
        buffers.dedent();
        buffers.line("};");
    }

    void operator()(const PushConstantSymbol& symbol) const {
        push_constants.line(std::string(glsl_type(symbol.type)) + " " + symbol.name + ";");
    }

    void operator()(const ConstantSymbol& symbol) const {
        const ScalarType type = std::holds_alternative<float>(symbol.value) ? ScalarType::Float : ScalarType::UInt;
        constants.line("const " + std::string(glsl_type(type)) + " " + symbol.name + " = " + format_constant(symbol.value) + ";");
    }

    void operator()(const VariableSymbol& /*symbol*/) const {
        // Declared by the template body.
    }
};

} // namespace

std::string format_float(float value) {
    std::array<char, 32> buffer{};
    auto [end, ec] = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
    std::string text(buffer.data(), end);
    if (text.find_first_of(".e") == std::string::npos) {
        text += ".0";
    }
    return text;
}

std::string emit_index(const IndexExprPtr& expr) {
    return std::visit(IndexEmitter{}, expr->node);
}

std::string emit_declarations(const SymbolTable& symbols, const std::array<uint32_t, 3>& local_size) {
    CodeWriter buffers;
    CodeWriter push_constants(1);
    CodeWriter constants;

    const DeclarationEmitter emitter{
        .buffers = buffers,
        .push_constants = push_constants,
        .constants = constants};

    for (const Symbol& symbol : symbols.symbols()) {
        std::visit(emitter, symbol);
    }

    CodeWriter out;
    out.line(
        "layout(local_size_x = " + std::to_string(local_size[0]) +
        ", local_size_y = " + std::to_string(local_size[1]) +
        ", local_size_z = " + std::to_string(local_size[2]) + ") in;");

    std::string code = out.str();
    if (!buffers.str().empty()) {
        code += "\n" + buffers.str();
    }
    // An empty push-constant block isn't valid GLSL.
    if (!push_constants.str().empty()) {
        code += "\nlayout(push_constant) uniform PushConstants {\n" + push_constants.str() + "};\n";
    }
    if (!constants.str().empty()) {
        code += "\n" + constants.str();
    }
    return code;
}

std::string emit_epilogue(const StoreExpr& store, const SymbolTable& symbols, uint32_t indent_level) {
    CodeWriter writer(indent_level);
    ValueEmitter emitter(writer, symbols);
    const std::string value = emitter.emit(store.value);
    const std::string index = emit_index(store.index);

    // Just one store at the root
    writer.line(store.buffer + "[" + index + "] = " + value + ";");
    return writer.str();
}

OperationResult inject_hook(std::string& source, std::string_view marker, std::string_view replacement) {
    const size_t pos = source.find(marker);
    if (pos == std::string::npos) {
        return {.success = false, .error = "template is missing hook '" + std::string(marker) + "'"};
    }
    if (source.find(marker, pos + marker.size()) != std::string::npos) {
        return {.success = false, .error = "template hook '" + std::string(marker) + "' appears more than once"};
    }

    const size_t newline_before = source.rfind('\n', pos);
    const size_t line_begin = newline_before == std::string::npos ? 0 : newline_before + 1;
    const size_t newline_after = source.find('\n', pos);
    const size_t line_end = newline_after == std::string::npos ? source.size() : newline_after + 1;

    source.replace(line_begin, line_end - line_begin, replacement);
    return OPERATION_OK;
}

} // namespace gdinfer::compile::codegen
