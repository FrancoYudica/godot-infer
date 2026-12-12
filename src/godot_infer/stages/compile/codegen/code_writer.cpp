#include "code_writer.hpp"

namespace gdinfer::compile::codegen {

namespace {
constexpr std::string_view INDENTATION = "  ";
}

CodeWriter::CodeWriter(uint32_t indent_level)
    : _indent_level(indent_level) {}

void CodeWriter::line(std::string_view text) {
    for (uint32_t i = 0; i < _indent_level; ++i) {
        _code += INDENTATION;
    }
    _code += text;
    _code += '\n';
}

void CodeWriter::comment(std::string_view text) {
    std::string commented = "// ";
    commented += text;
    line(commented);
}

void CodeWriter::blank() {
    _code += '\n';
}

void CodeWriter::indent() {
    ++_indent_level;
}

void CodeWriter::dedent() {
    if (_indent_level > 0) {
        --_indent_level;
    }
}

const std::string& CodeWriter::str() const {
    return _code;
}

} // namespace gdinfer::compile::codegen
