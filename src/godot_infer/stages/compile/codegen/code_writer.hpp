#pragma once
#include <cstdint>
#include <string>
#include <string_view>

namespace gdinfer::compile::codegen {

// Line-oriented source builder. Every line gets the current indentation and a trailing newline.
class CodeWriter {
  public:
    explicit CodeWriter(uint32_t indent_level = 0);

    void line(std::string_view text);
    void comment(std::string_view text);
    void blank();
    void indent();
    void dedent();

    const std::string& str() const;

  private:
    std::string _code;
    uint32_t _indent_level;
};

} // namespace gdinfer::compile::codegen
