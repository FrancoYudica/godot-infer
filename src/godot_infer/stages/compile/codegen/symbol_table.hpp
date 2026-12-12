#pragma once
#include "expr.hpp"

#include <cstdint>
#include <map>
#include <optional>

namespace gdinfer::compile::codegen {

enum class ScalarType : uint8_t {
    UInt,
    Float
};

// Ways of addressing the output element a thread writes. Grows per kind of fusion, not per operator.
enum class IndexRole : uint8_t {
    OutputFlatIndex,
    OutputChannel,
    OutputSpatial,
    BatchIndex
};

enum class BufferAccess : uint8_t {
    Read,
    Write
};

// A storage buffer bound to a graph tensor at dispatch time.
struct BufferSymbol {
    std::string name;   // GLSL array identifier
    std::string tensor; // graph tensor bound to `slot`
    uint32_t slot;
    BufferAccess access;
};

// A value that varies per dispatch (shape dimensions). Emitted into the push-constant block.
struct PushConstantSymbol {
    std::string name;
    ScalarType type;
};

using ConstantValue = std::variant<float, uint32_t>;

// A value known at compile time (operator attributes). Emitted as a `const`, so it is baked into
// the pipeline and folded by the GLSL compiler.
struct ConstantSymbol {
    std::string name;
    ConstantValue value;
};

// A variable the template body declares itself, e.g. thread indices or the accumulator.
struct VariableSymbol {
    std::string name;
    ScalarType type;
};

using Symbol = std::variant<BufferSymbol, PushConstantSymbol, ConstantSymbol, VariableSymbol>;

const std::string& symbol_name(const Symbol& symbol);

// Scalar type of a symbol usable in an expression; nullopt for buffers.
std::optional<ScalarType> symbol_type(const Symbol& symbol);

// Every name one kernel's code can reference, in declaration order. The operator's kernel
// definition declares its interface here, epilogue builders add to it, the validator resolves names
// against it and the emitter turns it into GLSL declarations.
//
// Declarations never fail loudly: the first error (e.g. a duplicate name) is recorded and returned
// by status(), so the code declaring a kernel stays a flat list of calls.
class SymbolTable {
  public:
    // Buffers take binding slots in declaration order, so every input must be declared before the
    // output, which takes the last slot. A taken name gets the slot appended (`bias` -> `bias_3`).
    // Return the GLSL name to use.
    std::string declare_input(const std::string& tensor, const std::string& name);
    std::string declare_output(const std::string& tensor);

    void declare_push_constant(const std::string& name, ScalarType type);
    void declare_constant(const std::string& name, ConstantValue value);
    void declare_variable(const std::string& name, ScalarType type);
    // Declares the float variable holding the kernel's result: what Expr::kernel_output() refers to.
    void declare_kernel_output(const std::string& name);
    void define_role(IndexRole role, IndexExprPtr expr);

    const Symbol* find(const std::string& name) const;
    const std::vector<Symbol>& symbols() const;
    const std::string& kernel_output() const;
    // Records an error and returns null when the kernel doesn't define `role`.
    IndexExprPtr require_role(IndexRole role);

    const OperationResult& status() const;

  private:
    void add(Symbol symbol);
    void error(const std::string& message);

    std::vector<Symbol> _symbols;
    std::map<IndexRole, IndexExprPtr> _roles;
    std::string _kernel_output;
    uint32_t _next_slot = 0;
    bool _has_output = false;
    OperationResult _status = OPERATION_OK;
};

} // namespace gdinfer::compile::codegen
