#include "stages/compile/codegen/codegen.hpp"
#include "stages/compile/codegen/glsl_emitter.hpp"
#include "stages/compile/codegen/ir_validator.hpp"
#include "stages/compile/codegen/symbol_table.hpp"

#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <sstream>

using namespace gdinfer::compile::codegen;
using gdinfer::OperationResult;

namespace {

std::optional<std::string> load_from_addon(const std::string &path) {
  std::ifstream file(std::string(CODEGEN_ADDON_DIR) + "/" + path);
  if (!file) {
    return std::nullopt;
  }
  std::stringstream ss;
  ss << file.rdbuf();
  return ss.str();
}

Physical::Node make_gemm(float alpha = 1.0F, float beta = 1.0F) {
  return Physical::Node{.op = Physical::Operator::Gemm,
                        .inputs = {"X", "W", "C"},
                        .outputs = {"Y"},
                        .attributes =
                            Physical::GemmAttrs{.alpha = alpha, .beta = beta}};
}

Physical::Node make_unary(Physical::Operator op, std::string in,
                          std::string out) {
  return Physical::Node{
      .op = op, .inputs = {std::move(in)}, .outputs = {std::move(out)}};
}

CodegenResult generate(const Physical::Node &base,
                       std::vector<const Physical::Node *> epilogues = {}) {
  return generate_kernel(
      FusionGroup{.base = &base, .epilogues = std::move(epilogues)},
      load_from_addon);
}

bool contains(const std::string &haystack, const std::string &needle) {
  return haystack.find(needle) != std::string::npos;
}

bool update_golden_requested() {
#ifdef _MSC_VER
  char *value = nullptr;
  size_t length = 0;
  _dupenv_s(&value, &length, "UPDATE_GOLDEN");
  const bool requested = value != nullptr && std::string(value) == "1";
  free(value);
  return requested;
#else
  const char *value = std::getenv("UPDATE_GOLDEN");
  return value != nullptr && std::string(value) == "1";
#endif
}

// Compares generated source against expected/<name>.glsl. Run with
// UPDATE_GOLDEN=1 to write the current output instead, then review the diff.
void expect_golden(const std::string &name, const std::string &actual) {
  const std::string path = std::string(CODEGEN_GOLDEN_DIR) + "/" + name + ".glsl";

  if (update_golden_requested()) {
    std::ofstream(path, std::ios::binary) << actual;
    return;
  }

  std::ifstream file(path, std::ios::binary);
  ASSERT_TRUE(file.good()) << "missing golden file " << path
                           << "; run with UPDATE_GOLDEN=1 to create it";
  std::stringstream ss;
  ss << file.rdbuf();
  std::string expected = ss.str();
  // Tolerate CRLF from a git checkout.
  std::erase(expected, '\r');
  EXPECT_EQ(expected, actual) << "generated source differs from " << path;
}

} // namespace

// ---- Passing: generated kernels (golden files in expected/) ----

TEST(CodegenTest, GemmAlone) {
  const Physical::Node gemm = make_gemm();
  CodegenResult result = generate(gemm);
  ASSERT_TRUE(result.status.success) << result.status.error;

  expect_golden("gemm", result.kernel.source);
  EXPECT_EQ(result.kernel.input_tensors,
            (std::vector<std::string>{"X", "W", "C"}));
  EXPECT_EQ(result.kernel.output_tensor, "Y");
  EXPECT_EQ(result.kernel.push_constants,
            (std::vector<std::string>{"M", "N", "K"}));
  EXPECT_EQ(result.kernel.local_size, (std::array<uint32_t, 3>{8, 8, 1}));
}

TEST(CodegenTest, GemmThenRelu) {
  const Physical::Node gemm = make_gemm();
  const Physical::Node relu = make_unary(Physical::Operator::ReLU, "Y", "Z");
  CodegenResult result = generate(gemm, {&relu});
  ASSERT_TRUE(result.status.success) << result.status.error;

  expect_golden("gemm_relu", result.kernel.source);
  // ReLU reads no buffer, so the binding layout matches the bare GEMM.
  EXPECT_EQ(result.kernel.input_tensors,
            (std::vector<std::string>{"X", "W", "C"}));
  EXPECT_EQ(result.kernel.output_tensor, "Z");
}

TEST(CodegenTest, EpiloguesChainInOrder) {
  const Physical::Node gemm = make_gemm();
  const Physical::Node relu = make_unary(Physical::Operator::ReLU, "Y", "Z");
  const Physical::Node sigmoid =
      make_unary(Physical::Operator::Sigmoid, "Z", "S");
  CodegenResult result = generate(gemm, {&relu, &sigmoid});
  ASSERT_TRUE(result.status.success) << result.status.error;

  expect_golden("gemm_relu_sigmoid", result.kernel.source);
  EXPECT_EQ(result.kernel.output_tensor, "S");
}

TEST(CodegenTest, AttributesAreBakedAsConstants) {
  const Physical::Node scaled = make_gemm(2.0F, 0.5F);
  CodegenResult result = generate(scaled);
  ASSERT_TRUE(result.status.success) << result.status.error;

  expect_golden("gemm_alpha2_beta0.5", result.kernel.source);
  EXPECT_EQ(result.kernel.push_constants,
            (std::vector<std::string>{"M", "N", "K"}));
}

TEST(CodegenTest, SourceIgnoresTensorNames) {
  const Physical::Node gemm = make_gemm();
  Physical::Node renamed = make_gemm();
  renamed.inputs = {"P", "Q", "R"};
  renamed.outputs = {"S"};

  CodegenResult a = generate(gemm);
  CodegenResult b = generate(renamed);
  ASSERT_TRUE(a.status.success && b.status.success);
  // Same structure, same source, so both share one pipeline.
  EXPECT_EQ(a.kernel.source, b.kernel.source);
  EXPECT_EQ(b.kernel.input_tensors, (std::vector<std::string>{"P", "Q", "R"}));
}

// ---- Failing: fusion group checks ----

TEST(CodegenTest, RejectsEpilogueOutOfDataflowOrder) {
  const Physical::Node gemm = make_gemm();
  const Physical::Node relu =
      make_unary(Physical::Operator::ReLU, "not_Y", "Z");
  CodegenResult result = generate(gemm, {&relu});
  ASSERT_FALSE(result.status.success);
  EXPECT_TRUE(contains(result.status.error, "R6"));
}

TEST(CodegenTest, RejectsNonElementwiseEpilogue) {
  const Physical::Node gemm = make_gemm();
  const Physical::Node pool =
      make_unary(Physical::Operator::MaxPool2D, "Y", "Z");
  CodegenResult result = generate(gemm, {&pool});
  ASSERT_FALSE(result.status.success);
  EXPECT_TRUE(contains(result.status.error, "not elementwise"));
}

TEST(CodegenTest, RejectsBaseWithoutKernelDefinition) {
  const Physical::Node relu = make_unary(Physical::Operator::ReLU, "X", "Y");
  CodegenResult result = generate(relu);
  ASSERT_FALSE(result.status.success);
  EXPECT_TRUE(contains(result.status.error, "no kernel definition"));
}

TEST(CodegenTest, RejectsMissingBase) {
  CodegenResult result = generate_kernel(FusionGroup{}, load_from_addon);
  ASSERT_FALSE(result.status.success);
  EXPECT_TRUE(contains(result.status.error, "no base node"));
}

TEST(CodegenTest, RejectsUnreadableTemplate) {
  const Physical::Node gemm = make_gemm();
  CodegenResult result =
      generate_kernel(FusionGroup{.base = &gemm},
                      [](const std::string &) { return std::nullopt; });
  ASSERT_FALSE(result.status.success);
  EXPECT_TRUE(contains(result.status.error, "could not load template"));
}

TEST(CodegenTest, RejectsTemplateWithoutHooks) {
  const Physical::Node gemm = make_gemm();
  CodegenResult result =
      generate_kernel(FusionGroup{.base = &gemm},
                      [](const std::string &) -> std::optional<std::string> {
                        return "#version 450\nvoid main() {}\n";
                      });
  ASSERT_FALSE(result.status.success);
  EXPECT_TRUE(contains(result.status.error, "missing hook"));
}

// ---- Failing: IR validation rules ----

class IrValidatorTest : public ::testing::Test {
protected:
  void SetUp() override {
    symbols.declare_input("X", "A");
    symbols.declare_push_constant("N", ScalarType::UInt);
    symbols.declare_constant("alpha", 1.0F);
    symbols.declare_variable("m", ScalarType::UInt);
    symbols.declare_variable("n", ScalarType::UInt);
    symbols.declare_kernel_output("accumulator");
    output = symbols.declare_output("Y");
    ASSERT_TRUE(symbols.status().success) << symbols.status().error;
  }

  OperationResult validate(ExprPtr value) {
    return validate_epilogue(Expr::store(output, flat, std::move(value)),
                             symbols);
  }

  SymbolTable symbols;
  std::string output;
  IndexExprPtr flat =
      Idx::iadd(Idx::imul(Idx::var("m"), Idx::var("N")), Idx::var("n"));
};

TEST_F(IrValidatorTest, AcceptsKernelOutputPlusInputLoad) {
  OperationResult r = validate(
      Expr::binary(Binary::Add, Expr::kernel_output(), Expr::load("A", flat)));
  EXPECT_TRUE(r.success) << r.error;
}

TEST_F(IrValidatorTest, R1RejectsMissingKernelOutput) {
  OperationResult r = validate(Expr::literal(1.0F));
  ASSERT_FALSE(r.success);
  EXPECT_TRUE(contains(r.error, "R1"));
}

TEST_F(IrValidatorTest, R1RejectsDuplicateKernelOutput) {
  OperationResult r = validate(
      Expr::binary(Binary::Add, Expr::kernel_output(), Expr::kernel_output()));
  ASSERT_FALSE(r.success);
  EXPECT_TRUE(contains(r.error, "R1"));
}

TEST_F(IrValidatorTest, R1RejectsStoreToInputBuffer) {
  OperationResult r =
      validate_epilogue(Expr::store("A", flat, Expr::kernel_output()), symbols);
  ASSERT_FALSE(r.success);
  EXPECT_TRUE(contains(r.error, "R1"));
}

TEST_F(IrValidatorTest, R2RejectsUndeclaredVariable) {
  OperationResult r = validate(Expr::binary(Binary::Add, Expr::kernel_output(),
                                            Expr::load("A", Idx::var("oc"))));
  ASSERT_FALSE(r.success);
  EXPECT_TRUE(contains(r.error, "R2"));
}

TEST_F(IrValidatorTest, R2RejectsLoadFromUndeclaredBuffer) {
  OperationResult r = validate(Expr::binary(Binary::Add, Expr::kernel_output(),
                                            Expr::load("residual", flat)));
  ASSERT_FALSE(r.success);
  EXPECT_TRUE(contains(r.error, "R2"));
}

TEST_F(IrValidatorTest, R2RejectsLoadFromOutputBuffer) {
  OperationResult r = validate(Expr::binary(Binary::Add, Expr::kernel_output(),
                                            Expr::load(output, flat)));
  ASSERT_FALSE(r.success);
  EXPECT_TRUE(contains(r.error, "R2"));
}

TEST_F(IrValidatorTest, R4RejectsNonFiniteLiteral) {
  OperationResult r = validate(Expr::binary(
      Binary::Mul, Expr::literal(std::numeric_limits<float>::infinity()),
      Expr::kernel_output()));
  ASSERT_FALSE(r.success);
  EXPECT_TRUE(contains(r.error, "R4"));
}

TEST_F(IrValidatorTest, R5RejectsFloatConstantInIndex) {
  OperationResult r = validate(Expr::binary(
      Binary::Add, Expr::kernel_output(), Expr::load("A", Idx::var("alpha"))));
  ASSERT_FALSE(r.success);
  EXPECT_TRUE(contains(r.error, "R5"));
}

TEST_F(IrValidatorTest, R5RejectsBufferInIndex) {
  OperationResult r = validate(Expr::binary(Binary::Add, Expr::kernel_output(),
                                            Expr::load("A", Idx::var("A"))));
  ASSERT_FALSE(r.success);
  EXPECT_TRUE(contains(r.error, "R5"));
}

// ---- Symbol table ----

TEST(SymbolTableTest, DuplicateNameIsRecorded) {
  SymbolTable symbols;
  symbols.declare_push_constant("M", ScalarType::UInt);
  symbols.declare_constant("M", 1.0F);
  ASSERT_FALSE(symbols.status().success);
  EXPECT_TRUE(contains(symbols.status().error, "declared twice"));
}

TEST(SymbolTableTest, TakenNameGetsSlotSuffix) {
  SymbolTable symbols;
  EXPECT_EQ(symbols.declare_input("X", "A"), "A");
  EXPECT_EQ(symbols.declare_input("Z", "A"), "A_1");
  EXPECT_TRUE(symbols.status().success);
}

TEST(SymbolTableTest, SameTensorTwiceKeepsBothNames) {
  // A GEMM computing X * X^T: the template reads both A and B, so neither
  // may be merged away.
  SymbolTable symbols;
  EXPECT_EQ(symbols.declare_input("X", "A"), "A");
  EXPECT_EQ(symbols.declare_input("X", "B"), "B");
  EXPECT_TRUE(symbols.status().success);
}

TEST(SymbolTableTest, OutputMustBeDeclaredLast) {
  SymbolTable symbols;
  symbols.declare_input("X", "A");
  symbols.declare_output("Y");
  symbols.declare_input("Z", "B");
  ASSERT_FALSE(symbols.status().success);
  EXPECT_TRUE(contains(symbols.status().error, "after the output"));
}

TEST(SymbolTableTest, MissingRoleIsRecorded) {
  SymbolTable symbols;
  EXPECT_EQ(symbols.require_role(IndexRole::OutputChannel), nullptr);
  ASSERT_FALSE(symbols.status().success);
  EXPECT_TRUE(contains(symbols.status().error, "OutputChannel"));
}

// ---- Emitter details ----

TEST(GlslEmitterTest, FloatLiteralsAlwaysParseAsFloat) {
  EXPECT_EQ(format_float(1.0F), "1.0");
  EXPECT_EQ(format_float(0.5F), "0.5");
  EXPECT_EQ(format_float(-2.0F), "-2.0");
}

TEST(GlslEmitterTest, UintConstantsAndNoEmptyPushBlock) {
  SymbolTable symbols;
  symbols.declare_constant("stride", uint32_t{2});
  const std::string declarations = emit_declarations(symbols, {64, 1, 1});
  EXPECT_TRUE(contains(declarations, "const uint stride = 2u;"));
  EXPECT_FALSE(contains(declarations, "push_constant"));
}
