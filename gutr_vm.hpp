#ifndef GUTR_VM_HPP
#define GUTR_VM_HPP

#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <cstdint>
#include <functional>
#include <mutex>
#include <stdexcept>

namespace uzagpt { struct GPUBuffer; class VulkanBackend; }
extern uzagpt::VulkanBackend* g_vk_global;

namespace uzaleat {

enum class ValueType { NIL, BOOL, INT, FLOAT, STRING, TENSOR, FUNCTION, TUPLE, SECT };

struct Tensor {
    std::vector<size_t> shape;
    std::vector<float> data;
    std::vector<float> grad;
    bool requires_grad = true;
    uzagpt::GPUBuffer* gpu_data = nullptr;
    bool is_gpu_dirty = false;
    bool is_cpu_dirty = false;

    Tensor() = default;
    explicit Tensor(const std::vector<size_t>& sh, bool req_grad = true);
    Tensor(const std::vector<size_t>& sh, float fill_value, bool req_grad = true);
    ~Tensor() { free_gpu(); }

    size_t size() const;
    void zero_grad();
    void fill(float value);
    void random_normal(float mean = 0.0f, float stddev = 0.02f);
    void random_uniform(float min = -0.1f, float max = 0.1f);
    void from_array(const std::vector<float>& arr);
    void sync_to_cpu();
    void sync_to_gpu();
    void free_gpu();
};

struct GUTRFunction;
struct GUTRContext;

struct GUTRValue {
    ValueType type = ValueType::NIL;
    bool bool_val = false;
    int64_t int_val = 0;
    double float_val = 0.0;
    std::string string_val;
    std::shared_ptr<Tensor> tensor_val;
    std::vector<GUTRValue> tuple_val;
    std::shared_ptr<GUTRFunction> func_val;
    std::unordered_map<std::string, GUTRValue> sect_fields;

    GUTRValue() = default;

    static GUTRValue nil() { GUTRValue r; return r; }
    static GUTRValue boolean(bool v) { GUTRValue r; r.type = ValueType::BOOL; r.bool_val = v; return r; }
    static GUTRValue integer(int64_t v) { GUTRValue r; r.type = ValueType::INT; r.int_val = v; return r; }
    static GUTRValue real(double v) { GUTRValue r; r.type = ValueType::FLOAT; r.float_val = v; return r; }
    static GUTRValue string(const std::string& v) { GUTRValue r; r.type = ValueType::STRING; r.string_val = v; return r; }
    static GUTRValue tensor(std::shared_ptr<Tensor> t) { GUTRValue r; r.type = ValueType::TENSOR; r.tensor_val = t; return r; }
    static GUTRValue tuple(const std::vector<GUTRValue>& v) { GUTRValue r; r.type = ValueType::TUPLE; r.tuple_val = v; return r; }
    static GUTRValue function(std::shared_ptr<GUTRFunction> f) { GUTRValue r; r.type = ValueType::FUNCTION; r.func_val = f; return r; }
    static GUTRValue sect(const std::unordered_map<std::string, GUTRValue>& fields) { GUTRValue r; r.type = ValueType::SECT; r.sect_fields = fields; return r; }

    bool is_nil() const { return type == ValueType::NIL; }
    bool is_number() const { return type == ValueType::INT || type == ValueType::FLOAT; }
    double as_number() const {
        if (type == ValueType::INT) return static_cast<double>(int_val);
        if (type == ValueType::FLOAT) return float_val;
        throw std::runtime_error("Not a number");
    }
};

struct GUTRFunction {
    std::string name;
    virtual ~GUTRFunction() = default;
    virtual GUTRValue call(const std::vector<GUTRValue>& args) = 0;
};

struct GUTRBuiltinFunction : public GUTRFunction {
    using FuncType = std::function<GUTRValue(const std::vector<GUTRValue>&)>;
    FuncType impl;
    GUTRBuiltinFunction(FuncType f, const std::string& n = "") : impl(f) { name = n; }
    GUTRValue call(const std::vector<GUTRValue>& args) override { return impl(args); }
};

enum class OpCode : uint8_t {
    LOAD_CONST, LOAD_LOCAL, STORE_LOCAL, LOAD_GLOBAL, STORE_GLOBAL,
    POP, DUP,
    ADD, SUB, MUL, DIV,
    NEG, NOT,
    EQ, NE, LT, GT, LE, GE,
    AND, OR,
    JMP, JMP_FALSE, JMP_TRUE,
    CALL, RETURN,
    BUILD_TUPLE,
    GET_INDEX, SET_INDEX,
    GET_FIELD, SET_FIELD,
    NEW_TENSOR, NEW_SECT
};

struct BytecodeChunk {
    std::vector<uint8_t> code;
    std::vector<GUTRValue> constants;
    std::vector<std::string> local_names;
    int local_count = 0;
};

struct GUTRUserFunction : public GUTRFunction {
    BytecodeChunk chunk;
    std::vector<std::string> param_names;
    std::shared_ptr<GUTRContext> global_ctx;
    GUTRValue call(const std::vector<GUTRValue>& args) override;
};

struct GUTRExpr {
    int line = 0;
    int col = 0;
    virtual ~GUTRExpr() = default;
    virtual void compile(class Compiler& comp) = 0;
};

struct GUTRLiteralExpr : public GUTRExpr {
    GUTRValue value;
    explicit GUTRLiteralExpr(const GUTRValue& v) : value(v) {}
    void compile(Compiler& comp) override;
};

struct GUTRVarExpr : public GUTRExpr {
    std::string name;
    explicit GUTRVarExpr(const std::string& n) : name(n) {}
    void compile(Compiler& comp) override;
};

struct GUTRBinaryOpExpr : public GUTRExpr {
    enum Op { ADD, SUB, MUL, DIV, LT, GT, EQ, NE, LE, GE, AND, OR };
    Op op;
    std::shared_ptr<GUTRExpr> left, right;
    void compile(Compiler& comp) override;
};

struct GUTRUnaryOpExpr : public GUTRExpr {
    enum Op { NEG, NOT };
    Op op;
    std::shared_ptr<GUTRExpr> arg;
    void compile(Compiler& comp) override;
};

struct GUTRCallExpr : public GUTRExpr {
    std::shared_ptr<GUTRExpr> callee;
    std::vector<std::shared_ptr<GUTRExpr>> args;
    void compile(Compiler& comp) override;
};

struct GUTRIndexExpr : public GUTRExpr {
    std::shared_ptr<GUTRExpr> object;
    std::shared_ptr<GUTRExpr> index;
    void compile(Compiler& comp) override;
};

struct GUTRAssignExpr : public GUTRExpr {
    std::string var_name;
    std::shared_ptr<GUTRExpr> value;
    bool is_let = false;
    void compile(Compiler& comp) override;
};

struct GUTRBlockStmt : public GUTRExpr {
    std::vector<std::shared_ptr<GUTRExpr>> statements;
    void compile(Compiler& comp) override;
};

struct GUTRIfStmt : public GUTRExpr {
    std::shared_ptr<GUTRExpr> condition;
    std::shared_ptr<GUTRExpr> then_branch;
    std::shared_ptr<GUTRExpr> else_branch;
    void compile(Compiler& comp) override;
};

struct GUTRWhileStmt : public GUTRExpr {
    std::shared_ptr<GUTRExpr> condition;
    std::shared_ptr<GUTRExpr> body;
    void compile(Compiler& comp) override;
};

struct GUTRForStmt : public GUTRExpr {
    std::string var_name;
    std::shared_ptr<GUTRExpr> start_expr;
    std::shared_ptr<GUTRExpr> end_expr;
    std::shared_ptr<GUTRExpr> step_expr;
    std::shared_ptr<GUTRExpr> body;
    void compile(Compiler& comp) override;
};

struct GUTRReturnStmt : public GUTRExpr {
    std::shared_ptr<GUTRExpr> value;
    void compile(Compiler& comp) override;
};

struct GUTRBreakStmt : public GUTRExpr {
    void compile(Compiler& comp) override;
};

struct GUTRContinueStmt : public GUTRExpr {
    void compile(Compiler& comp) override;
};

struct GUTRArrayLiteralExpr : public GUTRExpr {
    std::vector<std::shared_ptr<GUTRExpr>> elements;
    void compile(Compiler& comp) override;
};

struct GUTRFunctionDefExpr : public GUTRExpr {
    std::string name;
    std::vector<std::string> params;
    std::shared_ptr<GUTRBlockStmt> body;
    void compile(Compiler& comp) override;
};

struct GUTRSectDefExpr : public GUTRExpr {
    std::string name;
    std::vector<std::pair<std::string, std::shared_ptr<GUTRExpr>>> field_inits;
    void compile(Compiler& comp) override;
};

struct GUTRContext : public std::enable_shared_from_this<GUTRContext> {
    std::unordered_map<std::string, GUTRValue> variables;
    std::shared_ptr<GUTRContext> parent;
    GUTRValue return_value;
    bool break_flag = false;
    bool continue_flag = false;

    explicit GUTRContext(std::shared_ptr<GUTRContext> p = nullptr) : parent(p) {}
    GUTRValue get(const std::string& name);
    void set(const std::string& name, const GUTRValue& value);
    void define_builtin(const std::string& name, GUTRBuiltinFunction::FuncType func);
};

class Compiler {
public:
    BytecodeChunk chunk;
    std::shared_ptr<Compiler> parent;

    std::vector<std::vector<int>> break_patches;
    std::vector<std::vector<int>> continue_patches;

    Compiler(std::shared_ptr<Compiler> p = nullptr) : parent(p) {}

    int add_constant(const GUTRValue& v);
    int resolve_local(const std::string& name);
    int declare_local(const std::string& name);
    void emit(OpCode op);
    void emit_byte(uint8_t b);
    void emit_int(int32_t i);
    int emit_jump(OpCode op);
    void patch_jump(int offset);
    void patch_jump_locations(const std::vector<int>& locations, int target);
};

class VM {
public:
    std::shared_ptr<GUTRContext> global_ctx;
    VM(std::shared_ptr<GUTRContext> ctx) : global_ctx(ctx) {}
    GUTRValue run(GUTRUserFunction* func, std::vector<GUTRValue> args);
};

void register_builtins(std::shared_ptr<GUTRContext> ctx);

class GUTRProgram {
public:
    std::shared_ptr<GUTRContext> global_ctx;
    std::shared_ptr<GUTRUserFunction> init_func;
    std::shared_ptr<GUTRUserFunction> train_step_func;
    std::shared_ptr<GUTRUserFunction> save_func;
    std::shared_ptr<GUTRUserFunction> load_func;
    std::shared_ptr<GUTRUserFunction> generate_func;

    GUTRProgram() {
        global_ctx = std::make_shared<GUTRContext>();
        register_builtins(global_ctx);
    }

    void set_global(const std::string& key, const GUTRValue& val) { global_ctx->set(key, val); }
    GUTRValue get_global(const std::string& key) const { return global_ctx->get(key); }

    void init(const std::string& config_json);
    float train_step(const std::vector<int>& input, const std::vector<int>& target, const std::vector<int>& mask, float lr);
    void save(const std::string& path);
    void load(const std::string& path);
    int generate(const std::vector<int>& prompt, std::vector<int>& output, int max_tokens, float temp, float top_p);
};

} // namespace uzaleat

#endif
