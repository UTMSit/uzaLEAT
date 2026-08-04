#include "gutr_vm.hpp"
#include "vulkan_backend.hpp"
#include <iostream>
#include <cmath>
#include <random>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <cstring>
#include <cstdlib>
#include <cfloat>
#include <limits>
#include <cassert>
#include <chrono>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace uzaleat {

constexpr float EPSILON = 1e-8f;
constexpr float MAX_EXP = 80.0f;

static inline float safe_exp(float x) {
    if (std::isnan(x)) return 1.0f;
    if (std::isinf(x)) return (x > 0) ? std::numeric_limits<float>::infinity() : 0.0f;
    if (x > MAX_EXP) return std::exp(MAX_EXP);
    if (x < -MAX_EXP) return std::exp(-MAX_EXP);
    return std::exp(x);
}

Tensor::Tensor(const std::vector<size_t>& sh, bool req_grad) : shape(sh), requires_grad(req_grad) {
    size_t sz = 1;
    for (auto d : shape) sz *= d;
    if (sz == 0) sz = 1;
    data.resize(sz, 0.0f);
    if (requires_grad) grad.resize(sz, 0.0f);
}

Tensor::Tensor(const std::vector<size_t>& sh, float val, bool req_grad) : Tensor(sh, req_grad) { fill(val); }

size_t Tensor::size() const { size_t s = 1; for (auto d : shape) s *= d; return s; }
void Tensor::zero_grad() { if (requires_grad) std::fill(grad.begin(), grad.end(), 0.0f); }
void Tensor::fill(float value) { std::fill(data.begin(), data.end(), value); }

void Tensor::random_normal(float mean, float stddev) {
    if (stddev <= 0.0f) { std::fill(data.begin(), data.end(), mean); return; }
    thread_local static std::mt19937 gen(std::random_device{}());
    std::normal_distribution<float> dist(mean, stddev);
    for (auto& v : data) v = dist(gen);
}

void Tensor::random_uniform(float min, float max) {
    if (min >= max) { std::fill(data.begin(), data.end(), min); return; }
    thread_local static std::mt19937 gen(std::random_device{}());
    std::uniform_real_distribution<float> dist(min, max);
    for (auto& v : data) v = dist(gen);
}

void Tensor::from_array(const std::vector<float>& arr) {
    if (arr.size() != data.size()) throw std::runtime_error("from_array size mismatch");
    data = arr;
}

void Tensor::sync_to_cpu() {
    if (!gpu_data || !is_gpu_dirty) return;
    if (g_vk_global) {
        g_vk_global->download_from_buffer(data.data(), gpu_data, data.size() * sizeof(float));
        is_gpu_dirty = false;
    }
}

void Tensor::sync_to_gpu() {
    if (!g_vk_global) return;
    if (!gpu_data) {
        gpu_data = g_vk_global->allocate_buffer(data.size() * sizeof(float));
    }
    if (is_cpu_dirty) {
        g_vk_global->upload_to_buffer(gpu_data, data.data(), data.size() * sizeof(float));
        is_cpu_dirty = false;
    }
}

void Tensor::free_gpu() {
    if (gpu_data && g_vk_global) {
        g_vk_global->free_buffer(gpu_data);
        gpu_data = nullptr;
    }
}

GUTRValue GUTRContext::get(const std::string& name) {
    auto it = variables.find(name);
    if (it != variables.end()) return it->second;
    if (parent) return parent->get(name);
    throw std::runtime_error("Undefined variable: " + name);
}

void GUTRContext::set(const std::string& name, const GUTRValue& value) {
    variables[name] = value;
}

void GUTRContext::define_builtin(const std::string& name, GUTRBuiltinFunction::FuncType func) {
    set(name, GUTRValue::function(std::make_shared<GUTRBuiltinFunction>(func, name)));
}

int Compiler::add_constant(const GUTRValue& v) {
    chunk.constants.push_back(v);
    return chunk.constants.size() - 1;
}

int Compiler::resolve_local(const std::string& name) {
    for (int i = chunk.local_names.size() - 1; i >= 0; --i) {
        if (chunk.local_names[i] == name) return i;
    }
    return -1;
}

int Compiler::declare_local(const std::string& name) {
    chunk.local_names.push_back(name);
    return chunk.local_names.size() - 1;
}

void Compiler::emit(OpCode op) { chunk.code.push_back(static_cast<uint8_t>(op)); }
void Compiler::emit_byte(uint8_t b) { chunk.code.push_back(b); }
void Compiler::emit_int(int32_t i) { chunk.code.insert(chunk.code.end(), reinterpret_cast<uint8_t*>(&i), reinterpret_cast<uint8_t*>(&i) + 4); }

int Compiler::emit_jump(OpCode op) {
    emit(op);
    int patch_loc = chunk.code.size();
    emit_int(0);
    return patch_loc;
}

void Compiler::patch_jump(int offset) {
    int32_t jump_dist = chunk.code.size() - offset - 4;
    memcpy(&chunk.code[offset], &jump_dist, 4);
}

void GUTRLiteralExpr::compile(Compiler& comp) {
    comp.emit(OpCode::LOAD_CONST);
    comp.emit_int(comp.add_constant(value));
}

void GUTRVarExpr::compile(Compiler& comp) {
    int local_idx = comp.resolve_local(name);
    if (local_idx != -1) {
        comp.emit(OpCode::LOAD_LOCAL);
        comp.emit_int(local_idx);
    } else {
        comp.emit(OpCode::LOAD_GLOBAL);
        comp.emit_int(comp.add_constant(GUTRValue::string(name)));
    }
}

void GUTRBinaryOpExpr::compile(Compiler& comp) {
    left->compile(comp);
    right->compile(comp);
    switch (op) {
        case ADD: comp.emit(OpCode::ADD); break;
        case SUB: comp.emit(OpCode::SUB); break;
        case MUL: comp.emit(OpCode::MUL); break;
        case DIV: comp.emit(OpCode::DIV); break;
        case LT: comp.emit(OpCode::LT); break;
        case GT: comp.emit(OpCode::GT); break;
        case EQ: comp.emit(OpCode::EQ); break;
        case NE: comp.emit(OpCode::NE); break;
        case LE: comp.emit(OpCode::LE); break;
        case GE: comp.emit(OpCode::GE); break;
        case AND: comp.emit(OpCode::AND); break;
        case OR: comp.emit(OpCode::OR); break;
    }
}

void GUTRUnaryOpExpr::compile(Compiler& comp) {
    arg->compile(comp);
    comp.emit(op == NEG ? OpCode::NEG : OpCode::NOT);
}

void GUTRCallExpr::compile(Compiler& comp) {
    callee->compile(comp);
    for (auto& a : args) a->compile(comp);
    comp.emit(OpCode::CALL);
    comp.emit_byte(static_cast<uint8_t>(args.size()));
}

void GUTRIndexExpr::compile(Compiler& comp) {
    object->compile(comp);
    index->compile(comp);
    comp.emit(OpCode::GET_INDEX);
}

void GUTRAssignExpr::compile(Compiler& comp) {
    value->compile(comp);
    int local_idx = comp.resolve_local(var_name);
    if (local_idx != -1) {
        comp.emit(OpCode::STORE_LOCAL);
        comp.emit_int(local_idx);
    } else {
        comp.emit(OpCode::STORE_GLOBAL);
        comp.emit_int(comp.add_constant(GUTRValue::string(var_name)));
    }
}

void GUTRBlockStmt::compile(Compiler& comp) {
    for (auto& stmt : statements) stmt->compile(comp);
}

void GUTRIfStmt::compile(Compiler& comp) {
    condition->compile(comp);
    int else_jump = comp.emit_jump(OpCode::JMP_FALSE);
    then_branch->compile(comp);
    int end_jump = comp.emit_jump(OpCode::JMP);
    comp.patch_jump(else_jump);
    if (else_branch) else_branch->compile(comp);
    comp.patch_jump(end_jump);
}

void GUTRWhileStmt::compile(Compiler& comp) {
    int loop_start = comp.chunk.code.size();
    condition->compile(comp);
    int exit_jump = comp.emit_jump(OpCode::JMP_FALSE);
    comp.break_patches.push_back({0, 0});
    comp.continue_patches.push_back({loop_start, 0});
    body->compile(comp);
    comp.emit(OpCode::JMP);
    comp.emit_int(loop_start - comp.chunk.code.size() - 4);
    comp.patch_jump(exit_jump);

    int break_target = comp.chunk.code.size();
    auto& bp = comp.break_patches.back();
    int32_t break_dist = break_target - bp.second - 4;
    memcpy(&comp.chunk.code[bp.second], &break_dist, 4);
    comp.break_patches.pop_back();
    comp.continue_patches.pop_back();
}

void GUTRForStmt::compile(Compiler& comp) {
    start_expr->compile(comp);
    int loop_var_idx = comp.declare_local(var_name);
    comp.emit(OpCode::STORE_LOCAL);
    comp.emit_int(loop_var_idx);

    int loop_start = comp.chunk.code.size();
    comp.emit(OpCode::LOAD_LOCAL);
    comp.emit_int(loop_var_idx);
    end_expr->compile(comp);
    comp.emit(OpCode::LT);
    int exit_jump = comp.emit_jump(OpCode::JMP_FALSE);

    comp.break_patches.push_back({0, 0});
    comp.continue_patches.push_back({loop_start, 0});
    body->compile(comp);

    comp.emit(OpCode::LOAD_LOCAL);
    comp.emit_int(loop_var_idx);
    step_expr->compile(comp);
    comp.emit(OpCode::ADD);
    comp.emit(OpCode::STORE_LOCAL);
    comp.emit_int(loop_var_idx);

    comp.emit(OpCode::JMP);
    comp.emit_int(loop_start - comp.chunk.code.size() - 4);
    comp.patch_jump(exit_jump);

    int break_target = comp.chunk.code.size();
    auto& bp = comp.break_patches.back();
    int32_t break_dist = break_target - bp.second - 4;
    memcpy(&comp.chunk.code[bp.second], &break_dist, 4);
    comp.break_patches.pop_back();
    comp.continue_patches.pop_back();
}

void GUTRReturnStmt::compile(Compiler& comp) {
    if (value) value->compile(comp);
    else comp.emit(OpCode::LOAD_CONST), comp.emit_int(comp.add_constant(GUTRValue::nil()));
    comp.emit(OpCode::RETURN);
}

void GUTRBreakStmt::compile(Compiler& comp) {
    if (comp.break_patches.empty()) throw std::runtime_error("break outside loop");
    comp.emit(OpCode::JMP);
    int patch_loc = comp.chunk.code.size();
    comp.emit_int(0);
    comp.break_patches.back().second = patch_loc;
}

void GUTRContinueStmt::compile(Compiler& comp) {
    if (comp.continue_patches.empty()) throw std::runtime_error("continue outside loop");
    comp.emit(OpCode::JMP);
    int patch_loc = comp.chunk.code.size();
    comp.emit_int(comp.continue_patches.back().first - patch_loc - 4);
}

void GUTRArrayLiteralExpr::compile(Compiler& comp) {
    for (auto& e : elements) e->compile(comp);
    comp.emit(OpCode::BUILD_TUPLE);
    comp.emit_byte(static_cast<uint8_t>(elements.size()));
}

void GUTRFunctionDefExpr::compile(Compiler& comp) {
    auto func = std::make_shared<GUTRUserFunction>();
    func->name = name;
    func->param_names = params;

    Compiler func_compiler(std::make_shared<Compiler>(comp));
    for (auto& p : params) func_compiler.declare_local(p);
    body->compile(func_compiler);
    func_compiler.emit(OpCode::LOAD_CONST);
    func_compiler.emit_int(func_compiler.add_constant(GUTRValue::nil()));
    func_compiler.emit(OpCode::RETURN);

    func->chunk = std::move(func_compiler.chunk);
    comp.emit(OpCode::LOAD_CONST);
    comp.emit_int(comp.add_constant(GUTRValue::function(func)));
    comp.emit(OpCode::STORE_GLOBAL);
    comp.emit_int(comp.add_constant(GUTRValue::string(name)));
}

void GUTRSectDefExpr::compile(Compiler& comp) {
    for (auto& f : field_inits) {
        f.second->compile(comp);
        comp.emit(OpCode::LOAD_CONST);
        comp.emit_int(comp.add_constant(GUTRValue::string(f.first)));
    }
    comp.emit(OpCode::NEW_SECT);
    comp.emit_byte(static_cast<uint8_t>(field_inits.size()));
    comp.emit(OpCode::STORE_GLOBAL);
    comp.emit_int(comp.add_constant(GUTRValue::string(name)));
}

GUTRValue GUTRUserFunction::call(const std::vector<GUTRValue>& args) {
    auto ctx = std::make_shared<GUTRContext>(closure);
    for (size_t i = 0; i < param_names.size(); ++i) {
        ctx->set(param_names[i], i < args.size() ? args[i] : GUTRValue::nil());
    }
    VM vm(ctx);
    return vm.run(this, args);
}

GUTRValue VM::run(GUTRUserFunction* func, std::vector<GUTRValue> args) {
    std::vector<GUTRValue> stack;
    std::vector<GUTRValue> locals(func->chunk.local_count);
    for (size_t i = 0; i < args.size() && i < locals.size(); ++i) locals[i] = args[i];

    size_t ip = 0;
    const auto& code = func->chunk.code;
    const auto& consts = func->chunk.constants;

    while (ip < code.size()) {
        OpCode op = static_cast<OpCode>(code[ip++]);
        switch (op) {
            case OpCode::LOAD_CONST: {
                int32_t idx; memcpy(&idx, &code[ip], 4); ip += 4;
                stack.push_back(consts[idx]);
                break;
            }
            case OpCode::LOAD_LOCAL: {
                int32_t idx; memcpy(&idx, &code[ip], 4); ip += 4;
                stack.push_back(locals[idx]);
                break;
            }
            case OpCode::STORE_LOCAL: {
                int32_t idx; memcpy(&idx, &code[ip], 4); ip += 4;
                locals[idx] = stack.back(); stack.pop_back();
                break;
            }
            case OpCode::LOAD_GLOBAL: {
                int32_t idx; memcpy(&idx, &code[ip], 4); ip += 4;
                stack.push_back(global_ctx->get(consts[idx].string_val));
                break;
            }
            case OpCode::STORE_GLOBAL: {
                int32_t idx; memcpy(&idx, &code[ip], 4); ip += 4;
                global_ctx->set(consts[idx].string_val, stack.back()); stack.pop_back();
                break;
            }
            case OpCode::POP: stack.pop_back(); break;
            case OpCode::DUP: stack.push_back(stack.back()); break;
            case OpCode::ADD: { auto r = stack.back(); stack.pop_back(); auto l = stack.back(); stack.pop_back(); stack.push_back(l.is_number() && r.is_number() ? GUTRValue::real(l.as_number() + r.as_number()) : GUTRValue::nil()); break; }
            case OpCode::SUB: { auto r = stack.back(); stack.pop_back(); auto l = stack.back(); stack.pop_back(); stack.push_back(GUTRValue::real(l.as_number() - r.as_number())); break; }
            case OpCode::MUL: { auto r = stack.back(); stack.pop_back(); auto l = stack.back(); stack.pop_back(); stack.push_back(GUTRValue::real(l.as_number() * r.as_number())); break; }
            case OpCode::DIV: { auto r = stack.back(); stack.pop_back(); auto l = stack.back(); stack.pop_back(); stack.push_back(GUTRValue::real(l.as_number() / r.as_number())); break; }
            case OpCode::NEG: { auto v = stack.back(); stack.pop_back(); stack.push_back(GUTRValue::real(-v.as_number())); break; }
            case OpCode::NOT: { auto v = stack.back(); stack.pop_back(); stack.push_back(GUTRValue::boolean(!v.bool_val)); break; }
            case OpCode::EQ: { auto r = stack.back(); stack.pop_back(); auto l = stack.back(); stack.pop_back(); stack.push_back(GUTRValue::boolean(l.as_number() == r.as_number())); break; }
            case OpCode::NE: { auto r = stack.back(); stack.pop_back(); auto l = stack.back(); stack.pop_back(); stack.push_back(GUTRValue::boolean(l.as_number() != r.as_number())); break; }
            case OpCode::LT: { auto r = stack.back(); stack.pop_back(); auto l = stack.back(); stack.pop_back(); stack.push_back(GUTRValue::boolean(l.as_number() < r.as_number())); break; }
            case OpCode::GT: { auto r = stack.back(); stack.pop_back(); auto l = stack.back(); stack.pop_back(); stack.push_back(GUTRValue::boolean(l.as_number() > r.as_number())); break; }
            case OpCode::LE: { auto r = stack.back(); stack.pop_back(); auto l = stack.back(); stack.pop_back(); stack.push_back(GUTRValue::boolean(l.as_number() <= r.as_number())); break; }
            case OpCode::GE: { auto r = stack.back(); stack.pop_back(); auto l = stack.back(); stack.pop_back(); stack.push_back(GUTRValue::boolean(l.as_number() >= r.as_number())); break; }
            case OpCode::AND: { auto r = stack.back(); stack.pop_back(); auto l = stack.back(); stack.pop_back(); stack.push_back(GUTRValue::boolean(l.bool_val && r.bool_val)); break; }
            case OpCode::OR: { auto r = stack.back(); stack.pop_back(); auto l = stack.back(); stack.pop_back(); stack.push_back(GUTRValue::boolean(l.bool_val || r.bool_val)); break; }
            case OpCode::JMP: { int32_t off; memcpy(&off, &code[ip], 4); ip += off + 4; break; }
            case OpCode::JMP_FALSE: { int32_t off; memcpy(&off, &code[ip], 4); ip += 4; if (!stack.back().bool_val) ip += off; stack.pop_back(); break; }
            case OpCode::JMP_TRUE: { int32_t off; memcpy(&off, &code[ip], 4); ip += 4; if (stack.back().bool_val) ip += off; stack.pop_back(); break; }
            case OpCode::CALL: {
                uint8_t argc = code[ip++];
                std::vector<GUTRValue> args(argc);
                for (int i = argc - 1; i >= 0; --i) args[i] = stack.back(), stack.pop_back();
                auto callee = stack.back(); stack.pop_back();
                stack.push_back(callee.func_val->call(args));
                break;
            }
            case OpCode::RETURN: {
                return stack.back();
            }
            case OpCode::BUILD_TUPLE: {
                uint8_t cnt = code[ip++];
                std::vector<GUTRValue> tup(cnt);
                for (int i = cnt - 1; i >= 0; --i) tup[i] = stack.back(), stack.pop_back();
                stack.push_back(GUTRValue::tuple(tup));
                break;
            }
            case OpCode::GET_INDEX: {
                auto idx = stack.back(); stack.pop_back();
                auto obj = stack.back(); stack.pop_back();
                if (obj.type == ValueType::TUPLE) stack.push_back(obj.tuple_val[idx.int_val]);
                else if (obj.type == ValueType::TENSOR) stack.push_back(GUTRValue::real(obj.tensor_val->data[idx.int_val]));
                else if (obj.type == ValueType::SECT) stack.push_back(obj.sect_fields[idx.string_val]);
                else throw std::runtime_error("Invalid index");
                break;
            }
            case OpCode::NEW_TENSOR: {
                stack.push_back(GUTRValue::tensor(std::make_shared<Tensor>()));
                break;
            }
            case OpCode::NEW_SECT: {
                uint8_t cnt = code[ip++];
                std::unordered_map<std::string, GUTRValue> fields;
                for (int i = 0; i < cnt; ++i) {
                    auto key = stack.back(); stack.pop_back();
                    auto val = stack.back(); stack.pop_back();
                    fields[key.string_val] = val;
                }
                stack.push_back(GUTRValue::sect(fields));
                break;
            }
        }
    }
    return GUTRValue::nil();
}

static GUTRValue builtin_tensor(const std::vector<GUTRValue>& args) {
    if (args.empty()) throw std::runtime_error("tensor requires shape");
    std::vector<size_t> shape;
    if (args[0].type == ValueType::TUPLE) for (auto& d : args[0].tuple_val) shape.push_back(d.int_val);
    else if (args[0].type == ValueType::INT) shape.push_back(args[0].int_val);
    auto t = std::make_shared<Tensor>(shape);
    if (args.size() > 1) {
        if (args[1].type == ValueType::STRING) {
            if (args[1].string_val == "zeros") t->fill(0.0f);
            else if (args[1].string_val == "ones") t->fill(1.0f);
            else if (args[1].string_val == "random_normal") t->random_normal();
            else if (args[1].string_val == "random_uniform") t->random_uniform();
        } else if (args[1].is_number()) {
            t->fill(args[1].as_number());
        }
    }
    if (g_vk_global) t->sync_to_gpu();
    return GUTRValue::tensor(t);
}

static GUTRValue builtin_matmul(const std::vector<GUTRValue>& args) {
    auto A = args[0].tensor_val, B = args[1].tensor_val;
    size_t M = A->shape[0], K = A->shape[1], N = B->shape[1];
    auto C = std::make_shared<Tensor>(std::vector<size_t>{M, N});

    if (g_vk_global) {
        A->sync_to_gpu();
        B->sync_to_gpu();
        C->sync_to_gpu();
        g_vk_global->matmul(A->gpu_data, B->gpu_data, C->gpu_data, M, K, N);
        C->is_gpu_dirty = true;
    } else {
        std::fill(C->data.begin(), C->data.end(), 0.0f);
        #pragma omp parallel for
        for (size_t i = 0; i < M; ++i) {
            for (size_t k = 0; k < K; ++k) {
                float a_val = A->data[i*K+k];
                #pragma omp simd
                for (size_t j = 0; j < N; ++j) C->data[i*N+j] += a_val * B->data[k*N+j];
            }
        }
    }
    return GUTRValue::tensor(C);
}

static GUTRValue builtin_vulkan_compute(const std::vector<GUTRValue>& args) {
    if (!g_vk_global) throw std::runtime_error("Vulkan not enabled");
    std::string shader_name = args[0].string_val;
    auto tensors = args[1].tuple_val;
    auto push_vals = args[2].tuple_val;
    uint32_t wx = args[3].int_val, wy = args[4].int_val, wz = args[5].int_val;

    std::vector<uzagpt::GPUBuffer*> bufs;
    for (auto& t : tensors) {
        t.tensor_val->sync_to_gpu();
        bufs.push_back(t.tensor_val->gpu_data);
        t.tensor_val->is_gpu_dirty = true;
    }
    std::vector<uint32_t> push;
    for (auto& p : push_vals) push.push_back(static_cast<uint32_t>(p.int_val));

    g_vk_global->dispatch_dynamic(shader_name, bufs, push, wx, wy, wz);
    return GUTRValue::nil();
}

static GUTRValue builtin_print(const std::vector<GUTRValue>& args) {
    for (auto& a : args) {
        if (a.type == ValueType::INT) std::cout << a.int_val;
        else if (a.type == ValueType::FLOAT) std::cout << a.float_val;
        else if (a.type == ValueType::STRING) std::cout << a.string_val;
        else if (a.type == ValueType::BOOL) std::cout << (a.bool_val ? "true" : "false");
        else if (a.type == ValueType::NIL) std::cout << "nil";
        else std::cout << "<obj>";
        std::cout << " ";
    }
    std::cout << std::endl;
    return GUTRValue::nil();
}

void register_builtins(std::shared_ptr<GUTRContext> ctx) {
    ctx->define_builtin("tensor", builtin_tensor);
    ctx->define_builtin("matmul", builtin_matmul);
    ctx->define_builtin("vulkan_compute", builtin_vulkan_compute);
    ctx->define_builtin("print", builtin_print);
}

void GUTRProgram::init(const std::string& config_json) { init_func->call({GUTRValue::string(config_json)}); }
void GUTRProgram::train_step(const std::vector<int>& input, const std::vector<int>& target, float lr) { train_step_func->call({GUTRValue::nil(), GUTRValue::nil(), GUTRValue::real(lr)}); }
void GUTRProgram::save(const std::string& path) { save_func->call({GUTRValue::string(path)}); }
void GUTRProgram::load(const std::string& path) { load_func->call({GUTRValue::string(path)}); }
int GUTRProgram::generate(const std::vector<int>& prompt, std::vector<int>& output, int max_tokens, float temp, float top_p) {
    GUTRValue res = generate_func->call({GUTRValue::nil(), GUTRValue::integer(max_tokens), GUTRValue::real(temp), GUTRValue::real(top_p)});
    if (res.type == ValueType::TUPLE) {
        output.clear();
        for (auto& v : res.tuple_val) if (v.type == ValueType::INT) output.push_back(v.int_val);
    }
    return output.size();
}

} // namespace uzaleat
