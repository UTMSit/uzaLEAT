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
#include <atomic>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace uzaleat {

constexpr float EPSILON = 1e-8f;
constexpr float MAX_EXP = 80.0f;

std::atomic<uint64_t> g_gutr_gpu_ops{0};
std::atomic<uint64_t> g_gutr_cpu_ops{0};

static inline void count_gpu_op() {
    g_gutr_gpu_ops.fetch_add(1, std::memory_order_relaxed);
}

static inline void count_cpu_op() {
    g_gutr_cpu_ops.fetch_add(1, std::memory_order_relaxed);
}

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

Tensor::Tensor(const std::vector<size_t>& sh, float val, bool req_grad) : Tensor(sh, req_grad) {
    fill(val);
}

size_t Tensor::size() const {
    size_t s = 1;
    for (auto d : shape) s *= d;
    return s;
}

void Tensor::zero_grad() {
    if (requires_grad) std::fill(grad.begin(), grad.end(), 0.0f);
}

void Tensor::fill(float value) {
    std::fill(data.begin(), data.end(), value);
}

void Tensor::random_normal(float mean, float stddev) {
    if (stddev <= 0.0f) {
        std::fill(data.begin(), data.end(), mean);
        return;
    }

    thread_local static std::mt19937 gen(std::random_device{}());
    std::normal_distribution<float> dist(mean, stddev);

    for (auto& v : data) v = dist(gen);
}

void Tensor::random_uniform(float min, float max) {
    if (min >= max) {
        std::fill(data.begin(), data.end(), min);
        return;
    }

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

    bool need_upload = is_cpu_dirty;

    if (!gpu_data) {
        gpu_data = g_vk_global->allocate_buffer(data.size() * sizeof(float));
        need_upload = true;
    }

    if (need_upload) {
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

static inline void ensure_cpu_tensor(const std::shared_ptr<Tensor>& t) {
    if (t && t->is_gpu_dirty) t->sync_to_cpu();
}

static inline void upload_cpu_tensor(const std::shared_ptr<Tensor>& t) {
    if (!t || !g_vk_global) return;

    size_t bytes = std::max<size_t>(1, t->data.size()) * sizeof(float);

    if (!t->gpu_data) {
        t->gpu_data = g_vk_global->allocate_buffer(bytes);
    }

    try {
        g_vk_global->upload_to_buffer_batched(t->gpu_data, t->data.data(), bytes);
    } catch (...) {
        g_vk_global->upload_to_buffer(t->gpu_data, t->data.data(), bytes);
    }

    t->is_cpu_dirty = false;
    t->is_gpu_dirty = false;
}

static inline void ensure_gpu_tensor(const std::shared_ptr<Tensor>& t) {
    if (!t || !g_vk_global) return;

    size_t bytes = std::max<size_t>(1, t->data.size()) * sizeof(float);

    if (!t->gpu_data) {
        t->gpu_data = g_vk_global->allocate_buffer(bytes);
        t->is_cpu_dirty = true;
    }

    if (t->is_cpu_dirty) {
        try {
            g_vk_global->upload_to_buffer_batched(t->gpu_data, t->data.data(), bytes);
        } catch (...) {
            g_vk_global->upload_to_buffer(t->gpu_data, t->data.data(), bytes);
        }

        t->is_cpu_dirty = false;
    }
}

static inline void prepare_gpu_output(const std::shared_ptr<Tensor>& t) {
    if (!t || !g_vk_global) return;

    size_t bytes = std::max<size_t>(1, t->data.size()) * sizeof(float);

    if (!t->gpu_data) {
        t->gpu_data = g_vk_global->allocate_buffer(bytes);
    }

    t->is_cpu_dirty = false;
    t->is_gpu_dirty = false;
}

static inline void finish_gpu_write(const std::shared_ptr<Tensor>& t) {
    if (!t) return;

    t->is_gpu_dirty = true;
    t->is_cpu_dirty = false;
}

static void gpu_dispatch(
    const std::string& shader,
    const std::vector<std::shared_ptr<Tensor>>& tensors,
    const std::vector<uint32_t>& push,
    uint32_t wx,
    uint32_t wy = 1,
    uint32_t wz = 1
) {
    if (!g_vk_global) throw std::runtime_error("Vulkan not enabled");

    std::vector<uzagpt::GPUBuffer*> bufs;

    for (auto& t : tensors) {
        if (!t) throw std::runtime_error("Nil tensor in GPU dispatch");

        ensure_gpu_tensor(t);
        bufs.push_back(t->gpu_data);
    }

    g_vk_global->dispatch_dynamic(shader, bufs, push, wx, wy, wz);

    count_gpu_op();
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
    for (int i = static_cast<int>(chunk.local_names.size()) - 1; i >= 0; --i) {
        if (chunk.local_names[i] == name) return i;
    }
    return -1;
}

int Compiler::declare_local(const std::string& name) {
    chunk.local_names.push_back(name);
    return static_cast<int>(chunk.local_names.size()) - 1;
}

void Compiler::emit(OpCode op) {
    chunk.code.push_back(static_cast<uint8_t>(op));
}

void Compiler::emit_byte(uint8_t b) {
    chunk.code.push_back(b);
}

void Compiler::emit_int(int32_t i) {
    chunk.code.insert(chunk.code.end(), reinterpret_cast<uint8_t*>(&i), reinterpret_cast<uint8_t*>(&i) + 4);
}

int Compiler::emit_jump(OpCode op) {
    emit(op);
    int patch_loc = static_cast<int>(chunk.code.size());
    emit_int(0);
    return patch_loc;
}

void Compiler::patch_jump(int offset) {
    int32_t jump_dist = static_cast<int32_t>(chunk.code.size()) - offset - 4;
    memcpy(&chunk.code[offset], &jump_dist, 4);
}

void Compiler::patch_jump_locations(const std::vector<int>& locations, int target) {
    for (int loc : locations) {
        if (loc < 0 || loc + 4 > static_cast<int>(chunk.code.size())) {
            throw std::runtime_error("Invalid jump patch location");
        }

        int32_t jump_dist = target - loc - 4;
        memcpy(&chunk.code[loc], &jump_dist, 4);
    }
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

    int local_idx = -1;

    if (is_let) local_idx = comp.declare_local(var_name);
    else local_idx = comp.resolve_local(var_name);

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
    int loop_start = static_cast<int>(comp.chunk.code.size());

    condition->compile(comp);
    int exit_jump = comp.emit_jump(OpCode::JMP_FALSE);

    comp.break_patches.emplace_back();
    comp.continue_patches.emplace_back();

    body->compile(comp);

    comp.patch_jump_locations(comp.continue_patches.back(), loop_start);

    comp.emit(OpCode::JMP);
    int back_patch = static_cast<int>(comp.chunk.code.size());
    comp.emit_int(loop_start - back_patch - 4);

    comp.patch_jump(exit_jump);

    int break_target = static_cast<int>(comp.chunk.code.size());
    comp.patch_jump_locations(comp.break_patches.back(), break_target);

    comp.break_patches.pop_back();
    comp.continue_patches.pop_back();
}

void GUTRForStmt::compile(Compiler& comp) {
    start_expr->compile(comp);

    int loop_var_idx = comp.declare_local(var_name);

    comp.emit(OpCode::STORE_LOCAL);
    comp.emit_int(loop_var_idx);

    int loop_start = static_cast<int>(comp.chunk.code.size());

    comp.emit(OpCode::LOAD_LOCAL);
    comp.emit_int(loop_var_idx);
    end_expr->compile(comp);
    comp.emit(OpCode::LT);

    int exit_jump = comp.emit_jump(OpCode::JMP_FALSE);

    comp.break_patches.emplace_back();
    comp.continue_patches.emplace_back();

    body->compile(comp);

    int continue_target = static_cast<int>(comp.chunk.code.size());
    comp.patch_jump_locations(comp.continue_patches.back(), continue_target);

    comp.emit(OpCode::LOAD_LOCAL);
    comp.emit_int(loop_var_idx);
    step_expr->compile(comp);
    comp.emit(OpCode::ADD);
    comp.emit(OpCode::STORE_LOCAL);
    comp.emit_int(loop_var_idx);

    comp.emit(OpCode::JMP);
    int back_patch = static_cast<int>(comp.chunk.code.size());
    comp.emit_int(loop_start - back_patch - 4);

    comp.patch_jump(exit_jump);

    int break_target = static_cast<int>(comp.chunk.code.size());
    comp.patch_jump_locations(comp.break_patches.back(), break_target);

    comp.break_patches.pop_back();
    comp.continue_patches.pop_back();
}

void GUTRReturnStmt::compile(Compiler& comp) {
    if (value) value->compile(comp);
    else {
        comp.emit(OpCode::LOAD_CONST);
        comp.emit_int(comp.add_constant(GUTRValue::nil()));
    }

    comp.emit(OpCode::RETURN);
}

void GUTRBreakStmt::compile(Compiler& comp) {
    if (comp.break_patches.empty()) throw std::runtime_error("break outside loop");

    comp.emit(OpCode::JMP);
    int patch_loc = static_cast<int>(comp.chunk.code.size());
    comp.emit_int(0);
    comp.break_patches.back().push_back(patch_loc);
}

void GUTRContinueStmt::compile(Compiler& comp) {
    if (comp.continue_patches.empty()) throw std::runtime_error("continue outside loop");

    comp.emit(OpCode::JMP);
    int patch_loc = static_cast<int>(comp.chunk.code.size());
    comp.emit_int(0);
    comp.continue_patches.back().push_back(patch_loc);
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
    func->chunk.local_count = static_cast<int>(func->chunk.local_names.size());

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
    VM vm(global_ctx);
    return vm.run(this, args);
}

static GUTRValue builtin_log(const std::vector<GUTRValue>& args) {
    if (args.empty() || !args[0].is_number()) throw std::runtime_error("log requires a number");

    double x = args[0].as_number();
    if (x <= 0.0) x = 1e-15;

    return GUTRValue::real(std::log(x));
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
                int32_t idx;
                memcpy(&idx, &code[ip], 4);
                ip += 4;
                stack.push_back(consts[idx]);
                break;
            }

            case OpCode::LOAD_LOCAL: {
                int32_t idx;
                memcpy(&idx, &code[ip], 4);
                ip += 4;
                stack.push_back(locals[idx]);
                break;
            }

            case OpCode::STORE_LOCAL: {
                int32_t idx;
                memcpy(&idx, &code[ip], 4);
                ip += 4;
                locals[idx] = stack.back();
                stack.pop_back();
                break;
            }

            case OpCode::LOAD_GLOBAL: {
                int32_t idx;
                memcpy(&idx, &code[ip], 4);
                ip += 4;
                stack.push_back(global_ctx->get(consts[idx].string_val));
                break;
            }

            case OpCode::STORE_GLOBAL: {
                int32_t idx;
                memcpy(&idx, &code[ip], 4);
                ip += 4;
                global_ctx->set(consts[idx].string_val, stack.back());
                stack.pop_back();
                break;
            }

            case OpCode::POP:
                stack.pop_back();
                break;

            case OpCode::DUP:
                stack.push_back(stack.back());
                break;

            case OpCode::ADD: {
                if (stack.size() < 2) throw std::runtime_error("VM stack underflow in ADD");

                auto r = stack.back();
                stack.pop_back();
                auto l = stack.back();
                stack.pop_back();

                if (l.type == ValueType::STRING && r.type == ValueType::STRING) {
                    stack.push_back(GUTRValue::string(l.string_val + r.string_val));
                } else if (l.type == ValueType::INT && r.type == ValueType::INT) {
                    stack.push_back(GUTRValue::integer(l.int_val + r.int_val));
                } else if (l.is_number() && r.is_number()) {
                    stack.push_back(GUTRValue::real(l.as_number() + r.as_number()));
                } else {
                    throw std::runtime_error("Type mismatch in ADD");
                }

                break;
            }

            case OpCode::SUB: {
                auto r = stack.back();
                stack.pop_back();
                auto l = stack.back();
                stack.pop_back();

                if (l.type == ValueType::INT && r.type == ValueType::INT) {
                    stack.push_back(GUTRValue::integer(l.int_val - r.int_val));
                } else if (l.is_number() && r.is_number()) {
                    stack.push_back(GUTRValue::real(l.as_number() - r.as_number()));
                } else {
                    throw std::runtime_error("Type mismatch in SUB");
                }

                break;
            }

            case OpCode::MUL: {
                auto r = stack.back();
                stack.pop_back();
                auto l = stack.back();
                stack.pop_back();

                if (l.type == ValueType::INT && r.type == ValueType::INT) {
                    stack.push_back(GUTRValue::integer(l.int_val * r.int_val));
                } else if (l.is_number() && r.is_number()) {
                    stack.push_back(GUTRValue::real(l.as_number() * r.as_number()));
                } else {
                    throw std::runtime_error("Type mismatch in MUL");
                }

                break;
            }

            case OpCode::DIV: {
                auto r = stack.back();
                stack.pop_back();
                auto l = stack.back();
                stack.pop_back();

                if (l.type == ValueType::INT && r.type == ValueType::INT) {
                    if (r.int_val == 0) throw std::runtime_error("Division by zero");
                    stack.push_back(GUTRValue::integer(l.int_val / r.int_val));
                } else if (l.is_number() && r.is_number()) {
                    stack.push_back(GUTRValue::real(l.as_number() / r.as_number()));
                } else {
                    throw std::runtime_error("Type mismatch in DIV");
                }

                break;
            }

            case OpCode::NEG: {
                auto v = stack.back();
                stack.pop_back();
                stack.push_back(GUTRValue::real(-v.as_number()));
                break;
            }

            case OpCode::NOT: {
                auto v = stack.back();
                stack.pop_back();
                stack.push_back(GUTRValue::boolean(!v.bool_val));
                break;
            }

            case OpCode::EQ: {
                auto r = stack.back();
                stack.pop_back();
                auto l = stack.back();
                stack.pop_back();
                stack.push_back(GUTRValue::boolean(l.as_number() == r.as_number()));
                break;
            }

            case OpCode::NE: {
                auto r = stack.back();
                stack.pop_back();
                auto l = stack.back();
                stack.pop_back();
                stack.push_back(GUTRValue::boolean(l.as_number() != r.as_number()));
                break;
            }

            case OpCode::LT: {
                auto r = stack.back();
                stack.pop_back();
                auto l = stack.back();
                stack.pop_back();
                stack.push_back(GUTRValue::boolean(l.as_number() < r.as_number()));
                break;
            }

            case OpCode::GT: {
                auto r = stack.back();
                stack.pop_back();
                auto l = stack.back();
                stack.pop_back();
                stack.push_back(GUTRValue::boolean(l.as_number() > r.as_number()));
                break;
            }

            case OpCode::LE: {
                auto r = stack.back();
                stack.pop_back();
                auto l = stack.back();
                stack.pop_back();
                stack.push_back(GUTRValue::boolean(l.as_number() <= r.as_number()));
                break;
            }

            case OpCode::GE: {
                auto r = stack.back();
                stack.pop_back();
                auto l = stack.back();
                stack.pop_back();
                stack.push_back(GUTRValue::boolean(l.as_number() >= r.as_number()));
                break;
            }

            case OpCode::AND: {
                auto r = stack.back();
                stack.pop_back();
                auto l = stack.back();
                stack.pop_back();
                stack.push_back(GUTRValue::boolean(l.bool_val && r.bool_val));
                break;
            }

            case OpCode::OR: {
                auto r = stack.back();
                stack.pop_back();
                auto l = stack.back();
                stack.pop_back();
                stack.push_back(GUTRValue::boolean(l.bool_val || r.bool_val));
                break;
            }

            case OpCode::JMP: {
                int32_t off;
                memcpy(&off, &code[ip], 4);
                ip += off + 4;
                break;
            }

            case OpCode::JMP_FALSE: {
                int32_t off;
                memcpy(&off, &code[ip], 4);
                ip += 4;

                if (!stack.back().bool_val) ip += off;

                stack.pop_back();
                break;
            }

            case OpCode::JMP_TRUE: {
                int32_t off;
                memcpy(&off, &code[ip], 4);
                ip += 4;

                if (stack.back().bool_val) ip += off;

                stack.pop_back();
                break;
            }

            case OpCode::CALL: {
                uint8_t argc = code[ip++];

                std::vector<GUTRValue> c_args(argc);

                for (int i = argc - 1; i >= 0; --i) {
                    c_args[i] = stack.back();
                    stack.pop_back();
                }

                auto callee = stack.back();
                stack.pop_back();

                if (callee.type != ValueType::FUNCTION || !callee.func_val) {
                    throw std::runtime_error("Attempt to call a non-function value");
                }

                stack.push_back(callee.func_val->call(c_args));
                break;
            }

            case OpCode::RETURN: {
                if (g_vk_global) {
                    try {
                        g_vk_global->flush();
                    } catch (...) {
                    }
                }

                return stack.back();
            }

            case OpCode::BUILD_TUPLE: {
                uint8_t cnt = code[ip++];

                std::vector<GUTRValue> tup(cnt);

                for (int i = cnt - 1; i >= 0; --i) {
                    tup[i] = stack.back();
                    stack.pop_back();
                }

                stack.push_back(GUTRValue::tuple(tup));
                break;
            }

            case OpCode::GET_INDEX: {
                auto idx = stack.back();
                stack.pop_back();
                auto obj = stack.back();
                stack.pop_back();

                if (obj.type == ValueType::TUPLE) {
                    if (!idx.is_number()) throw std::runtime_error("Tuple index must be number");

                    size_t i = static_cast<size_t>(idx.as_number());

                    if (i >= obj.tuple_val.size()) throw std::runtime_error("Tuple index out of bounds");

                    stack.push_back(obj.tuple_val[i]);
                } else if (obj.type == ValueType::TENSOR) {
                    if (!obj.tensor_val) throw std::runtime_error("Nil tensor");

                    if (idx.type == ValueType::STRING) {
                        if (idx.string_val == "data" || idx.string_val == "grad") {
                            stack.push_back(GUTRValue::tensor(obj.tensor_val));
                        } else {
                            throw std::runtime_error("Unknown tensor field");
                        }
                    } else {
                        if (!idx.is_number()) throw std::runtime_error("Tensor index must be number");

                        ensure_cpu_tensor(obj.tensor_val);

                        size_t i = static_cast<size_t>(idx.as_number());

                        if (i >= obj.tensor_val->data.size()) throw std::runtime_error("Tensor index out of bounds");

                        stack.push_back(GUTRValue::real(obj.tensor_val->data[i]));
                    }
                } else if (obj.type == ValueType::SECT) {
                    if (idx.type != ValueType::STRING) throw std::runtime_error("Sect index must be string");
                    stack.push_back(obj.sect_fields[idx.string_val]);
                } else {
                    throw std::runtime_error("Invalid index type");
                }

                break;
            }

            case OpCode::SET_INDEX: {
                auto val = stack.back();
                stack.pop_back();
                auto idx = stack.back();
                stack.pop_back();
                auto obj = stack.back();
                stack.pop_back();

                if (obj.type == ValueType::TENSOR && obj.tensor_val) {
                    ensure_cpu_tensor(obj.tensor_val);

                    size_t i = static_cast<size_t>(idx.as_number());

                    if (i >= obj.tensor_val->data.size()) throw std::runtime_error("Tensor index out of bounds");

                    obj.tensor_val->data[i] = static_cast<float>(val.as_number());
                    obj.tensor_val->is_cpu_dirty = true;
                }

                break;
            }

            case OpCode::GET_FIELD: {
                auto key = stack.back();
                stack.pop_back();
                auto obj = stack.back();
                stack.pop_back();

                if (obj.type == ValueType::SECT) stack.push_back(obj.sect_fields[key.string_val]);
                else throw std::runtime_error("Not a sect");

                break;
            }

            case OpCode::SET_FIELD: {
                auto val = stack.back();
                stack.pop_back();
                auto key = stack.back();
                stack.pop_back();
                auto obj = stack.back();
                stack.pop_back();

                if (obj.type == ValueType::SECT) obj.sect_fields[key.string_val] = val;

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
                    auto key = stack.back();
                    stack.pop_back();
                    auto val = stack.back();
                    stack.pop_back();
                    fields[key.string_val] = val;
                }

                stack.push_back(GUTRValue::sect(fields));
                break;
            }
        }
    }

    if (g_vk_global) {
        try {
            g_vk_global->flush();
        } catch (...) {
        }
    }

    return GUTRValue::nil();
}

static GUTRValue builtin_tensor(const std::vector<GUTRValue>& args) {
    if (args.empty()) throw std::runtime_error("tensor requires shape");

    std::vector<size_t> shape;

    if (args[0].type == ValueType::TUPLE) {
        for (auto& d : args[0].tuple_val) shape.push_back(static_cast<size_t>(d.int_val));
    } else if (args[0].type == ValueType::INT) {
        shape.push_back(static_cast<size_t>(args[0].int_val));
    }

    auto t = std::make_shared<Tensor>(shape);

    if (args.size() > 1) {
        if (args[1].type == ValueType::STRING) {
            if (args[1].string_val == "zeros") t->fill(0.0f);
            else if (args[1].string_val == "ones") t->fill(1.0f);
            else if (args[1].string_val == "random_normal") t->random_normal();
            else if (args[1].string_val == "random_uniform") t->random_uniform();
            else if (args[1].string_val == "xavier") {
                float fan_in = (shape.size() > 1) ? static_cast<float>(shape[1]) : static_cast<float>(shape[0]);
                float stddev = std::sqrt(1.0f / fan_in);
                t->random_normal(0.0f, stddev);
            }
        } else if (args[1].is_number()) {
            t->fill(static_cast<float>(args[1].as_number()));
        }
    }

    if (g_vk_global) upload_cpu_tensor(t);

    return GUTRValue::tensor(t);
}

static GUTRValue builtin_matmul(const std::vector<GUTRValue>& args) {
    if (args.size() != 2 || args[0].type != ValueType::TENSOR || args[1].type != ValueType::TENSOR) {
        throw std::runtime_error("matmul needs two tensors");
    }

    auto A = args[0].tensor_val;
    auto B = args[1].tensor_val;

    if (!A || !B) throw std::runtime_error("matmul nil tensor");

    if (A->shape.size() != 2 || B->shape.size() != 2) throw std::runtime_error("matmul requires 2D tensors");

    size_t M = A->shape[0];
    size_t K = A->shape[1];
    size_t N = B->shape[1];

    auto C = std::make_shared<Tensor>(std::vector<size_t>{M, N});

    if (M == 0 || K == 0 || N == 0) return GUTRValue::tensor(C);

    if (g_vk_global) {
        ensure_gpu_tensor(A);
        ensure_gpu_tensor(B);
        prepare_gpu_output(C);

        if (M == 1) {
            uint32_t kk = static_cast<uint32_t>(K);
            uint32_t nn = static_cast<uint32_t>(N);

            gpu_dispatch(
                "row_mat",
                {A, B, C},
                {kk, nn},
                (nn + 255) / 256
            );
        } else {
            g_vk_global->matmul(
                A->gpu_data,
                B->gpu_data,
                C->gpu_data,
                static_cast<uint32_t>(M),
                static_cast<uint32_t>(K),
                static_cast<uint32_t>(N)
            );

            count_gpu_op();
        }

        finish_gpu_write(C);

        return GUTRValue::tensor(C);
    }

    ensure_cpu_tensor(A);
    ensure_cpu_tensor(B);

    std::fill(C->data.begin(), C->data.end(), 0.0f);

#pragma omp parallel for
    for (size_t i = 0; i < M; ++i) {
        for (size_t k = 0; k < K; ++k) {
            float a_val = A->data[i * K + k];

#pragma omp simd
            for (size_t j = 0; j < N; ++j) {
                C->data[i * N + j] += a_val * B->data[k * N + j];
            }
        }
    }

    count_cpu_op();

    return GUTRValue::tensor(C);
}

static GUTRValue builtin_matmul_row_transpose_b(const std::vector<GUTRValue>& args) {
    if (args.size() != 2 || args[0].type != ValueType::TENSOR || args[1].type != ValueType::TENSOR) {
        throw std::runtime_error("matmul_row_transpose_b needs two tensors");
    }

    auto A = args[0].tensor_val;
    auto B = args[1].tensor_val;

    if (!A || !B) throw std::runtime_error("matmul_row_transpose_b nil tensor");

    size_t K = A->size();

    if (B->shape.size() != 2 || B->shape[1] != K) {
        throw std::runtime_error("matmul_row_transpose_b shape mismatch");
    }

    size_t N = B->shape[0];

    auto C = std::make_shared<Tensor>(std::vector<size_t>{1, N});

    if (K == 0 || N == 0) return GUTRValue::tensor(C);

    if (g_vk_global) {
        ensure_gpu_tensor(A);
        ensure_gpu_tensor(B);
        prepare_gpu_output(C);

        uint32_t kk = static_cast<uint32_t>(K);
        uint32_t nn = static_cast<uint32_t>(N);

        gpu_dispatch(
            "row_mat_trans_b",
            {A, B, C},
            {kk, nn},
            (nn + 255) / 256
        );

        finish_gpu_write(C);

        return GUTRValue::tensor(C);
    }

    ensure_cpu_tensor(A);
    ensure_cpu_tensor(B);

    for (size_t j = 0; j < N; ++j) {
        float sum = 0.0f;

        for (size_t i = 0; i < K; ++i) {
            sum += A->data[i] * B->data[j * K + i];
        }

        C->data[j] = sum;
    }

    count_cpu_op();

    return GUTRValue::tensor(C);
}

static GUTRValue builtin_add_tensors(const std::vector<GUTRValue>& args) {
    if (args.size() != 2 || args[0].type != ValueType::TENSOR || args[1].type != ValueType::TENSOR) {
        throw std::runtime_error("add_tensors needs two tensors");
    }

    auto a = args[0].tensor_val;
    auto b = args[1].tensor_val;

    if (!a || !b) throw std::runtime_error("add_tensors nil tensor");

    if (a->shape != b->shape) throw std::runtime_error("add_tensors shape mismatch");

    auto res = std::make_shared<Tensor>(a->shape);

    if (g_vk_global) {
        ensure_gpu_tensor(a);
        ensure_gpu_tensor(b);
        prepare_gpu_output(res);

        uint32_t n = static_cast<uint32_t>(res->size());

        gpu_dispatch("ew_add", {a, b, res}, {n}, (n + 255) / 256);

        finish_gpu_write(res);

        return GUTRValue::tensor(res);
    }

    ensure_cpu_tensor(a);
    ensure_cpu_tensor(b);

    for (size_t i = 0; i < a->size(); ++i) res->data[i] = a->data[i] + b->data[i];

    count_cpu_op();

    return GUTRValue::tensor(res);
}

static GUTRValue builtin_sub_tensors(const std::vector<GUTRValue>& args) {
    if (args.size() != 2 || args[0].type != ValueType::TENSOR || args[1].type != ValueType::TENSOR) {
        throw std::runtime_error("sub_tensors needs two tensors");
    }

    auto a = args[0].tensor_val;
    auto b = args[1].tensor_val;

    if (!a || !b) throw std::runtime_error("sub_tensors nil tensor");

    if (a->shape != b->shape) throw std::runtime_error("sub_tensors shape mismatch");

    auto res = std::make_shared<Tensor>(a->shape);

    if (g_vk_global) {
        ensure_gpu_tensor(a);
        ensure_gpu_tensor(b);
        prepare_gpu_output(res);

        uint32_t n = static_cast<uint32_t>(res->size());

        gpu_dispatch("ew_sub", {a, b, res}, {n}, (n + 255) / 256);

        finish_gpu_write(res);

        return GUTRValue::tensor(res);
    }

    ensure_cpu_tensor(a);
    ensure_cpu_tensor(b);

    for (size_t i = 0; i < a->size(); ++i) res->data[i] = a->data[i] - b->data[i];

    count_cpu_op();

    return GUTRValue::tensor(res);
}

static GUTRValue builtin_mul_tensors(const std::vector<GUTRValue>& args) {
    if (args.size() != 2 || args[0].type != ValueType::TENSOR || args[1].type != ValueType::TENSOR) {
        throw std::runtime_error("mul_tensors needs two tensors");
    }

    auto a = args[0].tensor_val;
    auto b = args[1].tensor_val;

    if (!a || !b) throw std::runtime_error("mul_tensors nil tensor");

    if (a->shape != b->shape) throw std::runtime_error("mul_tensors shape mismatch");

    auto res = std::make_shared<Tensor>(a->shape);

    if (g_vk_global) {
        ensure_gpu_tensor(a);
        ensure_gpu_tensor(b);
        prepare_gpu_output(res);

        uint32_t n = static_cast<uint32_t>(res->size());

        gpu_dispatch("ew_mul", {a, b, res}, {n}, (n + 255) / 256);

        finish_gpu_write(res);

        return GUTRValue::tensor(res);
    }

    ensure_cpu_tensor(a);
    ensure_cpu_tensor(b);

    for (size_t i = 0; i < a->size(); ++i) res->data[i] = a->data[i] * b->data[i];

    count_cpu_op();

    return GUTRValue::tensor(res);
}

static GUTRValue builtin_tanh(const std::vector<GUTRValue>& args) {
    if (args.empty() || args[0].type != ValueType::TENSOR || !args[0].tensor_val) {
        throw std::runtime_error("tanh needs tensor");
    }

    auto x = args[0].tensor_val;
    auto res = std::make_shared<Tensor>(x->shape);

    if (g_vk_global) {
        ensure_gpu_tensor(x);
        prepare_gpu_output(res);

        uint32_t n = static_cast<uint32_t>(res->size());

        gpu_dispatch("tanh", {x, res}, {n}, (n + 255) / 256);

        finish_gpu_write(res);

        return GUTRValue::tensor(res);
    }

    ensure_cpu_tensor(x);

    for (size_t i = 0; i < x->size(); ++i) res->data[i] = std::tanh(x->data[i]);

    count_cpu_op();

    return GUTRValue::tensor(res);
}

static GUTRValue builtin_softmax(const std::vector<GUTRValue>& args) {
    if (args.empty() || args[0].type != ValueType::TENSOR || !args[0].tensor_val) {
        throw std::runtime_error("softmax needs tensor");
    }

    auto x = args[0].tensor_val;
    auto res = std::make_shared<Tensor>(x->shape);

    if (g_vk_global && x->shape.size() == 2 && x->shape[0] == 1) {
        ensure_gpu_tensor(x);
        prepare_gpu_output(res);

        uint32_t cols = static_cast<uint32_t>(x->shape[1]);

        gpu_dispatch("softmax_row", {x, res}, {cols}, 1);

        finish_gpu_write(res);

        return GUTRValue::tensor(res);
    }

    ensure_cpu_tensor(x);

    float max_val = *std::max_element(x->data.begin(), x->data.end());
    float sum = 0.0f;

    for (size_t i = 0; i < x->size(); ++i) {
        float e = safe_exp(x->data[i] - max_val);
        res->data[i] = e;
        sum += e;
    }

    if (sum <= 0.0f) sum = 1.0f;

    for (size_t i = 0; i < x->size(); ++i) res->data[i] /= sum;

    count_cpu_op();

    return GUTRValue::tensor(res);
}

static GUTRValue builtin_extract_row(const std::vector<GUTRValue>& args) {
    if (args.size() != 2) throw std::runtime_error("extract_row requires 2 arguments");
    if (args[0].type != ValueType::TENSOR || !args[0].tensor_val) throw std::runtime_error("extract_row arg 0 must be tensor");
    if (!args[1].is_number()) throw std::runtime_error("extract_row arg 1 must be number");

    auto t = args[0].tensor_val;

    int idx = static_cast<int>(args[1].as_number());

    if (t->shape.size() < 2) throw std::runtime_error("extract_row requires 2D tensor");
    if (idx < 0 || static_cast<size_t>(idx) >= t->shape[0]) throw std::runtime_error("extract_row index out of bounds");

    size_t cols = t->shape[1];

    auto res = std::make_shared<Tensor>(std::vector<size_t>{1, cols});

    if (g_vk_global) {
        ensure_gpu_tensor(t);
        prepare_gpu_output(res);

        uint32_t row = static_cast<uint32_t>(idx);
        uint32_t cc = static_cast<uint32_t>(cols);

        gpu_dispatch("extract_row", {t, res}, {row, cc}, (cc + 255) / 256);

        finish_gpu_write(res);

        return GUTRValue::tensor(res);
    }

    ensure_cpu_tensor(t);

    std::copy(t->data.begin() + idx * cols, t->data.begin() + (idx + 1) * cols, res->data.begin());

    count_cpu_op();

    return GUTRValue::tensor(res);
}

static GUTRValue builtin_sub_scalar_from_row(const std::vector<GUTRValue>& args) {
    if (args.size() != 3) throw std::runtime_error("sub_scalar_from_row requires 3 arguments");
    if (args[0].type != ValueType::TENSOR || !args[0].tensor_val) throw std::runtime_error("sub_scalar_from_row arg 0 must be tensor");

    auto t = args[0].tensor_val;

    int idx = static_cast<int>(args[1].as_number());
    float mask = static_cast<float>(args[2].as_number());

    if (idx < 0 || static_cast<size_t>(idx) >= t->size()) throw std::runtime_error("sub_scalar_from_row index out of bounds");

    auto res = std::make_shared<Tensor>(t->shape);

    if (g_vk_global) {
        ensure_gpu_tensor(t);
        prepare_gpu_output(res);

        uint32_t n = static_cast<uint32_t>(t->size());
        uint32_t ii = static_cast<uint32_t>(idx);
        uint32_t mm = (mask != 0.0f) ? 1u : 0u;

        gpu_dispatch("sub_scalar_from_row", {t, res}, {n, ii, mm}, (n + 255) / 256);

        finish_gpu_write(res);

        return GUTRValue::tensor(res);
    }

    ensure_cpu_tensor(t);

    if (mask == 0.0f) {
        std::fill(res->data.begin(), res->data.end(), 0.0f);
    } else {
        res->data = t->data;
        res->data[idx] -= mask;
    }

    count_cpu_op();

    return GUTRValue::tensor(res);
}

static GUTRValue builtin_outer_accum(const std::vector<GUTRValue>& args) {
    if (args.size() != 3 ||
        args[0].type != ValueType::TENSOR ||
        args[1].type != ValueType::TENSOR ||
        args[2].type != ValueType::TENSOR) {
        throw std::runtime_error("outer_accum requires three tensors");
    }

    auto x = args[0].tensor_val;
    auto y = args[1].tensor_val;
    auto C = args[2].tensor_val;

    if (!x || !y || !C) throw std::runtime_error("outer_accum nil tensor");

    size_t M = x->size();
    size_t N = y->size();

    if (C->size() != M * N) throw std::runtime_error("outer_accum output size mismatch");

    if (M == 0 || N == 0) return GUTRValue::nil();

    if (g_vk_global) {
        ensure_gpu_tensor(x);
        ensure_gpu_tensor(y);
        ensure_gpu_tensor(C);

        uint32_t mm = static_cast<uint32_t>(M);
        uint32_t nn = static_cast<uint32_t>(N);

        gpu_dispatch(
            "outer_accum",
            {x, y, C},
            {mm, nn},
            (mm + 15) / 16,
            (nn + 15) / 16
        );

        finish_gpu_write(C);

        return GUTRValue::nil();
    }

    ensure_cpu_tensor(x);
    ensure_cpu_tensor(y);
    ensure_cpu_tensor(C);

    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            C->data[i * N + j] += x->data[i] * y->data[j];
        }
    }

    C->is_cpu_dirty = true;

    count_cpu_op();

    return GUTRValue::nil();
}

static GUTRValue builtin_add_to_row(const std::vector<GUTRValue>& args) {
    if (args.size() != 3) throw std::runtime_error("add_to_row requires 3 arguments");
    if (args[0].type != ValueType::TENSOR || args[2].type != ValueType::TENSOR) throw std::runtime_error("add_to_row arg 0 and 2 must be tensors");

    auto t = args[0].tensor_val;
    auto val = args[2].tensor_val;

    if (!t || !val) throw std::runtime_error("add_to_row nil tensor");

    int idx = static_cast<int>(args[1].as_number());

    if (t->shape.size() < 2) throw std::runtime_error("add_to_row requires 2D tensor");
    if (idx < 0 || static_cast<size_t>(idx) >= t->shape[0]) throw std::runtime_error("add_to_row index out of bounds");

    size_t cols = t->shape[1];

    if (val->size() != cols) throw std::runtime_error("add_to_row value size mismatch");

    if (g_vk_global) {
        ensure_gpu_tensor(t);
        ensure_gpu_tensor(val);

        uint32_t row = static_cast<uint32_t>(idx);
        uint32_t cc = static_cast<uint32_t>(cols);

        gpu_dispatch("add_to_row", {t, val}, {row, cc}, (cc + 255) / 256);

        finish_gpu_write(t);

        return GUTRValue::nil();
    }

    ensure_cpu_tensor(t);
    ensure_cpu_tensor(val);

    for (size_t i = 0; i < cols; ++i) t->data[idx * cols + i] += val->data[i];

    t->is_cpu_dirty = true;

    count_cpu_op();

    return GUTRValue::nil();
}

static GUTRValue builtin_update_params(const std::vector<GUTRValue>& args) {
    if (args.size() != 3) throw std::runtime_error("update_params requires 3 arguments");
    if (args[0].type != ValueType::TENSOR || args[1].type != ValueType::TENSOR) throw std::runtime_error("update_params arg 0 and 1 must be tensors");

    auto t = args[0].tensor_val;
    auto g = args[1].tensor_val;

    if (!t || !g) throw std::runtime_error("update_params nil tensor");

    if (t->size() != g->size()) throw std::runtime_error("update_params size mismatch");

    float lr = static_cast<float>(args[2].as_number());

    if (g_vk_global) {
        ensure_gpu_tensor(t);
        ensure_gpu_tensor(g);

        uint32_t n = static_cast<uint32_t>(t->size());

        uint32_t lr_bits = 0;
        memcpy(&lr_bits, &lr, sizeof(float));

        gpu_dispatch("update_params", {t, g}, {n, lr_bits}, (n + 255) / 256);

        finish_gpu_write(t);

        return GUTRValue::nil();
    }

    ensure_cpu_tensor(t);
    ensure_cpu_tensor(g);

    for (size_t i = 0; i < t->size(); ++i) t->data[i] -= lr * g->data[i];

    t->is_cpu_dirty = true;

    count_cpu_op();

    return GUTRValue::nil();
}

static GUTRValue builtin_accumulate_ce_loss(const std::vector<GUTRValue>& args) {
    if (args.size() != 3) throw std::runtime_error("accumulate_ce_loss requires loss_acc, p, target");
    if (args[0].type != ValueType::TENSOR || args[1].type != ValueType::TENSOR) throw std::runtime_error("accumulate_ce_loss tensors invalid");

    auto loss_acc = args[0].tensor_val;
    auto p = args[1].tensor_val;

    if (!loss_acc || !p) throw std::runtime_error("accumulate_ce_loss nil tensor");

    int idx = static_cast<int>(args[2].as_number());

    if (idx < 0 || static_cast<size_t>(idx) >= p->size()) throw std::runtime_error("accumulate_ce_loss target out of bounds");

    if (g_vk_global) {
        ensure_gpu_tensor(loss_acc);
        ensure_gpu_tensor(p);

        uint32_t ii = static_cast<uint32_t>(idx);

        gpu_dispatch("ce_loss_accum", {p, loss_acc}, {ii}, 1);

        finish_gpu_write(loss_acc);

        return GUTRValue::nil();
    }

    ensure_cpu_tensor(loss_acc);
    ensure_cpu_tensor(p);

    float prob = std::max(p->data[idx], 1e-12f);
    loss_acc->data[0] += -std::log(prob);
    loss_acc->is_cpu_dirty = true;

    count_cpu_op();

    return GUTRValue::nil();
}

static GUTRValue builtin_get_scalar(const std::vector<GUTRValue>& args) {
    if (args.empty() || args[0].type != ValueType::TENSOR || !args[0].tensor_val) {
        throw std::runtime_error("get_scalar requires tensor");
    }

    auto t = args[0].tensor_val;

    ensure_cpu_tensor(t);

    if (t->data.empty()) return GUTRValue::real(0.0);

    return GUTRValue::real(t->data[0]);
}

static GUTRValue builtin_sample_token(const std::vector<GUTRValue>& args) {
    if (args.size() != 3) throw std::runtime_error("sample_token requires logits, temp, top_p");
    if (args[0].type != ValueType::TENSOR || !args[0].tensor_val) throw std::runtime_error("sample_token arg 0 must be tensor");

    auto logits = args[0].tensor_val;

    ensure_cpu_tensor(logits);

    float temp = static_cast<float>(args[1].as_number());
    float top_p = static_cast<float>(args[2].as_number());

    size_t n = logits->size();

    if (n == 0) return GUTRValue::integer(0);

    int greedy_idx = 0;
    float max_raw = logits->data[0];

    for (size_t i = 1; i < n; ++i) {
        if (logits->data[i] > max_raw) {
            max_raw = logits->data[i];
            greedy_idx = static_cast<int>(i);
        }
    }

    if (temp <= 0.0f || top_p <= 0.0f) return GUTRValue::integer(greedy_idx);

    if (top_p > 1.0f) top_p = 1.0f;

    std::vector<std::pair<float, int>> probs;
    probs.reserve(n);

    double sum = 0.0;

    for (size_t i = 0; i < n; ++i) {
        float z = (logits->data[i] - max_raw) / temp;
        float p = safe_exp(z);
        probs.push_back({p, static_cast<int>(i)});
        sum += p;
    }

    if (sum <= 0.0) return GUTRValue::integer(greedy_idx);

    std::sort(probs.begin(), probs.end(),
        [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            return a.first > b.first;
        }
    );

    double cumulative = 0.0;
    double kept_sum = 0.0;
    size_t kept = 0;

    for (size_t i = 0; i < probs.size(); ++i) {
        cumulative += static_cast<double>(probs[i].first) / sum;
        kept_sum += probs[i].first;
        kept = i + 1;

        if (cumulative >= top_p) break;
    }

    if (kept == 0) {
        kept = 1;
        kept_sum = probs[0].first;
    }

    if (kept_sum <= 0.0) return GUTRValue::integer(greedy_idx);

    thread_local static std::mt19937 gen(std::random_device{}());
    std::uniform_real_distribution<double> dist(0.0, kept_sum);

    double r = dist(gen);
    double acc = 0.0;

    for (size_t i = 0; i < kept; ++i) {
        acc += probs[i].first;
        if (r <= acc) return GUTRValue::integer(probs[i].second);
    }

    return GUTRValue::integer(probs[kept - 1].second);
}

static GUTRValue builtin_save_tensor(const std::vector<GUTRValue>& args) {
    if (args.size() != 2) throw std::runtime_error("save_tensor requires path and tensor");
    if (args[0].type != ValueType::STRING) throw std::runtime_error("save_tensor path must be string");
    if (args[1].type != ValueType::TENSOR || !args[1].tensor_val) throw std::runtime_error("save_tensor tensor is invalid");

    std::string path = args[0].string_val;
    auto t = args[1].tensor_val;

    ensure_cpu_tensor(t);

    std::ofstream f(path, std::ios::binary);

    if (!f) throw std::runtime_error("Cannot open file for writing: " + path);

    if (!t->data.empty()) {
        f.write(reinterpret_cast<const char*>(t->data.data()), t->data.size() * sizeof(float));
    }

    f.flush();

    if (!f) throw std::runtime_error("Write failed: " + path);

    return GUTRValue::nil();
}

static GUTRValue builtin_load_tensor(const std::vector<GUTRValue>& args) {
    if (args.size() != 2) throw std::runtime_error("load_tensor requires path and tensor");
    if (args[0].type != ValueType::STRING) throw std::runtime_error("load_tensor path must be string");
    if (args[1].type != ValueType::TENSOR || !args[1].tensor_val) throw std::runtime_error("load_tensor tensor is invalid");

    std::string path = args[0].string_val;
    auto t = args[1].tensor_val;

    std::ifstream f(path, std::ios::binary);

    if (!f) throw std::runtime_error("Cannot open file for reading: " + path);

    if (!t->data.empty()) {
        f.read(reinterpret_cast<char*>(t->data.data()), t->data.size() * sizeof(float));
    }

    if (!f) throw std::runtime_error("Read failed: " + path);

    t->is_cpu_dirty = true;
    t->is_gpu_dirty = false;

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

static void gutr_define_builtin_if_missing(
    const std::shared_ptr<GUTRContext>& ctx,
    const std::string& name,
    GUTRBuiltinFunction::FuncType fn
) {
    try {
        ctx->get(name);
    } catch (...) {
        ctx->define_builtin(name, fn);
    }
}

static GUTRValue gutr_compat_list_len(const std::vector<GUTRValue>& args) {
    if (args.empty() || args[0].type != ValueType::TUPLE) {
        throw std::runtime_error("list_len requires a tuple");
    }

    return GUTRValue::integer(static_cast<int64_t>(args[0].tuple_val.size()));
}

static GUTRValue gutr_compat_list_nth(const std::vector<GUTRValue>& args) {
    if (args.size() != 2) throw std::runtime_error("list_nth requires 2 arguments");
    if (args[0].type != ValueType::TUPLE) throw std::runtime_error("list_nth arg 0 must be tuple");
    if (!args[1].is_number()) throw std::runtime_error("list_nth arg 1 must be number");

    size_t idx = static_cast<size_t>(args[1].as_number());

    if (idx >= args[0].tuple_val.size()) throw std::runtime_error("list_nth index out of bounds");

    return args[0].tuple_val[idx];
}

static GUTRValue gutr_compat_append(const std::vector<GUTRValue>& args) {
    if (args.size() != 2 || args[0].type != ValueType::TUPLE) {
        throw std::runtime_error("append requires tuple and value");
    }

    auto lst = args[0].tuple_val;
    lst.push_back(args[1]);

    return GUTRValue::tuple(lst);
}

static GUTRValue gutr_compat_transpose(const std::vector<GUTRValue>& args) {
    if (args.size() != 1 || args[0].type != ValueType::TENSOR || !args[0].tensor_val) {
        throw std::runtime_error("transpose needs tensor");
    }

    auto m = args[0].tensor_val;

    if (m->is_gpu_dirty) m->sync_to_cpu();

    if (m->shape.size() < 2) throw std::runtime_error("transpose requires 2D tensor");

    size_t rows = m->shape[0];
    size_t cols = m->shape[1];

    auto res = std::make_shared<Tensor>(std::vector<size_t>{cols, rows});

    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            res->data[j * rows + i] = m->data[i * cols + j];
        }
    }

    return GUTRValue::tensor(res);
}

static GUTRValue gutr_compat_vulkan_compute(const std::vector<GUTRValue>& args) {
    if (!g_vk_global) throw std::runtime_error("Vulkan not enabled");
    if (args.size() != 6) throw std::runtime_error("vulkan_compute requires 6 arguments");

    std::string shader_name = args[0].string_val;
    auto tensors = args[1].tuple_val;
    auto push_vals = args[2].tuple_val;

    uint32_t wx = static_cast<uint32_t>(args[3].as_number());
    uint32_t wy = static_cast<uint32_t>(args[4].as_number());
    uint32_t wz = static_cast<uint32_t>(args[5].as_number());

    std::vector<uzagpt::GPUBuffer*> bufs;

    for (auto& t : tensors) {
        if (t.type != ValueType::TENSOR || !t.tensor_val) {
            throw std::runtime_error("vulkan_compute tensor arg invalid");
        }

        t.tensor_val->sync_to_gpu();
        bufs.push_back(t.tensor_val->gpu_data);
    }

    std::vector<uint32_t> push;

    for (auto& p : push_vals) {
        push.push_back(static_cast<uint32_t>(p.as_number()));
    }

    g_vk_global->dispatch_dynamic(shader_name, bufs, push, wx, wy, wz);

    for (auto& t : tensors) {
        t.tensor_val->is_gpu_dirty = true;
    }

    return GUTRValue::nil();
}

static GUTRValue gutr_compat_add_to_matmul_accumulate(const std::vector<GUTRValue>& args) {
    if (args.size() != 3) throw std::runtime_error("add_to_matmul_accumulate requires 3 arguments");

    if (args[0].type != ValueType::TENSOR ||
        args[1].type != ValueType::TENSOR ||
        args[2].type != ValueType::TENSOR) {
        throw std::runtime_error("add_to_matmul_accumulate args must be tensors");
    }

    auto C = args[0].tensor_val;
    auto A = args[1].tensor_val;
    auto B = args[2].tensor_val;

    if (!C || !A || !B) throw std::runtime_error("add_to_matmul_accumulate nil tensor");

    if (C->is_gpu_dirty) C->sync_to_cpu();
    if (A->is_gpu_dirty) A->sync_to_cpu();
    if (B->is_gpu_dirty) B->sync_to_cpu();

    if (A->shape.size() != 2 || B->shape.size() != 2) {
        throw std::runtime_error("add_to_matmul_accumulate requires 2D tensors");
    }

    size_t M = A->shape[0];
    size_t K = A->shape[1];
    size_t N = B->shape[1];

    if (C->shape.size() != 2 || C->shape[0] != M || C->shape[1] != N) {
        throw std::runtime_error("add_to_matmul_accumulate output shape mismatch");
    }

    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            float sum = 0.0f;

            for (size_t k = 0; k < K; ++k) {
                sum += A->data[i * K + k] * B->data[k * N + j];
            }

            C->data[i * N + j] += sum;
        }
    }

    C->is_cpu_dirty = true;

    return GUTRValue::nil();
}

static GUTRValue gutr_compat_matmul_row_transpose_b(const std::vector<GUTRValue>& args) {
    if (args.size() != 2 || args[0].type != ValueType::TENSOR || args[1].type != ValueType::TENSOR) {
        throw std::runtime_error("matmul_row_transpose_b needs two tensors");
    }

    auto A = args[0].tensor_val;
    auto B = args[1].tensor_val;

    if (!A || !B) throw std::runtime_error("matmul_row_transpose_b nil tensor");

    if (A->is_gpu_dirty) A->sync_to_cpu();
    if (B->is_gpu_dirty) B->sync_to_cpu();

    size_t K = A->size();

    if (B->shape.size() != 2 || B->shape[1] != K) {
        throw std::runtime_error("matmul_row_transpose_b shape mismatch");
    }

    size_t N = B->shape[0];

    auto C = std::make_shared<Tensor>(std::vector<size_t>{1, N});

    for (size_t j = 0; j < N; ++j) {
        float sum = 0.0f;

        for (size_t i = 0; i < K; ++i) {
            sum += A->data[i] * B->data[j * K + i];
        }

        C->data[j] = sum;
    }

    return GUTRValue::tensor(C);
}

static GUTRValue gutr_compat_outer_accum(const std::vector<GUTRValue>& args) {
    if (args.size() != 3 ||
        args[0].type != ValueType::TENSOR ||
        args[1].type != ValueType::TENSOR ||
        args[2].type != ValueType::TENSOR) {
        throw std::runtime_error("outer_accum requires three tensors");
    }

    auto x = args[0].tensor_val;
    auto y = args[1].tensor_val;
    auto C = args[2].tensor_val;

    if (!x || !y || !C) throw std::runtime_error("outer_accum nil tensor");

    if (x->is_gpu_dirty) x->sync_to_cpu();
    if (y->is_gpu_dirty) y->sync_to_cpu();
    if (C->is_gpu_dirty) C->sync_to_cpu();

    size_t M = x->size();
    size_t N = y->size();

    if (C->size() != M * N) throw std::runtime_error("outer_accum output size mismatch");

    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            C->data[i * N + j] += x->data[i] * y->data[j];
        }
    }

    C->is_cpu_dirty = true;

    return GUTRValue::nil();
}

static GUTRValue gutr_compat_accumulate_ce_loss(const std::vector<GUTRValue>& args) {
    if (args.size() != 3) throw std::runtime_error("accumulate_ce_loss requires loss_acc, p, target");

    if (args[0].type != ValueType::TENSOR || args[1].type != ValueType::TENSOR) {
        throw std::runtime_error("accumulate_ce_loss tensors invalid");
    }

    auto loss_acc = args[0].tensor_val;
    auto p = args[1].tensor_val;

    if (!loss_acc || !p) throw std::runtime_error("accumulate_ce_loss nil tensor");

    if (loss_acc->is_gpu_dirty) loss_acc->sync_to_cpu();
    if (p->is_gpu_dirty) p->sync_to_cpu();

    int idx = static_cast<int>(args[2].as_number());

    if (idx < 0 || static_cast<size_t>(idx) >= p->size()) {
        throw std::runtime_error("accumulate_ce_loss target out of bounds");
    }

    float prob = std::max(p->data[idx], 1e-12f);

    loss_acc->data[0] += -std::log(prob);
    loss_acc->is_cpu_dirty = true;

    return GUTRValue::nil();
}

static GUTRValue gutr_compat_get_scalar(const std::vector<GUTRValue>& args) {
    if (args.empty() || args[0].type != ValueType::TENSOR || !args[0].tensor_val) {
        throw std::runtime_error("get_scalar requires tensor");
    }

    auto t = args[0].tensor_val;

    if (t->is_gpu_dirty) t->sync_to_cpu();

    if (t->data.empty()) return GUTRValue::real(0.0);

    return GUTRValue::real(t->data[0]);
}

static void register_missing_builtins(std::shared_ptr<GUTRContext> ctx) {
    if (!ctx) return;

    gutr_define_builtin_if_missing(ctx, "list_len", gutr_compat_list_len);
    gutr_define_builtin_if_missing(ctx, "list_nth", gutr_compat_list_nth);
    gutr_define_builtin_if_missing(ctx, "append", gutr_compat_append);
    gutr_define_builtin_if_missing(ctx, "transpose", gutr_compat_transpose);
    gutr_define_builtin_if_missing(ctx, "vulkan_compute", gutr_compat_vulkan_compute);
    gutr_define_builtin_if_missing(ctx, "add_to_matmul_accumulate", gutr_compat_add_to_matmul_accumulate);
    gutr_define_builtin_if_missing(ctx, "matmul_row_transpose_b", gutr_compat_matmul_row_transpose_b);
    gutr_define_builtin_if_missing(ctx, "outer_accum", gutr_compat_outer_accum);
    gutr_define_builtin_if_missing(ctx, "accumulate_ce_loss", gutr_compat_accumulate_ce_loss);
    gutr_define_builtin_if_missing(ctx, "get_scalar", gutr_compat_get_scalar);
}

void register_builtins(std::shared_ptr<GUTRContext> ctx) {
    ctx->define_builtin("tensor", builtin_tensor);
    ctx->define_builtin("matmul", builtin_matmul);
    ctx->define_builtin("matmul_row_transpose_b", builtin_matmul_row_transpose_b);
    ctx->define_builtin("add_tensors", builtin_add_tensors);
    ctx->define_builtin("sub_tensors", builtin_sub_tensors);
    ctx->define_builtin("mul_tensors", builtin_mul_tensors);
    ctx->define_builtin("tanh", builtin_tanh);
    ctx->define_builtin("softmax", builtin_softmax);
    ctx->define_builtin("extract_row", builtin_extract_row);
    ctx->define_builtin("sub_scalar_from_row", builtin_sub_scalar_from_row);
    ctx->define_builtin("outer_accum", builtin_outer_accum);
    ctx->define_builtin("add_to_row", builtin_add_to_row);
    ctx->define_builtin("update_params", builtin_update_params);
    ctx->define_builtin("accumulate_ce_loss", builtin_accumulate_ce_loss);
    ctx->define_builtin("get_scalar", builtin_get_scalar);
    ctx->define_builtin("sample_token", builtin_sample_token);
    ctx->define_builtin("save_tensor", builtin_save_tensor);
    ctx->define_builtin("load_tensor", builtin_load_tensor);
    ctx->define_builtin("log", builtin_log);
    ctx->define_builtin("print", builtin_print);
}

void GUTRProgram::init(const std::string& config_json) {
    init_func->call({GUTRValue::string(config_json)});
}

float GUTRProgram::train_step(
    const std::vector<int>& input,
    const std::vector<int>& target,
    const std::vector<int>& mask,
    float lr
) {
    if (!train_step_func) throw std::runtime_error("No train_step function");

    register_missing_builtins(global_ctx);

    std::vector<GUTRValue> inp, tgt, msk;

    for (int v : input) inp.push_back(GUTRValue::integer(v));
    for (int v : target) tgt.push_back(GUTRValue::integer(v));
    for (int v : mask) msk.push_back(GUTRValue::integer(v));

    GUTRValue res = train_step_func->call({
        GUTRValue::tuple(inp),
        GUTRValue::tuple(tgt),
        GUTRValue::tuple(msk),
        GUTRValue::real(lr)
    });

    if (res.type == ValueType::FLOAT) return res.float_val;
    if (res.type == ValueType::INT) return static_cast<float>(res.int_val);

    return 0.0f;
}

void GUTRProgram::save(const std::string& path) {
    save_func->call({GUTRValue::string(path)});
}

void GUTRProgram::load(const std::string& path) {
    load_func->call({GUTRValue::string(path)});
}

int GUTRProgram::generate(
    const std::vector<int>& prompt,
    std::vector<int>& output,
    int max_tokens,
    float temp,
    float top_p
) {
    if (!generate_func) throw std::runtime_error("No generate function");

    register_missing_builtins(global_ctx);

    std::vector<GUTRValue> p;

    for (int v : prompt) p.push_back(GUTRValue::integer(v));

    GUTRValue res = generate_func->call({
        GUTRValue::tuple(p),
        GUTRValue::integer(max_tokens),
        GUTRValue::real(temp),
        GUTRValue::real(top_p)
    });

    if (res.type == ValueType::TUPLE) {
        output.clear();

        for (auto& v : res.tuple_val) {
            if (v.type == ValueType::INT) output.push_back(v.int_val);
        }
    }

    return static_cast<int>(output.size());
}

} // namespace uzaleat
