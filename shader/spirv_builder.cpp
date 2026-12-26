// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/spirv_builder.h"

#include <cstring>

namespace mariachii::shader {

void SpirvBuilder::Reset() {
    next_id_ = 1;
    ext_imports_.clear();
    entry_points_.clear();
    exec_modes_.clear();
    decorations_.clear();
    types_globals_.clear();
    func_body_.clear();
}

void SpirvBuilder::PushInsn(std::vector<uint32_t>& buf, uint16_t opcode,
                            const std::vector<uint32_t>& operands) {
    const uint32_t word_count = static_cast<uint32_t>(1 + operands.size());
    buf.push_back((word_count << 16) | opcode);
    buf.insert(buf.end(), operands.begin(), operands.end());
}

uint32_t SpirvBuilder::ImportGlsl450() {
    const uint32_t id = AllocId();
    const char name[] = "GLSL.std.450";
    std::vector<uint32_t> ops{id};
    uint32_t w[4]{};
    std::memcpy(w, name, sizeof(name));
    ops.insert(ops.end(), w, w + 4);
    PushInsn(ext_imports_, OpExtInstImport, ops);
    return id;
}

uint32_t SpirvBuilder::TypeVoid() {
    const uint32_t id = AllocId();
    PushInsn(types_globals_, OpTypeVoid, {id});
    return id;
}

uint32_t SpirvBuilder::TypeBool() {
    const uint32_t id = AllocId();
    PushInsn(types_globals_, OpTypeBool, {id});
    return id;
}

uint32_t SpirvBuilder::TypeInt(uint32_t width, uint32_t signedness) {
    const uint32_t id = AllocId();
    PushInsn(types_globals_, OpTypeInt, {id, width, signedness});
    return id;
}

uint32_t SpirvBuilder::TypeFloat(uint32_t width) {
    const uint32_t id = AllocId();
    PushInsn(types_globals_, OpTypeFloat, {id, width});
    return id;
}

uint32_t SpirvBuilder::TypeVector(uint32_t elem_type, uint32_t count) {
    const uint32_t id = AllocId();
    PushInsn(types_globals_, OpTypeVector, {id, elem_type, count});
    return id;
}

uint32_t SpirvBuilder::TypeImage2D(uint32_t sampled_type) {
    const uint32_t id = AllocId();
    // Dim=1 (2D), Depth=0, Arrayed=0, MS=0, Sampled=1, Format=0 (Unknown)
    PushInsn(types_globals_, OpTypeImage, {id, sampled_type, 1, 0, 0, 0, 1, 0});
    return id;
}

uint32_t SpirvBuilder::TypeSampledImage(uint32_t image_type) {
    const uint32_t id = AllocId();
    PushInsn(types_globals_, OpTypeSampledImage, {id, image_type});
    return id;
}

uint32_t SpirvBuilder::TypeArray(uint32_t elem_type, uint32_t len_const_id) {
    const uint32_t id = AllocId();
    PushInsn(types_globals_, OpTypeArray, {id, elem_type, len_const_id});
    return id;
}

uint32_t SpirvBuilder::TypeRuntimeArray(uint32_t elem_type) {
    const uint32_t id = AllocId();
    PushInsn(types_globals_, OpTypeRuntimeArray, {id, elem_type});
    return id;
}

uint32_t SpirvBuilder::TypeStruct(const std::vector<uint32_t>& members) {
    const uint32_t id = AllocId();
    std::vector<uint32_t> ops{id};
    ops.insert(ops.end(), members.begin(), members.end());
    PushInsn(types_globals_, OpTypeStruct, ops);
    return id;
}

uint32_t SpirvBuilder::TypePointer(uint32_t storage_class, uint32_t base_type) {
    const uint32_t id = AllocId();
    PushInsn(types_globals_, OpTypePointer, {id, storage_class, base_type});
    return id;
}

uint32_t SpirvBuilder::TypeFunction(uint32_t ret_type) {
    const uint32_t id = AllocId();
    PushInsn(types_globals_, OpTypeFunction, {id, ret_type});
    return id;
}

uint32_t SpirvBuilder::ConstTrue(uint32_t bool_type) {
    const uint32_t id = AllocId();
    PushInsn(types_globals_, OpConstantTrue, {bool_type, id});
    return id;
}

uint32_t SpirvBuilder::ConstFalse(uint32_t bool_type) {
    const uint32_t id = AllocId();
    PushInsn(types_globals_, OpConstantFalse, {bool_type, id});
    return id;
}

uint32_t SpirvBuilder::ConstU32(uint32_t u32_type, uint32_t val) {
    const uint32_t id = AllocId();
    PushInsn(types_globals_, OpConstant, {u32_type, id, val});
    return id;
}

uint32_t SpirvBuilder::ConstS32(uint32_t s32_type, int32_t val) {
    const uint32_t id = AllocId();
    PushInsn(types_globals_, OpConstant, {s32_type, id, static_cast<uint32_t>(val)});
    return id;
}

uint32_t SpirvBuilder::ConstF32(uint32_t f32_type, float val) {
    const uint32_t id = AllocId();
    uint32_t bits = 0;
    std::memcpy(&bits, &val, 4);
    PushInsn(types_globals_, OpConstant, {f32_type, id, bits});
    return id;
}

uint32_t SpirvBuilder::GlobalVar(uint32_t ptr_type, uint32_t storage_class) {
    const uint32_t id = AllocId();
    PushInsn(types_globals_, OpVariable, {ptr_type, id, storage_class});
    return id;
}

void SpirvBuilder::Decorate(uint32_t target, uint32_t dec) {
    PushInsn(decorations_, OpDecorate, {target, dec});
}

void SpirvBuilder::DecorateU32(uint32_t target, uint32_t dec, uint32_t arg) {
    PushInsn(decorations_, OpDecorate, {target, dec, arg});
}

void SpirvBuilder::MemberDecorateU32(uint32_t struct_type, uint32_t member,
                                     uint32_t dec, uint32_t arg) {
    PushInsn(decorations_, OpMemberDecorate, {struct_type, member, dec, arg});
}

void SpirvBuilder::SetEntryPoint(uint32_t exec_model, uint32_t fn_id, std::string_view name,
                                 const std::vector<uint32_t>& interface_ids) {
    std::vector<uint32_t> ops{exec_model, fn_id};
    const size_t name_words = (name.size() + 4) / 4;
    for (size_t i = 0; i < name_words; ++i) {
        uint32_t w = 0;
        for (size_t b = 0; b < 4; ++b) {
            const size_t pos = i * 4 + b;
            if (pos < name.size()) {
                w |= static_cast<uint32_t>(static_cast<uint8_t>(name[pos])) << (b * 8);
            }
        }
        ops.push_back(w);
    }
    ops.insert(ops.end(), interface_ids.begin(), interface_ids.end());
    PushInsn(entry_points_, OpEntryPoint, ops);
}

void SpirvBuilder::SetOriginUpperLeft(uint32_t fn_id) {
    PushInsn(exec_modes_, OpExecutionMode, {fn_id, 7}); // OriginUpperLeft = 7
}

void SpirvBuilder::SetLocalSize(uint32_t fn_id, uint32_t x, uint32_t y, uint32_t z) {
    PushInsn(exec_modes_, OpExecutionMode, {fn_id, 17, x, y, z}); // LocalSize = 17
}

uint32_t SpirvBuilder::BeginMain(uint32_t void_type, uint32_t fn_type, uint32_t* out_entry_label) {
    const uint32_t fn_id = AllocId();
    const uint32_t label_id = AllocId();
    PushInsn(func_body_, OpFunction, {void_type, fn_id, 0, fn_type});
    PushInsn(func_body_, OpLabel, {label_id});
    if (out_entry_label) *out_entry_label = label_id;
    return fn_id;
}

void SpirvBuilder::EndMain() {
    PushInsn(func_body_, OpReturn, {});
    PushInsn(func_body_, OpFunctionEnd, {});
}

void SpirvBuilder::EmitLabel(uint32_t label_id) {
    PushInsn(func_body_, OpLabel, {label_id});
}

void SpirvBuilder::EmitSelectionMerge(uint32_t merge_label) {
    PushInsn(func_body_, OpSelectionMerge, {merge_label, 0}); // SelectionControl = None
}

void SpirvBuilder::EmitBranch(uint32_t target_label) {
    PushInsn(func_body_, OpBranch, {target_label});
}

void SpirvBuilder::EmitBranchConditional(uint32_t cond, uint32_t true_label, uint32_t false_label) {
    PushInsn(func_body_, OpBranchConditional, {cond, true_label, false_label});
}

uint32_t SpirvBuilder::EmitPhi2(uint32_t res_type, uint32_t val0, uint32_t lbl0,
                                uint32_t val1, uint32_t lbl1) {
    const uint32_t id = AllocId();
    PushInsn(func_body_, OpPhi, {res_type, id, val0, lbl0, val1, lbl1});
    return id;
}

uint32_t SpirvBuilder::EmitLoad(uint32_t res_type, uint32_t ptr) {
    const uint32_t id = AllocId();
    PushInsn(func_body_, OpLoad, {res_type, id, ptr});
    return id;
}

void SpirvBuilder::EmitStore(uint32_t ptr, uint32_t val) {
    PushInsn(func_body_, OpStore, {ptr, val});
}

uint32_t SpirvBuilder::EmitAccessChain(uint32_t ptr_type, uint32_t base,
                                       const std::vector<uint32_t>& indices) {
    const uint32_t id = AllocId();
    std::vector<uint32_t> ops{ptr_type, id, base};
    ops.insert(ops.end(), indices.begin(), indices.end());
    PushInsn(func_body_, OpAccessChain, ops);
    return id;
}

uint32_t SpirvBuilder::EmitCompositeConstruct(uint32_t res_type,
                                              const std::vector<uint32_t>& elems) {
    const uint32_t id = AllocId();
    std::vector<uint32_t> ops{res_type, id};
    ops.insert(ops.end(), elems.begin(), elems.end());
    PushInsn(func_body_, OpCompositeConstruct, ops);
    return id;
}

uint32_t SpirvBuilder::EmitCompositeExtract(uint32_t res_type, uint32_t comp, uint32_t idx) {
    const uint32_t id = AllocId();
    PushInsn(func_body_, OpCompositeExtract, {res_type, id, comp, idx});
    return id;
}

uint32_t SpirvBuilder::EmitImageSampleImplicitLod(uint32_t res_type, uint32_t sampled_img,
                                                  uint32_t coord) {
    const uint32_t id = AllocId();
    PushInsn(func_body_, OpImageSampleImplicitLod, {res_type, id, sampled_img, coord});
    return id;
}

uint32_t SpirvBuilder::EmitUnaryOp(uint16_t opcode, uint32_t res_type, uint32_t a) {
    const uint32_t id = AllocId();
    PushInsn(func_body_, opcode, {res_type, id, a});
    return id;
}

uint32_t SpirvBuilder::EmitBinOp(uint16_t opcode, uint32_t res_type, uint32_t a, uint32_t b) {
    const uint32_t id = AllocId();
    PushInsn(func_body_, opcode, {res_type, id, a, b});
    return id;
}

uint32_t SpirvBuilder::EmitSelect(uint32_t res_type, uint32_t cond,
                                  uint32_t obj_true, uint32_t obj_false) {
    const uint32_t id = AllocId();
    PushInsn(func_body_, OpSelect, {res_type, id, cond, obj_true, obj_false});
    return id;
}

uint32_t SpirvBuilder::EmitExtInst1(uint32_t res_type, uint32_t glsl_id,
                                    uint32_t ext_op, uint32_t a) {
    const uint32_t id = AllocId();
    PushInsn(func_body_, OpExtInst, {res_type, id, glsl_id, ext_op, a});
    return id;
}

uint32_t SpirvBuilder::EmitExtInst2(uint32_t res_type, uint32_t glsl_id,
                                    uint32_t ext_op, uint32_t a, uint32_t b) {
    const uint32_t id = AllocId();
    PushInsn(func_body_, OpExtInst, {res_type, id, glsl_id, ext_op, a, b});
    return id;
}

uint32_t SpirvBuilder::EmitFma(uint32_t res_type, uint32_t glsl_id,
                               uint32_t a, uint32_t b, uint32_t c) {
    const uint32_t id = AllocId();
    PushInsn(func_body_, OpExtInst, {res_type, id, glsl_id, GlslFma, a, b, c});
    return id;
}

std::vector<uint32_t> SpirvBuilder::Finalize() const {
    std::vector<uint32_t> out;
    out.reserve(64 + ext_imports_.size() + entry_points_.size() + exec_modes_.size() +
                decorations_.size() + types_globals_.size() + func_body_.size());

    // SPIR-V 1.5 header
    out.push_back(0x07230203u); // Magic
    out.push_back(0x00010500u); // Version 1.5
    out.push_back(0x00000000u); // Generator
    out.push_back(next_id_);    // Bound
    out.push_back(0x00000000u); // Schema

    PushInsn(out, OpCapability, {1}); // Shader
    out.insert(out.end(), ext_imports_.begin(), ext_imports_.end());
    PushInsn(out, OpMemoryModel, {0, 1}); // Logical, GLSL450
    out.insert(out.end(), entry_points_.begin(), entry_points_.end());
    out.insert(out.end(), exec_modes_.begin(), exec_modes_.end());
    out.insert(out.end(), decorations_.begin(), decorations_.end());
    out.insert(out.end(), types_globals_.begin(), types_globals_.end());
    out.insert(out.end(), func_body_.begin(), func_body_.end());
    return out;
}

// Some predicated moves become thousands of consecutive empty selections.
// Only fold a direct edge and a single empty arm feeding one integer Phi.
// Neither arm evaluates an instruction, so both values already dominate the
// branch. Leave the input (and thus the disk cache and guest keys) intact.
std::vector<uint32_t> FoldEmptySelections(const std::vector<uint32_t>& words) {
    using Op = SpirvBuilder;
    if (words.size() < 5 || words[0] != 0x07230203u || !words[3] || words[3] > (1u << 20))
        return {};
    const uint32_t bound = words[3];
    std::vector<uint32_t> refs(bound);
    uint32_t u32 = 0;
    for (size_t i = 5; i < words.size();) {
        const size_t n = words[i] >> 16;
        const auto op = static_cast<uint16_t>(words[i]);
        if (!n || n > words.size() - i) return {};
        if (op == Op::OpTypeInt && n == 4 && words[i + 2] == 32 && !words[i + 3])
            u32 = words[i + 1];
        // Count references conservatively, including debug names and decorations.
        // Constants often have literal values equal to label IDs. Phi parents
        // are remapped separately once the surviving labels are known.
        if (op != Op::OpLabel && op != Op::OpPhi && op != Op::OpConstant) {
            for (size_t j = i + 1; j < i + n; ++j)
                if (words[j] < bound) ++refs[words[j]];
        }
        i += n;
    }
    if (!u32) return {};

    std::vector<uint32_t> out, parent;
    uint32_t block = 0;
    size_t copy_from = 0;
    constexpr auto inst = [](uint16_t opcode, uint32_t count) { return (count << 16) | opcode; };
    constexpr size_t length = 3 + 4 + 2 + 2 + 2 + 7;
    for (size_t cursor = 5; cursor < words.size();) {
        const size_t start = cursor;
        const auto* selection = words.data() + start;
        cursor += selection[0] >> 16;
        if (selection[0] == inst(Op::OpLabel, 2)) block = selection[1];
        if (selection[0] != inst(Op::OpSelectionMerge, 3) || selection[2] ||
            words.size() - start <= length) continue;

        const auto* branch = selection + 3;
        const auto* arm = branch + 4;
        const auto* merge = arm + 4;
        const auto* phi = merge + 2;
        if (branch[0] != inst(Op::OpBranchConditional, 4) ||
            arm[0] != inst(Op::OpLabel, 2) || arm[2] != inst(Op::OpBranch, 2) ||
            merge[0] != inst(Op::OpLabel, 2) || phi[0] != inst(Op::OpPhi, 7) || phi[1] != u32)
            continue;
        const uint16_t next = static_cast<uint16_t>(selection[length]);
        if (next == Op::OpPhi || next == 8u /* OpLine */ || next == 317u /* OpNoLine */) continue;
        const uint32_t via = arm[1], join = merge[1];
        if (!block || block >= bound || !via || via >= bound || !join || join >= bound ||
            refs[via] != 1 || refs[join] != 3 || selection[1] != join || arm[3] != join) continue;
        if (!((branch[2] == via && branch[3] == join) || (branch[2] == join && branch[3] == via))) continue;
        if (!((phi[4] == block && phi[6] == via) || (phi[4] == via && phi[6] == block))) continue;

        if (out.empty()) {
            out.reserve(words.size());
            parent.resize(bound);
        }
        out.insert(out.end(), words.data() + copy_from, selection);
        const bool first_true = (branch[2] == via) == (phi[4] == via);
        out.insert(out.end(), {inst(Op::OpSelect, 6), u32, phi[2], branch[1],
                               first_true ? phi[3] : phi[5], first_true ? phi[5] : phi[3]});
        parent[join] = parent[block] ? parent[block] : block;
        block = join;
        cursor = copy_from = start + length;
    }
    if (out.empty()) return {};
    out.insert(out.end(), words.data() + copy_from, words.data() + words.size());
    for (size_t i = 5; i < out.size(); i += out[i] >> 16) {
        if (static_cast<uint16_t>(out[i]) != Op::OpPhi) continue;
        for (size_t j = i + 4; j < i + (out[i] >> 16); j += 2) {
            if (out[j] < bound && parent[out[j]]) out[j] = parent[out[j]];
        }
    }
    return out;
}

} // namespace mariachii::shader
