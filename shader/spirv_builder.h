// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

namespace mariachii::shader {

// Minimal, zero-dependency SPIR-V 1.5 binary builder targeting PS5 RADV (ACO).
class SpirvBuilder {
public:
    // SPIR-V opcodes
    static constexpr uint16_t OpNop = 0;
    static constexpr uint16_t OpExtInstImport = 11;
    static constexpr uint16_t OpExtInst = 12;
    static constexpr uint16_t OpMemoryModel = 14;
    static constexpr uint16_t OpEntryPoint = 15;
    static constexpr uint16_t OpExecutionMode = 16;
    static constexpr uint16_t OpCapability = 17;
    static constexpr uint16_t OpTypeVoid = 19;
    static constexpr uint16_t OpTypeBool = 20;
    static constexpr uint16_t OpTypeInt = 21;
    static constexpr uint16_t OpTypeFloat = 22;
    static constexpr uint16_t OpTypeVector = 23;
    static constexpr uint16_t OpTypeImage = 25;
    static constexpr uint16_t OpTypeSampledImage = 27;
    static constexpr uint16_t OpTypeArray = 28;
    static constexpr uint16_t OpTypeRuntimeArray = 29;
    static constexpr uint16_t OpTypeStruct = 30;
    static constexpr uint16_t OpTypePointer = 32;
    static constexpr uint16_t OpTypeFunction = 33;
    static constexpr uint16_t OpConstantTrue = 41;
    static constexpr uint16_t OpConstantFalse = 42;
    static constexpr uint16_t OpConstant = 43;
    static constexpr uint16_t OpFunction = 54;
    static constexpr uint16_t OpFunctionEnd = 56;
    static constexpr uint16_t OpVariable = 59;
    static constexpr uint16_t OpLoad = 61;
    static constexpr uint16_t OpStore = 62;
    static constexpr uint16_t OpAccessChain = 65;
    static constexpr uint16_t OpDecorate = 71;
    static constexpr uint16_t OpMemberDecorate = 72;
    static constexpr uint16_t OpCompositeConstruct = 80;
    static constexpr uint16_t OpCompositeExtract = 81;
    static constexpr uint16_t OpImageSampleImplicitLod = 87;
    static constexpr uint16_t OpConvertFToS = 110;
    static constexpr uint16_t OpConvertSToF = 111;
    static constexpr uint16_t OpConvertUToF = 112;
    static constexpr uint16_t OpBitcast = 124;
    static constexpr uint16_t OpFNegate = 127;
    static constexpr uint16_t OpIAdd = 128;
    static constexpr uint16_t OpFAdd = 129;
    static constexpr uint16_t OpISub = 130;
    static constexpr uint16_t OpFSub = 131;
    static constexpr uint16_t OpIMul = 132;
    static constexpr uint16_t OpFMul = 133;
    static constexpr uint16_t OpFDiv = 136;
    static constexpr uint16_t OpLogicalNot = 168;
    static constexpr uint16_t OpSelect = 169;
    static constexpr uint16_t OpIEqual = 170;
    static constexpr uint16_t OpINotEqual = 171;
    static constexpr uint16_t OpSLessThan = 177;
    static constexpr uint16_t OpSGreaterThan = 179;
    static constexpr uint16_t OpSLessThanEqual = 181;
    static constexpr uint16_t OpSGreaterThanEqual = 183;
    static constexpr uint16_t OpFOrdEqual = 184;
    static constexpr uint16_t OpFOrdNotEqual = 185;
    static constexpr uint16_t OpFOrdLessThan = 186;
    static constexpr uint16_t OpFOrdGreaterThan = 187;
    static constexpr uint16_t OpFOrdLessThanEqual = 188;
    static constexpr uint16_t OpFOrdGreaterThanEqual = 189;
    static constexpr uint16_t OpShiftRightLogical = 194;
    static constexpr uint16_t OpShiftRightArithmetic = 195;
    static constexpr uint16_t OpShiftLeftLogical = 196;
    static constexpr uint16_t OpBitwiseOr = 197;
    static constexpr uint16_t OpBitwiseXor = 198;
    static constexpr uint16_t OpBitwiseAnd = 199;
    static constexpr uint16_t OpNot = 200;
    static constexpr uint16_t OpPhi = 245;
    static constexpr uint16_t OpSelectionMerge = 247;
    static constexpr uint16_t OpLabel = 248;
    static constexpr uint16_t OpBranch = 249;
    static constexpr uint16_t OpBranchConditional = 250;
    static constexpr uint16_t OpReturn = 253;

    // Storage classes
    static constexpr uint32_t StorageUniformConstant = 0;
    static constexpr uint32_t StorageInput = 1;
    static constexpr uint32_t StorageUniform = 2;
    static constexpr uint32_t StorageOutput = 3;
    static constexpr uint32_t StorageFunction = 7;
    static constexpr uint32_t StorageStorageBuffer = 12;

    // Decorations
    static constexpr uint32_t DecBlock = 2;
    static constexpr uint32_t DecArrayStride = 6;
    static constexpr uint32_t DecBuiltIn = 11;
    static constexpr uint32_t DecLocation = 30;
    static constexpr uint32_t DecBinding = 33;
    static constexpr uint32_t DecDescriptorSet = 34;
    static constexpr uint32_t DecOffset = 35;

    // BuiltIns
    static constexpr uint32_t BuiltInPosition = 0;
    static constexpr uint32_t BuiltInGlobalInvocationId = 28;
    static constexpr uint32_t BuiltInVertexIndex = 42;

    // Execution models
    static constexpr uint32_t ExecVertex = 0;
    static constexpr uint32_t ExecFragment = 4;
    static constexpr uint32_t ExecGLCompute = 5;

    // GLSL.std.450 ext ops
    static constexpr uint32_t GlslFAbs = 4;
    static constexpr uint32_t GlslSin = 13;
    static constexpr uint32_t GlslCos = 14;
    static constexpr uint32_t GlslExp2 = 29;
    static constexpr uint32_t GlslLog2 = 30;
    static constexpr uint32_t GlslSqrt = 31;
    static constexpr uint32_t GlslInverseSqrt = 32;
    static constexpr uint32_t GlslFMin = 37;
    static constexpr uint32_t GlslFMax = 40;
    static constexpr uint32_t GlslFma = 50;

    SpirvBuilder() { Reset(); }

    void Reset();
    uint32_t AllocId() { return next_id_++; }

    uint32_t ImportGlsl450();

    // Types & constants
    uint32_t TypeVoid();
    uint32_t TypeBool();
    uint32_t TypeInt(uint32_t width, uint32_t signedness);
    uint32_t TypeFloat(uint32_t width);
    uint32_t TypeVector(uint32_t elem_type, uint32_t count);
    uint32_t TypeImage2D(uint32_t sampled_type);
    uint32_t TypeSampledImage(uint32_t image_type);
    uint32_t TypeArray(uint32_t elem_type, uint32_t len_const_id);
    uint32_t TypeRuntimeArray(uint32_t elem_type);
    uint32_t TypeStruct(const std::vector<uint32_t>& members);
    uint32_t TypePointer(uint32_t storage_class, uint32_t base_type);
    uint32_t TypeFunction(uint32_t ret_type);

    uint32_t ConstTrue(uint32_t bool_type);
    uint32_t ConstFalse(uint32_t bool_type);
    uint32_t ConstU32(uint32_t u32_type, uint32_t val);
    uint32_t ConstS32(uint32_t s32_type, int32_t val);
    uint32_t ConstF32(uint32_t f32_type, float val);

    // Globals & decorations
    uint32_t GlobalVar(uint32_t ptr_type, uint32_t storage_class);
    void Decorate(uint32_t target, uint32_t dec);
    void DecorateU32(uint32_t target, uint32_t dec, uint32_t arg);
    void MemberDecorateU32(uint32_t struct_type, uint32_t member, uint32_t dec, uint32_t arg);

    void SetEntryPoint(uint32_t exec_model, uint32_t fn_id, std::string_view name,
                       const std::vector<uint32_t>& interface_ids);
    void SetOriginUpperLeft(uint32_t fn_id);
    void SetLocalSize(uint32_t fn_id, uint32_t x, uint32_t y, uint32_t z);

    // Function body instructions
    uint32_t BeginMain(uint32_t void_type, uint32_t fn_type, uint32_t* out_entry_label = nullptr);
    void EndMain();

    void EmitLabel(uint32_t label_id);
    void EmitSelectionMerge(uint32_t merge_label);
    void EmitBranch(uint32_t target_label);
    void EmitBranchConditional(uint32_t cond, uint32_t true_label, uint32_t false_label);
    uint32_t EmitPhi2(uint32_t res_type, uint32_t val0, uint32_t lbl0, uint32_t val1, uint32_t lbl1);

    uint32_t EmitLoad(uint32_t res_type, uint32_t ptr);
    void EmitStore(uint32_t ptr, uint32_t val);
    uint32_t EmitAccessChain(uint32_t ptr_type, uint32_t base, const std::vector<uint32_t>& indices);
    uint32_t EmitCompositeConstruct(uint32_t res_type, const std::vector<uint32_t>& elems);
    uint32_t EmitCompositeExtract(uint32_t res_type, uint32_t comp, uint32_t idx);
    uint32_t EmitImageSampleImplicitLod(uint32_t res_type, uint32_t sampled_img, uint32_t coord);
    uint32_t EmitUnaryOp(uint16_t opcode, uint32_t res_type, uint32_t a);
    uint32_t EmitBinOp(uint16_t opcode, uint32_t res_type, uint32_t a, uint32_t b);
    uint32_t EmitSelect(uint32_t res_type, uint32_t cond, uint32_t obj_true, uint32_t obj_false);
    uint32_t EmitExtInst1(uint32_t res_type, uint32_t glsl_id, uint32_t ext_op, uint32_t a);
    uint32_t EmitExtInst2(uint32_t res_type, uint32_t glsl_id, uint32_t ext_op, uint32_t a, uint32_t b);
    uint32_t EmitFma(uint32_t res_type, uint32_t glsl_id, uint32_t a, uint32_t b, uint32_t c);

    // Finalizes and returns the complete SPIR-V 1.5 binary word stream.
    std::vector<uint32_t> Finalize() const;

private:
    static void PushInsn(std::vector<uint32_t>& buf, uint16_t opcode,
                         const std::vector<uint32_t>& operands);

    uint32_t next_id_ = 1;
    std::vector<uint32_t> ext_imports_;
    std::vector<uint32_t> entry_points_;
    std::vector<uint32_t> exec_modes_;
    std::vector<uint32_t> decorations_;
    std::vector<uint32_t> types_globals_;
    std::vector<uint32_t> func_body_;
};

// Returns an empty vector when no safe rewrite applies.
std::vector<uint32_t> FoldEmptySelections(const std::vector<uint32_t>& words);

} // namespace mariachii::shader
