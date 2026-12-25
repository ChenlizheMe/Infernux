#include <function/renderer/shader/ShaderTargetArchive.h>
#include <function/renderer/shader/ShaderValueCopy.h>
#include <function/resources/AssetFormatRegistry.h>
#include <function/resources/ShaderAsset/SlangCompiler.h>
#include <function/resources/ShaderAsset/SlangNativeModule.h>
#include <function/resources/ShaderAsset/SlangParticleModule.h>
#include <function/resources/ShaderAsset/SlangUIModule.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <tuple>

using namespace infernux;

namespace
{
void Require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

bool HasSpirvEntry(const std::vector<char> &code, const std::string &name)
{
    std::vector<uint32_t> words(code.size() / sizeof(uint32_t));
    std::memcpy(words.data(), code.data(), code.size());
    Require(words.at(0) == 0x07230203u, "Slang did not produce SPIR-V");
    for (size_t cursor = 5; cursor < words.size(); cursor += words[cursor] >> 16) {
        if ((words[cursor] & 0xffffu) == 15u &&
            std::string(reinterpret_cast<const char *>(words.data() + cursor + 3)) == name)
            return true;
    }
    return false;
}

bool SameStageVariables(const std::vector<ShaderStageVariable> &a, const std::vector<ShaderStageVariable> &b)
{
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const auto &left, const auto &right) {
        return std::tie(left.name, left.location, left.scalar, left.components) ==
               std::tie(right.name, right.location, right.scalar, right.components);
    });
}

auto BindingFields(const rhi::BindingLayoutEntry &binding)
{
    return std::tie(binding.binding, binding.type, binding.visibility, binding.count, binding.depthRead,
                    binding.readOnlyStorage, binding.viewDimension, binding.sampleType, binding.multisampled,
                    binding.storageFormat, binding.storageAccess, binding.samplerType, binding.minBufferBindingSize);
}

void CheckTargetArchive(const ShaderTargetCode &expected)
{
    const auto bytes = EncodeShaderTarget(expected);
    // The physics and author caches embed length-prefixed target archives.
    // Decoding must not keep any borrowed data after the package is released.
    const auto decoded = [&] {
        std::string payload;
        shader_target_archive::AppendString(payload, bytes);
        shader_target_archive::Reader reader(payload);
        const auto view = reader.ReadStringView(false);
        Require(reader.AtEnd() && view.data() == payload.data() + sizeof(uint32_t) && view == bytes,
                "Shader target did not borrow the complete archive payload");
        return DecodeShaderTarget(view);
    }();
    Require(decoded.target == expected.target && decoded.reflection == expected.reflection &&
                decoded.entries.size() == expected.entries.size() &&
                decoded.resources.size() == expected.resources.size(),
            "Shader archive changed target reflection or layout counts");
    for (size_t i = 0; i < expected.entries.size(); ++i) {
        const auto &entry = expected.entries[i];
        const auto &current = decoded.entries[i];
        Require(current.name == entry.name && current.stage == entry.stage &&
                    current.workgroupSize == entry.workgroupSize && current.bindings == entry.bindings &&
                    current.code == entry.code && current.sampleRateShading == entry.sampleRateShading &&
                    current.rootConstants == entry.rootConstants,
                "Shader archive changed entry code, bindings, or execution layouts");
        Require(SameStageVariables(current.inputs, entry.inputs) && SameStageVariables(current.outputs, entry.outputs),
                "Shader archive changed stage input or output locations");
    }
    for (size_t i = 0; i < expected.resources.size(); ++i) {
        const auto &resource = expected.resources[i];
        const auto &current = decoded.resources[i];
        Require(current.name == resource.name && current.set == resource.set &&
                    BindingFields(current.binding) == BindingFields(resource.binding) &&
                    current.elementStride == resource.elementStride && current.value == resource.value,
                "Shader archive changed resource bindings or value layout");
    }
    Require(EncodeShaderTarget(decoded) == bytes, "Shader archive round-trip changed the encoded bytes");
}

void RequireInvalidTargetArchive(std::string_view bytes)
{
    try {
        (void)DecodeShaderTarget(bytes);
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("Invalid shader archive was accepted");
}
} // namespace

int main()
{
    try {
        for (const auto &kind : asset_formats::kShaderSourceKinds) {
            const auto path = "Assets/nested/program" + std::string(kind.suffix);
            Require(asset_formats::SourceExtension(path) == kind.suffix, "Compound shader suffix lost");
        }
        Require(asset_formats::SourceExtension("Assets/nested/program.FRaG.PY") == ".frag.py",
                "Shader suffix classification must be case insensitive");
        Require(asset_formats::SourceExtension("Assets/program.frag.py.txt") == ".txt",
                "Only the final complete shader suffix classifies a source");
        auto &compiler = SlangCompiler::Get();
        const ShaderSourceModule library{"palette", "palette.shaderlib.py", R"(
public float3 tint(float3 color) { return color * float3(1.0, 0.5, 0.25); }
)"};
        ShaderSourceModule source{"fixture", "fixture.compute.py", R"(
import palette;
struct Parameters { float scale; uint count; float2 bias; };
ConstantBuffer<Parameters> params;
StructuredBuffer<float> inputValues;
RWStructuredBuffer<float> outputValues;
[Differentiable]
float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
[shader("vertex")]
float4 triangle(uint id : SV_VulkanVertexID) : SV_Position
{
    return float4(float(id & 1) * 2.0 - 1.0, float(id >> 1) * 2.0 - 1.0, 0.0, 1.0);
}
[shader("fragment")]
float4 color() : SV_Target3 { return float4(tint(float3(1.0)), 1.0); }
[shader("compute")]
[numthreads(32, 1, 1)]
void affine(uint3 id : SV_DispatchThreadID)
{
    if (id.x < params.count)
        outputValues[id.x] = inputValues[id.x] * params.scale + params.bias.x;
}
[shader("compute")]
[numthreads(32, 1, 1)]
void derivative(uint3 id : SV_DispatchThreadID)
{
    if (id.x < params.count) {
        DifferentialPair<float> x = diffPair(inputValues[id.x], 0.0);
        bwd_diff(sigmoid)(x, 1.0);
        outputValues[id.x] = x.d;
    }
}
)"};
        const auto start = std::chrono::steady_clock::now();
        const auto result = compiler.Compile(source, {library}, {ShaderCodeTarget::SpirV, ShaderCodeTarget::Wgsl});
        Require(result.targets.size() == 2, "Both targets must be generated");
        for (const auto &target : result.targets) {
            Require(target.entries.size() == 4, "The module's four entries must be retained");
            Require(target.resources.size() == 3, "Typed resource reflection is missing");
            const auto &parameters = target.resources[0];
            Require(parameters.name == "params" && parameters.binding.type == rhi::BindingType::UniformBuffer &&
                        parameters.value.byteSize == 16 && parameters.value.fields.size() == 3 &&
                        parameters.value.fields[2].name == "bias" && parameters.value.fields[2].offset == 8,
                    "Target parameter block layout changed");
            const auto affineEntry = std::find_if(target.entries.begin(), target.entries.end(),
                                                  [](const auto &entry) { return entry.name == "affine"; });
            Require(affineEntry != target.entries.end() && affineEntry->stage == rhi::ShaderStage::Compute &&
                        target.resources[1].binding.type == rhi::BindingType::StorageBuffer &&
                        target.resources[2].binding.type == rhi::BindingType::StorageBuffer &&
                        rhi::HasShaderStage(target.resources[1].binding.visibility, rhi::ShaderStage::Compute) &&
                        rhi::HasShaderStage(target.resources[2].binding.visibility, rhi::ShaderStage::Compute),
                    "Compiler target layout lost the Compute stage");
            Require(target.resources[1].binding.readOnlyStorage && !target.resources[2].binding.readOnlyStorage,
                    "Storage access qualifiers changed");
            Require(target.reflection.find("params") != std::string::npos, "Constant-buffer reflection is missing");
            Require(target.reflection.find("outputValues") != std::string::npos, "Storage reflection is missing");
            for (const auto &entry : target.entries) {
                Require(!entry.code.empty(), "Shader code is empty");
                if (entry.stage == rhi::ShaderStage::Compute)
                    Require(entry.workgroupSize == std::array<uint32_t, 3>{32, 1, 1}, "Workgroup size changed");
                if (entry.stage == rhi::ShaderStage::Fragment)
                    Require(entry.outputs.size() == 1 && entry.outputs[0].location == 3,
                            "Direct return target location was overwritten during allocation");
                Require(entry.bindings.size() == (entry.stage == rhi::ShaderStage::Compute ? 3 : 0),
                        "Entry resource use must come from the compiled target metadata");
                if (target.target == ShaderCodeTarget::SpirV)
                    Require(HasSpirvEntry(entry.code, entry.name), "Reflection and SPIR-V entry names differ");
                else {
                    const std::string text(entry.code.begin(), entry.code.end());
                    Require(text.find("fn " + entry.name + "(") != std::string::npos,
                            "Reflection and WGSL entry names differ");
                }
            }
        }

        // Import resolution follows the frozen source snapshot, independently
        // of vector order. An unused library is not parsed or diagnosed.
        const ShaderSourceModule top{"top", "Assets/top.shaderlib.py",
                                     "import leaf; public float apply(float x) { return twice(x) + 3.0; }"};
        ShaderSourceModule leaf{"leaf", "Assets/数学库🌱.shaderlib.py",
                                "public float twice(float x) { return x * 2.0; }"};
        const ShaderSourceModule unused{"unused", "Assets/unused.shaderlib.py", "this is not valid Slang"};
        const ShaderSourceModule imported{"imports", "Assets/imports.compute.py", R"(
import top;
import inx_camera;
RWStructuredBuffer<float> values;
[shader("compute")][numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { values[id.x] = apply(float(id.x) + inx_view.depth_params.x); }
)"};
        const std::vector importTargets{ShaderCodeTarget::SpirV, ShaderCodeTarget::Wgsl};
        const auto transitive = compiler.Compile(imported, {top, unused, leaf}, importTargets);
        Require(transitive.targets.size() == 2 && transitive.targets[0].entries.size() == 1,
                "Unordered transitive imports did not compile to both targets");
        const auto warmImports = compiler.Compile(imported, {top, unused, leaf}, importTargets);
        for (size_t i = 0; i < importTargets.size(); ++i) {
            Require(warmImports.targets[i].entries[0].code == transitive.targets[i].entries[0].code &&
                        warmImports.targets[i].reflection == transitive.targets[i].reflection,
                    "Reusing a built-in module changed code or reflection");
        }
        leaf.source = "public float twice(float x) { return x * 5.0; }";
        const auto changedImport = compiler.Compile(imported, {top, unused, leaf}, importTargets);
        for (size_t i = 0; i < importTargets.size(); ++i)
            Require(changedImport.targets[i].entries[0].code != transitive.targets[i].entries[0].code,
                    "A dependency edit reused a module from another source snapshot");
        leaf.source = "public float twice(float x) {\n    return missing_value;\n}";
        bool libraryLocated = false;
        try {
            compiler.Compile(imported, {top, unused, leaf}, importTargets);
        } catch (const ShaderCompilationError &error) {
            libraryLocated = std::any_of(error.diagnostics.begin(), error.diagnostics.end(),
                                         [&](const auto &item) { return item.path == leaf.path && item.line == 2; });
        }
        Require(libraryLocated, "Lazy import diagnostics lost the original dependency path or line");

        const ShaderSourceModule definitions{"definitions", "Assets/native/types/values.h",
                                             "static const float multiplier = 7.0;"};
        const ShaderSourceModule included{"included", "Assets/native/kernels/included.slang", R"(
#include "../types/values.h"
public float apply_value(float x) { return x * multiplier; }
)"};
        const ShaderSourceModule nativeInclude{"native_include", "Assets/native/main.slang", R"(
#include "kernels/included.slang"
RWStructuredBuffer<float> values;
[shader("compute")][numthreads(1,1,1)] void main() { values[0] = apply_value(3.0); }
)"};
        const auto includeProgram =
            compiler.Compile(nativeInclude, {definitions, included}, {ShaderCodeTarget::SpirV, ShaderCodeTarget::Wgsl});
        Require(includeProgram.targets[0].entries.size() == 1, "Frozen nested includes did not compile");
        auto importedInclude = nativeInclude;
        importedInclude.source.replace(importedInclude.source.find("#include \"kernels/included.slang\""),
                                       std::strlen("#include \"kernels/included.slang\""), "import included;");
        const auto includeModule = compiler.Compile(importedInclude, {definitions, included},
                                                    {ShaderCodeTarget::SpirV, ShaderCodeTarget::Wgsl});
        Require(includeModule.targets[0].entries.size() == 1, "Imported module lost its original include directory");

        const auto stageProgram = compiler.Compile({"stage_io", "stage_io.frag.py", R"(
struct VertexInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(4)]] float2 uv : TEXCOORD0;
};
struct Varying {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint instance : TEXCOORD1;
    float2x3 axes : TEXCOORD2;
    float2 samples[2] : TEXCOORD4;
};
Texture2D<float4> image;
SamplerState image_sampler;
RWStructuredBuffer<uint> unrelated_output;
[shader("vertex")]
Varying vertex_main(VertexInput input, uint instance : SV_VulkanInstanceID) {
    Varying output;
    output.position = float4(input.position, 1.0);
    output.uv = input.uv;
    output.instance = instance;
    output.axes = float2x3(1, 2, 3, 4, 5, 6);
    output.samples[0] = input.uv;
    output.samples[1] = input.uv * 2.0;
    return output;
}
[shader("fragment")]
float4 fragment_main(Varying input) : SV_Target0 {
    return image.Sample(image_sampler, input.uv) + float(input.instance) +
           float4(input.axes[0] + input.axes[1], input.samples[0].x + input.samples[1].y);
}
[shader("compute")]
[numthreads(1, 1, 1)]
void fill(uint id : SV_DispatchThreadID) { unrelated_output[id] = id; }
)"},
                                                   {}, {ShaderCodeTarget::SpirV, ShaderCodeTarget::Wgsl});
        for (const auto &target : stageProgram.targets) {
            CheckTargetArchive(target);
            for (const auto &entry : target.entries) {
                if (entry.stage == rhi::ShaderStage::Vertex) {
                    Require(entry.inputs.size() == 2 && entry.inputs[0].location == 0 &&
                                entry.inputs[0].components == 3 && entry.inputs[1].location == 4,
                            "Compiler stage inputs must retain explicit locations and exclude system values");
                    Require(entry.outputs.size() == 6 && entry.outputs[1].scalar == ShaderScalarKind::UInt32,
                            "Compiler varyings must retain integer shape and exclude raster position");
                    Require(entry.outputs[2].components == 3 && entry.outputs[3].location == 3 &&
                                entry.outputs[4].components == 2 && entry.outputs[5].location == 5,
                            "Matrix and array stage IO must expand using target locations and strides");
                } else if (entry.stage == rhi::ShaderStage::Fragment) {
                    Require(entry.inputs.size() == 6 && entry.outputs.size() == 1 &&
                                entry.inputs[1].scalar == ShaderScalarKind::UInt32 && entry.inputs[1].components == 1,
                            "Graphics consumer must use the compiler's stage IO");
                    Require(entry.bindings.size() == 2 && target.resources.size() == 3 &&
                                target.resources[0].binding.type == rhi::BindingType::SampledTexture &&
                                target.resources[1].binding.type == rhi::BindingType::Sampler &&
                                target.resources[2].binding.type == rhi::BindingType::StorageBuffer &&
                                std::find(entry.bindings.begin(), entry.bindings.end(),
                                          std::array<uint32_t, 2>{target.resources[2].set,
                                                                  target.resources[2].binding.binding}) ==
                                    entry.bindings.end(),
                            "Selected entry must retain separate image/sampler types and exclude unrelated storage");
                }
            }
        }

        const auto depthProgram = compiler.Compile({"depth", "depth.frag.py", R"(
DepthTexture2D sceneDepth;
SamplerComparisonState depthSampler;
[shader("fragment")]
float4 shadow(float2 uv : TEXCOORD0) : SV_Target0
{
    return sceneDepth.SampleCmpLevelZero(depthSampler, uv, 0.5).xxxx;
}
)"},
                                                   {}, {ShaderCodeTarget::SpirV, ShaderCodeTarget::Wgsl});
        for (const auto &target : depthProgram.targets) {
            CheckTargetArchive(target);
            Require(target.resources.size() == 2 && target.resources[0].binding.depthRead &&
                        target.resources[1].binding.samplerType == rhi::SamplerBindingType::Comparison,
                    "Depth texture and comparison sampler lost their target binding types");
        }

        const auto gatheredDepth = compiler.Compile({"depth_gather", "depth_gather.frag.py", R"(
[__AttributeUsage(_AttributeTargets.Var)]
struct InxNonFilteringSamplerAttribute {};
DepthTexture2D sceneDepth;
[InxNonFilteringSampler] SamplerState rawDepth;
[shader("fragment")]
float4 shadow(float2 uv : TEXCOORD0) : SV_Target0 { return sceneDepth.Gather(rawDepth, uv); }
)"},
                                                    {}, {ShaderCodeTarget::SpirV, ShaderCodeTarget::Wgsl});
        for (const auto &target : gatheredDepth.targets)
            Require(target.resources.size() == 2 && target.resources[0].binding.depthRead &&
                        target.resources[1].binding.samplerType == rhi::SamplerBindingType::NonFiltering,
                    "Raw depth gather lost its non-filtering sampler contract");

        const auto blocks = compiler.Compile({"blocks", "blocks.compute.py", R"(
struct Material { float3 tint; float weight; Texture2D<float4> image; SamplerState sampler; };
struct Scene { float4x4 world; float2 offsets[3]; ParameterBlock<Material> material; };
ParameterBlock<Scene> scene;
float gain;
RWStructuredBuffer<float4> output;
[shader("compute")][numthreads(1,1,1)]
void main()
{
    output[0] = mul(scene.world, float4(scene.material.tint, gain)) * scene.material.weight
        + scene.material.image.SampleLevel(scene.material.sampler, scene.offsets[1], 0);
}
)"},
                                             {}, {ShaderCodeTarget::SpirV, ShaderCodeTarget::Wgsl});
        for (const auto &target : blocks.targets) {
            Require(target.resources.size() == 6 && target.entries[0].bindings.size() == 6,
                    "Nested blocks or implicit globals lost a descriptor or entry use");
            const auto find = [&](const std::string &name) -> const ShaderResourceLayout & {
                for (const auto &resource : target.resources)
                    if (resource.name == name)
                        return resource;
                throw std::runtime_error("Missing logical resource: " + name);
            };
            const auto &scene = find("scene");
            const auto &material = find("scene.material");
            Require(find("$global").set == 0 && find("output").binding.binding == 1 && scene.set == 1 &&
                        scene.binding.binding == 0 && material.set == 2 && material.binding.binding == 0 &&
                        find("scene.material.image").binding.binding == 1 &&
                        find("scene.material.sampler").binding.binding == 2,
                    "Container offsets were applied twice or nested spaces were flattened");
            Require(scene.value.byteSize == 112 && scene.value.fields.size() == 2 &&
                        scene.value.fields[0].kind == ShaderValueKind::Matrix && scene.value.fields[0].stride == 16 &&
                        scene.value.fields[1].kind == ShaderValueKind::Array && scene.value.fields[1].offset == 64 &&
                        scene.value.fields[1].stride == 16 && material.value.fields[1].offset == 12,
                    "Matrix, array or nested uniform contents lost the target's physical layout");
        }

        const auto matrices = compiler.Compile({"matrices", "matrices.compute.py", R"(
struct Values { float3x3 rotation; column_major float2x3 rectangular; };
ConstantBuffer<Values> uniforms;
StructuredBuffer<Values> records;
StructuredBuffer<float3> directions;
RWStructuredBuffer<float> output;
[shader("compute")][numthreads(1,1,1)]
void main() { output[0] = uniforms.rotation[1][2] + uniforms.rectangular[1][2] + records[1].rectangular[1][2] + directions[1].x; }
)"},
                                               {}, {ShaderCodeTarget::SpirV, ShaderCodeTarget::Wgsl});
        for (const auto &target : matrices.targets) {
            const auto &uniforms = target.resources[0].value.fields;
            const auto &records = target.resources[1];
            Require(uniforms[0].stride == 16 && uniforms[0].rowMajor && uniforms[1].stride == 16 &&
                        !uniforms[1].rowMajor && records.value.fields[1].stride == 8 &&
                        !records.value.fields[1].rowMajor && records.elementStride == 80 &&
                        records.value.byteSize == 80 && target.resources[2].value.byteSize == 12 &&
                        target.resources[2].elementStride == 16,
                    "Rectangular matrices or structured-buffer tail padding lost their target layout");
        }

        // A changed revision with the same virtual module name must not reuse
        // the module cached inside an earlier Slang session.
        const auto previous = result.targets[0].entries[1].code;
        const std::string oldColor = "float3(1.0)), 1.0";
        source.source.replace(source.source.find(oldColor), oldColor.size(), "float3(0.5)), 1.0");
        const auto edited = compiler.Compile(source, {library}, {ShaderCodeTarget::SpirV});
        Require(edited.targets[0].entries[1].code != previous, "Shader edit reused the previous module");

        const auto precise = compiler.Compile(source, {library}, {ShaderCodeTarget::SpirV}, true);
        const auto &numericalCode = precise.targets[0].entries.back().code;
        std::vector<uint32_t> words(numericalCode.size() / sizeof(uint32_t));
        std::memcpy(words.data(), numericalCode.data(), numericalCode.size());
        bool preserve = false;
        bool separate = false;
        for (size_t cursor = 5; cursor < words.size(); cursor += words[cursor] >> 16) {
            const auto opcode = words[cursor] & 0xffffu;
            preserve |= opcode == 16 && words[cursor + 2] == 4461 && words[cursor + 3] == 32;
            separate |= opcode == 71 && words[cursor + 2] == 42;
        }
        Require(preserve && separate, "Numerical programs lost float32 preservation or NoContraction");

        // Every packaged standard-library family must deserialize from the
        // compiler itself while preserving Slang's experimental-module rules.
        for (const auto *module :
             {"slang.numerics", "slang.neural", "slang.functional", "slang.numerics.differentiable"}) {
            bool standardModuleFound = false;
            try {
                compiler.Compile(
                    {"standard_module", "standard_module.compute.py",
                     std::string("import ") + module + "; [shader(\"compute\")] [numthreads(1,1,1)] void main() {}"},
                    {}, {ShaderCodeTarget::SpirV});
            } catch (const std::runtime_error &error) {
                standardModuleFound = std::string(error.what()).find("experimental module") != std::string::npos;
            }
            Require(standardModuleFound, "Embedded Slang standard module was not found");
        }

        // A shared module can select its native root representation per target.
        // Its unused alternative and an unrelated entry must not overwrite layout.
        const ShaderSourceModule executionLibrary{"execution_values", "<infernux/shader/execution_values>", R"(
[ForceInline]
public T read_execution_values<T>(T native, T emulated)
{
    __target_switch {
    case spirv: return native;
    case wgsl: return emulated;
    }
}
)"};
        const ShaderSourceModule rootLibrary{"shared_roots", "Assets/shared_roots.shaderlib.py", R"(
import execution_values;
public struct Values { public float prefix; public float weights[3]; public float3x3 basis; };
[[vk::push_constant]] ConstantBuffer<Values> native_values;
[[vk::binding(999, 0)]] ConstantBuffer<Values> emulated_values;
public Values read_values()
{
    return read_execution_values<Values>(native_values, emulated_values);
}
)"};
        const auto roots =
            compiler.Compile({"entry_roots", "Assets/entry_roots.compute.py", R"(
import shared_roots;
[[vk::binding(0, 1)]] RWStructuredBuffer<float4> output;
[shader("compute")][numthreads(1, 1, 1)]
void root_main()
{
    Values value = read_values();
    output[0] = float4(value.prefix, value.weights[1], value.basis[0][1], value.basis[2][2]);
}
[shader("compute")][numthreads(1, 1, 1)]
void independent_main() { output[1] = float4(11.0); }
)"},
                             {executionLibrary, rootLibrary}, {ShaderCodeTarget::SpirV, ShaderCodeTarget::Wgsl});
        for (const auto &target : roots.targets) {
            const auto used = std::find_if(target.entries.begin(), target.entries.end(),
                                           [](const auto &entry) { return entry.name == "root_main"; });
            const auto independent = std::find_if(target.entries.begin(), target.entries.end(),
                                                  [](const auto &entry) { return entry.name == "independent_main"; });
            Require(used != target.entries.end() && independent != target.entries.end(),
                    "Root specialization lost a module entry");
            Require(used->rootConstants && !independent->rootConstants,
                    "Per-execution layout must follow final entry usage");
            const bool native = target.target == ShaderCodeTarget::SpirV;
            const auto &value = *used->rootConstants;
            Require(value.byteSize == (native ? 64u : 112u) && value.fields[1].offset == (native ? 4u : 16u) &&
                        value.fields[1].stride == (native ? 4u : 16u) && value.fields[2].offset == (native ? 16u : 64u),
                    "An unused root alternative overwrote the selected array/matrix layout");
            if (!native) {
                const std::string text(used->code.begin(), used->code.end());
                Require(text.find("var<immediate>") == std::string::npos &&
                            text.find("@binding(999)") != std::string::npos,
                        "Portable root values must use the existing uniform ABI");
            }
            Require(target.resources.size() == 1 && target.resources[0].name == "output",
                    "Root representations leaked into ordinary author resources");
        }

        bool ambiguousRootRejected = false;
        try {
            compiler.Compile({"ambiguous_roots", "Assets/ambiguous_roots.compute.py", R"(
struct Values { float value; };
[[vk::push_constant]] ConstantBuffer<Values> native_values;
[[vk::binding(999, 0)]] ConstantBuffer<Values> emulated_values;
[[vk::binding(0, 1)]] RWStructuredBuffer<float> output;
[shader("compute")][numthreads(1, 1, 1)]
void main() { output[0] = native_values.value + emulated_values.value; }
)"},
                             {}, {ShaderCodeTarget::SpirV});
        } catch (const ShaderCompilationError &error) {
            ambiguousRootRejected = error.diagnostics.size() == 1 &&
                                    error.diagnostics[0].code == "author.root_parameters" &&
                                    error.diagnostics[0].path == "Assets/ambiguous_roots.compute.py";
        }
        Require(ambiguousRootRejected, "Conflicting execution blocks must fail before device preparation");

        for (auto target : {ShaderCodeTarget::SpirV, ShaderCodeTarget::Wgsl}) {
            const auto native = CompileSlangNativeModule({"native_root", "native_root.slang", R"slang(
struct Arguments { float weights[2]; };
INX_ROOT_CONSTANTS ConstantBuffer<Arguments> pc;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> output;
[shader("compute")] [numthreads(1, 1, 1)]
void main(uint id : SV_DispatchThreadID) { output[id] = pc.weights[0] + pc.weights[1]; }
)slang"},
                                                         target);
            CheckTargetArchive(native);
            auto archive = EncodeShaderTarget(native);
            RequireInvalidTargetArchive(std::string_view(archive).substr(0, archive.size() - 1));
            RequireInvalidTargetArchive(archive + 'x');
            archive[0] = 'x';
            RequireInvalidTargetArchive(archive);
            Require(native.entries.front().rootConstants.has_value(), "Native root values lost their target layout");
            Require(native.resources.size() == 1 && native.resources[0].binding.binding == 3,
                    "Native root values must not enter user descriptor groups");
            const auto &root = *native.entries.front().rootConstants;
            const auto &array = root.fields.at(0);
            const auto expectedStride = target == ShaderCodeTarget::SpirV ? 4u : 16u;
            Require(array.stride == expectedStride, "Root array packing must follow the concrete target");
            ShaderValueCopy copy(root);
            const float weights[2] = {2.0f, 7.0f};
            std::vector<char> values(root.byteSize);
            copy.Write(values.data(), weights);
            float second = 0;
            std::memcpy(&second, values.data() + array.offset + array.stride, sizeof(second));
            Require(copy.GetSourceBytes() == sizeof(weights) && second == 7.0f,
                    "Root values must copy logical data into reflected storage");
        }

        for (const auto *source : {&GetSlangScreenUIModule(), &GetSlangWorldUIModule(), &GetSlangEditorUIModule()}) {
            for (const auto target : {ShaderCodeTarget::SpirV, ShaderCodeTarget::Wgsl}) {
                const auto ui = CompileSlangNativeModule(*source, target);
                const auto world = source == &GetSlangWorldUIModule();
                const auto editor = source == &GetSlangEditorUIModule();
                const auto split = target == ShaderCodeTarget::Wgsl;
                Require(ui.entries.size() == 2 && ui.entries[0].name == "vertex_main" &&
                            ui.entries[1].name == "fragment_main",
                        "Native UI entries must share the compiled module");
                const auto rootBytes = editor ? (split ? 32u : 24u) : (world ? 128u : 64u);
                Require(ui.entries.front().rootConstants && ui.entries.front().rootConstants->byteSize == rootBytes,
                        "Native UI root values must match the host's target layout");
                if (editor)
                    Require(ui.entries.front().rootConstants->fields[0].offset == 0 &&
                                ui.entries.front().rootConstants->fields[1].offset == 8 &&
                                ui.entries.front().rootConstants->fields[2].offset == 16,
                            "Editor UI must retain the backend's shared root block offsets");
                else
                    Require(ui.entries.front().rootConstants->fields[world ? 1 : 6].offset == (world ? 64u : 32u),
                            "UI material color offset differs between targets");
                Require(ui.resources.size() == (split ? 2u : 1u) && ui.resources[0].binding.binding == 0 &&
                            ui.resources[0].binding.type ==
                                (split ? rhi::BindingType::SampledTexture : rhi::BindingType::CombinedTextureSampler),
                        "UI combined sampling must reflect the target's actual descriptors");
                if (split)
                    Require(ui.resources[1].binding.binding == 1 &&
                                ui.resources[1].binding.type == rhi::BindingType::Sampler,
                            "Portable UI sampling needs a separate reflected sampler");
                Require(ui.entries[0].bindings.empty() && ui.entries[1].bindings.size() == ui.resources.size(),
                        "UI sampling belongs to the fragment entry");
            }
        }

        for (const auto &source : GetSlangParticleGraphicsModules()) {
            for (const auto target : {ShaderCodeTarget::SpirV, ShaderCodeTarget::Wgsl}) {
                const auto particle = CompileSlangNativeModule(source.module, target);
                Require(particle.entries.size() == 3, "Particle geometry lost a material pass entry");
                for (const auto &entry : particle.entries) {
                    Require(entry.stage == rhi::ShaderStage::Vertex &&
                                (entry.name == "vertex_main" || entry.name == "vertex_motion" ||
                                 entry.name == "vertex_shadow"),
                            "Particle geometry owns a fragment surface");
                    Require(entry.rootConstants && entry.rootConstants->byteSize == 112,
                            "Particle draw constants differ from the shared host layout");
                    const bool shadow = entry.name == "vertex_shadow";
                    Require((std::find(entry.bindings.begin(), entry.bindings.end(), std::array<uint32_t, 2>{1, 7}) !=
                             entry.bindings.end()) == shadow,
                            "Particle light-view parameters leaked into ordinary geometry");
                    const auto alpha = std::find_if(entry.outputs.begin(), entry.outputs.end(),
                                                    [](const auto &value) { return value.location == 14; });
                    Require(alpha != entry.outputs.end() && alpha->scalar == ShaderScalarKind::Float32 &&
                                alpha->components == 1,
                            "Particle geometry lost interpolated coverage");
                    const auto identity = std::find_if(entry.outputs.begin(), entry.outputs.end(),
                                                       [](const auto &value) { return value.location == 13; });
                    Require(identity != entry.outputs.end() && identity->scalar == ShaderScalarKind::UInt32 &&
                                identity->components == 1,
                            "Particle geometry lost integer identity");
                }
                for (const auto &resource : particle.resources) {
                    if (resource.binding.type != rhi::BindingType::StorageBuffer)
                        continue;
                    Require(resource.binding.readOnlyStorage, "Particle geometry cannot write simulation data");
                    if (resource.name == "instances")
                        Require(resource.elementStride == 128, "Particle instance packing differs between targets");
                    if (resource.name == "mesh_vertices")
                        Require(resource.elementStride == 80, "Particle mesh packing differs between targets");
                }
            }
        }

        const auto samplers = compiler.Compile({"samplers", "samplers.slang", R"(
[[vk::binding(2, 3)]] Sampler2D<float4> single;
[[vk::binding(8, 3)]] Sampler2D<float4> pair[2];
[shader("fragment")]
float4 main(float2 uv : TEXCOORD0) : SV_Target0 { return single.Sample(uv) + pair[1].Sample(uv); }
)"},
                                               {}, {ShaderCodeTarget::SpirV, ShaderCodeTarget::Wgsl});
        for (const auto &target : samplers.targets) {
            const auto split = target.target == ShaderCodeTarget::Wgsl;
            Require(target.resources.size() == (split ? 4u : 2u), "Combined sampler array ranges were lost");
            for (size_t index = 0; index < target.resources.size(); ++index) {
                const auto array = index >= (split ? 2u : 1u);
                const auto &resource = target.resources[index];
                Require(resource.set == 3 && resource.binding.count == (array ? 2u : 1u) &&
                            resource.binding.binding == (array ? 8u : 2u) + (split ? index % 2u : 0u),
                        "Combined sampler descriptors differ from the target's scalar/array bindings");
            }
        }

        const auto worldRays = compiler.Compile({"world_rays", "world_rays.slang", R"(
import inx_ray_traversal;
RWStructuredBuffer<uint> results;
[shader("compute")]
[numthreads(1, 1, 1)]
void trace_main(uint3 id : SV_DispatchThreadID)
{
    TraceRay ray = {float3(0, 0, -1), 0.0, float3(0, 0, 1), 10.0};
    RayHit hit = trace_closest(ray_page(), ray, 1u);
    results[id.x] = hit.surface_id;
}
)"},
                                                {}, {ShaderCodeTarget::SpirV, ShaderCodeTarget::Wgsl});
        for (const auto &target : worldRays.targets) {
            for (const auto *name : {"world_ray_geometry", "world_ray_meshes"}) {
                const auto page = std::find_if(target.resources.begin(), target.resources.end(),
                                               [name](const auto &value) { return value.name == name; });
                Require(page != target.resources.end() && page->binding.readOnlyStorage && page->elementStride == 16,
                        "Resident ray module did not retain both read-only word buffers");
            }
        }

        bool diagnosed = false;
        try {
            compiler.Compile({"broken", "broken.frag.py", "float4 broken( {"}, {}, {ShaderCodeTarget::SpirV});
        } catch (const std::runtime_error &error) {
            diagnosed = std::string(error.what()).find("broken.frag.py") != std::string::npos;
        }
        Require(diagnosed, "Compiler diagnostics lost the source location");
        std::cout
            << "Slang " << compiler.GetVersion()
            << ": vertex/fragment/compute/AD, direct SPIR-V + WGSL, layout, imports, edit and diagnostics passed in "
            << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() << " ms\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
