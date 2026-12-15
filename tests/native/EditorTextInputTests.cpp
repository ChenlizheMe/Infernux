#include "ImGuiTestFont.h"
#include <function/renderer/gui/InxGUIContext.h>
#include <function/renderer/gui/InxGUISemantics.h>
#include <function/renderer/gui/NumericExpression.h>
#include <imgui_internal.h>

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
void Check(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

struct Fixture
{
    infernux::InxGUIContext context;
    Fixture()
    {
        CreateImGuiTestContext();
        auto &io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.DisplaySize = ImVec2(900, 600);
        io.DeltaTime = 1.0f / 60.0f;
        io.ConfigInputTrickleEventQueue = false;
        unsigned char *pixels;
        int width, height;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    }
    ~Fixture()
    {
        ImGui::DestroyContext();
    }
    void Begin()
    {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(850, 540), ImGuiCond_Always);
        ImGui::Begin("Text editing", nullptr, ImGuiWindowFlags_NoSavedSettings);
    }
    void End()
    {
        ImGui::End();
        ImGui::Render();
    }
};

void VerifyBatchIdle(bool multiline, const std::string &value, bool mixed)
{
    Fixture fixture;
    infernux::PropertyDesc descriptor;
    descriptor.type = infernux::PropertyDesc::String;
    descriptor.widgetId = "##dialogue";
    descriptor.label = "Dialogue";
    descriptor.sVal = value;
    descriptor.multiline = multiline;
    descriptor.mixed = mixed;
    for (int frame = 0; frame < 3; ++frame) {
        fixture.Begin();
        int active = -2, deactivated = -2;
        const auto edits = fixture.context.RenderPropertyBatch({descriptor}, 140, &active, &deactivated);
        Check(edits.empty(), "An idle String batch manufactured an edit");
        Check(active == -1 && deactivated == -1, "Idle text unexpectedly owns editing");
        fixture.End();
    }
}

// Exercise genuine mouse/key/text events through each public native input path.
void VerifyTextGrowth(int route)
{
    Fixture fixture;
    std::string value(5000, 'a');
    value += "原始对话";
    const std::string initial = value;
    const std::string addition = std::string(5000, 'z') + "新增线索";
    int changes = 0;
    ImVec2 itemMin, itemMax;
    auto frame = [&] {
        fixture.Begin();
        bool edited = false;
        if (route < 2) {
            infernux::PropertyDesc descriptor;
            descriptor.type = infernux::PropertyDesc::String;
            descriptor.widgetId = "##dialogue";
            descriptor.label = "Dialogue";
            descriptor.multiline = route == 1;
            descriptor.sVal = value;
            const auto result = fixture.context.RenderPropertyBatch({descriptor}, 140);
            Check(result.size() <= 1, "One input generated duplicate changes");
            if (!result.empty()) {
                value = result.front().sVal;
                edited = true;
            }
        } else if (route == 2) {
            edited = fixture.context.TextInput("##dialogue", value);
        } else if (route == 3) {
            edited = fixture.context.TextArea("##dialogue", value);
        } else {
            edited = fixture.context.InputTextWithHint("##dialogue", "Dialogue", value);
        }
        itemMin = ImGui::GetItemRectMin();
        itemMax = ImGui::GetItemRectMax();
        changes += edited;
        fixture.End();
    };
    frame();
    frame();
    Check(value == initial && changes == 0, "Displaying full text changed it");
    auto &io = ImGui::GetIO();
    io.AddMousePosEvent(itemMin.x + (itemMax.x - itemMin.x) * 0.75f, itemMin.y + 8);
    frame();
    io.AddMouseButtonEvent(0, true);
    frame();
    io.AddMouseButtonEvent(0, false);
    frame();
    Check(ImGui::GetCurrentContext()->ActiveId != 0, "Text input did not activate");
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiKey_End, true);
    frame();
    io.AddKeyEvent(ImGuiKey_End, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    frame();
    io.AddInputCharactersUTF8(addition.c_str());
    frame();
    Check(value == initial + addition, "Editing lost the full UTF-8 prefix or failed to grow");
    Check(changes == 1, "One input event did not produce exactly one change");
    frame();
    Check(changes == 1, "An idle follow-up frame repeated a text edit");
}

void VerifyNumericExpressions()
{
    using infernux::NumericExpression;
    for (auto text : {"", "1+", "1 2", "4/0", "3/(2-2)", "/=0", "(1+3", "1.2.3", "1e300*1e300", "nan", "inf"})
        Check(!NumericExpression::Parse(text), "Invalid expression accepted");
    auto edit = NumericExpression::Parse(" += (2+3)*4/2 - 1e-1*10 ");
    float a = 1.5f, b = -3;
    Check(edit && edit->Apply(a) && edit->Apply(b) && a == 10.5f && b == 6, "Relative edit lost offsets");
    int n = 10;
    Check(NumericExpression::Parse("8/2/2 - -3")->Apply(n) && n == 5, "Incorrect associativity");
    Check(!NumericExpression::Parse("3/2")->Apply(n) && n == 5, "Fraction silently truncated");
    Check(!NumericExpression::Parse("1e50")->Apply(a) && a == 10.5f, "Overflow changed the field");
}

void VerifyNumericCommit(const char *input, ImGuiKey key, float expected)
{
    Fixture fixture;
    auto &io = ImGui::GetIO();
    fixture.context.s_monoFont = io.Fonts->Fonts[0];
    float value = 10.5f;
    ImVec2 center;
    int writes = 0;
    auto frame = [&] {
        fixture.Begin();
        writes += fixture.context.DragFloat("##scale", &value, 0.1f, -20, 20);
        center = ImGui::GetItemRectMin();
        fixture.End();
    };
    frame();
    frame();
    io.AddMousePosEvent(center.x + 30, center.y + 8);
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    frame();
    io.AddMouseButtonEvent(0, true);
    frame();
    io.AddMouseButtonEvent(0, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    frame();
    Check(ImGui::GetCurrentContext()->TempInputId != 0, "Numeric text input did not activate");
    io.AddInputCharactersUTF8(input);
    frame();
    frame();
    Check(writes == 0 && value == 10.5f, "Draft produced an author write");
    if (key == ImGuiKey_None) {
        io.AddMousePosEvent(720, 430);
        io.AddMouseButtonEvent(0, true);
    } else {
        io.AddKeyEvent(key, true);
    }
    frame();
    frame();
    fixture.context.s_monoFont = nullptr;
    Check(value == expected && writes == (expected != 10.5f), "Numeric commit was lost or repeated");
}

void VerifyViewportOwnership()
{
    Fixture fixture;
    ImGuiID gameWindow = 0;
    auto frame = [&](bool floating) {
        fixture.Begin();
        ImGui::BeginChild("Game viewport", ImVec2(400, 300));
        gameWindow = ImGui::GetCurrentWindow()->ID;
        if (!floating)
            ImGui::SetWindowFocus();
        ImGui::EndChild();
        ImGui::End();
        if (floating) {
            ImGui::SetNextWindowPos(ImVec2(80, 80), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(180, 160), ImGuiCond_Always);
            ImGui::Begin("Floating Editor");
            ImGui::SetWindowFocus();
            ImGui::End();
        }
        ImGui::Render();
    };
    using infernux::InxGUISemantics;
    InxGUISemantics::SetCaptureEnabled(false);
    frame(false);
    frame(false);
    Check(InxGUISemantics::ReceivesPointerAt(gameWindow, 100, 100), "Game child lost its pointer surface");
    Check(InxGUISemantics::ReceivesKeyboard(gameWindow), "Game child lost keyboard ownership");
    frame(true);
    frame(true);
    Check(!InxGUISemantics::ReceivesPointerAt(gameWindow, 100, 100), "Floating Editor leaked a Game click");
    Check(InxGUISemantics::ReceivesPointerAt(gameWindow, 300, 240), "Uncovered Game surface stopped receiving input");
    Check(!InxGUISemantics::ReceivesKeyboard(gameWindow), "Editor keyboard focus leaked into Game");
}
} // namespace

int main()
try {
    int cases = 0;
    for (bool multiline : {false, true})
        for (const std::string &value : {std::string(), std::string(255, 'a'), std::string(4095, 'b'),
                                         std::string(5000, 'c'), std::string(4094, 'd') + "谜题线索"})
            for (bool mixed : {false, true}) {
                VerifyBatchIdle(multiline, value, mixed);
                ++cases;
            }
    for (int route = 0; route < 5; ++route) {
        VerifyTextGrowth(route);
        ++cases;
    }
    VerifyNumericExpressions();
    VerifyNumericCommit("10.500+4", ImGuiKey_Enter, 14.5f);
    VerifyNumericCommit("+=4", ImGuiKey_None, 14.5f);
    VerifyNumericCommit("2*(3+9)", ImGuiKey_Enter, 20.0f);
    VerifyNumericCommit("25/0", ImGuiKey_Enter, 10.5f);
    VerifyNumericCommit("3*4", ImGuiKey_Escape, 10.5f);
    cases += 6;
    VerifyViewportOwnership();
    ++cases;
    std::cout << cases << " text editing cases passed\n";
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
