#if WITH_DEV_AUTOMATION_TESTS

#include "BioFrameRoundedSpeech.h"
#include "Misc/AutomationTest.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FBioFrameRoundedSpeechTest, "BioFrame.Portrait.RoundedSpeech",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FBioFrameRoundedSpeechTest::RunTest(const FString& Parameters)
{
    using namespace BioFrameRoundedSpeech;
    const TArray<FName>& Names = FBioFramePacketParser::GetCanonicalFaceNames();
    for (const TPair<int32, FName>& Channel : TMap<int32, FName>{
        {Jaw, TEXT("jawOpen")}, {Close, TEXT("mouthClose")}, {Funnel, TEXT("mouthFunnel")},
        {DepressL, TEXT("mouthLowerDownLeft")}, {DepressR, TEXT("mouthLowerDownRight")},
        {PressL, TEXT("mouthPressLeft")}, {PressR, TEXT("mouthPressRight")}, {Pucker, TEXT("mouthPucker")},
        {Roll, TEXT("mouthRollLower")}, {Chin, TEXT("mouthShrugLower")},
        {RaiseL, TEXT("mouthUpperUpLeft")}, {RaiseR, TEXT("mouthUpperUpRight")}})
    {
        if (!TestTrue(TEXT("Aligned with the canonical packet"), Names.IsValidIndex(Channel.Key) &&
            Names[Channel.Key] == Channel.Value))
        {
            return false;
        }
    }

    TArray<float> Input;
    Input.Init(0.f, Names.Num());
    Input[Jaw] = .23f;
    Input[Close] = .10f;
    Input[Pucker] = .65f;
    Input[DepressL] = .18f;
    Input[DepressR] = .14f;
    Input[RaiseL] = .98f;
    FBioFrameOrgans Organs;
    const auto Active = EBioFrameStage::Speaking;
    TArray<float> Output = Input;
    Shape(Output, Organs, Active);
    TestTrue(TEXT("Lift and compensate without rigidly translating the teeth"),
        Output[Chin] > 0.f && Output[DepressL] < Input[DepressL] && Output[DepressL] > Output[DepressR] &&
        Output[Jaw] > Input[Jaw] && Output[Close] < Input[Close] && Output[RaiseR] > 0.f &&
        Output[RaiseL] <= 1.f && Output[Pucker] == Input[Pucker]);

    auto Unchanged = [&](TArray<float> Face, FBioFrameOrgans Targets, EBioFrameStage Stage)
    {
        const TArray<float> Before = Face;
        Shape(Face, Targets, Stage);
        TestTrue(TEXT("Protected gestures are unchanged"), Before == Face);
    };
    Unchanged(Input, Organs, EBioFrameStage::Listening);
    for (int32 Index : {Jaw, Pucker, PressL, PressR, Roll, Chin, Close})
    {
        TArray<float> Probe = Input;
        Probe[Index] = Index == Pucker ? 0.f : .7f;
        Unchanged(Probe, Organs, Active);
    }
    for (float* Value : {&Organs.BilabialSeal, &Organs.Tongue.TongueTipUp,
                         &Organs.Tongue.TongueBladeArch, &Organs.TongueLateralAperture})
    {
        *Value = .60f;
        Unchanged(Input, Organs, Active);
        *Value = 0.f;
    }
    TestEqual(TEXT("No extra support at rest"), EdgeMargin(0.f, .18f), 0.f);
    TestTrue(TEXT("Margin increases smoothly and saturates"),
        EdgeMargin(.11f, 0.f) > 0.f && EdgeMargin(.11f, 0.f) < EdgeMargin(.2f, 0.f) &&
        EdgeMargin(.2f, 0.f) < EdgeMargin(.31f, 0.f) && EdgeMargin(.31f, 0.f) < EdgeMargin(.31f, .13f) &&
        EdgeMargin(.31f, .13f) == EdgeMargin(.45f, .5f));
    const float Narrow = Falloff(.55f, .65f, 3.5f, 1.8f);
    TestTrue(TEXT("Narrow aperture is shaded with bounded gain"), Narrow > .55f && Narrow <= .75f);
    TestEqual(TEXT("Zero stays off"), Falloff(0.f, .65f, 3.5f, 1.8f), 0.f);
    TestEqual(TEXT("Wide opening keeps original light"), Falloff(.55f, .65f, 3.5f, 2.8f), .55f);
    TestEqual(TEXT("Unrounded speech keeps original light"), Falloff(.55f, .05f, 3.5f, 1.8f), .55f);
    return true;
}
#endif
