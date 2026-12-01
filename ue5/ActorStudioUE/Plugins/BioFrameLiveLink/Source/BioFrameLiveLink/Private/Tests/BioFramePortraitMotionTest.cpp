#if WITH_DEV_AUTOMATION_TESTS

#include "BioFramePortraitMotion.h"
#include "Math/SpringMath.h"
#include "Misc/AutomationTest.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FBioFramePortraitMotionTest, "BioFrame.Portrait.HeadAndShoulders",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FBioFramePortraitMotionTest::RunTest(const FString& Parameters)
{
    const TMap<FName, FQuat> Neutral;
    auto Pitch = [](double Degrees) { return FQuat(FVector::ForwardVector, FMath::DegreesToRadians(Degrees)); };
    auto Degrees = [](const FQuat& Q) { return FMath::RadiansToDegrees(Q.GetAngle()); };

    FBioFramePortraitMotion Steady, Repeated;
    FBioFramePacket Packet;
    Packet.Clock.Stage = EBioFrameStage::Speaking;
    const FName Head(TEXT("Head")), Shoulder(TEXT("LeftShoulder"));
    for (int32 I = 0; I <= 60; ++I)
    {
        Packet.TimestampMs = I * (1000.0 / 60.0);
        Packet.L1Body.Add(Head, Pitch(I < 30 ? 4.0 : 8.0));
        Steady.Observe(Packet, Neutral);
        Repeated.Observe(Packet, Neutral);
        Repeated.Observe(Packet, Neutral);
    }
    TestTrue(TEXT("Duplicate packets preserve the head posture"),
        Steady.MapJoint(Head, Pitch(8)).Equals(Repeated.MapJoint(Head, Pitch(8)), 1.e-8));
    TestTrue(TEXT("The speaking clavicle preserves a small motion"),
        FMath::IsNearlyEqual(Degrees(Steady.MapJoint(Shoulder, Pitch(4))), 1.60, 1.e-4));
    TestTrue(TEXT("Large gestures stay inside the studio clavicle limit"),
        Degrees(Steady.MapJoint(Shoulder, Pitch(80))) <= 8.00001);
    TestTrue(TEXT("Equivalent quaternion signs produce the same pose"),
        Steady.MapJoint(Head, Pitch(8)).Equals(Steady.MapJoint(Head, Pitch(8) * -1.0), 1.e-8));

    Packet.TimestampMs = 0.0;
    Packet.Clock.Stage = EBioFrameStage::Listening;
    TestTrue(TEXT("A clock rewind resets the temporal state"), Steady.Observe(Packet, Neutral));
    TestTrue(TEXT("A stationary listening shoulder keeps its resting calibration"),
        FMath::IsNearlyEqual(Degrees(Steady.MapJoint(Shoulder, Pitch(4))), .32, 1.e-4));

    auto SpringAt = [&](int32 Rate)
    {
        FQuat Pose = FQuat::Identity;
        FVector Velocity = FVector::ZeroVector;
        for (int32 I = 0; I < Rate / 6; ++I)
        {
            SpringMath::CriticalSpringDamperQuat(Pose, Velocity, Pitch(8),
                FBioFramePortraitMotion::SmoothingTime(TEXT("clavicle_l")), 1.0f / Rate);
        }
        return Degrees(Pose);
    };
    TestTrue(TEXT("Shoulder travel follows elapsed time at 30 and 120 Hz"),
        FMath::Abs(SpringAt(30) - SpringAt(120)) < .03);
    return true;
}

#endif

