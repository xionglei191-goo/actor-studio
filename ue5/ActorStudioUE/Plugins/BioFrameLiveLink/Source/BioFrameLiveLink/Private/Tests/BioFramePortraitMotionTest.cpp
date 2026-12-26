#if WITH_DEV_AUTOMATION_TESTS

#include "BioFramePortraitMotion.h"
#include "BioFrameCoordConvert.h"
#include "Math/SpringMath.h"
#include "Misc/AutomationTest.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FBioFramePortraitGazeTest, "BioFrame.Portrait.Gaze",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FBioFramePortraitGazeTest::RunTest(const FString& Parameters)
{
    const FQuat Bind = FQuat::MakeFromRotationVector(FVector(.42, .16, -.82));
    const FQuat Input = FQuat::MakeFromRotationVector(FVector(.18, -.125, .04));
    const FQuat Shown = FQuat::MakeFromRotationVector(FVector(.045, -.092, .06));
    const FVector L = FVector(-.084, .15, 1.).GetSafeNormal();
    const FVector R = FVector(-.027, .15, 1.).GetSafeNormal();
    for (const bool bPlusY : { false, true })
    {
        const FQuat Align = bPlusY ? FQuat(FVector::UpVector, UE_HALF_PI) : FQuat::Identity;
        const FQuat Pose = Align * FBioFrameCoordConvert::GltfQuatToUe5(Shown) * Align.Inverse() * Bind;
        const FQuat Correction = FBioFramePortraitMotion::EyeSpaceDelta(Input, Bind, Pose, bPlusY);
        for (const FVector& Eye : { L, R })
        {
            TestTrue(TEXT("World gaze follows the intended glance after a combined nod, tilt and turn"),
                (Shown * Correction).RotateVector(Eye).Equals(Input.RotateVector(Eye), 1.e-6));
        }
        TestTrue(TEXT("Both eyes keep their angle of convergence"),
            FMath::IsNearlyEqual(Correction.RotateVector(L) | Correction.RotateVector(R), L | R, 1.e-6));
        TestTrue(TEXT("No change for unstabilized motion and opposite quaternion sign"),
            FBioFramePortraitMotion::EyeSpaceDelta(Shown, Bind, Pose * -1., bPlusY).Equals(FQuat::Identity, 1.e-6));
    }
    TestTrue(TEXT("A broken transform cannot redirect the eyes"),
        FBioFramePortraitMotion::EyeSpaceDelta(Input, Bind, FQuat(0,0,0,0), true).Equals(FQuat::Identity));
    const FQuat Far = FBioFramePortraitMotion::EyeSpaceDelta(FQuat(FVector::UpVector, 1.), Bind, Bind, false);
    TestTrue(TEXT("An extreme tracking jump is bounded"), FMath::RadiansToDegrees(Far.GetAngle()) < 15.001);
    return true;
}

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
        FMath::IsNearlyEqual(Degrees(Steady.MapJoint(Shoulder, Pitch(4))), 2.16, 1.e-4));
    TestTrue(TEXT("Large gestures stay inside the studio clavicle limit"),
        Degrees(Steady.MapJoint(Shoulder, Pitch(80))) <= 8.00001);
    TestTrue(TEXT("Equivalent quaternion signs produce the same pose"),
        Steady.MapJoint(Head, Pitch(8)).Equals(Steady.MapJoint(Head, Pitch(8) * -1.0), 1.e-8));

    Packet.TimestampMs = 0.0;
    Packet.Clock.Stage = EBioFrameStage::Listening;
    TestTrue(TEXT("A clock rewind resets the temporal state"), Steady.Observe(Packet, Neutral));
    TestTrue(TEXT("A stationary listening shoulder keeps its resting calibration"),
        FMath::IsNearlyEqual(Degrees(Steady.MapJoint(Shoulder, Pitch(4))), .32, 1.e-4));

    auto Handoff = [&](int32 Rate, int32 Seconds)
    {
        FBioFramePortraitMotion Motion;
        FBioFramePacket P;
        P.Clock.Stage = EBioFrameStage::Speaking;
        P.TimestampMs = 0.0;
        Motion.Observe(P, Neutral);
        P.Clock.Stage = EBioFrameStage::Listening;
        for (int32 I = 1; I <= Rate * Seconds; ++I)
        {
            P.TimestampMs = I * (1000.0 / Rate);
            Motion.Observe(P, Neutral);
            Motion.Observe(P, Neutral);
        }
        TestTrue(TEXT("No synthetic rotation at rest"),
            Motion.MapJoint(Shoulder, FQuat::Identity).Equals(FQuat::Identity, 1.e-8));
        return Degrees(Motion.MapJoint(Shoulder, Pitch(4)));
    };
    const double OneSecond = Handoff(30, 1);
    TestTrue(TEXT("Retain part of the shoulder support on a change of speaker"),
        OneSecond > 1.0 && OneSecond < 2.16);
    TestTrue(TEXT("Listening release follows elapsed time across packet rates"),
        FMath::IsNearlyEqual(Handoff(120, 1), OneSecond, 1.e-5));
    TestTrue(TEXT("Long silence settles to the original listening calibration"),
        FMath::IsNearlyEqual(Handoff(60, 14), .32, .001));

    auto Listen = [&](int32 Rate, bool bChest, bool bHold)
    {
        FBioFramePortraitMotion Motion;
        FBioFramePacket P;
        P.Clock.Stage = EBioFrameStage::Listening;
        for (int32 I = 0; I <= Rate * (bHold ? 10 : 1); ++I)
        {
            const double Time = static_cast<double>(I) / Rate;
            const double Part = FMath::Min(1., Time);
            P.TimestampMs = Time * 1000.;
            P.L1Body.Add(Head, Pitch(5. * Part) * (I % 2 ? -1. : 1.));
            P.L1Body.Add(TEXT("Spine2"), Pitch(bChest ? 1.5 * Part : 0.));
            Motion.Observe(P, Neutral);
            Motion.Observe(P, Neutral);
        }
        TestTrue(TEXT("Listening cannot invent shoulder movement"),
            Motion.MapJoint(Shoulder, FQuat::Identity).Equals(FQuat::Identity, 1.e-8));
        TestTrue(TEXT("Listening never exceeds the clavicle envelope"),
            Degrees(Motion.MapJoint(Shoulder, Pitch(90))) <= 2.00001);
        return Degrees(Motion.MapJoint(Shoulder, Pitch(3.)));
    };
    TestTrue(TEXT("A coordinated listener can move even without speech"), Listen(30, true, false) > 1.2);
    TestTrue(TEXT("An isolated head turn does not recruit the shoulders"), Listen(30, false, false) < .241);
    TestTrue(TEXT("A held pose releases the additional support"), Listen(30, true, true) < .241);
    TestTrue(TEXT("Motion transmission follows elapsed time"),
        FMath::IsNearlyEqual(Listen(30, true, false), Listen(120, true, false), .001));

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

