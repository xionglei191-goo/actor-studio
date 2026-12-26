#include "BioFramePortraitMotion.h"
#include "BioFrameCoordConvert.h"
#include "HAL/IConsoleManager.h"

namespace
{
    constexpr double SpineGain = 0.65;
    constexpr double GesturePitchLimit = 2.6 * UE_PI / 180.0;
    TAutoConsoleVariable<int32> CVarListeningSupport(
        TEXT("a.BioFrame.ListeningSupport"), 1,
        TEXT("Preserve small coordinated listener motions through portrait stabilization."));

    double NeutralRelativePitch(FName Joint, const FQuat& Pose, const TMap<FName, FQuat>& Neutrals)
    {
        const FQuat* Rest = Neutrals.Find(Joint);
        return FBioFrameCoordConvert::ComputeNeutralDeltaGltf(Pose, Rest ? *Rest : FQuat::Identity)
            .GetShortestArcWith(FQuat::Identity).ToRotationVector().X;
    }

    FVector LimitSpokenRotation(const FVector& Rotation, double MaxDegrees)
    {
        const double Limit = FMath::DegreesToRadians(MaxDegrees);
        const double Knee = 0.65 * Limit;
        const double Angle = Rotation.Size();
        if (Angle <= Knee)
        {
            return Rotation;
        }
        const double Travel = Limit - Knee;
        return Rotation * ((Knee + Travel * FMath::Tanh((Angle - Knee) / Travel)) / Angle);
    }
}

bool FBioFramePortraitMotion::Observe(const FBioFramePacket& Packet, const TMap<FName, FQuat>& NeutralPose)
{
    const double Now = Packet.TimestampMs;
    const double Dt = LastTimeMs.IsSet() ? (Now - LastTimeMs.GetValue()) * 0.001 : 0.0;
    const bool bReset = !LastTimeMs.IsSet() || Dt < 0.0 || Dt > 0.5;
    LastTimeMs = Now;
    const double WantsSpeech = Packet.Clock.Stage == EBioFrameStage::Listening ? 0.0 : 1.0;
    // A change of speaker is a change of calibration, not a request to
    // straighten the torso. Settle the gain over the listening turn. The
    // live joint delta still goes to zero immediately for a neutral input.
    const double GainTime = WantsSpeech > 0.0 ? 0.08 : 1.60;
    SpeechWeight = bReset ? WantsSpeech : FMath::Lerp(SpeechWeight, WantsSpeech, 1.0 - FMath::Exp(-Dt / GainTime));

    // Quiet is not the same as stationary. A sustained change in both the
    // neck and the chest can recruit the rest of the upper body. Measure
    // input motion, not the filtered output, to avoid positive feedback.
    if (bReset)
    {
        PreviousHead.Reset();
        PreviousChest.Reset();
        ListeningSupport = 0.;
    }
    if (bReset || Dt > 0.)
    {
        auto Speed = [&](FName Name, TOptional<FQuat>& Previous)
        {
            const FQuat* Current = Packet.L1Body.Find(Name);
            if (!Current)
            {
                Previous.Reset();
                return 0.;
            }
            const FQuat Unit = Current->GetNormalized();
            const double Rate = Previous.IsSet() && Dt > 1.e-4
                ? FMath::RadiansToDegrees(Previous.GetValue().AngularDistance(Unit)) / Dt : 0.;
            Previous = Unit;
            return Rate;
        };
        const double HeadRate = Speed(TEXT("Head"), PreviousHead);
        const double ChestRate = Speed(TEXT("Spine2"), PreviousChest);
        const double Moving = WantsSpeech > 0. ? 0. :
            FMath::SmoothStep(.95, 4.8, HeadRate) * FMath::SmoothStep(.22, 1.25, ChestRate);
        const double Tau = Moving > ListeningSupport ? .14 : .82;
        if (!bReset)
        {
            ListeningSupport = FMath::Lerp(ListeningSupport, Moving, 1. - FMath::Exp(-Dt / Tau));
        }
    }

    if (const FQuat* Head = Packet.L1Body.Find(TEXT("Head")))
    {
        const double Pitch = NeutralRelativePitch(TEXT("Head"), *Head, NeutralPose);
        RestingPitch = bReset || !RestingPitch.IsSet() ? Pitch
            : FMath::Lerp(RestingPitch.GetValue(), Pitch, 1.0 - FMath::Exp(-Dt / 0.60));
    }
    else
    {
        RestingPitch.Reset();
    }

    // Some thoracic pitch supports the shoulders while the speaker keeps looking ahead.
    TrunkPitchCorrection = 0.0;
    for (const FName Spine : { FName(TEXT("Spine")), FName(TEXT("Spine1")), FName(TEXT("Spine2")) })
    {
        if (const FQuat* Pose = Packet.L1Body.Find(Spine))
        {
            const double RestGain = Spine == TEXT("Spine2") ? 0.26 : 0.20;
            TrunkPitchCorrection += 0.60 * (SpineGain - RestGain) * NeutralRelativePitch(Spine, *Pose, NeutralPose);
        }
    }
    return bReset;
}

FQuat FBioFramePortraitMotion::MapJoint(FName Joint, const FQuat& Delta) const
{
    const FVector Input = Delta.GetShortestArcWith(FQuat::Identity).ToRotationVector();
    FVector Spoken = Input;
    double RestGain = 0.25, RestLimit = 4.5, SpeechLimit = 4.5;
    if (Joint == TEXT("Head"))
    {
        RestGain = 0.52;
        RestLimit = 11.0;
        SpeechLimit = 16.0;
        const double Posture = RestingPitch.Get(Input.X);
        const double Gesture = GesturePitchLimit * FMath::Tanh(1.35 * (Input.X - Posture) / GesturePitchLimit);
        Spoken = FVector(0.30 * Posture + Gesture - TrunkPitchCorrection, 1.10 * Input.Y, 1.02 * Input.Z);
    }
    else if (Joint == TEXT("Spine") || Joint == TEXT("Spine1") || Joint == TEXT("Spine2"))
    {
        const bool bUpper = Joint == TEXT("Spine2");
        RestGain = bUpper ? 0.26 : 0.20;
        RestLimit = bUpper ? 4.0 : 3.5;
        SpeechLimit = bUpper ? 7.0 : 6.0;
        Spoken *= SpineGain;
    }
    else if (Joint == TEXT("LeftShoulder") || Joint == TEXT("RightShoulder"))
    {
        RestGain = 0.08;
        RestLimit = 2.0;
        SpeechLimit = 8.0;
        // Retain asymmetry on small gestures while keeping the same shrug limit.
        Spoken *= 0.54;
    }
    else
    {
        return FQuat::MakeFromRotationVector((RestGain * Input).GetClampedToMaxSize(FMath::DegreesToRadians(RestLimit)));
    }

    const double Support = CVarListeningSupport.GetValueOnAnyThread() ? ListeningSupport : 0.;
    const double InMotion = Joint == TEXT("Head") ? .80 :
        (Joint == TEXT("LeftShoulder") || Joint == TEXT("RightShoulder")) ? .48 : .54;
    // Keep the calibrated stationary gain and the same absolute bounds.
    RestGain = FMath::Lerp(RestGain, InMotion, Support);
    const FVector Rest = (RestGain * Input).GetClampedToMaxSize(FMath::DegreesToRadians(RestLimit));
    return FQuat::MakeFromRotationVector(FMath::Lerp(Rest, LimitSpokenRotation(Spoken, SpeechLimit), SpeechWeight));
}

FQuat FBioFramePortraitMotion::EyeSpaceDelta(const FQuat& InputHeadDelta,
    const FQuat& BindHeadComponent, const FQuat& ShownHeadComponent, bool bMeshFacesPlusY)
{
    if (!InputHeadDelta.IsNormalized() || !BindHeadComponent.IsNormalized() || !ShownHeadComponent.IsNormalized())
    {
        return FQuat::Identity;
    }
    // Undo the mesh's bind orientation and the +Y mesh alignment used in retargeting.
    // The accumulated head rotation includes all spine, neck and spring motion.
    const FQuat Align = bMeshFacesPlusY ? FQuat(FVector::UpVector, UE_HALF_PI) : FQuat::Identity;
    const FQuat Applied = Align.Inverse() * ShownHeadComponent * BindHeadComponent.Inverse() * Align;
    const FQuat Shown = FBioFrameCoordConvert::Ue5QuatToGltf(Applied);
    // Shown * correction * eye == input * eye. Keep tracking latency, vergence,
    // voluntary glances and microsaccades. Never aim directly at the camera.
    const FQuat Error = (Shown.Inverse() * InputHeadDelta).GetNormalized().GetShortestArcWith(FQuat::Identity);
    return FQuat::MakeFromRotationVector(Error.ToRotationVector().GetClampedToMaxSize(FMath::DegreesToRadians(15.)));
}

float FBioFramePortraitMotion::SmoothingTime(FName Bone)
{
    if (Bone == TEXT("head") || Bone == TEXT("mixamorig_Head") || Bone == TEXT("mixamorig:Head"))
    {
        return 0.095f;
    }
    if (Bone == TEXT("neck_02") || Bone == TEXT("mixamorig_Neck") || Bone == TEXT("mixamorig:Neck"))
    {
        return 0.12f;
    }
    if (Bone == TEXT("clavicle_l") || Bone == TEXT("clavicle_r") ||
        Bone == TEXT("LeftShoulder") || Bone == TEXT("RightShoulder") ||
        Bone == TEXT("mixamorig_LeftShoulder") || Bone == TEXT("mixamorig_RightShoulder") ||
        Bone == TEXT("mixamorig:LeftShoulder") || Bone == TEXT("mixamorig:RightShoulder"))
    {
        return 0.19f;
    }
    return 0.14f;
}

