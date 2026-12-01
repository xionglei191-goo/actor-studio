#include "BioFramePortraitMotion.h"
#include "BioFrameCoordConvert.h"

namespace
{
    constexpr double SpineGain = 0.65;
    constexpr double GesturePitchLimit = 2.6 * UE_PI / 180.0;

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
    SpeechWeight = bReset ? WantsSpeech : FMath::Lerp(SpeechWeight, WantsSpeech, 1.0 - FMath::Exp(-Dt / 0.08));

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
        Spoken = FVector(0.30 * Posture + Gesture - TrunkPitchCorrection, 0.96 * Input.Y, 0.82 * Input.Z);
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
        Spoken *= 0.40;
    }
    else
    {
        return FQuat::MakeFromRotationVector((RestGain * Input).GetClampedToMaxSize(FMath::DegreesToRadians(RestLimit)));
    }

    const FVector Rest = (RestGain * Input).GetClampedToMaxSize(FMath::DegreesToRadians(RestLimit));
    return FQuat::MakeFromRotationVector(FMath::Lerp(Rest, LimitSpokenRotation(Spoken, SpeechLimit), SpeechWeight));
}

float FBioFramePortraitMotion::SmoothingTime(FName Bone)
{
    if (Bone == TEXT("head") || Bone == TEXT("mixamorig_Head") || Bone == TEXT("mixamorig:Head"))
    {
        return 0.075f;
    }
    if (Bone == TEXT("neck_02") || Bone == TEXT("mixamorig_Neck") || Bone == TEXT("mixamorig:Neck"))
    {
        return 0.1075f;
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

