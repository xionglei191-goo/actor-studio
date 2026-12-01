#include "BioFrameProtocol.h"
#include "BioFrameCoordConvert.h"
#include "Dom/JsonObject.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

namespace
{
    constexpr double BioFrameTau = 6.283185307179586;

    bool TryGetFiniteDouble(const TSharedPtr<FJsonObject>& Obj, const FString& Key, double& OutVal, FString& OutError)
    {
        if (!Obj.IsValid() || !Obj->HasTypedField<EJson::Number>(Key))
        {
            OutError = FString::Printf(TEXT("Missing or non-numeric field '%s'"), *Key);
            return false;
        }
        const double Val = Obj->GetNumberField(Key);
        if (!FMath::IsFinite(Val))
        {
            OutError = FString::Printf(TEXT("Non-finite field '%s'"), *Key);
            return false;
        }
        OutVal = Val;
        return true;
    }

    bool TryGetBoundedFloat(
        const TSharedPtr<FJsonObject>& Obj,
        const FString& Key,
        double MinVal,
        double MaxVal,
        float& OutVal,
        FString& OutError,
        bool bUpperExclusive = false)
    {
        double DVal = 0.0;
        if (!TryGetFiniteDouble(Obj, Key, DVal, OutError))
        {
            return false;
        }
        if (DVal < MinVal || (bUpperExclusive ? DVal >= MaxVal : DVal > MaxVal))
        {
            OutError = FString::Printf(TEXT("Field '%s' value %f out of range [%f, %f]"), *Key, DVal, MinVal, MaxVal);
            return false;
        }
        OutVal = static_cast<float>(DVal);
        return true;
    }

    bool TryParseVec3(const TSharedPtr<FJsonObject>& Obj, const FString& Key, FVector& OutVec, FString& OutError)
    {
        if (!Obj.IsValid() || !Obj->HasTypedField<EJson::Array>(Key))
        {
            OutError = FString::Printf(TEXT("Missing array '%s'"), *Key);
            return false;
        }
        const TArray<TSharedPtr<FJsonValue>>& Arr = Obj->GetArrayField(Key);
        if (Arr.Num() != 3)
        {
            OutError = FString::Printf(TEXT("Vec3 '%s' expected 3 elements, got %d"), *Key, Arr.Num());
            return false;
        }
        double Vals[3] = {0.0, 0.0, 0.0};
        for (int32 i = 0; i < 3; ++i)
        {
            if (!Arr[i].IsValid() || Arr[i]->Type != EJson::Number || !FMath::IsFinite(Arr[i]->AsNumber()))
            {
                OutError = FString::Printf(TEXT("Vec3 '%s' element %d invalid"), *Key, i);
                return false;
            }
            Vals[i] = Arr[i]->AsNumber();
        }
        OutVec = FVector(Vals[0], Vals[1], Vals[2]);
        return true;
    }
}

const TArray<FName>& FBioFramePacketParser::GetCanonicalJointNames()
{
    static const TArray<FName> Joints = {
        TEXT("Head"),
        TEXT("Spine"),
        TEXT("Spine1"),
        TEXT("Spine2"),
        TEXT("LeftShoulder"),
        TEXT("RightShoulder"),
        TEXT("LeftArm"),
        TEXT("RightArm"),
        TEXT("LeftForeArm"),
        TEXT("RightForeArm"),
        TEXT("LeftHand"),
        TEXT("RightHand"),
        TEXT("LeftHandIndex1"),
        TEXT("LeftHandIndex2"),
        TEXT("LeftHandIndex3"),
        TEXT("LeftHandMiddle1"),
        TEXT("LeftHandMiddle2"),
        TEXT("LeftHandMiddle3"),
        TEXT("LeftHandPinky1"),
        TEXT("LeftHandPinky2"),
        TEXT("LeftHandPinky3"),
        TEXT("LeftHandRing1"),
        TEXT("LeftHandRing2"),
        TEXT("LeftHandRing3"),
        TEXT("LeftHandThumb1"),
        TEXT("LeftHandThumb2"),
        TEXT("LeftHandThumb3"),
        TEXT("RightHandIndex1"),
        TEXT("RightHandIndex2"),
        TEXT("RightHandIndex3"),
        TEXT("RightHandMiddle1"),
        TEXT("RightHandMiddle2"),
        TEXT("RightHandMiddle3"),
        TEXT("RightHandPinky1"),
        TEXT("RightHandPinky2"),
        TEXT("RightHandPinky3"),
        TEXT("RightHandRing1"),
        TEXT("RightHandRing2"),
        TEXT("RightHandRing3"),
        TEXT("RightHandThumb1"),
        TEXT("RightHandThumb2"),
        TEXT("RightHandThumb3")
    };
    return Joints;
}

const TArray<FName>& FBioFramePacketParser::GetCanonicalFaceNames()
{
    static const TArray<FName> FaceNames = {
        TEXT("browDownLeft"),
        TEXT("browDownRight"),
        TEXT("browInnerUp"),
        TEXT("browOuterUpLeft"),
        TEXT("browOuterUpRight"),
        TEXT("cheekPuff"),
        TEXT("cheekSquintLeft"),
        TEXT("cheekSquintRight"),
        TEXT("eyeBlinkLeft"),
        TEXT("eyeBlinkRight"),
        TEXT("eyeLookDownLeft"),
        TEXT("eyeLookDownRight"),
        TEXT("eyeLookInLeft"),
        TEXT("eyeLookInRight"),
        TEXT("eyeLookOutLeft"),
        TEXT("eyeLookOutRight"),
        TEXT("eyeLookUpLeft"),
        TEXT("eyeLookUpRight"),
        TEXT("eyeSquintLeft"),
        TEXT("eyeSquintRight"),
        TEXT("eyeWideLeft"),
        TEXT("eyeWideRight"),
        TEXT("jawForward"),
        TEXT("jawLeft"),
        TEXT("jawOpen"),
        TEXT("jawRight"),
        TEXT("mouthClose"),
        TEXT("mouthDimpleLeft"),
        TEXT("mouthDimpleRight"),
        TEXT("mouthFrownLeft"),
        TEXT("mouthFrownRight"),
        TEXT("mouthFunnel"),
        TEXT("mouthLeft"),
        TEXT("mouthLowerDownLeft"),
        TEXT("mouthLowerDownRight"),
        TEXT("mouthPressLeft"),
        TEXT("mouthPressRight"),
        TEXT("mouthPucker"),
        TEXT("mouthRight"),
        TEXT("mouthRollLower"),
        TEXT("mouthRollUpper"),
        TEXT("mouthShrugLower"),
        TEXT("mouthShrugUpper"),
        TEXT("mouthSmileLeft"),
        TEXT("mouthSmileRight"),
        TEXT("mouthStretchLeft"),
        TEXT("mouthStretchRight"),
        TEXT("mouthUpperUpLeft"),
        TEXT("mouthUpperUpRight"),
        TEXT("noseSneerLeft"),
        TEXT("noseSneerRight")
    };
    return FaceNames;
}

void FBioFramePacketParser::ApplyEyelidAuthorityRule(TArray<float>& InOutL2Face, bool bOcularLidsActive)
{
    if (!bOcularLidsActive)
    {
        return;
    }
    if (InOutL2Face.IsValidIndex(EyeBlinkLeftIndex))
    {
        InOutL2Face[EyeBlinkLeftIndex] = 0.0f;
    }
    if (InOutL2Face.IsValidIndex(EyeBlinkRightIndex))
    {
        InOutL2Face[EyeBlinkRightIndex] = 0.0f;
    }
}

bool FBioFramePacketParser::ParseJson(const FString& JsonStr, FBioFramePacket& OutPacket, FString& OutError)
{
    TSharedPtr<FJsonObject> RootObj;
    const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(JsonStr);
    if (!FJsonSerializer::Deserialize(Reader, RootObj) || !RootObj.IsValid())
    {
        OutError = TEXT("Malformed JSON payload");
        return false;
    }

    FString Version;
    if (!RootObj->TryGetStringField(TEXT("version"), Version) || Version != TEXT("bioframe.v1"))
    {
        OutError = FString::Printf(TEXT("Invalid version '%s' (expected bioframe.v1)"), *Version);
        return false;
    }
    OutPacket.Version = Version;

    double SeqDouble = -1.0;
    if (!TryGetFiniteDouble(RootObj, TEXT("seq"), SeqDouble, OutError) || SeqDouble < 0.0 || FMath::Frac(SeqDouble) != 0.0)
    {
        OutError = TEXT("Invalid seq (must be non-negative integer)");
        return false;
    }
    OutPacket.Seq = static_cast<int64>(SeqDouble);

    double TimestampMs = 0.0;
    if (!TryGetFiniteDouble(RootObj, TEXT("timestamp_ms"), TimestampMs, OutError) || TimestampMs < 0.0)
    {
        OutError = TEXT("Invalid timestamp_ms");
        return false;
    }
    OutPacket.TimestampMs = TimestampMs;

    // 1. clock
    const TSharedPtr<FJsonObject>* ClockObj = nullptr;
    if (!RootObj->TryGetObjectField(TEXT("clock"), ClockObj) || ClockObj == nullptr || !ClockObj->IsValid())
    {
        OutError = TEXT("Missing clock object");
        return false;
    }
    double SampleIndexD = 0.0;
    double SampleRateD = 0.0;
    double AudioTimeS = 0.0;
    if (!TryGetFiniteDouble(*ClockObj, TEXT("sample_index"), SampleIndexD, OutError) || SampleIndexD < 0.0 || FMath::Frac(SampleIndexD) != 0.0)
    {
        OutError = TEXT("Invalid clock.sample_index (must be non-negative integer)");
        return false;
    }
    if (!TryGetFiniteDouble(*ClockObj, TEXT("sample_rate"), SampleRateD, OutError) || SampleRateD < 1.0 || FMath::Frac(SampleRateD) != 0.0)
    {
        OutError = TEXT("Invalid clock.sample_rate (must be integer >= 1)");
        return false;
    }
    if (!TryGetFiniteDouble(*ClockObj, TEXT("audio_time_s"), AudioTimeS, OutError) || AudioTimeS < 0.0)
    {
        OutError = TEXT("Invalid clock.audio_time_s");
        return false;
    }
    FString StageStr;
    if (!(*ClockObj)->TryGetStringField(TEXT("stage"), StageStr))
    {
        OutError = TEXT("Missing clock.stage");
        return false;
    }
    if (StageStr == TEXT("listening"))
    {
        OutPacket.Clock.Stage = EBioFrameStage::Listening;
    }
    else if (StageStr == TEXT("pre_speech"))
    {
        OutPacket.Clock.Stage = EBioFrameStage::PreSpeech;
    }
    else if (StageStr == TEXT("speaking"))
    {
        OutPacket.Clock.Stage = EBioFrameStage::Speaking;
    }
    else if (StageStr == TEXT("post_speech"))
    {
        OutPacket.Clock.Stage = EBioFrameStage::PostSpeech;
    }
    else
    {
        OutError = FString::Printf(TEXT("Invalid clock.stage '%s'"), *StageStr);
        return false;
    }
    OutPacket.Clock.SampleIndex = static_cast<int64>(SampleIndexD);
    OutPacket.Clock.SampleRate = static_cast<int32>(SampleRateD);
    OutPacket.Clock.AudioTimeS = AudioTimeS;
    (*ClockObj)->TryGetStringField(TEXT("utterance_id"), OutPacket.Clock.UtteranceId);

    // 2. l0_affect
    const TSharedPtr<FJsonObject>* AffObj = nullptr;
    if (!RootObj->TryGetObjectField(TEXT("l0_affect"), AffObj) || AffObj == nullptr || !AffObj->IsValid())
    {
        OutError = TEXT("Missing l0_affect object");
        return false;
    }
    if (!TryGetBoundedFloat(*AffObj, TEXT("arousal"), 0.0f, 1.0f, OutPacket.L0Affect.Arousal, OutError) ||
        !TryGetBoundedFloat(*AffObj, TEXT("valence"), -1.0f, 1.0f, OutPacket.L0Affect.Valence, OutError) ||
        !TryGetBoundedFloat(*AffObj, TEXT("restraint"), 0.0f, 1.0f, OutPacket.L0Affect.Restraint, OutError) ||
        !TryGetBoundedFloat(*AffObj, TEXT("breath_phase"), 0.0, BioFrameTau, OutPacket.L0Affect.BreathPhase, OutError, true) ||
        !TryGetBoundedFloat(*AffObj, TEXT("breath_hz"), 0.0001f, 2.0f, OutPacket.L0Affect.BreathHz, OutError) ||
        !TryGetBoundedFloat(*AffObj, TEXT("vasodilation"), -1.0f, 1.0f, OutPacket.L0Affect.Vasodilation, OutError) ||
        !TryGetBoundedFloat(*AffObj, TEXT("sweat"), 0.0f, 1.0f, OutPacket.L0Affect.Sweat, OutError) ||
        !TryGetBoundedFloat(*AffObj, TEXT("tear_wetness"), 0.0f, 1.0f, OutPacket.L0Affect.TearWetness, OutError))
    {
        return false;
    }

    OutPacket.L0Affect.NasalInhale = 0.0f;
    if ((*AffObj)->HasField(TEXT("nasal_inhale")) &&
        !TryGetBoundedFloat(*AffObj, TEXT("nasal_inhale"), 0.0f, 1.0f, OutPacket.L0Affect.NasalInhale, OutError))
    {
        return false;
    }

    // 3. l1_body (exact 42 SMPL-X joints)
    const TSharedPtr<FJsonObject>* BodyObj = nullptr;
    if (!RootObj->TryGetObjectField(TEXT("l1_body"), BodyObj) || BodyObj == nullptr || !BodyObj->IsValid())
    {
        OutError = TEXT("Missing l1_body object");
        return false;
    }
    const TArray<FName>& CanonicalJoints = GetCanonicalJointNames();
    if ((*BodyObj)->Values.Num() != ExpectedJointCount)
    {
        OutError = FString::Printf(TEXT("l1_body expected %d joints, got %d"), ExpectedJointCount, (*BodyObj)->Values.Num());
        return false;
    }
    OutPacket.L1Body.Empty(ExpectedJointCount);
    for (const FName& JointName : CanonicalJoints)
    {
        const FString JointKey = JointName.ToString();
        if (!(*BodyObj)->HasTypedField<EJson::Array>(JointKey))
        {
            OutError = FString::Printf(TEXT("l1_body missing joint '%s'"), *JointKey);
            return false;
        }
        const TArray<TSharedPtr<FJsonValue>>& QArr = (*BodyObj)->GetArrayField(JointKey);
        if (QArr.Num() != 4)
        {
            OutError = FString::Printf(TEXT("l1_body['%s'] must have 4 components"), *JointKey);
            return false;
        }
        double QVals[4] = {0.0, 0.0, 0.0, 1.0};
        for (int32 i = 0; i < 4; ++i)
        {
            if (!QArr[i].IsValid() || QArr[i]->Type != EJson::Number || !FMath::IsFinite(QArr[i]->AsNumber()))
            {
                OutError = FString::Printf(TEXT("l1_body['%s'] contains non-finite component"), *JointKey);
                return false;
            }
            QVals[i] = QArr[i]->AsNumber();
        }
        const FQuat RawQ(QVals[0], QVals[1], QVals[2], QVals[3]);
        const double Norm = RawQ.Size();
        if (FMath::Abs(Norm - 1.0) > 1e-3)
        {
            OutError = FString::Printf(TEXT("l1_body['%s'] quaternion norm %f is not unit"), *JointKey, Norm);
            return false;
        }
        OutPacket.L1Body.Add(JointName, RawQ.GetNormalized());
    }

    // 4. l2_face (exact 51 ARKit channels)
    if (!RootObj->HasTypedField<EJson::Array>(TEXT("l2_face")))
    {
        OutError = TEXT("Missing l2_face array");
        return false;
    }
    const TArray<TSharedPtr<FJsonValue>>& FaceArr = RootObj->GetArrayField(TEXT("l2_face"));
    if (FaceArr.Num() != ExpectedFaceCount)
    {
        OutError = FString::Printf(TEXT("l2_face expected %d channels, got %d"), ExpectedFaceCount, FaceArr.Num());
        return false;
    }
    OutPacket.L2Face.SetNumUninitialized(ExpectedFaceCount);
    for (int32 i = 0; i < ExpectedFaceCount; ++i)
    {
        if (!FaceArr[i].IsValid() || FaceArr[i]->Type != EJson::Number || !FMath::IsFinite(FaceArr[i]->AsNumber()))
        {
            OutError = FString::Printf(TEXT("l2_face[%d] invalid"), i);
            return false;
        }
        const double Val = FaceArr[i]->AsNumber();
        if (Val < 0.0 || Val > 1.0)
        {
            OutError = FString::Printf(TEXT("l2_face[%d]=%f out of [0,1]"), i, Val);
            return false;
        }
        OutPacket.L2Face[i] = static_cast<float>(Val);
    }

    // 5. l3_organs
    const TSharedPtr<FJsonObject>* OrgObj = nullptr;
    if (!RootObj->TryGetObjectField(TEXT("l3_organs"), OrgObj) || OrgObj == nullptr || !OrgObj->IsValid())
    {
        OutError = TEXT("Missing l3_organs object");
        return false;
    }
    if (!TryParseVec3(*OrgObj, TEXT("gaze_target_mm"), OutPacket.L3Organs.GazeTargetMm, OutError) ||
        !TryParseVec3(*OrgObj, TEXT("gaze_target_world"), OutPacket.L3Organs.GazeTargetWorld, OutError) ||
        !TryParseVec3(*OrgObj, TEXT("left_eye_dir"), OutPacket.L3Organs.LeftEyeDir, OutError) ||
        !TryParseVec3(*OrgObj, TEXT("right_eye_dir"), OutPacket.L3Organs.RightEyeDir, OutError))
    {
        return false;
    }
    if (FMath::Abs(OutPacket.L3Organs.LeftEyeDir.Size() - 1.0) > 1e-3 ||
        FMath::Abs(OutPacket.L3Organs.RightEyeDir.Size() - 1.0) > 1e-3)
    {
        OutError = TEXT("l3_organs eye direction vectors must be unit length");
        return false;
    }

    if (!TryGetBoundedFloat(*OrgObj, TEXT("pupil_mm"), 1.8f, 8.5f, OutPacket.L3Organs.PupilMm, OutError) ||
        !TryGetBoundedFloat(*OrgObj, TEXT("upper_lid_l"), 0.0f, 1.0f, OutPacket.L3Organs.UpperLidL, OutError) ||
        !TryGetBoundedFloat(*OrgObj, TEXT("upper_lid_r"), 0.0f, 1.0f, OutPacket.L3Organs.UpperLidR, OutError) ||
        !TryGetBoundedFloat(*OrgObj, TEXT("lower_lid_l"), 0.0f, 1.0f, OutPacket.L3Organs.LowerLidL, OutError) ||
        !TryGetBoundedFloat(*OrgObj, TEXT("lower_lid_r"), 0.0f, 1.0f, OutPacket.L3Organs.LowerLidR, OutError) ||
        !TryGetBoundedFloat(*OrgObj, TEXT("blink_pulse"), 0.0f, 1.0f, OutPacket.L3Organs.BlinkPulse, OutError) ||
        !TryGetBoundedFloat(*OrgObj, TEXT("tear_film"), 0.0f, 1.0f, OutPacket.L3Organs.TearFilm, OutError) ||
        !TryGetBoundedFloat(*OrgObj, TEXT("bilabial_seal"), 0.0f, 1.0f, OutPacket.L3Organs.BilabialSeal, OutError))
    {
        return false;
    }

    // A v1 recording without a depth correction uses just its ARKit face.
    OutPacket.L3Organs.UpperLipForward = 0.0f;
    OutPacket.L3Organs.LowerLipForward = 0.0f;
    OutPacket.L3Organs.TongueLateralAperture = 0.0f;
    OutPacket.L3Organs.TongueTipHeightMm = 0.0f;
    OutPacket.L3Organs.bHasTongueTipHeight = (*OrgObj)->HasField(TEXT("tongue_tip_height_mm"));
    if (((*OrgObj)->HasField(TEXT("upper_lip_forward")) &&
         !TryGetBoundedFloat(*OrgObj, TEXT("upper_lip_forward"), -1.0f, 1.0f, OutPacket.L3Organs.UpperLipForward, OutError)) ||
        ((*OrgObj)->HasField(TEXT("lower_lip_forward")) &&
         !TryGetBoundedFloat(*OrgObj, TEXT("lower_lip_forward"), -1.0f, 1.0f, OutPacket.L3Organs.LowerLipForward, OutError)) ||
        ((*OrgObj)->HasField(TEXT("tongue_lateral_aperture")) &&
         !TryGetBoundedFloat(*OrgObj, TEXT("tongue_lateral_aperture"), -1.0f, 1.0f, OutPacket.L3Organs.TongueLateralAperture, OutError)) ||
        (OutPacket.L3Organs.bHasTongueTipHeight &&
         !TryGetBoundedFloat(*OrgObj, TEXT("tongue_tip_height_mm"), -8.f, 8.f, OutPacket.L3Organs.TongueTipHeightMm, OutError)))
    {
        return false;
    }

    const TSharedPtr<FJsonObject>* TongueObj = nullptr;
    if (!(*OrgObj)->TryGetObjectField(TEXT("tongue"), TongueObj) || TongueObj == nullptr || !TongueObj->IsValid())
    {
        OutError = TEXT("Missing l3_organs.tongue object");
        return false;
    }
    if (!TryGetBoundedFloat(*TongueObj, TEXT("tongueDrop"), 0.0f, 1.0f, OutPacket.L3Organs.Tongue.TongueDrop, OutError) ||
        !TryGetBoundedFloat(*TongueObj, TEXT("tongueTipUp"), 0.0f, 1.0f, OutPacket.L3Organs.Tongue.TongueTipUp, OutError) ||
        !TryGetBoundedFloat(*TongueObj, TEXT("tongueBladeArch"), 0.0f, 1.0f, OutPacket.L3Organs.Tongue.TongueBladeArch, OutError) ||
        !TryGetBoundedFloat(*TongueObj, TEXT("tongueBackRetract"), 0.0f, 1.0f, OutPacket.L3Organs.Tongue.TongueBackRetract, OutError))
    {
        return false;
    }

    return true;
}

bool FBioFramePacketParser::LoadBoneMapJson(const FString& FilePath, TMap<FName, FName>& OutMap)
{
    OutMap.Empty();
    FString JsonStr;
    if (!FFileHelper::LoadFileToString(JsonStr, *FilePath))
    {
        // Graceful identity fallback if BioFrameBoneMap.json is absent
        for (const FName& Joint : GetCanonicalJointNames())
        {
            OutMap.Add(Joint, Joint);
        }
        return false;
    }

    TSharedPtr<FJsonObject> RootObj;
    const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(JsonStr);
    if (!FJsonSerializer::Deserialize(Reader, RootObj) || !RootObj.IsValid())
    {
        for (const FName& Joint : GetCanonicalJointNames())
        {
            OutMap.Add(Joint, Joint);
        }
        return false;
    }

    const TSharedPtr<FJsonObject>* JointsObj = nullptr;
    const TSharedPtr<FJsonObject>& MapObj =
        (RootObj->TryGetObjectField(TEXT("joints"), JointsObj) && JointsObj != nullptr && JointsObj->IsValid())
        ? *JointsObj
        : RootObj;

    for (const auto& Pair : MapObj->Values)
    {
        FString TargetName;
        if (Pair.Value.IsValid() && Pair.Value->TryGetString(TargetName) && !TargetName.IsEmpty())
        {
            OutMap.Add(FName(*Pair.Key), FName(*TargetName));
        }
    }
    return OutMap.Num() > 0;
}

bool FBioFramePacketParser::LoadNeutralPoseJson(const FString& FilePath, TMap<FName, FQuat>& OutNeutral)
{
    OutNeutral.Empty();
    // Pre-populate identity fallback for all 42 canonical joints
    for (const FName& Joint : GetCanonicalJointNames())
    {
        OutNeutral.Add(Joint, FQuat::Identity);
    }

    FString JsonStr;
    if (!FFileHelper::LoadFileToString(JsonStr, *FilePath))
    {
        return false;
    }

    TSharedPtr<FJsonObject> RootObj;
    const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(JsonStr);
    if (!FJsonSerializer::Deserialize(Reader, RootObj) || !RootObj.IsValid())
    {
        return false;
    }

    bool bLoadedAny = false;
    for (const FName& Joint : GetCanonicalJointNames())
    {
        const FString Key = Joint.ToString();
        if (RootObj->HasTypedField<EJson::Array>(Key))
        {
            const TArray<TSharedPtr<FJsonValue>>& Arr = RootObj->GetArrayField(Key);
            if (Arr.Num() == 4)
            {
                double QVals[4] = {0.0, 0.0, 0.0, 1.0};
                bool bValidQuat = true;
                for (int32 i = 0; i < 4; ++i)
                {
                    if (!Arr[i].IsValid() || Arr[i]->Type != EJson::Number || !FMath::IsFinite(Arr[i]->AsNumber()))
                    {
                        bValidQuat = false;
                        break;
                    }
                    QVals[i] = Arr[i]->AsNumber();
                }
                if (bValidQuat)
                {
                    const FQuat Q(QVals[0], QVals[1], QVals[2], QVals[3]);
                    OutNeutral[Joint] = FBioFrameCoordConvert::NormalizeSafe(Q);
                    bLoadedAny = true;
                }
            }
        }
    }
    return bLoadedAny;
}
