#if defined(BIOFRAME_STANDALONE_TEST)
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include "../Plugins/BioFrameLiveLink/Source/BioFrameLiveLink/Public/BioFrameCoordConvert.h"

namespace
{
    bool NearlyEqual(double A, double B, double Tol = 1e-6)
    {
        return std::abs(A - B) <= Tol;
    }

    bool QuatNearlyEqual(const FQuat& A, const FQuat& B, double Tol = 1e-6)
    {
        const double Direct = std::abs(A.X - B.X) + std::abs(A.Y - B.Y) + std::abs(A.Z - B.Z) + std::abs(A.W - B.W);
        const double Flipped = std::abs(A.X + B.X) + std::abs(A.Y + B.Y) + std::abs(A.Z + B.Z) + std::abs(A.W + B.W);
        return (Direct < Tol) || (Flipped < Tol);
    }

    struct FStandaloneSeqTracker
    {
        long long LastSeq = -1;
        long long Accepted = 0;
        long long StaleDropped = 0;
        long long Gaps = 0;

        bool Accept(long long Seq)
        {
            if (Seq < 0) { ++StaleDropped; return false; }
            if (LastSeq < 0) { LastSeq = Seq; ++Accepted; return true; }
            if (Seq == 0 && LastSeq > 10) { LastSeq = 0; ++Accepted; return true; }
            if (Seq <= LastSeq) { ++StaleDropped; return false; }
            if (Seq > LastSeq + 1) { Gaps += (Seq - LastSeq - 1); }
            LastSeq = Seq;
            ++Accepted;
            return true;
        }
    };
}

int main()
{
    // 1. GltfPosToUe5Cm & round-trip
    const FVector P(0.25, 1.40, -0.50);
    const FVector Pue = FBioFrameCoordConvert::GltfPosToUe5Cm(P);
    assert(NearlyEqual(Pue.X, -50.0) && NearlyEqual(Pue.Y, -25.0) && NearlyEqual(Pue.Z, 140.0));
    const FVector PBack = FBioFrameCoordConvert::Ue5CmToGltfPos(Pue);
    assert(NearlyEqual(PBack.X, P.X) && NearlyEqual(PBack.Y, P.Y) && NearlyEqual(PBack.Z, P.Z));

    // 2. GltfQuatToUe5 including antipolar & 90-deg rotations
    const FQuat QAnti(0.0, 0.0, 0.0, -1.0);
    const FQuat QAntiUe = FBioFrameCoordConvert::GltfQuatToUe5(QAnti);
    assert(QuatNearlyEqual(QAntiUe, FQuat(0.0, 0.0, 0.0, -1.0)));

    const double S = std::sqrt(0.5);
    const FQuat Q90(0.0, S, 0.0, S);
    const FQuat Q90Ue = FBioFrameCoordConvert::GltfQuatToUe5(Q90);
    assert(NearlyEqual(Q90Ue.X, 0.0) && NearlyEqual(Q90Ue.Y, 0.0) && NearlyEqual(Q90Ue.Z, -S) && NearlyEqual(Q90Ue.W, S));
    const FQuat Q90Back = FBioFrameCoordConvert::Ue5QuatToGltf(Q90Ue);
    assert(QuatNearlyEqual(Q90Back, Q90));

    // 3. ComputeNeutralDeltaGltf
    const FQuat QNeutral(0.0464062446, -0.1153170213, -0.4359267069, 0.8913564670);
    const FQuat DeltaSelf = FBioFrameCoordConvert::ComputeNeutralDeltaGltf(QNeutral, QNeutral);
    assert(QuatNearlyEqual(DeltaSelf, FQuat::Identity));

    // 4. RetargetToTargetBoneLocal rest-world conjugation
    const FQuat RestWorld(0.0, 0.0, S, S);
    const FQuat RestLocal(0.0, 0.0, 0.0, 1.0);
    const FQuat DeltaUe = FBioFrameCoordConvert::GltfQuatToUe5(FQuat(0.1, 0.2, -0.3, 0.9).GetNormalized());
    const FQuat Retargeted = FBioFrameCoordConvert::RetargetToTargetBoneLocal(DeltaUe, RestWorld, RestLocal);
    assert(NearlyEqual(Retargeted.Size(), 1.0));

    // 5. Seq tracker stale drop & gap accounting
    FStandaloneSeqTracker Tracker;
    assert(Tracker.Accept(1));
    assert(!Tracker.Accept(1));
    assert(!Tracker.Accept(0));
    assert(Tracker.Accept(5));
    assert(Tracker.Accepted == 2);
    assert(Tracker.StaleDropped == 2);
    assert(Tracker.Gaps == 3);

    std::cout << "test_bioframe_protocol standalone C++17 checks passed\n";
    return 0;
}

#else
// UE5 Automation Test Suite
#include "CoreMinimal.h"
#include "Misc/AutomationTest.h"
#include "BioFrameCoordConvert.h"
#include "BioFrameProtocol.h"
#include "BioFrameAnimInstance.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FBioFrameProtocolAutomationTest,
    "ActorStudio.BioFrame.ProtocolAndRetargeting",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FBioFrameProtocolAutomationTest::RunTest(const FString& Parameters)
{
    // 1. GltfPosToUe5Cm & round-trip
    const FVector GltfPos(0.25, 1.40, -0.50);
    const FVector UePos = FBioFrameCoordConvert::GltfPosToUe5Cm(GltfPos);
    TestEqual(TEXT("UePos.X"), UePos.X, -50.0, 1e-5);
    TestEqual(TEXT("UePos.Y"), UePos.Y, -25.0, 1e-5);
    TestEqual(TEXT("UePos.Z"), UePos.Z, 140.0, 1e-5);

    const FVector RoundTripPos = FBioFrameCoordConvert::Ue5CmToGltfPos(UePos);
    TestTrue(TEXT("Position round-trip"), RoundTripPos.Equals(GltfPos, 1e-5));

    // 2. GltfQuatToUe5 & neutral delta
    const FQuat Q(0.1, -0.2, 0.3, 0.9);
    const FQuat QNorm = Q.GetNormalized();
    const FQuat QUe = FBioFrameCoordConvert::GltfQuatToUe5(QNorm);
    const FQuat QBack = FBioFrameCoordConvert::Ue5QuatToGltf(QUe);
    TestTrue(TEXT("Quaternion round-trip"), QBack.Equals(QNorm, 1e-5));
    TestTrue(TEXT("Neutral delta self is identity"), FBioFrameCoordConvert::ComputeNeutralDeltaGltf(QNorm, QNorm).Equals(FQuat::Identity, 1e-5));

    // 3. FBioFramePacketParser malformed / wrong-length rejection
    FBioFramePacket Parsed;
    FString Err;
    TestFalse(TEXT("Malformed JSON rejected"), FBioFramePacketParser::ParseJson(TEXT("{bad"), Parsed, Err));

    const FString WrongVersion = TEXT("{\"version\":\"bioframe.v0\",\"seq\":1,\"timestamp_ms\":0}");
    TestFalse(TEXT("Wrong version rejected"), FBioFramePacketParser::ParseJson(WrongVersion, Parsed, Err));

    // Build valid minimal bioframe.v1 payload
    const TArray<FName>& Joints = FBioFramePacketParser::GetCanonicalJointNames();
    TestEqual(TEXT("42 canonical joints"), Joints.Num(), 42);
    FString BodyJson = TEXT("{");
    for (int32 i = 0; i < Joints.Num(); ++i)
    {
        BodyJson += FString::Printf(TEXT("\"%s\":[0,0,0,1]%s"), *Joints[i].ToString(), (i + 1 < Joints.Num()) ? TEXT(",") : TEXT(""));
    }
    BodyJson += TEXT("}");

    FString FaceJson = TEXT("[");
    for (int32 i = 0; i < 51; ++i)
    {
        FaceJson += (i == 8 || i == 9) ? TEXT("0.75") : TEXT("0.0");
        if (i + 1 < 51) { FaceJson += TEXT(","); }
    }
    FaceJson += TEXT("]");

    const FString ValidJson = FString::Printf(
        TEXT("{\"version\":\"bioframe.v1\",\"seq\":7,\"timestamp_ms\":116.7,")
        TEXT("\"clock\":{\"sample_index\":2800,\"sample_rate\":24000,\"audio_time_s\":0.1167,\"stage\":\"speaking\",\"utterance_id\":\"utt1\"},")
        TEXT("\"l0_affect\":{\"arousal\":0.4,\"valence\":0.2,\"restraint\":0.1,\"breath_phase\":1.0,\"breath_hz\":0.25,\"vasodilation\":0.1,\"sweat\":0.05,\"tear_wetness\":0.3},")
        TEXT("\"l1_body\":%s,\"l2_face\":%s,")
        TEXT("\"l3_organs\":{\"gaze_target_mm\":[0,0,920],\"gaze_target_world\":[0,1.4,1.0],\"left_eye_dir\":[0,0,1],\"right_eye_dir\":[0,0,1],")
        TEXT("\"pupil_mm\":3.6,\"upper_lid_l\":0.1,\"upper_lid_r\":0.1,\"lower_lid_l\":0.0,\"lower_lid_r\":0.0,\"blink_pulse\":0.0,\"tear_film\":0.8,")
        TEXT("\"tongue\":{\"tongueDrop\":0.2,\"tongueTipUp\":0.5,\"tongueBladeArch\":0.3,\"tongueBackRetract\":0.1},\"bilabial_seal\":0.9}}"),
        *BodyJson, *FaceJson);

    TestTrue(TEXT("Valid BioFrame v1 parses"), FBioFramePacketParser::ParseJson(ValidJson, Parsed, Err));
    TestEqual(TEXT("Parsed seq"), Parsed.Seq, static_cast<int64>(7));
    TestEqual(TEXT("Parsed 51 face weights"), Parsed.L2Face.Num(), 51);

    // Wrong l2_face length (50 instead of 51)
    FString WrongFaceJson = ValidJson;
    WrongFaceJson.ReplaceInline(TEXT("0.75,0.75,"), TEXT("0.75,"));
    TestFalse(TEXT("50-element l2_face rejected"), FBioFramePacketParser::ParseJson(WrongFaceJson, Parsed, Err));

    // 4. Eyelid Authority Rule
    TArray<float> FaceCopy = Parsed.L2Face;
    FBioFramePacketParser::ApplyEyelidAuthorityRule(FaceCopy, true);
    TestEqual(TEXT("eyeBlinkLeft zeroed"), FaceCopy[8], 0.0f);
    TestEqual(TEXT("eyeBlinkRight zeroed"), FaceCopy[9], 0.0f);

    // 5. FBioFrameSeqTracker
    FBioFrameSeqTracker SeqTracker;
    TestTrue(TEXT("Accept seq 1"), SeqTracker.AcceptSeq(1));
    TestFalse(TEXT("Reject duplicate seq 1"), SeqTracker.AcceptSeq(1));
    TestFalse(TEXT("Reject stale seq 0"), SeqTracker.AcceptSeq(0));
    TestTrue(TEXT("Accept seq 4 with gap"), SeqTracker.AcceptSeq(4));
    TestEqual(TEXT("Gap count == 2"), SeqTracker.DroppedPackets, static_cast<int64>(2));
    TestEqual(TEXT("Stale drop count == 2"), SeqTracker.StaleDroppedPackets, static_cast<int64>(2));

    // 6. 4-DOF tongue hydrostatic & bilabial seal constraints
    FBioFrameTongue Tongue = Parsed.L3Organs.Tongue;
    Tongue.TongueDrop = 0.95f;
    Tongue.TongueTipUp = 0.90f;
    float JawOpen = 0.80f;
    float MouthClose = 0.0f;
    UBioFrameAnimInstance::ConstrainTongueAndBilabial(Tongue, 0.95f, JawOpen, MouthClose);
    TestTrue(TEXT("Hydrostatic drop clamped"), Tongue.TongueDrop <= 1.05f - 0.72f * 0.90f + 1e-4f);
    TestTrue(TEXT("Bilabial jaw clamped <= 0.15"), JawOpen <= 0.15f + 1e-4f);
    TestTrue(TEXT("Bilabial mouthClose raised"), MouthClose >= JawOpen * 0.94f);

    return true;
}
#endif
