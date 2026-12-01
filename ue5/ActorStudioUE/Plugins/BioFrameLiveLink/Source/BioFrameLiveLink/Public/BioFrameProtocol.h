#pragma once

#include "CoreMinimal.h"
#include "BioFrameProtocol.generated.h"

UENUM(BlueprintType)
enum class EBioFrameStage : uint8
{
    Listening UMETA(DisplayName = "Listening"),
    PreSpeech UMETA(DisplayName = "PreSpeech"),
    Speaking UMETA(DisplayName = "Speaking"),
    PostSpeech UMETA(DisplayName = "PostSpeech")
};

USTRUCT(BlueprintType)
struct BIOFRAMELIVELINK_API FBioFrameClock
{
    GENERATED_BODY()

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Clock")
    int64 SampleIndex = 0;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Clock")
    int32 SampleRate = 24000;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Clock")
    double AudioTimeS = 0.0;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Clock")
    EBioFrameStage Stage = EBioFrameStage::Listening;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Clock")
    FString UtteranceId;
};

USTRUCT(BlueprintType)
struct BIOFRAMELIVELINK_API FBioFrameAffect
{
    GENERATED_BODY()

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Affect")
    float Arousal = 0.20f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Affect")
    float Valence = 0.10f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Affect")
    float Restraint = 0.15f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Affect")
    float BreathPhase = 0.0f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Affect")
    float BreathHz = 0.24f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Affect")
    float NasalInhale = 0.0f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Affect")
    float Vasodilation = 0.02f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Affect")
    float Sweat = 0.0f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Affect")
    float TearWetness = 0.35f;
};

USTRUCT(BlueprintType)
struct BIOFRAMELIVELINK_API FBioFrameTongue
{
    GENERATED_BODY()

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Tongue")
    float TongueDrop = 0.0f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Tongue")
    float TongueTipUp = 0.0f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Tongue")
    float TongueBladeArch = 0.0f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Tongue")
    float TongueBackRetract = 0.0f;
};

USTRUCT(BlueprintType)
struct BIOFRAMELIVELINK_API FBioFrameOrgans
{
    GENERATED_BODY()

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    FVector GazeTargetMm = FVector(0.0, 0.0, 920.0);

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    FVector GazeTargetWorld = FVector(0.0, 1.407577, 1.04512);

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    FVector LeftEyeDir = FVector(0.0, 0.0, 1.0);

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    FVector RightEyeDir = FVector(0.0, 0.0, 1.0);

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    float PupilMm = 3.5f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    float UpperLidL = 0.0f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    float UpperLidR = 0.0f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    float LowerLidL = 0.0f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    float LowerLidR = 0.0f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    float BlinkPulse = 0.0f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    float TearFilm = 0.82f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    FBioFrameTongue Tongue;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    float BilabialSeal = 0.0f;

    /** Signed labial depth corrections, added to the projected L2 pose before curve limiting. */
    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    float UpperLipForward = 0.0f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    float LowerLipForward = 0.0f;

    /** Signed, vowel-conditioned tongue-side aperture during an apical constriction. */
    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    float TongueLateralAperture = 0.0f;

    /** Measured displacement from the speaker's resting tip height relative to the lower incisor. */
    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    float TongueTipHeightMm = 0.0f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Organs")
    bool bHasTongueTipHeight = false;
};

USTRUCT(BlueprintType)
struct BIOFRAMELIVELINK_API FBioFramePacket
{
    GENERATED_BODY()

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame")
    FString Version = TEXT("bioframe.v1");

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame")
    int64 Seq = 0;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame")
    double TimestampMs = 0.0;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame")
    FBioFrameClock Clock;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame")
    FBioFrameAffect L0Affect;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame")
    TMap<FName, FQuat> L1Body;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame")
    TArray<float> L2Face;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame")
    FBioFrameOrgans L3Organs;
};

/**
 * Tracks monotonic sequence IDs across WS/UDP streams:
 * drops stale / out-of-order packets (seq <= LastSeq) unless stream resets cleanly,
 * and records packet-loss gaps.
 */
struct BIOFRAMELIVELINK_API FBioFrameSeqTracker
{
    int64 LastSeq = -1;
    int64 AcceptedPackets = 0;
    int64 StaleDroppedPackets = 0;
    int64 DroppedPackets = 0;

    void Reset()
    {
        LastSeq = -1;
        AcceptedPackets = 0;
        StaleDroppedPackets = 0;
        DroppedPackets = 0;
    }

    bool AcceptSeq(int64 Seq)
    {
        if (Seq < 0)
        {
            ++StaleDroppedPackets;
            return false;
        }
        if (LastSeq < 0)
        {
            LastSeq = Seq;
            ++AcceptedPackets;
            return true;
        }
        // Explicit stream restart detection (new session starts at seq=0 after prior higher seq)
        if (Seq == 0 && LastSeq > 10)
        {
            LastSeq = 0;
            ++AcceptedPackets;
            return true;
        }
        if (Seq <= LastSeq)
        {
            ++StaleDroppedPackets;
            return false;
        }
        if (Seq > LastSeq + 1)
        {
            DroppedPackets += (Seq - LastSeq - 1);
        }
        LastSeq = Seq;
        ++AcceptedPackets;
        return true;
    }
};

class BIOFRAMELIVELINK_API FBioFramePacketParser
{
public:
    static constexpr int32 ExpectedJointCount = 42;
    static constexpr int32 ExpectedFaceCount = 51;
    static constexpr int32 EyeBlinkLeftIndex = 8;
    static constexpr int32 EyeBlinkRightIndex = 9;
    static constexpr int32 UdpMaxBytes = 8192;

    static bool ParseJson(const FString& JsonStr, FBioFramePacket& OutPacket, FString& OutError);

    /**
     * Eyelid Authority Rule:
     * When l3_organs upper/lower lids drive ocular rendering, zero l2_face eyeBlinkLeft ([8])
     * and eyeBlinkRight ([9]) to prevent double-blinking.
     */
    static void ApplyEyelidAuthorityRule(TArray<float>& InOutL2Face, bool bOcularLidsActive);

    static const TArray<FName>& GetCanonicalJointNames();
    static const TArray<FName>& GetCanonicalFaceNames();

    static bool LoadBoneMapJson(const FString& FilePath, TMap<FName, FName>& OutMap);
    static bool LoadNeutralPoseJson(const FString& FilePath, TMap<FName, FQuat>& OutNeutral);
};
