#pragma once

#include "CoreMinimal.h"
#include "Animation/AnimInstance.h"
#include "BioFramePortraitMotion.h"
#include "BioFrameProtocol.h"
#include "LiveLinkTypes.h"
#include "BioFrameAnimInstance.generated.h"

class UMaterialParameterCollection;
struct FBioFrameAnimInstanceProxy;

/** Signed anterior tongue-to-upper-arch clearance measured on the posed portrait mesh, in mm. */
struct FBioFrameTongueClearance
{
    void Load(const FString& MeshPath);
    void ResolveElevation(const FBioFrameTongue& Tongue, float Jaw, float Forward, float Lateral,
        float SideCompensation, float& TipCurve, float& BladeCurve) const;

    void FitSpeechHeight(const FBioFrameTongue& Tongue, float TargetMm, float Jaw, float Forward, float Lateral,
        TMap<FName, float>& Rig) const;
    void SupportLowerIncisors(float Jaw, float Forward, float Lateral, TMap<FName, float>& Rig) const;

    bool bEnabled = false;
    float RestMm = 0, JawOpenMm = 0, JawForwardMm = 0, JawLateralMm = 0;
    float TipUpMm = 0, BladeUpMm = 0, RetractMm = 0, DropMm = 0, JawDropMm = 0, ReserveMm = 0;
    float SideThinMax = 0, SideThickMax = 0, ThinTipGain = 0, ThickTipGain = 0;
    float MaxAdditionalTip = 0, MaxSupportingBlade = 0;
    float SpeechHeightGain = 0, SideThickEnamelLimit = 0, LowerIncisorReserveMm = 0;
};

UCLASS(Blueprintable, Transient)
class BIOFRAMELIVELINK_API UBioFrameAnimInstance : public UAnimInstance
{
    GENERATED_BODY()

public:
    virtual void NativeInitializeAnimation() override;
    virtual void NativeUninitializeAnimation() override;
    virtual void NativeUpdateAnimation(float DeltaSeconds) override;

    /** Consume a BioFrame v1 packet directly (from LiveLink, BridgeActor, or unit tests), enforcing Eyelid Authority & tongue/bilabial constraints. */
    UFUNCTION(BlueprintCallable, Category = "BioFrame")
    void ApplyBioFramePacket(const FBioFramePacket& Packet);

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "BioFrame|LiveLink")
    FLiveLinkSubjectName LiveLinkSubjectName = FLiveLinkSubjectName(TEXT("BioFrameActor"));

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "BioFrame|Ocular")
    bool bOcularLidsActive = true;

    /** Neutral RigLogic controls for the current face, loaded from its project eye-fit section. */
    UPROPERTY(Transient, EditAnywhere, BlueprintReadWrite, Category = "BioFrame|Ocular", meta = (ClampMin = "0.0", ClampMax = "1.0"))
    float RestingEyeRelax = 0.0f;

    UPROPERTY(Transient, EditAnywhere, BlueprintReadWrite, Category = "BioFrame|Ocular", meta = (ClampMin = "0.0", ClampMax = "1.0"))
    float RestingLowerLidUp = 0.0f;

    /** True when the SkeletalMesh bind pose faces +Y (UE glTF Interchange import); false when it faces +X (standard UE/MetaHuman). */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "BioFrame|Retargeting")
    bool bMeshFacesPlusY = true;

    /** Drive skeletal body/neck/head bone rotations on this mesh (enable on Body or monolithic meshes; disable on child MetaHuman FaceMesh that copies pose from Body). */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "BioFrame|Retargeting")
    bool bDriveBodyBones = true;

    /** Drive ARKit / RigLogic facial curves on this mesh (enable on FaceMesh or monolithic meshes; disable on headless BodyMesh). */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "BioFrame|Retargeting")
    bool bDriveFaceCurves = true;

    /** Apply livestream portrait damping & resting A-pose arm stabilization (prevents SMPL-X T-pose arm twisting on MetaHuman). */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "BioFrame|Retargeting")
    bool bPortraitBodyStabilization = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "BioFrame|MPC")
    TObjectPtr<UMaterialParameterCollection> AffectMpc;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "BioFrame|MPC")
    TObjectPtr<UMaterialParameterCollection> OcularMpc;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|State")
    FBioFrameAffect L0Affect;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|State")
    FBioFrameOrgans L3Organs;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|State")
    FBioFrameTongue Tongue4Dof;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|State")
    float BilabialSeal = 0.0f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|State")
    TArray<float> SanitizedArkitFace;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|State")
    FVector GazeTargetUe5Cm = FVector(104.512, 0.0, 140.7577);

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|State")
    float EffectiveJawOpen = 0.0f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|State")
    float EffectiveMouthClose = 0.0f;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|State")
    float AudioSyncErrorMs = 0.0f;

    /** Enforce muscular-hydrostat constant-volume bounds on 4-DOF tongue + bilabial_seal > 0.5 jaw/lip clamping. */
    static void ConstrainTongueAndBilabial(FBioFrameTongue& InOutTongue, float BilabialSeal, float& InOutJawOpen, float& InOutMouthClose);

protected:
    virtual void NativePostEvaluateAnimation() override;
    virtual FAnimInstanceProxy* CreateAnimInstanceProxy() override;
    virtual void DestroyAnimInstanceProxy(FAnimInstanceProxy* InProxy) override;

private:
    friend struct FBioFrameAnimInstanceProxy;

    void EnsureRetargetingTablesLoaded();
    void ComputeCurrentPoseAndCurves(TMap<FName, FQuat>& OutBoneLocalRots, TMap<FName, float>& OutMorphCurves) const;
    void StepSmoothing(float DeltaSeconds, bool bAdvanceBody = true);
    FQuat PortraitEyeSpace() const;

    bool bTablesLoaded = false;
    bool bUsePortraitEyeSpace = false;
    FQuat EyeSpace = FQuat::Identity;
    float GazeEyeRelaxPerDegree = 0.0f;
    float GazeLowerLidUpPerDegree = 0.0f;
    FBioFrameTongueClearance TongueClearance;
    FDelegateHandle LipPoseHandle;
    void UpdateOralLight();
    void UpdateOralFalloff(USkeletalMeshComponent* Mesh, float Width, float Height);
    void RestoreOralFalloff();
    TWeakObjectPtr<class UMaterialInstanceDynamic> OralMaterial;
    float BaseFalloff = 0.f;
    float AppliedFalloff = 0.f;
    bool bRoundedSpeechStage = false;
    void UnbindLipPose();
    bool bHasPacket = false;
    TMap<FName, FName> JointToMetaHumanMap;
    TMap<FName, FQuat> NeutralPoseGltf;
    // Per-SkeletalMesh mapping: SemanticCurveName -> Actual UEnum/Interchange MorphTarget FName
    TMap<FName, TMap<FName, FName>> MeshMorphAliasMap;
    // MetaHuman ARKit PoseAsset mapping: camelCase ARKit curve -> {CTRL_expressions_* / wrinkle curve: weight}
    TMap<FName, TMap<FName, float>> MetaHumanRigLogicPoseMap;
    TMap<FName, FQuat> LatestL1BodyGltf;
    FBioFramePortraitMotion PortraitMotion;
    TMap<FName, FVector> BoneAngularVelocities;
    TMap<FName, FQuat> TargetBoneLocalRots;
    TMap<FName, float> TargetMorphCurves;
    TMap<FName, FQuat> CachedBoneLocalRots;
    TMap<FName, float> CachedMorphCurves;
};
