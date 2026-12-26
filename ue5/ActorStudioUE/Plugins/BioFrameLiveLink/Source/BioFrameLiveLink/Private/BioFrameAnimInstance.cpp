#include "BioFrameAnimInstance.h"
#include "BioFrameCoordConvert.h"
#include "BioFrameRoundedSpeech.h"
#include "HAL/IConsoleManager.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Animation/AnimInstanceProxy.h"
#include "Animation/AnimNodeBase.h"
#include "BonePose.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Features/IModularFeatures.h"
#include "ILiveLinkClient.h"
#include "Math/SpringMath.h"
#include "Kismet/KismetMaterialLibrary.h"
#include "Materials/MaterialParameterCollection.h"
#include "Misc/FileHelper.h"
#include "Misc/ConfigCacheIni.h"
#include "Misc/Paths.h"
#include "ReferenceSkeleton.h"
#include "Roles/LiveLinkAnimationRole.h"
#include "Roles/LiveLinkAnimationTypes.h"
#include "Dom/JsonObject.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

struct FBioFrameAnimInstanceProxy : public FAnimInstanceProxy
{
public:
    FBioFrameAnimInstanceProxy() = default;
    explicit FBioFrameAnimInstanceProxy(UAnimInstance* Instance)
        : FAnimInstanceProxy(Instance)
    {
    }

    TMap<FName, FQuat> PendingBoneLocalRots;
    TMap<FName, float> PendingCurves;
    bool bHasPoseData = false;

    virtual void PreUpdate(UAnimInstance* InAnimInstance, float DeltaSeconds) override
    {
        FAnimInstanceProxy::PreUpdate(InAnimInstance, DeltaSeconds);
        if (const UBioFrameAnimInstance* BioAnim = Cast<UBioFrameAnimInstance>(InAnimInstance))
        {
            PendingBoneLocalRots = BioAnim->CachedBoneLocalRots;
            PendingCurves = BioAnim->CachedMorphCurves;
            bHasPoseData = BioAnim->bHasPacket || PendingCurves.Num() > 0 || PendingBoneLocalRots.Num() > 0;
        }
    }

    virtual bool Evaluate(FPoseContext& Output) override
    {
        Output.ResetToRefPose();
        if (!bHasPoseData)
        {
            return true;
        }

        const FBoneContainer& BoneContainer = Output.Pose.GetBoneContainer();
        if (PendingBoneLocalRots.Num() > 0)
        {
            for (const TPair<FName, FQuat>& Pair : PendingBoneLocalRots)
            {
                const int32 MeshBoneIndex = BoneContainer.GetPoseBoneIndexForBoneName(Pair.Key);
                if (MeshBoneIndex != INDEX_NONE)
                {
                    const FCompactPoseBoneIndex CompactIdx = BoneContainer.MakeCompactPoseIndex(FMeshPoseBoneIndex(MeshBoneIndex));
                    if (CompactIdx.IsValid())
                    {
                        Output.Pose[CompactIdx].SetRotation(Pair.Value.GetNormalized());
                    }
                }
            }
        }

        if (PendingCurves.Num() > 0)
        {
            for (const TPair<FName, float>& CurvePair : PendingCurves)
            {
                Output.Curve.Set(CurvePair.Key, CurvePair.Value);
            }
        }

        return true;
    }
};

FAnimInstanceProxy* UBioFrameAnimInstance::CreateAnimInstanceProxy()
{
    return new FBioFrameAnimInstanceProxy(this);
}

void UBioFrameAnimInstance::DestroyAnimInstanceProxy(FAnimInstanceProxy* InProxy)
{
    delete InProxy;
}

void UBioFrameAnimInstance::EnsureRetargetingTablesLoaded()
{
    if (bTablesLoaded)
    {
        return;
    }
    bTablesLoaded = true;
    const FString BoneMapPath = FPaths::Combine(FPaths::ProjectPluginsDir(), TEXT("BioFrameLiveLink/Config/BioFrameBoneMap.json"));
    FBioFramePacketParser::LoadBoneMapJson(BoneMapPath, JointToMetaHumanMap);

    const FString NeutralPath = FPaths::ConvertRelativePathToFull(FPaths::Combine(FPaths::ProjectDir(), TEXT("../../web/neutral.json")));
    FBioFramePacketParser::LoadNeutralPoseJson(NeutralPath, NeutralPoseGltf);

    const FString MorphMapPath = FPaths::Combine(FPaths::ProjectConfigDir(), TEXT("DetailedActorMorphMap.json"));
    FString MorphJsonStr;
    if (FFileHelper::LoadFileToString(MorphJsonStr, *MorphMapPath))
    {
        TSharedPtr<FJsonObject> RootObj;
        const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(MorphJsonStr);
        if (FJsonSerializer::Deserialize(Reader, RootObj) && RootObj.IsValid())
        {
            const TSharedPtr<FJsonObject>* MeshesObj = nullptr;
            if (RootObj->TryGetObjectField(TEXT("meshes"), MeshesObj) && MeshesObj && MeshesObj->IsValid())
            {
                for (const TPair<FString, TSharedPtr<FJsonValue>>& MeshPair : (*MeshesObj)->Values)
                {
                    if (MeshPair.Value.IsValid() && MeshPair.Value->Type == EJson::Object)
                    {
                        TMap<FName, FName> PerMesh;
                        const TSharedPtr<FJsonObject> PerObj = MeshPair.Value->AsObject();
                        for (const TPair<FString, TSharedPtr<FJsonValue>>& MorphPair : PerObj->Values)
                        {
                            FString TargetStr;
                            if (MorphPair.Value.IsValid() && MorphPair.Value->TryGetString(TargetStr))
                            {
                                PerMesh.Add(FName(*MorphPair.Key), FName(*TargetStr));
                            }
                        }
                        MeshMorphAliasMap.Add(FName(*MeshPair.Key), MoveTemp(PerMesh));
                    }
                }
            }
        }
    }

    const FString RigLogicMapPath = FPaths::Combine(FPaths::ProjectConfigDir(), TEXT("MetaHumanRigLogicMap.json"));
    FString RigLogicJsonStr;
    if (FFileHelper::LoadFileToString(RigLogicJsonStr, *RigLogicMapPath))
    {
        TSharedPtr<FJsonObject> RigRoot;
        const TSharedRef<TJsonReader<>> RigReader = TJsonReaderFactory<>::Create(RigLogicJsonStr);
        if (FJsonSerializer::Deserialize(RigReader, RigRoot) && RigRoot.IsValid())
        {
            const TSharedPtr<FJsonObject>* PosesObj = nullptr;
            if (RigRoot->TryGetObjectField(TEXT("poses"), PosesObj) && PosesObj && PosesObj->IsValid())
            {
                for (const TPair<FString, TSharedPtr<FJsonValue>>& PosePair : (*PosesObj)->Values)
                {
                    if (PosePair.Value.IsValid() && PosePair.Value->Type == EJson::Object)
                    {
                        TMap<FName, float> SparseWeights;
                        const TSharedPtr<FJsonObject> SparseObj = PosePair.Value->AsObject();
                        for (const TPair<FString, TSharedPtr<FJsonValue>>& CurvePair : SparseObj->Values)
                        {
                            double W = 0.0;
                            if (CurvePair.Key.StartsWith(TEXT("CTRL_expressions_")) && CurvePair.Value.IsValid()
                                && CurvePair.Value->TryGetNumber(W) && FMath::Abs(W) > 1e-4)
                            {
                                SparseWeights.Add(FName(*CurvePair.Key), static_cast<float>(W));
                            }
                        }
                        if (SparseWeights.Num() > 0)
                        {
                            MetaHumanRigLogicPoseMap.Add(FName(*PosePair.Key), MoveTemp(SparseWeights));
                        }
                    }
                }
            }
        }
    }
}

void FBioFrameTongueClearance::Load(const FString& MeshPath)
{
    const FString Section = TEXT("BioFrame.PortraitTongue ") + MeshPath;
    bEnabled = false;
    SpeechHeightGain = 0.f;
    if (!GConfig || !GConfig->GetFloat(*Section, TEXT("RestMm"), RestMm, GGameIni))
    {
        return;
    }
    auto Read = [&Section](const TCHAR* Key, float& Value)
    {
        return GConfig->GetFloat(*Section, Key, Value, GGameIni) && FMath::IsFinite(Value) && Value >= 0.0f;
    };
    bEnabled = FMath::IsFinite(RestMm) && RestMm > 0.0f &&
        Read(TEXT("JawOpenMm"), JawOpenMm) && Read(TEXT("JawForwardMm"), JawForwardMm) &&
        Read(TEXT("JawLateralMm"), JawLateralMm) && Read(TEXT("TipUpMm"), TipUpMm) &&
        Read(TEXT("BladeUpMm"), BladeUpMm) && Read(TEXT("RetractMm"), RetractMm) &&
        Read(TEXT("DropMm"), DropMm) && Read(TEXT("JawDropMm"), JawDropMm) && Read(TEXT("ReserveMm"), ReserveMm);
    auto ReadUnit = [&Read](const TCHAR* Key)
    {
        float Value = 0.0f;
        return Read(Key, Value) ? FMath::Min(Value, 1.0f) : 0.0f;
    };
    SideThinMax = ReadUnit(TEXT("SideThinMax"));
    SideThickMax = ReadUnit(TEXT("SideThickMax"));
    ThinTipGain = ReadUnit(TEXT("ThinTipGain"));
    ThickTipGain = ReadUnit(TEXT("ThickTipGain"));
    MaxAdditionalTip = ReadUnit(TEXT("MaxAdditionalTip"));
    MaxSupportingBlade = ReadUnit(TEXT("MaxSupportingBlade"));
    SpeechHeightGain = ReadUnit(TEXT("SpeechHeightGain"));
    SideThickEnamelLimit = ReadUnit(TEXT("SideThickEnamelLimit"));
    LowerIncisorReserveMm = ReadUnit(TEXT("LowerIncisorReserveMm"));
}

void FBioFrameTongueClearance::ResolveElevation(const FBioFrameTongue& Tongue, float Jaw, float Forward, float Lateral,
    float SideCompensation, float& TipCurve, float& BladeCurve) const
{
    constexpr float TipScale = 0.50f;
    constexpr float BladeScale = 0.35f;
    TipCurve = TipScale * Tongue.TongueTipUp + SideCompensation;
    BladeCurve = BladeScale * Tongue.TongueBladeArch;
    const float Lift = TipUpMm * Tongue.TongueTipUp + BladeUpMm * Tongue.TongueBladeArch;
    if (!bEnabled || Lift <= UE_SMALL_NUMBER)
    {
        return;
    }
    const float Gap = RestMm + JawOpenMm * Jaw - JawForwardMm * Forward - JawLateralMm * FMath::Abs(Lateral)
        + RetractMm * Tongue.TongueBackRetract + (DropMm + JawDropMm * Jaw) * Tongue.TongueDrop;
    const float Available = FMath::Max(0.0f, Gap - ReserveMm);
    // Smooth minimum around contact. The derivative joins the free trajectory and the ceiling continuously.
    const float Knee = FMath::Min(ReserveMm, Available);
    const float Blend = Knee > UE_SMALL_NUMBER ? FMath::Max(0.0f, 1.0f - FMath::Abs(Lift - Available) / Knee) : 0.0f;
    const float Allowed = FMath::Min(Lift, Available) - 0.25f * Knee * Blend * Blend;
    const float Gain = FMath::Clamp(Allowed / Lift, 0.0f, 1.0f);
    TipCurve *= Gain;
    BladeCurve *= Gain;

    // A high apical gesture can recruit the blade as the jaw opens. Spend only
    // clearance left by the base pose and its lateral shaping, in measured mm.
    if (TipUpMm <= UE_SMALL_NUMBER || BladeUpMm <= UE_SMALL_NUMBER)
    {
        return;
    }
    // An arched, retracted or lowered tongue body may coexist with a raised tip
    // during speech. Preserve those independently commanded shapes.
    const float BodyGesture = FMath::Max3(Tongue.TongueBladeArch, Tongue.TongueBackRetract, Tongue.TongueDrop);
    const float HighTip = FMath::SmoothStep(0.65f, 1.0f, Tongue.TongueTipUp)
        * FMath::SmoothStep(0.35f, 0.80f, Tongue.TongueTipUp - BodyGesture);
    const float TipMmPerCurve = TipUpMm / TipScale;
    const float BladeMmPerCurve = BladeUpMm / BladeScale;
    const float Spare = FMath::Max(0.0f, Available - Lift - SideCompensation * TipMmPerCurve);
    const float Budget = HighTip * Spare * FMath::SmoothStep(0.0f, FMath::Max(ReserveMm, UE_SMALL_NUMBER), Spare);
    const float ExtraTip = FMath::Min3(MaxAdditionalTip * HighTip, 1.0f - TipCurve, Budget / TipMmPerCurve);
    TipCurve += ExtraTip;
    const float Remaining = FMath::Max(0.0f, Budget - ExtraTip * TipMmPerCurve);
    BladeCurve += FMath::Min3(MaxSupportingBlade * HighTip, 0.82f - BladeCurve, Remaining / BladeMmPerCurve);
}

// Coefficients are mm per native RigLogic unit, measured on this opt-in portrait
// 10 mm behind the tongue apex relative to the paired lower central incisors.
void FBioFrameTongueClearance::FitSpeechHeight(const FBioFrameTongue& Tongue, float TargetMm, float Jaw, float Forward,
    float Lateral, TMap<FName, float>& Rig) const
{
    const float Tip = Rig.FindRef(TEXT("CTRL_expressions_tongueTipUp"));
    const float Blade = Rig.FindRef(TEXT("CTRL_expressions_tongueUp"));
    const float Back = Rig.FindRef(TEXT("CTRL_expressions_tongueIn"));
    const float Drop = Rig.FindRef(TEXT("CTRL_expressions_tongueDown"));
    const float Thin = Rig.FindRef(TEXT("CTRL_expressions_tongueThin"));
    const float Thick = Rig.FindRef(TEXT("CTRL_expressions_tongueThick"));
    const float NativeJaw = Rig.FindRef(TEXT("CTRL_expressions_jawOpen"));
    constexpr float BladeTravel = 15.77f, BackTravel = 7.20f, DropTravel = 4.21f, PressTravel = 15.1f;
    const float Displacement = 2.74f*Tip + BladeTravel*Blade - BackTravel*Back - DropTravel*Drop
        - 3.42f*Thin + 2.78f*Thick + 4.86f*NativeJaw;
    const float Error = SpeechHeightGain * (.75f * FMath::Clamp(TargetMm, -8.f, 8.f) - Displacement);
    const float RoofRoom = RestMm + JawOpenMm*Jaw - JawForwardMm*Forward - JawLateralMm*FMath::Abs(Lateral)
        + RetractMm*Tongue.TongueBackRetract + (DropMm + JawDropMm*Jaw)*Tongue.TongueDrop
        - (TipUpMm / 0.50f)*Tip - (BladeUpMm / 0.35f)*Blade;
    // Retain an established apical constriction independently of which native controls produced it.
    const float Opening = FMath::SmoothStep(2.40f, 7.f, RoofRoom);
    if (Error > 0.f)
    {
        // The roof and the anterior teeth each constrain the press gesture.
        const float DentalRoom = 1.1f + 15.f*Jaw - 4.6f*Thick - 9.f*Tip - 16.f*Blade;
        const float Limit = FMath::Clamp(FMath::Min(RoofRoom - .90f, DentalRoom) / 18.f, 0.f, .20f);
        Rig.Add(TEXT("CTRL_expressions_tonguePress"), Opening * FMath::Min(Error / PressTravel, Limit));
        return;
    }

    // Preserve the distal seal during a tight apical closure. Relax the arch first.
    const float Contact = FMath::SmoothStep(.58f, .96f, Tongue.TongueTipUp) * (1.f - FMath::SmoothStep(.70f, 3.3f, RoofRoom));
    const float Lower = -Error * (1.f - .93f*Contact);
    const float Release = FMath::Min(.78f*Blade, Lower / BladeTravel);
    const float Remaining = FMath::Max(0.f, Lower - BladeTravel*Release);
    // Simultaneous thickening and depression already occupy the lower tooth envelope.
    // Taper additional downward travel continuously as that envelope fills.
    const float LowerOpening = Opening * (1.f - FMath::SmoothStep(.065f, .10f, Drop + .55f*Thick));
    const float NewBlade = Blade - Release;
    const float Pull = FMath::Min3(.18f, FMath::Max(0.f, .45f - Back), Remaining / BackTravel);
    const float NewBack = Back + Pull;
    const float Depress = FMath::Max(0.f, Remaining - Pull*BackTravel);
    Rig.Add(TEXT("CTRL_expressions_tongueIn"), Back + LowerOpening*Pull);
    const float FloorRoom = FMath::Max(0.f, .115f - .60f*NewBack - .45f*Thick + .30f*NewBlade - Drop);
    Rig.Add(TEXT("CTRL_expressions_tongueUp"), Blade - LowerOpening*Release);
    Rig.Add(TEXT("CTRL_expressions_tongueDown"), Drop + LowerOpening*FMath::Min(Depress / DropTravel, FloorRoom));
}

namespace
{
    TAutoConsoleVariable<int32> CVarIncisorEdge(
        TEXT("a.BioFrame.IncisorEdge"), 1,
        TEXT("Reserve space for the side edges of the calibrated lower incisors during tongue retraction."));
}

void FBioFrameTongueClearance::SupportLowerIncisors(float Jaw, float Forward, float Lateral, TMap<FName, float>& Rig) const
{
    if (!bEnabled || LowerIncisorReserveMm <= 0.f)
    {
        return;
    }
    const float Tip = Rig.FindRef(TEXT("CTRL_expressions_tongueTipUp"));
    const float Blade = Rig.FindRef(TEXT("CTRL_expressions_tongueUp"));
    const float Press = Rig.FindRef(TEXT("CTRL_expressions_tonguePress"));
    // Millimetres from the ventral tongue to this portrait's inner incisal surface.
    // Use the final controls, including signed speech height and lateral shaping.
    constexpr float BladeTravelMm = 19.21f;
    const float Clearance = .45f + 5.91f*Tip + BladeTravelMm*Blade + 14.43f*Press
        - 1.18f*Rig.FindRef(TEXT("CTRL_expressions_tongueIn")) - 1.57f*Rig.FindRef(TEXT("CTRL_expressions_tongueDown"))
        + .55f*Rig.FindRef(TEXT("CTRL_expressions_tongueThin")) - 1.82f*Rig.FindRef(TEXT("CTRL_expressions_tongueThick"));
    // The inward-facing probes miss the nearly sideways crown edges. On this rig,
    // deep retraction can still catch those edges with positive inner clearance.
    // Blend an extra margin into the existing blade solve. The roof limit below
    // stays authoritative and there is no extra lift for a tongue at rest.
    const float Edge = CVarIncisorEdge.GetValueOnAnyThread() ?
        BioFrameRoundedSpeech::EdgeMargin(Rig.FindRef(TEXT("CTRL_expressions_tongueIn")),
            Rig.FindRef(TEXT("CTRL_expressions_tongueThin"))) : 0.f;
    const float Need = LowerIncisorReserveMm + Edge - Clearance;
    if (Need <= 0.f)
    {
        return;
    }
    const float RoofPerBlade = BladeUpMm / .35f;
    const float RoofRoom = RestMm + JawOpenMm*Jaw - JawForwardMm*Forward - JawLateralMm*FMath::Abs(Lateral)
        - ReserveMm - (TipUpMm / .50f)*Tip - RoofPerBlade*Blade - 18.f*Press;
    const float Support = FMath::Min3(.08f, Need * FMath::SmoothStep(0.f, .05f, Need) / BladeTravelMm,
        FMath::Max(0.f, RoofRoom) / FMath::Max(RoofPerBlade, UE_SMALL_NUMBER));
    Rig.Add(TEXT("CTRL_expressions_tongueUp"), Blade + Support);
}

void UBioFrameAnimInstance::NativeInitializeAnimation()
{
    Super::NativeInitializeAnimation();
    PortraitMotion = FBioFramePortraitMotion();
    BoneAngularVelocities.Reset();
    bUsePortraitEyeSpace = false;
    EyeSpace = FQuat::Identity;
    RestingEyeRelax = 0.0f;
    RestingLowerLidUp = 0.0f;
    GazeEyeRelaxPerDegree = 0.0f;
    GazeLowerLidUpPerDegree = 0.0f;
    UnbindLipPose();
    USkeletalMeshComponent* MeshComponent = GetSkelMeshComponent();
    const USkeletalMesh* Mesh = MeshComponent ? MeshComponent->GetSkeletalMeshAsset() : nullptr;
    TongueClearance.Load(Mesh ? Mesh->GetPathName() : FString());
    if (TongueClearance.bEnabled && MeshComponent && GetWorld() && GetWorld()->IsGameWorld()
        && MeshComponent->GetBoneIndex(TEXT("FACIAL_C_LipUpper")) != INDEX_NONE
        && MeshComponent->GetBoneIndex(TEXT("FACIAL_C_LipLower")) != INDEX_NONE)
    {
        LipPoseHandle = MeshComponent->RegisterOnBoneTransformsFinalizedDelegate(
            FOnBoneTransformsFinalizedMultiCast::FDelegate::CreateUObject(this, &UBioFrameAnimInstance::UpdateOralLight));
    }
    if (GConfig && Mesh)
    {
        const FString Section = TEXT("BioFrame.PortraitEyes ") + Mesh->GetPathName();
        GConfig->GetBool(*Section, TEXT("FollowStabilizedHead"), bUsePortraitEyeSpace, GGameIni);
        GConfig->GetFloat(*Section, TEXT("RestingEyeRelax"), RestingEyeRelax, GGameIni);
        GConfig->GetFloat(*Section, TEXT("RestingLowerLidUp"), RestingLowerLidUp, GGameIni);
        GConfig->GetFloat(*Section, TEXT("GazeEyeRelaxPerDegree"), GazeEyeRelaxPerDegree, GGameIni);
        GConfig->GetFloat(*Section, TEXT("GazeLowerLidUpPerDegree"), GazeLowerLidUpPerDegree, GGameIni);
    }
    SanitizedArkitFace.Init(0.0f, FBioFramePacketParser::ExpectedFaceCount);
    EnsureRetargetingTablesLoaded();
}

namespace
{
    TAutoConsoleVariable<int32> CVarPortraitGaze(
        TEXT("a.BioFrame.PortraitGaze"), 1,
        TEXT("Transport both eye rays through the rendered head pose on calibrated portraits."));
    TAutoConsoleVariable<int32> CVarRoundedSpeech(
        TEXT("a.BioFrame.RoundedSpeech"), 1,
        TEXT("Balance lower incisor coverage and aperture during rounded speech on calibrated faces."));
    TAutoConsoleVariable<int32> CVarRoundedLight(
        TEXT("a.BioFrame.RoundedLight"), 1,
        TEXT("Use the finalized rounded lip aperture for oral light attenuation."));
}

void UBioFrameAnimInstance::RestoreOralFalloff()
{
    if (UMaterialInstanceDynamic* Material = OralMaterial.Get())
    {
        if (FMath::IsNearlyEqual(Material->K2_GetScalarParameterValue(TEXT("OralLightFalloff")), AppliedFalloff))
        {
            Material->SetScalarParameterValue(TEXT("OralLightFalloff"), BaseFalloff);
        }
    }
    OralMaterial.Reset();
}

void UBioFrameAnimInstance::UpdateOralFalloff(USkeletalMeshComponent* Mesh, float Width, float Height)
{
    const float Round = FMath::Max(CachedMorphCurves.FindRef(TEXT("mouthPucker")),
                                   CachedMorphCurves.FindRef(TEXT("mouthFunnel")));
    if (Round <= .18f || !bRoundedSpeechStage || !bDriveFaceCurves || !CVarRoundedLight.GetValueOnGameThread())
    {
        RestoreOralFalloff();
        return;
    }
    static const FName Slot(TEXT("teeth_shader_shader")), Param(TEXT("OralLightFalloff"));
    // Updating the vector parameters above has already instanced the active material.
    UMaterialInstanceDynamic* Material = Cast<UMaterialInstanceDynamic>(Mesh->GetMaterialByName(Slot));
    if (Material != OralMaterial.Get())
    {
        RestoreOralFalloff();
    }
    if (!Material)
    {
        return;
    }

    // Do not feed last frame's gain back into itself. Respect live artist edits,
    // including a disabled (zero) material, and release the override at rest.
    const float Current = Material->K2_GetScalarParameterValue(Param);
    if (!OralMaterial.IsValid() || !FMath::IsNearlyEqual(Current, AppliedFalloff))
    {
        OralMaterial = Material;
        BaseFalloff = Current;
    }
    AppliedFalloff = BioFrameRoundedSpeech::Falloff(BaseFalloff, Round, Width, Height);
    if (!FMath::IsNearlyEqual(Current, AppliedFalloff))
    {
        Material->SetScalarParameterValue(Param, AppliedFalloff);
    }
}

void UBioFrameAnimInstance::UnbindLipPose()
{
    RestoreOralFalloff();
    bRoundedSpeechStage = false;
    if (LipPoseHandle.IsValid())
    {
        if (USkeletalMeshComponent* Mesh = GetSkelMeshComponent())
        {
            Mesh->UnregisterOnBoneTransformsFinalizedDelegate(LipPoseHandle);
        }
        LipPoseHandle.Reset();
    }
}

void UBioFrameAnimInstance::NativeUninitializeAnimation()
{
    UnbindLipPose();
    Super::NativeUninitializeAnimation();
}

void UBioFrameAnimInstance::UpdateOralLight()
{
    // The finalized lip joints include RigLogic, pucker and lip projection.
    // Both positions and shader surface points are in world centimetres.
    if (USkeletalMeshComponent* Mesh = GetSkelMeshComponent())
    {
        static const FName Upper(TEXT("FACIAL_C_LipUpper")), Lower(TEXT("FACIAL_C_LipLower"));
        static const FName UpperParam(TEXT("OralUpperCenter")), LowerParam(TEXT("OralLowerCenter"));
        const FVector U = Mesh->GetSocketLocation(Upper), D = Mesh->GetSocketLocation(Lower);
        Mesh->SetVectorParameterValueOnMaterials(UpperParam, U);
        Mesh->SetVectorParameterValueOnMaterials(LowerParam, D);
        // The mouth aperture and mandibular depth must use the same finalized pose.
        static const FName Left(TEXT("FACIAL_L_LipCorner")), Right(TEXT("FACIAL_R_LipCorner"));
        static const FName Arch(TEXT("FACIAL_C_TeethLower"));
        static const FName LeftParam(TEXT("OralLeftCorner")), RightParam(TEXT("OralRightCorner"));
        static const FName ArchParam(TEXT("OralLowerArch"));
        if (Mesh->GetBoneIndex(Left) != INDEX_NONE && Mesh->GetBoneIndex(Right) != INDEX_NONE
            && Mesh->GetBoneIndex(Arch) != INDEX_NONE)
        {
            const FVector L = Mesh->GetSocketLocation(Left), R = Mesh->GetSocketLocation(Right);
            Mesh->SetVectorParameterValueOnMaterials(LeftParam, L);
            Mesh->SetVectorParameterValueOnMaterials(RightParam, R);
            Mesh->SetVectorParameterValueOnMaterials(ArchParam, Mesh->GetSocketLocation(Arch));
            const FTransform& Frame = Mesh->GetComponentTransform();
            UpdateOralFalloff(Mesh, static_cast<float>(Frame.InverseTransformVector(L - R).Size()),
                static_cast<float>(Frame.InverseTransformVector(U - D).Size()));
        }
        else
        {
            RestoreOralFalloff();
        }
    }
}

void UBioFrameAnimInstance::ConstrainTongueAndBilabial(
    FBioFrameTongue& InOutTongue,
    float BilabialSeal,
    float& InOutJawOpen,
    float& InOutMouthClose)
{
    InOutTongue.TongueDrop = FMath::Clamp(InOutTongue.TongueDrop, 0.0f, 1.0f);
    InOutTongue.TongueTipUp = FMath::Clamp(InOutTongue.TongueTipUp, 0.0f, 1.0f);
    InOutTongue.TongueBladeArch = FMath::Clamp(InOutTongue.TongueBladeArch, 0.0f, 1.0f);
    InOutTongue.TongueBackRetract = FMath::Clamp(InOutTongue.TongueBackRetract, 0.0f, 1.0f);

    // Muscular-hydrostat constant-volume conservation (mirrors runtime/phonetics.py::_hydrostat_constrain)
    const float Elev = FMath::Max(InOutTongue.TongueTipUp, InOutTongue.TongueBladeArch);
    InOutTongue.TongueDrop = FMath::Clamp(FMath::Min(InOutTongue.TongueDrop, 1.05f - 0.72f * Elev), 0.0f, 1.0f);

    const float BodySum = InOutTongue.TongueBladeArch + InOutTongue.TongueBackRetract;
    if (BodySum > 1.15f)
    {
        const float Scale = 1.15f / BodySum;
        InOutTongue.TongueBladeArch = FMath::Clamp(InOutTongue.TongueBladeArch * Scale, 0.0f, 1.0f);
        InOutTongue.TongueBackRetract = FMath::Clamp(InOutTongue.TongueBackRetract * Scale, 0.0f, 1.0f);
    }

    // Bilabial seal constraint (b/p/m): threshold 0.5 clamps jawOpen <= 0.15 and enforces lip closure
    const float Sb = FMath::Clamp(BilabialSeal, 0.0f, 1.0f);
    if (Sb > 0.5f)
    {
        InOutJawOpen = FMath::Min(InOutJawOpen, 0.15f);
        const float SealTarget = InOutJawOpen * (0.94f + 0.14f * Sb) + 0.025f * Sb;
        InOutMouthClose = FMath::Clamp(FMath::Max(InOutMouthClose, SealTarget), 0.0f, 1.0f);
    }
}

FQuat UBioFrameAnimInstance::PortraitEyeSpace() const
{
    if (!bUsePortraitEyeSpace || bDriveBodyBones || !bDriveFaceCurves || !bPortraitBodyStabilization
        || !IsInGameThread() || !CVarPortraitGaze.GetValueOnGameThread())
    {
        return FQuat::Identity;
    }
    // Only the calibrated child face copies this pose. A detached face,
    // standalone skeleton or stream without a head keeps its own directions.
    const USkeletalMeshComponent* Face = GetSkelMeshComponent();
    const USkeletalMeshComponent* Body = Face ? Cast<USkeletalMeshComponent>(Face->GetAttachParent()) : nullptr;
    const UBioFrameAnimInstance* Driver = Body ? Cast<UBioFrameAnimInstance>(Body->GetAnimInstance()) : nullptr;
    const USkeletalMesh* Mesh = Body ? Body->GetSkeletalMeshAsset() : nullptr;
    const FQuat* Input = LatestL1BodyGltf.Find(TEXT("Head"));
    if (!Mesh || !Input || !Driver || !Driver->bDriveBodyBones || !Driver->bPortraitBodyStabilization)
    {
        return FQuat::Identity;
    }
    const FReferenceSkeleton& Skeleton = Mesh->GetRefSkeleton();
    static const FName Head(TEXT("head"));
    const int32 Bone = Skeleton.FindBoneIndex(Head);
    if (Bone == INDEX_NONE || !Body->GetComponentSpaceTransforms().IsValidIndex(Bone))
    {
        return FQuat::Identity;
    }
    const TArray<FTransform>& Bind = Skeleton.GetRefBonePose();
    FQuat Rest = FQuat::Identity;
    for (int32 Index = Bone; Index != INDEX_NONE; Index = Skeleton.GetParentIndex(Index))
    {
        Rest = Bind[Index].GetRotation() * Rest;
    }
    const FQuat* Neutral = Driver->NeutralPoseGltf.Find(TEXT("Head"));
    const FQuat Delta = FBioFrameCoordConvert::ComputeNeutralDeltaGltf(*Input, Neutral ? *Neutral : FQuat::Identity);
    return FBioFramePortraitMotion::EyeSpaceDelta(Delta, Rest.GetNormalized(),
        Body->GetComponentSpaceTransforms()[Bone].GetRotation(), Driver->bMeshFacesPlusY);
}

void UBioFrameAnimInstance::ComputeCurrentPoseAndCurves(TMap<FName, FQuat>& OutBoneLocalRots, TMap<FName, float>& OutMorphCurves) const
{
    OutBoneLocalRots.Reset();
    OutMorphCurves.Reset();

    if (bDriveFaceCurves)
    {
        // 1. Facial ARKit curves + Eyelid Authority physiological lids + Gaze + Pupil + 4-DOF Tongue
        const TArray<FName>& FaceNames = FBioFramePacketParser::GetCanonicalFaceNames();
        const int32 NumFace = FMath::Min(FaceNames.Num(), SanitizedArkitFace.Num());
        for (int32 i = 0; i < NumFace; ++i)
        {
            OutMorphCurves.Add(FaceNames[i], FMath::Clamp(SanitizedArkitFace[i], 0.0f, 1.0f));
        }

        if (bOcularLidsActive)
        {
            // Each upper lid carries its own closure trajectory. The shared pulse drives the tear-film wipe.
            const float BlinkL = FMath::Clamp(L3Organs.UpperLidL, 0.0f, 1.0f);
            const float BlinkR = FMath::Clamp(L3Organs.UpperLidR, 0.0f, 1.0f);
            OutMorphCurves.Add(TEXT("eyeBlinkLeft"), BlinkL);
            OutMorphCurves.Add(TEXT("eyeBlinkRight"), BlinkR);

            // Cheek lift supports the lower lid. Avoid narrowing a widening or closing eye twice.
            auto Squint = [&](int32 Side, float Blink, float Lower)
            {
                if (!SanitizedArkitFace.IsValidIndex(20 + Side))
                {
                    return FMath::Clamp(Lower * .35f, 0.f, .65f);
                }
                const float Cheek = SanitizedArkitFace[6 + Side];
                const float Room = (1.f - Blink) * (1.f - SanitizedArkitFace[20 + Side]);
                const float Active = Room * (.74f * SanitizedArkitFace[18 + Side] + .21f * Cheek);
                return FMath::Clamp(FMath::Max(Active, Lower * .35f), 0.f, .65f);
            };
            const float SquintL = Squint(0, BlinkL, L3Organs.LowerLidL);
            const float SquintR = Squint(1, BlinkR, L3Organs.LowerLidR);
            OutMorphCurves.Add(TEXT("eyeSquintLeft"), SquintL);
            OutMorphCurves.Add(TEXT("eyeSquintRight"), SquintR);
        }

        // Gaze direction in glTF (+X left, +Y up, +Z forward) -> natural conversational eyeLook* range
        auto ApplyEyeGazeCurves = [&OutMorphCurves](const FVector& EyeDirGltf, bool bIsLeft)
        {
            const FVector D = EyeDirGltf.GetSafeNormal();
            const float YawDeg = FMath::RadiansToDegrees(FMath::Atan2(D.X, FMath::Max(0.15, D.Z)));
            const float PitchDeg = FMath::RadiansToDegrees(FMath::Asin(FMath::Clamp(D.Y, -0.85, 0.85)));
            const float NormYaw = FMath::Clamp(YawDeg / 34.0f, -0.65f, 0.65f);
            const float NormPitch = FMath::Clamp(PitchDeg / 28.0f, -0.55f, 0.55f);

            if (bIsLeft)
            {
                OutMorphCurves.Add(TEXT("eyeLookOutLeft"), FMath::Max(0.0f, NormYaw));
                OutMorphCurves.Add(TEXT("eyeLookInLeft"), FMath::Max(0.0f, -NormYaw));
                OutMorphCurves.Add(TEXT("eyeLookUpLeft"), FMath::Max(0.0f, NormPitch));
                OutMorphCurves.Add(TEXT("eyeLookDownLeft"), FMath::Max(0.0f, -NormPitch));
            }
            else
            {
                OutMorphCurves.Add(TEXT("eyeLookInRight"), FMath::Max(0.0f, NormYaw));
                OutMorphCurves.Add(TEXT("eyeLookOutRight"), FMath::Max(0.0f, -NormYaw));
                OutMorphCurves.Add(TEXT("eyeLookUpRight"), FMath::Max(0.0f, NormPitch));
                OutMorphCurves.Add(TEXT("eyeLookDownRight"), FMath::Max(0.0f, -NormPitch));
            }
            return PitchDeg;
        };
        const float LeftPitchDeg = ApplyEyeGazeCurves(EyeSpace.RotateVector(L3Organs.LeftEyeDir), true);
        const float RightPitchDeg = ApplyEyeGazeCurves(EyeSpace.RotateVector(L3Organs.RightEyeDir), false);

        // Pupil dilation morphs (DetailedActor supports pupilDilateLeft/Right in [0, 1])
        const float PupilDilate = FMath::Clamp((L3Organs.PupilMm - 2.2f) / 3.4f, 0.0f, 1.0f);
        OutMorphCurves.Add(TEXT("pupilDilateLeft"), PupilDilate);
        OutMorphCurves.Add(TEXT("pupilDilateRight"), PupilDilate);

        // 4-DOF Hydrostatic Tongue curves -> DetailedActor channels (keep tongueOut zeroed during normal speech)
        OutMorphCurves.Add(TEXT("tongueTipUp"), Tongue4Dof.TongueTipUp);
        OutMorphCurves.Add(TEXT("tongueProtrude"), 0.0f);
        OutMorphCurves.Add(TEXT("tongueOut"), 0.0f);
        OutMorphCurves.Add(TEXT("tongueDrop"), Tongue4Dof.TongueDrop);
        OutMorphCurves.Add(TEXT("tongueBladeArch"), Tongue4Dof.TongueBladeArch);
        OutMorphCurves.Add(TEXT("tongueBackRetract"), Tongue4Dof.TongueBackRetract);
        OutMorphCurves.Add(TEXT("bilabial_seal"), BilabialSeal);
        OutMorphCurves.Add(TEXT("upperLipForward"), L3Organs.UpperLipForward);
        OutMorphCurves.Add(TEXT("lowerLipForward"), L3Organs.LowerLipForward);

        // Expand ARKit + Intra-oral Tongue + Co-articulation constraints into clean MetaHuman RigLogic CTRL_expressions_* curves
        if (MetaHumanRigLogicPoseMap.Num() > 0)
        {
            TMap<FName, float> RigCurves;
            for (const TPair<FName, float>& SrcPair : OutMorphCurves)
            {
                if (const TMap<FName, float>* TargetWeights = MetaHumanRigLogicPoseMap.Find(SrcPair.Key))
                {
                    // A zero source must still give its mapped controls a release target for smoothing.
                    for (const TPair<FName, float>& Tw : *TargetWeights)
                    {
                        RigCurves.FindOrAdd(Tw.Key) += Tw.Value * SrcPair.Value;
                    }
                }
            }

            if (bOcularLidsActive && (RestingEyeRelax > 0.0f || RestingLowerLidUp > 0.0f || GazeEyeRelaxPerDegree != 0.0f || GazeLowerLidUpPerDegree != 0.0f))
            {
                auto FitRestingLid = [&](float PitchDeg, FName Blink, FName Widen, FName Relax, FName LowerUp)
                {
                    // The portrait was measured over this range. Full closure and active widening own the lid.
                    const float Pitch = FMath::Clamp(PitchDeg, -12.0f, 12.0f);
                    const float Weight = (1.0f - OutMorphCurves.FindRef(Blink)) * (1.0f - OutMorphCurves.FindRef(Widen));
                    float& RelaxCurve = RigCurves.FindOrAdd(Relax);
                    RelaxCurve = FMath::Lerp(RelaxCurve, 1.0f, Weight * FMath::Clamp(RestingEyeRelax + Pitch * GazeEyeRelaxPerDegree, 0.0f, 1.0f));
                    float& LowerCurve = RigCurves.FindOrAdd(LowerUp);
                    // The pose map only sends eyeSquint to the inner canthus. Let the lower
                    // lid follow the recruited cheek, with full priority for blinks and widening.
                    const bool bLeft = Blink == TEXT("eyeBlinkLeft");
                    const float Effort = OutMorphCurves.FindRef(bLeft ? TEXT("eyeSquintLeft") : TEXT("eyeSquintRight"));
                    const float Support = .42f * FMath::Max(0.f, Effort - .055f);
                    LowerCurve = FMath::Lerp(LowerCurve, 1.0f, Weight *
                        FMath::Clamp(RestingLowerLidUp + Pitch * GazeLowerLidUpPerDegree + Support, 0.0f, 1.0f));
                };
                FitRestingLid(LeftPitchDeg, TEXT("eyeBlinkLeft"), TEXT("eyeWideLeft"), TEXT("CTRL_expressions_eyeRelaxL"), TEXT("CTRL_expressions_eyeLowerLidUpL"));
                FitRestingLid(RightPitchDeg, TEXT("eyeBlinkRight"), TEXT("eyeWideRight"), TEXT("CTRL_expressions_eyeRelaxR"), TEXT("CTRL_expressions_eyeLowerLidUpR"));
            }

            // Co-articulation mutual exclusion: when rounding vowels (u/o/ü), damp horizontal lip stretch/retraction so mouth doesn't square-grimace
            const float JawRaw = OutMorphCurves.FindRef(TEXT("jawOpen"));
            const float CloseRaw = OutMorphCurves.FindRef(TEXT("mouthClose"));
            const float RoundRaw = FMath::Max(OutMorphCurves.FindRef(TEXT("mouthFunnel")), OutMorphCurves.FindRef(TEXT("mouthPucker")));
            const float LateralDamp = 1.0f - 0.68f * FMath::Clamp(RoundRaw, 0.0f, 1.0f);
            // The portrait map transfers 16% of mouthUpperUp. Restore excursion only in
            // open vowels. Leave contact, pressure and round/pursed vowels to the oral solver.
            const float LipPress = FMath::Max(OutMorphCurves.FindRef(TEXT("mouthPressLeft")),
                                              OutMorphCurves.FindRef(TEXT("mouthPressRight")));
            const float OpenRoom = FMath::SmoothStep(.055f, .22f, JawRaw - CloseRaw) *
                (1.f - FMath::SmoothStep(.02f, .26f, FMath::Max(BilabialSeal, LipPress))) *
                (1.f - FMath::SmoothStep(.08f, .50f, RoundRaw));
            for (const TCHAR* LatName : {
                TEXT("CTRL_expressions_mouthStretchL"),
                TEXT("CTRL_expressions_mouthStretchR"),
                TEXT("CTRL_expressions_mouthCornerPullL"),
                TEXT("CTRL_expressions_mouthCornerPullR"),
                TEXT("CTRL_expressions_mouthUpperLipRaiseL"),
                TEXT("CTRL_expressions_mouthUpperLipRaiseR") })
            {
                if (float* ValPtr = RigCurves.Find(LatName))
                {
                    // Vertical lift is less constrained by a rounded vowel than horizontal stretch.
                    const bool bLift = FCString::Strstr(LatName, TEXT("UpperLipRaise")) != nullptr;
                    if (bLift)
                    {
                        *ValPtr *= 1.f - .34f * RoundRaw;
                        *ValPtr += OpenRoom * FMath::Clamp(1.45f * *ValPtr, 0.f, .135f);
                    }
                    else
                    {
                        *ValPtr *= LateralDamp;
                    }
                }
            }

            // Proper ARKit mouthClose + Mandarin bilabial seal (b/p/m) lip closure over jawOpen
            const float LipTogether = FMath::Clamp(
                CloseRaw * 0.92f + (BilabialSeal > 0.45f ? (BilabialSeal - 0.45f) * 1.25f : 0.0f),
                0.0f,
                0.95f);
            for (const TCHAR* LipName : {
                TEXT("CTRL_expressions_mouthLipsTogetherUL"),
                TEXT("CTRL_expressions_mouthLipsTogetherUR"),
                TEXT("CTRL_expressions_mouthLipsTogetherDL"),
                TEXT("CTRL_expressions_mouthLipsTogetherDR") })
            {
                RigCurves.Add(LipName, LipTogether);
            }

            // Tip and blade can prepare behind nearly closed teeth. The jaw limits downward travel only.
            const float DownRange = FMath::Lerp(0.12f, 0.30f, FMath::Clamp(JawRaw / 0.40f, 0.0f, 1.0f));
            const float Side = TongueClearance.bEnabled ? FMath::Clamp(L3Organs.TongueLateralAperture, -1.0f, 1.0f) : 0.0f;
            const float Thin = TongueClearance.SideThinMax * FMath::Max(0.0f, Side);
            float Thick = TongueClearance.SideThickMax * FMath::Max(0.0f, -Side);
            if (TongueClearance.bEnabled && TongueClearance.SideThickEnamelLimit > 0.f)
            {
                // Ease into the measured width limit before the sides reach the lower enamel.
                const float Limit = TongueClearance.SideThickEnamelLimit;
                const float Knee = FMath::Min(.04f, Limit);
                const float Blend = FMath::Max(0.f, 1.f - FMath::Abs(Thick - Limit) / Knee);
                Thick = FMath::Min(Thick, Limit) - .25f*Knee*Blend*Blend;
            }
            const float TipCompensation = Thin * TongueClearance.ThinTipGain + Thick * TongueClearance.ThickTipGain;
            RigCurves.Add(TEXT("CTRL_expressions_tongueThin"), Thin);
            RigCurves.Add(TEXT("CTRL_expressions_tongueThick"), Thick);
            float TipCurve, BladeCurve;
            TongueClearance.ResolveElevation(Tongue4Dof, JawRaw, OutMorphCurves.FindRef(TEXT("jawForward")),
                OutMorphCurves.FindRef(TEXT("jawLeft")) - OutMorphCurves.FindRef(TEXT("jawRight")),
                TipCompensation, TipCurve, BladeCurve);
            RigCurves.Add(TEXT("CTRL_expressions_tongueTipUp"), TipCurve);
            RigCurves.Add(TEXT("CTRL_expressions_tongueUp"), BladeCurve);
            RigCurves.Add(TEXT("CTRL_expressions_tongueDown"), DownRange * Tongue4Dof.TongueDrop);
            RigCurves.Add(TEXT("CTRL_expressions_tongueIn"), FMath::Clamp(Tongue4Dof.TongueBackRetract * 0.45f, 0.0f, 0.50f));
            RigCurves.Add(TEXT("CTRL_expressions_tongueOut"), 0.0f);
            if (TongueClearance.bEnabled && TongueClearance.SpeechHeightGain > 0.f)
            {
                // Optional drives must release when an older or listening frame follows speech.
                RigCurves.Add(TEXT("CTRL_expressions_tonguePress"), 0.f);
                if (L3Organs.bHasTongueTipHeight)
                {
                    TongueClearance.FitSpeechHeight(Tongue4Dof, L3Organs.TongueTipHeightMm, JawRaw,
                        OutMorphCurves.FindRef(TEXT("jawForward")), OutMorphCurves.FindRef(TEXT("jawLeft")) -
                        OutMorphCurves.FindRef(TEXT("jawRight")), RigCurves);
                }
            }
            TongueClearance.SupportLowerIncisors(JawRaw, OutMorphCurves.FindRef(TEXT("jawForward")),
                OutMorphCurves.FindRef(TEXT("jawLeft")) - OutMorphCurves.FindRef(TEXT("jawRight")), RigCurves);

            const float NasalDrive = 0.12f * L0Affect.NasalInhale;
            RigCurves.FindOrAdd(TEXT("CTRL_expressions_noseNostrilDilateL")) += NasalDrive;
            RigCurves.FindOrAdd(TEXT("CTRL_expressions_noseNostrilDilateR")) += NasalDrive;

            // Physiological pupil dilation/constriction from L3Organs.PupilMm (baseline 3.4 mm)
            const float PupilWide = FMath::Clamp((L3Organs.PupilMm - 3.4f) / 2.6f, 0.0f, 0.65f);
            const float PupilNarrow = FMath::Clamp((3.4f - L3Organs.PupilMm) / 1.8f, 0.0f, 0.65f);
            RigCurves.Add(TEXT("CTRL_expressions_eyePupilWideL"), PupilWide);
            RigCurves.Add(TEXT("CTRL_expressions_eyePupilWideR"), PupilWide);
            RigCurves.Add(TEXT("CTRL_expressions_eyePupilNarrowL"), PupilNarrow);
            RigCurves.Add(TEXT("CTRL_expressions_eyePupilNarrowR"), PupilNarrow);

            for (const TPair<FName, float>& Rc : RigCurves)
            {
                const FString KeyStr = Rc.Key.ToString();
                const bool bFullRange = KeyStr.Contains(TEXT("Blink")) || KeyStr.Contains(TEXT("LipsTogether"))
                    || (TongueClearance.MaxAdditionalTip > 0.0f && Rc.Key == TEXT("CTRL_expressions_tongueTipUp"));
                OutMorphCurves.Add(Rc.Key, FMath::Clamp(Rc.Value, 0.0f, bFullRange ? 1.0f : 0.82f));
            }
        }
    }

    if (!bDriveBodyBones)
    {
        return;
    }

    // 2. 3-step retargeting chain onto actual ReferenceSkeleton bind pose (Mixamo & MetaHuman compatible)
    const USkeletalMeshComponent* SkelComp = GetSkelMeshComponent();
    const USkeletalMesh* SkelMesh = SkelComp ? SkelComp->GetSkeletalMeshAsset() : nullptr;
    if (!SkelMesh)
    {
        return;
    }

    const FReferenceSkeleton& RefSkel = SkelMesh->GetRefSkeleton();
    const int32 NumBones = RefSkel.GetNum();
    if (NumBones <= 0)
    {
        return;
    }

    TArray<FQuat> RefLocalRots;
    TArray<FQuat> RefCompRots;
    RefLocalRots.SetNum(NumBones);
    RefCompRots.SetNum(NumBones);
    const TArray<FTransform>& RefPose = RefSkel.GetRefBonePose();
    for (int32 i = 0; i < NumBones; ++i)
    {
        RefLocalRots[i] = RefPose[i].GetRotation().GetNormalized();
        const int32 ParentIdx = RefSkel.GetParentIndex(i);
        RefCompRots[i] = (ParentIdx >= 0 && ParentIdx < i)
            ? (RefCompRots[ParentIdx] * RefLocalRots[i]).GetNormalized()
            : RefLocalRots[i];
    }

    // Mesh-local orientation alignment: UE glTF Interchange faces +Y (rotated +90 deg Z from UE +X forward)
    const FQuat MeshAlign = bMeshFacesPlusY ? FQuat(FVector::UpVector, FMath::DegreesToRadians(90.0)) : FQuat::Identity;
    const FQuat MeshAlignInv = MeshAlign.Inverse();

    auto ResolveBoneIndex = [&RefSkel, this](const FName& CanonicalJoint, FName& OutResolvedName) -> int32
    {
        // 1) UE 5.8 Interchange sanitized Mixamo convention: mixamorig_<Joint>
        const FName MixamoUnderscore(*FString::Printf(TEXT("mixamorig_%s"), *CanonicalJoint.ToString()));
        int32 Idx = RefSkel.FindBoneIndex(MixamoUnderscore);
        if (Idx != INDEX_NONE)
        {
            OutResolvedName = MixamoUnderscore;
            return Idx;
        }
        // 2) Original Mixamo colon convention: mixamorig:<Joint>
        const FName MixamoColon(*FString::Printf(TEXT("mixamorig:%s"), *CanonicalJoint.ToString()));
        Idx = RefSkel.FindBoneIndex(MixamoColon);
        if (Idx != INDEX_NONE)
        {
            OutResolvedName = MixamoColon;
            return Idx;
        }
        // 3) Exact joint name
        Idx = RefSkel.FindBoneIndex(CanonicalJoint);
        if (Idx != INDEX_NONE)
        {
            OutResolvedName = CanonicalJoint;
            return Idx;
        }
        // 4) MetaHuman BioFrameBoneMap.json convention
        if (const FName* Mapped = JointToMetaHumanMap.Find(CanonicalJoint))
        {
            Idx = RefSkel.FindBoneIndex(*Mapped);
            if (Idx != INDEX_NONE)
            {
                OutResolvedName = *Mapped;
                return Idx;
            }
        }
        return INDEX_NONE;
    };

    auto ApplyDeltaToBone = [&](int32 BoneIdx, const FName& BoneName, const FQuat& QDeltaUe)
    {
        if (BoneIdx < 0 || BoneIdx >= NumBones)
        {
            return;
        }
        const FQuat QDeltaMesh = (MeshAlign * QDeltaUe * MeshAlignInv).GetNormalized();
        const FQuat FinalLocal = FBioFrameCoordConvert::RetargetToTargetBoneLocal(QDeltaMesh, RefCompRots[BoneIdx], RefLocalRots[BoneIdx]);
        OutBoneLocalRots.Add(BoneName, FinalLocal);
    };

    // Apply joints present in LatestL1BodyGltf (with portrait stabilization keeping MetaHuman arms in natural A-pose)
    for (const TPair<FName, FQuat>& JointPair : LatestL1BodyGltf)
    {
        const FName& JointName = JointPair.Key;
        const FString JStr = JointName.ToString();

        if (bPortraitBodyStabilization)
        {
            // SMPL-X arm/hand quaternions are in T-pose space; keep MetaHuman arms relaxed in A-pose for bust/portrait livestream
            if (JStr.Contains(TEXT("Arm")) || JStr.Contains(TEXT("Hand")))
            {
                continue;
            }
        }

        const FQuat QGltf = JointPair.Value;
        const FQuat* QNeutralPtr = NeutralPoseGltf.Find(JointName);
        const FQuat QNeutral = QNeutralPtr ? *QNeutralPtr : FQuat::Identity;

        // 1. Neutral-subtracted delta in glTF space
        FQuat QDeltaGltf = FBioFrameCoordConvert::ComputeNeutralDeltaGltf(QGltf, QNeutral);
        if (bPortraitBodyStabilization)
        {
            QDeltaGltf = PortraitMotion.MapJoint(JointName, QDeltaGltf);
        }
        const FQuat QDeltaUe = FBioFrameCoordConvert::GltfQuatToUe5(QDeltaGltf);

        if (JointName == TEXT("Head"))
        {
            // Natural cervical-head distribution (35% Neck + 65% Head on Mixamo; 20/30/50 on MetaHuman)
            const int32 MixamoUNeckIdx = RefSkel.FindBoneIndex(TEXT("mixamorig_Neck"));
            const int32 MixamoUHeadIdx = RefSkel.FindBoneIndex(TEXT("mixamorig_Head"));
            if (MixamoUNeckIdx != INDEX_NONE && MixamoUHeadIdx != INDEX_NONE)
            {
                ApplyDeltaToBone(MixamoUNeckIdx, TEXT("mixamorig_Neck"), FQuat::Slerp(FQuat::Identity, QDeltaUe, 0.35f));
                ApplyDeltaToBone(MixamoUHeadIdx, TEXT("mixamorig_Head"), FQuat::Slerp(FQuat::Identity, QDeltaUe, 0.65f));
                continue;
            }
            const int32 MixamoNeckIdx = RefSkel.FindBoneIndex(TEXT("mixamorig:Neck"));
            const int32 MixamoHeadIdx = RefSkel.FindBoneIndex(TEXT("mixamorig:Head"));
            if (MixamoNeckIdx != INDEX_NONE && MixamoHeadIdx != INDEX_NONE)
            {
                ApplyDeltaToBone(MixamoNeckIdx, TEXT("mixamorig:Neck"), FQuat::Slerp(FQuat::Identity, QDeltaUe, 0.35f));
                ApplyDeltaToBone(MixamoHeadIdx, TEXT("mixamorig:Head"), FQuat::Slerp(FQuat::Identity, QDeltaUe, 0.65f));
                continue;
            }
            const int32 MhNeck1 = RefSkel.FindBoneIndex(TEXT("neck_01"));
            const int32 MhNeck2 = RefSkel.FindBoneIndex(TEXT("neck_02"));
            const int32 MhHead = RefSkel.FindBoneIndex(TEXT("head"));
            if (MhNeck1 != INDEX_NONE && MhNeck2 != INDEX_NONE && MhHead != INDEX_NONE)
            {
                ApplyDeltaToBone(MhNeck1, TEXT("neck_01"), FQuat::Slerp(FQuat::Identity, QDeltaUe, 0.20f));
                ApplyDeltaToBone(MhNeck2, TEXT("neck_02"), FQuat::Slerp(FQuat::Identity, QDeltaUe, 0.30f));
                ApplyDeltaToBone(MhHead, TEXT("head"), FQuat::Slerp(FQuat::Identity, QDeltaUe, 0.50f));
                continue;
            }
        }

        FName ResolvedName;
        const int32 BoneIdx = ResolveBoneIndex(JointName, ResolvedName);
        if (BoneIdx != INDEX_NONE)
        {
            ApplyDeltaToBone(BoneIdx, ResolvedName, QDeltaUe);
        }
    }

    // Respiratory spine rotations arrive in the joint-local L1 pose.

}

void UBioFrameAnimInstance::StepSmoothing(float DeltaSeconds, bool bAdvanceBody)
{
    const float Dt = FMath::Clamp(DeltaSeconds, 1.0f / 240.0f, 0.1f);
    const float BoneAlpha = 1.0f - FMath::Exp(-Dt * 13.0f);
    // Portrait curves advance only on the animation clock, including during packet bursts.
    const bool bPortrait = bPortraitBodyStabilization || MetaHumanRigLogicPoseMap.Num() > 0;
    const float CurveAlpha = 1.0f - FMath::Exp(-Dt * (bPortrait ? 40.f : 20.f));
    const float BlinkAlpha = 1.0f - FMath::Exp(-Dt * (bPortrait ? 76.f : 38.f));

    if (TargetBoneLocalRots.Num() == 0)
    {
        CachedBoneLocalRots.Reset();
        BoneAngularVelocities.Reset();
    }
    else if (bAdvanceBody && DeltaSeconds > 0.0f)
    {
        for (const TPair<FName, FQuat>& Pair : TargetBoneLocalRots)
        {
            if (FQuat* Prev = CachedBoneLocalRots.Find(Pair.Key))
            {
                if (bPortraitBodyStabilization)
                {
                    FVector& Velocity = BoneAngularVelocities.FindOrAdd(Pair.Key, FVector::ZeroVector);
                    SpringMath::CriticalSpringDamperQuat(*Prev, Velocity, Pair.Value,
                        FBioFramePortraitMotion::SmoothingTime(Pair.Key), FMath::Min(DeltaSeconds, 0.1f));
                    Prev->Normalize();
                }
                else
                {
                    *Prev = FQuat::Slerp(*Prev, Pair.Value, BoneAlpha).GetNormalized();
                }
            }
            else
            {
                CachedBoneLocalRots.Add(Pair.Key, Pair.Value);
            }
        }
    }

    if (TargetMorphCurves.Num() == 0)
    {
        CachedMorphCurves.Reset();
    }
    else
    {
        for (const TPair<FName, float>& Pair : TargetMorphCurves)
        {
            const FString KeyStr = Pair.Key.ToString();
            const float Alpha = KeyStr.Contains(TEXT("Blink")) ? BlinkAlpha : CurveAlpha;
            if (const float* Prev = CachedMorphCurves.Find(Pair.Key))
            {
                CachedMorphCurves.Add(Pair.Key, FMath::Lerp(*Prev, Pair.Value, Alpha));
            }
            else
            {
                CachedMorphCurves.Add(Pair.Key, Pair.Value);
            }
        }
    }
}

void UBioFrameAnimInstance::ApplyBioFramePacket(const FBioFramePacket& Packet)
{
    EnsureRetargetingTablesLoaded();
    const bool bWasFirstPacket = !bHasPacket;
    bHasPacket = true;
    if (bDriveBodyBones && bPortraitBodyStabilization && PortraitMotion.Observe(Packet, NeutralPoseGltf))
    {
        BoneAngularVelocities.Reset();
    }

    L0Affect = Packet.L0Affect;
    L3Organs = Packet.L3Organs;
    Tongue4Dof = Packet.L3Organs.Tongue;
    BilabialSeal = FMath::Clamp(Packet.L3Organs.BilabialSeal, 0.0f, 1.0f);
    GazeTargetUe5Cm = FBioFrameCoordConvert::GltfPosToUe5Cm(Packet.L3Organs.GazeTargetWorld);
    LatestL1BodyGltf = Packet.L1Body;

    SanitizedArkitFace = Packet.L2Face;
    if (SanitizedArkitFace.Num() < FBioFramePacketParser::ExpectedFaceCount)
    {
        SanitizedArkitFace.SetNumZeroed(FBioFramePacketParser::ExpectedFaceCount);
    }
    FBioFramePacketParser::ApplyEyelidAuthorityRule(SanitizedArkitFace, bOcularLidsActive);

    // Index 24 = jawOpen, Index 26 = mouthClose (assets/rig.json)
    float JawOpen = SanitizedArkitFace[24];
    float MouthClose = SanitizedArkitFace[26];
    ConstrainTongueAndBilabial(Tongue4Dof, BilabialSeal, JawOpen, MouthClose);
    SanitizedArkitFace[24] = JawOpen;
    SanitizedArkitFace[26] = MouthClose;
    bRoundedSpeechStage = Packet.Clock.Stage == EBioFrameStage::Speaking;
    if (bDriveFaceCurves && LipPoseHandle.IsValid() && CVarRoundedSpeech.GetValueOnGameThread())
    {
        BioFrameRoundedSpeech::Shape(SanitizedArkitFace, L3Organs, Packet.Clock.Stage);
    }
    EffectiveJawOpen = SanitizedArkitFace[24];
    EffectiveMouthClose = SanitizedArkitFace[26];

    EyeSpace = PortraitEyeSpace();
    ComputeCurrentPoseAndCurves(TargetBoneLocalRots, TargetMorphCurves);
    if (bWasFirstPacket)
    {
        CachedBoneLocalRots = TargetBoneLocalRots;
        CachedMorphCurves = TargetMorphCurves;
    }
    else
    {
        // The portrait bones integrate velocity on the animation clock. The bridge can
        // deliver the same packet on several ticks, or several packets between ticks.
        if (!bPortraitBodyStabilization && MetaHumanRigLogicPoseMap.IsEmpty())
        {
            StepSmoothing(1.f / 60.f);
        }
    }

    // Belt-and-suspenders direct morph target update so glTF Interchange morphs (aliased via DetailedActorMorphMap.json) always deform immediately
    if (USkeletalMeshComponent* SkelComp = GetSkelMeshComponent())
    {
        if (const USkeletalMesh* SkelMesh = SkelComp->GetSkeletalMeshAsset())
        {
            const TMap<FName, int32>& MorphMap = SkelMesh->GetMorphTargetIndexMap();
            if (MorphMap.Num() > 0)
            {
                const TMap<FName, FName>* PerMeshAliases = MeshMorphAliasMap.Find(SkelMesh->GetFName());
                for (const TPair<FName, float>& CurvePair : CachedMorphCurves)
                {
                    if (MorphMap.Contains(CurvePair.Key))
                    {
                        SkelComp->SetMorphTarget(CurvePair.Key, CurvePair.Value, false);
                    }
                    else if (PerMeshAliases)
                    {
                        if (const FName* AliasName = PerMeshAliases->Find(CurvePair.Key))
                        {
                            if (MorphMap.Contains(*AliasName))
                            {
                                SkelComp->SetMorphTarget(*AliasName, CurvePair.Value, false);
                            }
                        }
                    }
                }
            }
        }
    }

    if (UWorld* World = GetWorld())
    {
        if (AffectMpc)
        {
            UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("Arousal"), L0Affect.Arousal);
            UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("Valence"), L0Affect.Valence);
            UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("Restraint"), L0Affect.Restraint);
            UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("BreathPhase"), L0Affect.BreathPhase);
            UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("BreathHz"), L0Affect.BreathHz);
            UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("Vasodilation"), L0Affect.Vasodilation);
            UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("Sweat"), L0Affect.Sweat);
            UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("TearWetness"), L0Affect.TearWetness);

            const float WrinkleBrowDown = FMath::Clamp(FMath::Max(SanitizedArkitFace[0], SanitizedArkitFace[1]), 0.0f, 1.0f);
            // Include local compression from outer-brow lift and lid/cheek co-activation.
            const float OuterLift = .5f * (SanitizedArkitFace[3] + SanitizedArkitFace[4]);
            const float WrinkleBrowInnerUp = FMath::Clamp(SanitizedArkitFace[2] +
                .32f * OuterLift * (1.f - SanitizedArkitFace[2]), 0.f, 1.f);
            const float Cheek = FMath::Max(SanitizedArkitFace[6], SanitizedArkitFace[7]);
            const float Squint = FMath::Max(SanitizedArkitFace[18], SanitizedArkitFace[19]);
            const float WrinkleCheekSquint = FMath::Clamp(Cheek + .3f * Squint * (1.f - Cheek), 0.f, 1.f);
            const float WrinkleMouthSmile = FMath::Clamp(FMath::Max(SanitizedArkitFace[43], SanitizedArkitFace[44]), 0.0f, 1.0f);
            const float WrinkleNoseSneer = FMath::Clamp(FMath::Max(SanitizedArkitFace[49], SanitizedArkitFace[50]), 0.0f, 1.0f);
            UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("WrinkleBrowDown"), WrinkleBrowDown);
            UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("WrinkleBrowInnerUp"), WrinkleBrowInnerUp);
            UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("WrinkleCheekSquint"), WrinkleCheekSquint);
            UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("WrinkleNoseSneer"), WrinkleNoseSneer);
            UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("WrinkleMouthSmile"), WrinkleMouthSmile);
        }
        if (OcularMpc)
        {
            const float Closure = FMath::Clamp(0.5f * (L3Organs.UpperLidL + L3Organs.UpperLidR), 0.0f, 1.0f);
            const float ScleraVasodilation = FMath::Clamp(L0Affect.Vasodilation, -1.0f, 1.0f);
            UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("PupilRadiusMm"), L3Organs.PupilMm * 0.5f);
            UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("UpperLidL"), L3Organs.UpperLidL);
            UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("UpperLidR"), L3Organs.UpperLidR);
            UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("LowerLidL"), L3Organs.LowerLidL);
            UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("LowerLidR"), L3Organs.LowerLidR);
            UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("BlinkPulse"), L3Organs.BlinkPulse);
            UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("TearFilm"), L3Organs.TearFilm);
            UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("MeniscusWetness"), FMath::Clamp(L3Organs.TearFilm * 0.65f + L0Affect.TearWetness * 0.35f, 0.0f, 1.0f));
            UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("Closure"), Closure);
            UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("ScleraVasodilation"), ScleraVasodilation);
            const FVector GazeDirLUe = FBioFrameCoordConvert::GltfDirToUe5(EyeSpace.RotateVector(L3Organs.LeftEyeDir));
            const FVector GazeDirRUe = FBioFrameCoordConvert::GltfDirToUe5(EyeSpace.RotateVector(L3Organs.RightEyeDir));
            UKismetMaterialLibrary::SetVectorParameterValue(World, OcularMpc, TEXT("GazeDirL"), FLinearColor(GazeDirLUe.X, GazeDirLUe.Y, GazeDirLUe.Z, 1.0f));
            UKismetMaterialLibrary::SetVectorParameterValue(World, OcularMpc, TEXT("GazeDirR"), FLinearColor(GazeDirRUe.X, GazeDirRUe.Y, GazeDirRUe.Z, 1.0f));
        }
    }
}

void UBioFrameAnimInstance::NativeUpdateAnimation(float DeltaSeconds)
{
    Super::NativeUpdateAnimation(DeltaSeconds);

    // If bridge actor pushes packets, advance smooth interpolation toward latest target every render frame.
    if (bHasPacket)
    {
        // During a held packet the body can still be settling. Refresh from
        // the original rays, without feeding a prior correction back into them.
        if (bUsePortraitEyeSpace)
        {
            const FQuat Current = PortraitEyeSpace();
            if (!Current.Equals(EyeSpace, 1.e-6))
            {
                EyeSpace = Current;
                ComputeCurrentPoseAndCurves(TargetBoneLocalRots, TargetMorphCurves);
            }
        }
        StepSmoothing(DeltaSeconds);
        return;
    }

    if (!IModularFeatures::Get().IsModularFeatureAvailable(ILiveLinkClient::ModularFeatureName))
    {
        return;
    }

    ILiveLinkClient& LiveLinkClient = IModularFeatures::Get().GetModularFeature<ILiveLinkClient>(ILiveLinkClient::ModularFeatureName);
    FLiveLinkSubjectFrameData SubjectFrame;
    if (!LiveLinkClient.EvaluateFrame_AnyThread(LiveLinkSubjectName, ULiveLinkAnimationRole::StaticClass(), SubjectFrame))
    {
        return;
    }

    const FLiveLinkAnimationFrameData* AnimFrame = SubjectFrame.FrameData.Cast<FLiveLinkAnimationFrameData>();
    if (!AnimFrame)
    {
        return;
    }

    const TArray<float>& Values = AnimFrame->PropertyValues;
    if (Values.Num() >= FBioFramePacketParser::ExpectedFaceCount + 12)
    {
        SanitizedArkitFace.SetNumUninitialized(FBioFramePacketParser::ExpectedFaceCount);
        for (int32 i = 0; i < FBioFramePacketParser::ExpectedFaceCount; ++i)
        {
            SanitizedArkitFace[i] = Values[i];
        }
        FBioFramePacketParser::ApplyEyelidAuthorityRule(SanitizedArkitFace, bOcularLidsActive);

        const int32 Base = FBioFramePacketParser::ExpectedFaceCount;
        Tongue4Dof.TongueDrop = Values[Base + 0];
        Tongue4Dof.TongueTipUp = Values[Base + 1];
        Tongue4Dof.TongueBladeArch = Values[Base + 2];
        Tongue4Dof.TongueBackRetract = Values[Base + 3];
        BilabialSeal = Values[Base + 4];
        L3Organs.PupilMm = Values[Base + 5];
        L3Organs.UpperLidL = Values[Base + 6];
        L3Organs.UpperLidR = Values[Base + 7];
        L3Organs.LowerLidL = Values[Base + 8];
        L3Organs.LowerLidR = Values[Base + 9];
        L3Organs.BlinkPulse = Values[Base + 10];
        L3Organs.TearFilm = Values[Base + 11];
        L3Organs.UpperLipForward = Values.IsValidIndex(Base + 12) ? Values[Base + 12] : 0.0f;
        L3Organs.LowerLipForward = Values.IsValidIndex(Base + 13) ? Values[Base + 13] : 0.0f;
        L3Organs.TongueLateralAperture = Values.IsValidIndex(Base + 14) ? Values[Base + 14] : 0.0f;
        L3Organs.bHasTongueTipHeight = Values.IsValidIndex(Base + 16) && Values[Base + 16] > 0.5f;
        L3Organs.TongueTipHeightMm = L3Organs.bHasTongueTipHeight ? Values[Base + 15] : 0.f;
        L3Organs.Tongue = Tongue4Dof;
        L3Organs.BilabialSeal = BilabialSeal;

        float JawOpen = SanitizedArkitFace[24];
        float MouthClose = SanitizedArkitFace[26];
        ConstrainTongueAndBilabial(Tongue4Dof, BilabialSeal, JawOpen, MouthClose);
        SanitizedArkitFace[24] = JawOpen;
        SanitizedArkitFace[26] = MouthClose;
        EffectiveJawOpen = JawOpen;
        EffectiveMouthClose = MouthClose;

        ComputeCurrentPoseAndCurves(TargetBoneLocalRots, TargetMorphCurves);
        StepSmoothing(DeltaSeconds);
    }
}
