#include "BioFrameLiveLinkBridgeActor.h"
#include "BioFrameAnimInstance.h"
#include "BioFrameCoordConvert.h"
#include "BioFrameLiveLinkSource.h"
#include "CineCameraActor.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "Features/IModularFeatures.h"
#include "GameFramework/PlayerController.h"
#include "ILiveLinkClient.h"
#include "Kismet/KismetMaterialLibrary.h"
#include "Materials/MaterialParameterCollection.h"
#include "Misc/ConfigCacheIni.h"

DEFINE_LOG_CATEGORY_STATIC(LogBioFrameBridge, Log, All);

ABioFrameLiveLinkBridgeActor::ABioFrameLiveLinkBridgeActor()
{
    PrimaryActorTick.bCanEverTick = true;
    PrimaryActorTick.TickGroup = TG_PrePhysics;
}

void ABioFrameLiveLinkBridgeActor::BeginPlay()
{
    Super::BeginPlay();

    if (GConfig)
    {
        FString CfgWsUrl;
        if (GConfig->GetString(TEXT("/Script/BioFrameLiveLink.BioFrameSettings"), TEXT("WebSocketUrl"), CfgWsUrl, GEngineIni) && CfgWsUrl.Contains(TEXT("://")))
        {
            WebSocketUrl = CfgWsUrl;
        }
        GConfig->GetString(TEXT("/Script/BioFrameLiveLink.BioFrameSettings"), TEXT("UdpBindAddress"), UdpBindAddress, GEngineIni);
        GConfig->GetInt(TEXT("/Script/BioFrameLiveLink.BioFrameSettings"), TEXT("UdpPort"), UdpPort, GEngineIni);
        FString SubjectStr;
        if (GConfig->GetString(TEXT("/Script/BioFrameLiveLink.BioFrameSettings"), TEXT("SubjectName"), SubjectStr, GEngineIni) && !SubjectStr.IsEmpty())
        {
            LiveLinkSubjectName = FName(*SubjectStr);
        }
    }
    if (!WebSocketUrl.Contains(TEXT("://")))
    {
        WebSocketUrl = TEXT("ws://127.0.0.1:8764/api/bioframe");
    }

    if (!AffectMpc)
    {
        AffectMpc = LoadObject<UMaterialParameterCollection>(nullptr, TEXT("/Game/BioFrame/MPC_BioFrameAffect.MPC_BioFrameAffect"));
    }
    if (!OcularMpc)
    {
        OcularMpc = LoadObject<UMaterialParameterCollection>(nullptr, TEXT("/Game/BioFrame/MPC_BioFrameOcular.MPC_BioFrameOcular"));
    }

    DiscoverAndBindCharacterMeshes();
    EnsurePortraitCameraLocked();

    if (bAutoConnectOnBeginPlay)
    {
        EnsureLiveLinkConnected();
    }
}

void ABioFrameLiveLinkBridgeActor::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
    if (LiveLinkSource.IsValid())
    {
        if (IModularFeatures::Get().IsModularFeatureAvailable(ILiveLinkClient::ModularFeatureName))
        {
            ILiveLinkClient& Client = IModularFeatures::Get().GetModularFeature<ILiveLinkClient>(ILiveLinkClient::ModularFeatureName);
            if (LiveLinkSourceGuid.IsValid())
            {
                Client.RemoveSource(LiveLinkSourceGuid);
            }
        }
        LiveLinkSource->RequestSourceShutdown();
        LiveLinkSource.Reset();
        LiveLinkSourceGuid.Invalidate();
    }
    BoundMeshComponents.Reset();
    Super::EndPlay(EndPlayReason);
}

void ABioFrameLiveLinkBridgeActor::EnsureLiveLinkConnected()
{
    if (LiveLinkSource.IsValid())
    {
        return;
    }

    LiveLinkSource = MakeShared<FBioFrameLiveLinkSource>(WebSocketUrl, UdpBindAddress, UdpPort, LiveLinkSubjectName);
    LiveLinkSource->SetMaterialParameterCollections(AffectMpc, OcularMpc);

    if (IModularFeatures::Get().IsModularFeatureAvailable(ILiveLinkClient::ModularFeatureName))
    {
        ILiveLinkClient& Client = IModularFeatures::Get().GetModularFeature<ILiveLinkClient>(ILiveLinkClient::ModularFeatureName);
        LiveLinkSourceGuid = Client.AddSource(LiveLinkSource);
        UE_LOG(LogBioFrameBridge, Log, TEXT("Auto-registered BioFrameLiveLink source (%s, UDP:%d, Subject:%s, Guid:%s)"),
            *WebSocketUrl, UdpPort, *LiveLinkSubjectName.ToString(), *LiveLinkSourceGuid.ToString());
    }
    else
    {
        // Even if LiveLink modular feature isn't mounted, start WS/UDP transport directly
        LiveLinkSource->ReceiveClient(nullptr, FGuid::NewGuid());
        UE_LOG(LogBioFrameBridge, Warning, TEXT("ILiveLinkClient unavailable; started standalone BioFrame WS/UDP receiver (%s)"), *WebSocketUrl);
    }
}

void ABioFrameLiveLinkBridgeActor::EnsurePortraitCameraLocked()
{
    if (!bAutoLockPortraitCamera || bCameraLocked)
    {
        return;
    }

    UWorld* World = GetWorld();
    if (!World)
    {
        return;
    }

    APlayerController* PC = World->GetFirstPlayerController();
    if (!PC)
    {
        return;
    }

    ACineCameraActor* BestCam = nullptr;
    for (TActorIterator<ACineCameraActor> It(World); It; ++It)
    {
        ACineCameraActor* Cam = *It;
        if (!BestCam)
        {
            BestCam = Cam;
        }
        if (Cam->GetName().Contains(TEXT("BioFrame")) || Cam->ActorHasTag(TEXT("BioFramePortraitCam")))
        {
            BestCam = Cam;
            break;
        }
    }

    if (BestCam)
    {
        PC->SetViewTargetWithBlend(BestCam, 0.0f);
        PC->bShowMouseCursor = false;
        bCameraLocked = true;
        UE_LOG(LogBioFrameBridge, Log, TEXT("Locked Pixel Streaming viewport to portrait camera %s"), *BestCam->GetName());
    }
}

void ABioFrameLiveLinkBridgeActor::DiscoverAndBindCharacterMeshes()
{
    BoundMeshComponents.Reset();
    UWorld* World = GetWorld();
    if (!World)
    {
        return;
    }

    for (TActorIterator<AActor> It(World); It; ++It)
    {
        AActor* Actor = *It;
        if (!Actor || Actor == this || Actor->IsHidden())
        {
            continue;
        }
        const bool bTagged = Actor->ActorHasTag(CharacterActorTag);
        const bool bNameMatch = Actor->GetName().Contains(TEXT("BioActor")) || Actor->GetName().Contains(TEXT("DetailedActor")) || Actor->GetName().Contains(TEXT("MetaHuman"));
        if (!bTagged && !bNameMatch)
        {
            continue;
        }

        TArray<USkeletalMeshComponent*> SkelComps;
        Actor->GetComponents<USkeletalMeshComponent>(SkelComps);
        for (USkeletalMeshComponent* Comp : SkelComps)
        {
            if (!Comp || !Comp->GetSkeletalMeshAsset() || Comp->LeaderPoseComponent.IsValid())
            {
                continue;
            }
            Comp->SetAnimationMode(EAnimationMode::AnimationBlueprint);
            Comp->SetAnimInstanceClass(UBioFrameAnimInstance::StaticClass());
            Comp->InitAnim(true);
            Comp->VisibilityBasedAnimTickOption = EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;

            if (UAnimInstance* PPInst = Comp->GetPostProcessInstance())
            {
                for (TFieldIterator<FProperty> PropIt(PPInst->GetClass()); PropIt; ++PropIt)
                {
                    FProperty* Prop = *PropIt;
                    const FString PropName = Prop->GetName();
                    if (FBoolProperty* BoolProp = CastField<FBoolProperty>(Prop))
                    {
                        if (PropName.Contains(TEXT("Facial Animation")))
                        {
                            BoolProp->SetPropertyValue_InContainer(PPInst, true);
                        }
                    }
                    else if (FIntProperty* IntProp = CastField<FIntProperty>(Prop))
                    {
                        if (PropName.Contains(TEXT("RigLogic")) && PropName.Contains(TEXT("LOD")))
                        {
                            IntProp->SetPropertyValue_InContainer(PPInst, -1);
                        }
                    }
                }
            }

            if (UBioFrameAnimInstance* BioAnim = Cast<UBioFrameAnimInstance>(Comp->GetAnimInstance()))
            {
                BioAnim->LiveLinkSubjectName = LiveLinkSubjectName;
                BioAnim->AffectMpc = AffectMpc;
                BioAnim->OcularMpc = OcularMpc;

                const FString MeshName = Comp->GetSkeletalMeshAsset()->GetName();
                const bool bIsMetaHumanFace = MeshName.Contains(TEXT("FaceMesh")) || Actor->GetName().Contains(TEXT("MHC_Face"));
                const bool bIsMetaHumanBody = MeshName.Contains(TEXT("BodyMesh")) || Actor->GetName().Contains(TEXT("MHC_Body"));
                if (bIsMetaHumanFace && Actor->GetAttachParentActor() != nullptr)
                {
                    // Child MetaHuman FaceMesh copies pelvis..head pose from parent BodyMesh via ABP_Face_PostProcess CopyPoseFromMesh
                    BioAnim->bDriveBodyBones = false;
                    BioAnim->bDriveFaceCurves = true;
                }
                else if (bIsMetaHumanBody)
                {
                    BioAnim->bDriveBodyBones = true;
                    BioAnim->bDriveFaceCurves = false;
                    BioAnim->bPortraitBodyStabilization = true;
                }
            }
            BoundMeshComponents.Add(Comp);
        }
    }

    BoundSkeletalMeshCount = BoundMeshComponents.Num();
    UE_LOG(LogBioFrameBridge, Log, TEXT("Bound %d SkeletalMeshComponent(s) to UBioFrameAnimInstance"), BoundSkeletalMeshCount);
}

void ABioFrameLiveLinkBridgeActor::PushMpcUpdates(const FBioFramePacket& Packet)
{
    UWorld* World = GetWorld();
    if (!World)
    {
        return;
    }

    if (AffectMpc)
    {
        UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("Arousal"), Packet.L0Affect.Arousal);
        UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("Valence"), Packet.L0Affect.Valence);
        UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("Restraint"), Packet.L0Affect.Restraint);
        UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("BreathPhase"), Packet.L0Affect.BreathPhase);
        UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("BreathHz"), Packet.L0Affect.BreathHz);
        UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("Vasodilation"), Packet.L0Affect.Vasodilation);
        UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("Sweat"), Packet.L0Affect.Sweat);
        UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("TearWetness"), Packet.L0Affect.TearWetness);

        const TArray<float>& F = Packet.L2Face;
        const float WrinkleBrowDown = F.Num() >= 2 ? FMath::Clamp(FMath::Max(F[0], F[1]), 0.0f, 1.0f) : 0.0f;
        const float WrinkleBrowInnerUp = F.Num() >= 3 ? FMath::Clamp(F[2], 0.0f, 1.0f) : 0.0f;
        const float WrinkleCheekSquint = F.Num() >= 8 ? FMath::Clamp(FMath::Max(F[6], F[7]), 0.0f, 1.0f) : 0.0f;
        const float WrinkleMouthSmile = F.Num() >= 45 ? FMath::Clamp(FMath::Max(F[43], F[44]), 0.0f, 1.0f) : 0.0f;
        const float WrinkleNoseSneer = F.Num() >= 51 ? FMath::Clamp(FMath::Max(F[49], F[50]), 0.0f, 1.0f) : 0.0f;
        UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("WrinkleBrowDown"), WrinkleBrowDown);
        UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("WrinkleBrowInnerUp"), WrinkleBrowInnerUp);
        UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("WrinkleCheekSquint"), WrinkleCheekSquint);
        UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("WrinkleNoseSneer"), WrinkleNoseSneer);
        UKismetMaterialLibrary::SetScalarParameterValue(World, AffectMpc, TEXT("WrinkleMouthSmile"), WrinkleMouthSmile);
    }

    if (OcularMpc)
    {
        const float Closure = FMath::Clamp(FMath::Max(Packet.L3Organs.BlinkPulse, 0.5f * (Packet.L3Organs.UpperLidL + Packet.L3Organs.UpperLidR)), 0.0f, 1.0f);
        const float ScleraVasodilation = FMath::Clamp(Packet.L0Affect.Vasodilation, -1.0f, 1.0f);
        UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("PupilRadiusMm"), Packet.L3Organs.PupilMm * 0.5f);
        UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("UpperLidL"), Packet.L3Organs.UpperLidL);
        UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("UpperLidR"), Packet.L3Organs.UpperLidR);
        UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("LowerLidL"), Packet.L3Organs.LowerLidL);
        UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("LowerLidR"), Packet.L3Organs.LowerLidR);
        UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("BlinkPulse"), Packet.L3Organs.BlinkPulse);
        UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("TearFilm"), Packet.L3Organs.TearFilm);
        UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("MeniscusWetness"), FMath::Clamp(Packet.L3Organs.TearFilm * 0.65f + Packet.L0Affect.TearWetness * 0.35f, 0.0f, 1.0f));
        UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("Closure"), Closure);
        UKismetMaterialLibrary::SetScalarParameterValue(World, OcularMpc, TEXT("ScleraVasodilation"), ScleraVasodilation);
        const FVector GazeDirLUe = FBioFrameCoordConvert::GltfDirToUe5(Packet.L3Organs.LeftEyeDir);
        const FVector GazeDirRUe = FBioFrameCoordConvert::GltfDirToUe5(Packet.L3Organs.RightEyeDir);
        UKismetMaterialLibrary::SetVectorParameterValue(World, OcularMpc, TEXT("GazeDirL"), FLinearColor(GazeDirLUe.X, GazeDirLUe.Y, GazeDirLUe.Z, 1.0f));
        UKismetMaterialLibrary::SetVectorParameterValue(World, OcularMpc, TEXT("GazeDirR"), FLinearColor(GazeDirRUe.X, GazeDirRUe.Y, GazeDirRUe.Z, 1.0f));
    }
}

void ABioFrameLiveLinkBridgeActor::Tick(float DeltaSeconds)
{
    Super::Tick(DeltaSeconds);

    if (!bCameraLocked)
    {
        EnsurePortraitCameraLocked();
    }

    if (!LiveLinkSource.IsValid())
    {
        return;
    }

    FBioFramePacket Packet;
    if (!LiveLinkSource->GetLatestPacket(Packet))
    {
        return;
    }

    if (LastReceivedSeq < 0)
    {
        UE_LOG(LogBioFrameBridge, Log, TEXT("First BioFrame v1 packet received! Seq=%lld Stage=%d Joints=%d Face=%d PupilMm=%.2f"),
            Packet.Seq, static_cast<int32>(Packet.Clock.Stage), Packet.L1Body.Num(), Packet.L2Face.Num(), Packet.L3Organs.PupilMm);
    }
    LastReceivedSeq = Packet.Seq;
    PushMpcUpdates(Packet);

    for (const TWeakObjectPtr<USkeletalMeshComponent>& WeakComp : BoundMeshComponents)
    {
        if (USkeletalMeshComponent* Comp = WeakComp.Get())
        {
            if (UBioFrameAnimInstance* BioAnim = Cast<UBioFrameAnimInstance>(Comp->GetAnimInstance()))
            {
                // Keep MPC pointers null on per-mesh AnimInstance since BridgeActor already updated MPC once per frame
                BioAnim->AffectMpc = nullptr;
                BioAnim->OcularMpc = nullptr;
                BioAnim->ApplyBioFramePacket(Packet);
            }
        }
    }
}
