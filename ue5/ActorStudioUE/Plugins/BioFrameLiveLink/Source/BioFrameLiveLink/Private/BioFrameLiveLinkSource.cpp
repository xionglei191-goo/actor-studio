#include "BioFrameLiveLinkSource.h"
#include "BioFrameCoordConvert.h"
#include "Async/Async.h"
#include "Engine/World.h"
#include "HAL/RunnableThread.h"
#include "ILiveLinkClient.h"
#include "Kismet/KismetMaterialLibrary.h"
#include "Materials/MaterialParameterCollection.h"
#include "Misc/ConfigCacheIni.h"
#include "Misc/Paths.h"
#include "Roles/LiveLinkAnimationRole.h"
#include "Roles/LiveLinkAnimationTypes.h"
#include "WebSocketsModule.h"

DEFINE_LOG_CATEGORY_STATIC(LogBioFrameLiveLink, Log, All);

FBioFrameLiveLinkSource::FBioFrameLiveLinkSource(const FString& InWsUrl, const FString& InUdpBindAddress, int32 InUdpPort, const FName& InSubjectName)
    : WsUrl(InWsUrl)
    , UdpBindAddress(InUdpBindAddress)
    , UdpPort(InUdpPort)
    , SubjectName(InSubjectName)
{
    if (GConfig)
    {
        GConfig->GetBool(TEXT("/Script/BioFrameLiveLink.BioFrameSettings"), TEXT("bSuppressArkitBlinkWhenOcularActive"), bSuppressArkitBlink, GEngineIni);
        double TolMs = 33.3;
        if (GConfig->GetDouble(TEXT("/Script/BioFrameLiveLink.BioFrameSettings"), TEXT("SyncToleranceMs"), TolMs, GEngineIni))
        {
            SyncToleranceSeconds = FMath::Max(0.005, TolMs / 1000.0);
        }
    }
    InitializeMappings();
}

FBioFrameLiveLinkSource::~FBioFrameLiveLinkSource()
{
    RequestSourceShutdown();
}

void FBioFrameLiveLinkSource::InitializeMappings()
{
    const FString BoneMapPath = FPaths::Combine(FPaths::ProjectPluginsDir(), TEXT("BioFrameLiveLink/Config/BioFrameBoneMap.json"));
    if (!FBioFramePacketParser::LoadBoneMapJson(BoneMapPath, JointToMetaHumanMap))
    {
        UE_LOG(LogBioFrameLiveLink, Warning, TEXT("BioFrameBoneMap.json not found at %s; using identity bone map fallback"), *BoneMapPath);
    }

    const FString NeutralPath = FPaths::ConvertRelativePathToFull(FPaths::Combine(FPaths::ProjectDir(), TEXT("../../web/neutral.json")));
    if (!FBioFramePacketParser::LoadNeutralPoseJson(NeutralPath, NeutralPoseGltf))
    {
        UE_LOG(LogBioFrameLiveLink, Warning, TEXT("web/neutral.json not found at %s; using identity neutral pose fallback"), *NeutralPath);
    }
}

void FBioFrameLiveLinkSource::ReceiveClient(ILiveLinkClient* InClient, FGuid InSourceGuid)
{
    Client = InClient;
    SourceGuid = InSourceGuid;

    PushStaticData();

    UdpReceiver = MakeUnique<FBioFrameUdpReceiver>();
    UdpReceiver->Start(UdpBindAddress, UdpPort);

    WsClient = MakeShared<FBioFrameWebSocketClient, ESPMode::ThreadSafe>(WsUrl);
    TWeakPtr<FBioFrameLiveLinkSource> WeakSelf = AsWeak();
    WsClient->OnPacketReceived.BindLambda([WeakSelf](const FBioFramePacket& Packet)
    {
        if (const TSharedPtr<FBioFrameLiveLinkSource> Pinned = WeakSelf.Pin())
        {
            if (Pinned->UdpReceiver.IsValid())
            {
                Pinned->UdpReceiver->PushExternalPacket(Packet);
            }
        }
    });
    if (IsInGameThread())
    {
        FModuleManager::LoadModuleChecked<FWebSocketsModule>(TEXT("WebSockets"));
        WsClient->Connect();
    }
    else
    {
        AsyncTask(ENamedThreads::GameThread, [WeakSelf, WeakClient = TWeakPtr<FBioFrameWebSocketClient, ESPMode::ThreadSafe>(WsClient)]()
        {
            FModuleManager::LoadModuleChecked<FWebSocketsModule>(TEXT("WebSockets"));
            const TSharedPtr<FBioFrameLiveLinkSource> PinnedSource = WeakSelf.Pin();
            const TSharedPtr<FBioFrameWebSocketClient, ESPMode::ThreadSafe> PinnedClient = WeakClient.Pin();
            if (PinnedSource.IsValid() && !PinnedSource->bStopping && PinnedClient.IsValid())
            {
                PinnedClient->Connect();
            }
        });
    }

    bStopping = false;
    WorkerThread = FRunnableThread::Create(this, TEXT("BioFrameLiveLinkThread"), 0, TPri_AboveNormal);
    bInitialized = true;
}

void FBioFrameLiveLinkSource::PushStaticData()
{
    if (!Client)
    {
        return;
    }

    FLiveLinkStaticDataStruct StaticDataStruct = FLiveLinkStaticDataStruct(FLiveLinkSkeletonStaticData::StaticStruct());
    FLiveLinkSkeletonStaticData& SkeletonData = *StaticDataStruct.Cast<FLiveLinkSkeletonStaticData>();

    const TArray<FName>& CanonicalJoints = FBioFramePacketParser::GetCanonicalJointNames();
    TArray<FName> BoneNames;
    TArray<int32> BoneParents;
    BoneNames.Reserve(CanonicalJoints.Num());
    BoneParents.Reserve(CanonicalJoints.Num());

    for (int32 i = 0; i < CanonicalJoints.Num(); ++i)
    {
        const FName SourceJoint = CanonicalJoints[i];
        const FName* Mapped = JointToMetaHumanMap.Find(SourceJoint);
        BoneNames.Add(Mapped ? *Mapped : SourceJoint);
        BoneParents.Add(i == 0 ? INDEX_NONE : 0);
    }
    SkeletonData.SetBoneNames(BoneNames);
    SkeletonData.SetBoneParents(BoneParents);

    // 51 ARKit face curves + 4 tongue DOFs + bilabial_seal + ocular scalar curves
    TArray<FName> CurveNames = FBioFramePacketParser::GetCanonicalFaceNames();
    CurveNames.Add(TEXT("tongueDrop"));
    CurveNames.Add(TEXT("tongueTipUp"));
    CurveNames.Add(TEXT("tongueBladeArch"));
    CurveNames.Add(TEXT("tongueBackRetract"));
    CurveNames.Add(TEXT("bilabial_seal"));
    CurveNames.Add(TEXT("pupil_mm"));
    CurveNames.Add(TEXT("upper_lid_l"));
    CurveNames.Add(TEXT("upper_lid_r"));
    CurveNames.Add(TEXT("lower_lid_l"));
    CurveNames.Add(TEXT("lower_lid_r"));
    CurveNames.Add(TEXT("blink_pulse"));
    CurveNames.Add(TEXT("tear_film"));
    CurveNames.Add(TEXT("upper_lip_forward"));
    CurveNames.Add(TEXT("lower_lip_forward"));
    CurveNames.Add(TEXT("tongue_lateral_aperture"));
    CurveNames.Add(TEXT("tongue_tip_height_mm"));
    CurveNames.Add(TEXT("tongue_tip_height_present"));
    SkeletonData.PropertyNames = MoveTemp(CurveNames);

    Client->PushSubjectStaticData_AnyThread({SourceGuid, SubjectName}, ULiveLinkAnimationRole::StaticClass(), MoveTemp(StaticDataStruct));
}

uint32 FBioFrameLiveLinkSource::Run()
{
    constexpr float TickSeconds = 1.0f / 60.0f;
    while (!bStopping)
    {
        if (WsClient.IsValid())
        {
            WsClient->TickReconnect(TickSeconds);
        }

        if (UdpReceiver.IsValid())
        {
            FBioFramePacket Packet;
            bool bHasPacket = false;
            if (CurrentAudioTimeS >= 0.0)
            {
                double SyncErrMs = 0.0;
                bHasPacket = UdpReceiver->PopSyncedFrame(CurrentAudioTimeS, SyncToleranceSeconds, Packet, SyncErrMs);
                LastSyncErrorMs = SyncErrMs;
            }
            else
            {
                bHasPacket = UdpReceiver->GetLatestFrame(Packet);
                LastSyncErrorMs = 0.0;
            }

            if (bHasPacket)
            {
                PushFrameData(Packet);
            }
        }

        FPlatformProcess::Sleep(TickSeconds);
    }
    return 0;
}

void FBioFrameLiveLinkSource::PushFrameData(const FBioFramePacket& Packet)
{
    {
        FScopeLock Lock(&LatestPacketMutex);
        LatestPacket = Packet;
        bHasLatestPacket = true;
    }

    if (!Client)
    {
        return;
    }

    FLiveLinkFrameDataStruct FrameDataStruct = FLiveLinkFrameDataStruct(FLiveLinkAnimationFrameData::StaticStruct());
    FLiveLinkAnimationFrameData& AnimData = *FrameDataStruct.Cast<FLiveLinkAnimationFrameData>();

    const TArray<FName>& CanonicalJoints = FBioFramePacketParser::GetCanonicalJointNames();
    AnimData.Transforms.SetNum(CanonicalJoints.Num());

    // 3-step MetaHuman retargeting chain: never push raw q_ue directly into local transforms
    for (int32 i = 0; i < CanonicalJoints.Num(); ++i)
    {
        const FName& JointName = CanonicalJoints[i];
        const FName TargetBone = JointToMetaHumanMap.Contains(JointName) ? JointToMetaHumanMap[JointName] : JointName;

        const FQuat* QRawPtr = Packet.L1Body.Find(JointName);
        const FQuat QGltf = QRawPtr ? *QRawPtr : FQuat::Identity;
        const FQuat* QNeutralPtr = NeutralPoseGltf.Find(JointName);
        const FQuat QNeutral = QNeutralPtr ? *QNeutralPtr : FQuat::Identity;

        // 1. Neutral-subtracted delta in glTF space
        const FQuat QDeltaGltf = FBioFrameCoordConvert::ComputeNeutralDeltaGltf(QGltf, QNeutral);
        // 2. Conjugate to UE5 LHS Z-up
        const FQuat QDeltaUe = FBioFrameCoordConvert::GltfQuatToUe5(QDeltaGltf);
        // 3. Conjugate by target bone rest-world & compose with rest-local (identity fallback if rest transforms unset)
        const FQuat RestWorldUe = TargetRestWorldUe.Contains(TargetBone) ? TargetRestWorldUe[TargetBone] : FQuat::Identity;
        const FQuat RestLocalUe = TargetRestLocalUe.Contains(TargetBone) ? TargetRestLocalUe[TargetBone] : FQuat::Identity;
        const FQuat FinalLocal = FBioFrameCoordConvert::RetargetToTargetBoneLocal(QDeltaUe, RestWorldUe, RestLocalUe);

        AnimData.Transforms[i] = FTransform(FinalLocal, FVector::ZeroVector, FVector::OneVector);
    }

    // Apply Eyelid Authority Rule before emitting ARKit curves
    TArray<float> FaceCurves = Packet.L2Face;
    FBioFramePacketParser::ApplyEyelidAuthorityRule(FaceCurves, bSuppressArkitBlink);

    AnimData.PropertyValues.Reserve(FaceCurves.Num() + 17);
    AnimData.PropertyValues.Append(FaceCurves);
    AnimData.PropertyValues.Add(Packet.L3Organs.Tongue.TongueDrop);
    AnimData.PropertyValues.Add(Packet.L3Organs.Tongue.TongueTipUp);
    AnimData.PropertyValues.Add(Packet.L3Organs.Tongue.TongueBladeArch);
    AnimData.PropertyValues.Add(Packet.L3Organs.Tongue.TongueBackRetract);
    AnimData.PropertyValues.Add(Packet.L3Organs.BilabialSeal);
    AnimData.PropertyValues.Add(Packet.L3Organs.PupilMm);
    AnimData.PropertyValues.Add(Packet.L3Organs.UpperLidL);
    AnimData.PropertyValues.Add(Packet.L3Organs.UpperLidR);
    AnimData.PropertyValues.Add(Packet.L3Organs.LowerLidL);
    AnimData.PropertyValues.Add(Packet.L3Organs.LowerLidR);
    AnimData.PropertyValues.Add(Packet.L3Organs.BlinkPulse);
    AnimData.PropertyValues.Add(Packet.L3Organs.TearFilm);
    AnimData.PropertyValues.Add(Packet.L3Organs.UpperLipForward);
    AnimData.PropertyValues.Add(Packet.L3Organs.LowerLipForward);
    AnimData.PropertyValues.Add(Packet.L3Organs.TongueLateralAperture);
    AnimData.PropertyValues.Add(Packet.L3Organs.TongueTipHeightMm);
    AnimData.PropertyValues.Add(Packet.L3Organs.bHasTongueTipHeight ? 1.f : 0.f);

    AnimData.WorldTime = FLiveLinkWorldTime(FPlatformTime::Seconds());
    Client->PushSubjectFrameData_AnyThread({SourceGuid, SubjectName}, MoveTemp(FrameDataStruct));

    PushMpcUpdatesGameThread(Packet);
}

void FBioFrameLiveLinkSource::PushMpcUpdatesGameThread(const FBioFramePacket& Packet)
{
    if (!AffectMpc.IsValid() && !OcularMpc.IsValid())
    {
        return;
    }

    TWeakPtr<FBioFrameLiveLinkSource> WeakSelf = AsWeak();
    AsyncTask(ENamedThreads::GameThread, [WeakSelf, Packet]()
    {
        const TSharedPtr<FBioFrameLiveLinkSource> Pinned = WeakSelf.Pin();
        if (!Pinned.IsValid() || !GWorld)
        {
            return;
        }
        if (UMaterialParameterCollection* Aff = Pinned->AffectMpc.Get())
        {
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Aff, TEXT("Arousal"), Packet.L0Affect.Arousal);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Aff, TEXT("Valence"), Packet.L0Affect.Valence);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Aff, TEXT("Restraint"), Packet.L0Affect.Restraint);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Aff, TEXT("BreathPhase"), Packet.L0Affect.BreathPhase);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Aff, TEXT("BreathHz"), Packet.L0Affect.BreathHz);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Aff, TEXT("Vasodilation"), Packet.L0Affect.Vasodilation);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Aff, TEXT("Sweat"), Packet.L0Affect.Sweat);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Aff, TEXT("TearWetness"), Packet.L0Affect.TearWetness);

            const TArray<float>& F = Packet.L2Face;
            const float WrinkleBrowDown = F.Num() >= 2 ? FMath::Clamp(FMath::Max(F[0], F[1]), 0.0f, 1.0f) : 0.0f;
            const float WrinkleBrowInnerUp = F.Num() >= 3 ? FMath::Clamp(F[2], 0.0f, 1.0f) : 0.0f;
            const float WrinkleCheekSquint = F.Num() >= 8 ? FMath::Clamp(FMath::Max(F[6], F[7]), 0.0f, 1.0f) : 0.0f;
            const float WrinkleMouthSmile = F.Num() >= 45 ? FMath::Clamp(FMath::Max(F[43], F[44]), 0.0f, 1.0f) : 0.0f;
            const float WrinkleNoseSneer = F.Num() >= 51 ? FMath::Clamp(FMath::Max(F[49], F[50]), 0.0f, 1.0f) : 0.0f;
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Aff, TEXT("WrinkleBrowDown"), WrinkleBrowDown);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Aff, TEXT("WrinkleBrowInnerUp"), WrinkleBrowInnerUp);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Aff, TEXT("WrinkleCheekSquint"), WrinkleCheekSquint);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Aff, TEXT("WrinkleNoseSneer"), WrinkleNoseSneer);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Aff, TEXT("WrinkleMouthSmile"), WrinkleMouthSmile);
        }
        if (UMaterialParameterCollection* Ocu = Pinned->OcularMpc.Get())
        {
            const float Closure = FMath::Clamp(0.5f * (Packet.L3Organs.UpperLidL + Packet.L3Organs.UpperLidR), 0.0f, 1.0f);
            const float ScleraVasodilation = FMath::Clamp(Packet.L0Affect.Vasodilation, -1.0f, 1.0f);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Ocu, TEXT("PupilRadiusMm"), Packet.L3Organs.PupilMm * 0.5f);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Ocu, TEXT("UpperLidL"), Packet.L3Organs.UpperLidL);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Ocu, TEXT("UpperLidR"), Packet.L3Organs.UpperLidR);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Ocu, TEXT("LowerLidL"), Packet.L3Organs.LowerLidL);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Ocu, TEXT("LowerLidR"), Packet.L3Organs.LowerLidR);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Ocu, TEXT("BlinkPulse"), Packet.L3Organs.BlinkPulse);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Ocu, TEXT("TearFilm"), Packet.L3Organs.TearFilm);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Ocu, TEXT("MeniscusWetness"), FMath::Clamp(Packet.L3Organs.TearFilm * 0.65f + Packet.L0Affect.TearWetness * 0.35f, 0.0f, 1.0f));
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Ocu, TEXT("Closure"), Closure);
            UKismetMaterialLibrary::SetScalarParameterValue(GWorld, Ocu, TEXT("ScleraVasodilation"), ScleraVasodilation);
            const FVector GazeDirLUe = FBioFrameCoordConvert::GltfDirToUe5(Packet.L3Organs.LeftEyeDir);
            const FVector GazeDirRUe = FBioFrameCoordConvert::GltfDirToUe5(Packet.L3Organs.RightEyeDir);
            UKismetMaterialLibrary::SetVectorParameterValue(GWorld, Ocu, TEXT("GazeDirL"), FLinearColor(GazeDirLUe.X, GazeDirLUe.Y, GazeDirLUe.Z, 1.0f));
            UKismetMaterialLibrary::SetVectorParameterValue(GWorld, Ocu, TEXT("GazeDirR"), FLinearColor(GazeDirRUe.X, GazeDirRUe.Y, GazeDirRUe.Z, 1.0f));
        }
    });
}

void FBioFrameLiveLinkSource::Stop()
{
    bStopping = true;
}

bool FBioFrameLiveLinkSource::IsSourceStillValid() const
{
    return bInitialized && !bStopping;
}

bool FBioFrameLiveLinkSource::RequestSourceShutdown()
{
    bStopping = true;
    if (WorkerThread)
    {
        WorkerThread->WaitForCompletion();
        delete WorkerThread;
        WorkerThread = nullptr;
    }
    if (WsClient.IsValid())
    {
        WsClient->Disconnect();
        WsClient.Reset();
    }
    if (UdpReceiver.IsValid())
    {
        UdpReceiver->Stop();
        UdpReceiver.Reset();
    }
    bInitialized = false;
    return true;
}

FText FBioFrameLiveLinkSource::GetSourceType() const
{
    return FText::FromString(TEXT("BioFrame v1 (WS + UDP)"));
}

FText FBioFrameLiveLinkSource::GetSourceMachineName() const
{
    return FText::FromString(WsUrl);
}

FText FBioFrameLiveLinkSource::GetSourceStatus() const
{
    const bool bWs = WsClient.IsValid() && WsClient->IsConnected();
    const bool bUdp = UdpReceiver.IsValid() && UdpReceiver->IsRunning();
    return FText::FromString(FString::Printf(TEXT("WS:%s UDP:%s SyncErr:%.1fms"), bWs ? TEXT("OK") : TEXT("Retry"), bUdp ? TEXT("Listen") : TEXT("Off"), LastSyncErrorMs));
}

void FBioFrameLiveLinkSource::SetAudioPlaybackTimeSeconds(double InAudioTimeS)
{
    CurrentAudioTimeS = InAudioTimeS;
}

void FBioFrameLiveLinkSource::SetTargetBoneRestTransforms(const TMap<FName, FQuat>& InRestWorldUe, const TMap<FName, FQuat>& InRestLocalUe)
{
    TargetRestWorldUe = InRestWorldUe;
    TargetRestLocalUe = InRestLocalUe;
}

void FBioFrameLiveLinkSource::SetMaterialParameterCollections(UMaterialParameterCollection* InAffectMpc, UMaterialParameterCollection* InOcularMpc)
{
    AffectMpc = InAffectMpc;
    OcularMpc = InOcularMpc;
}

bool FBioFrameLiveLinkSource::SendAttentionTarget(const FVector& TargetWorldGltf, const FString& Space, float Salience, float DurationS)
{
    return WsClient.IsValid() && WsClient->SendAttentionTarget(TargetWorldGltf, Space, Salience, DurationS);
}

bool FBioFrameLiveLinkSource::GetLatestPacket(FBioFramePacket& OutPacket) const
{
    FScopeLock Lock(&LatestPacketMutex);
    if (!bHasLatestPacket)
    {
        return false;
    }
    OutPacket = LatestPacket;
    return true;
}

FText UBioFrameLiveLinkSourceFactory::GetSourceDisplayName() const
{
    return FText::FromString(TEXT("BioFrame v1 Source"));
}

FText UBioFrameLiveLinkSourceFactory::GetSourceTooltip() const
{
    return FText::FromString(TEXT("Connects to actor-studio BioFrame v1 WebSocket (/api/bioframe) and UDP (:9765)."));
}

TSharedPtr<ILiveLinkSource> UBioFrameLiveLinkSourceFactory::CreateSource(const FString& ConnectionString) const
{
    FString WsUrl = TEXT("ws://127.0.0.1:8764/api/bioframe");
    FString UdpBind = TEXT("0.0.0.0");
    int32 UdpPort = 9765;
    FName Subject = TEXT("BioFrameActor");

    if (GConfig)
    {
        FString CfgWsUrl;
        if (GConfig->GetString(TEXT("/Script/BioFrameLiveLink.BioFrameSettings"), TEXT("WebSocketUrl"), CfgWsUrl, GEngineIni) && CfgWsUrl.Contains(TEXT("://")))
        {
            WsUrl = CfgWsUrl;
        }
        GConfig->GetString(TEXT("/Script/BioFrameLiveLink.BioFrameSettings"), TEXT("UdpBindAddress"), UdpBind, GEngineIni);
        GConfig->GetInt(TEXT("/Script/BioFrameLiveLink.BioFrameSettings"), TEXT("UdpPort"), UdpPort, GEngineIni);
        FString SubjectStr;
        if (GConfig->GetString(TEXT("/Script/BioFrameLiveLink.BioFrameSettings"), TEXT("SubjectName"), SubjectStr, GEngineIni) && !SubjectStr.IsEmpty())
        {
            Subject = FName(*SubjectStr);
        }
    }

    if (!ConnectionString.IsEmpty())
    {
        WsUrl = ConnectionString;
    }

    return MakeShared<FBioFrameLiveLinkSource>(WsUrl, UdpBind, UdpPort, Subject);
}
