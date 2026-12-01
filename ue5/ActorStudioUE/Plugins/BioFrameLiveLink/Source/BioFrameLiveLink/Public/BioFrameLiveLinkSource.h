#pragma once

#include "CoreMinimal.h"
#include "ILiveLinkSource.h"
#include "LiveLinkSourceFactory.h"
#include "BioFrameProtocol.h"
#include "BioFrameUdpReceiver.h"
#include "BioFrameWebSocketClient.h"
#include "HAL/Runnable.h"
#include "BioFrameLiveLinkSource.generated.h"

class UMaterialParameterCollection;

class BIOFRAMELIVELINK_API FBioFrameLiveLinkSource : public ILiveLinkSource, public FRunnable, public TSharedFromThis<FBioFrameLiveLinkSource>
{
public:
    FBioFrameLiveLinkSource(const FString& InWsUrl, const FString& InUdpBindAddress, int32 InUdpPort, const FName& InSubjectName = TEXT("BioFrameActor"));
    virtual ~FBioFrameLiveLinkSource() override;

    // ILiveLinkSource
    virtual void ReceiveClient(ILiveLinkClient* InClient, FGuid InSourceGuid) override;
    virtual bool IsSourceStillValid() const override;
    virtual bool RequestSourceShutdown() override;
    virtual FText GetSourceType() const override;
    virtual FText GetSourceMachineName() const override;
    virtual FText GetSourceStatus() const override;

    // FRunnable
    virtual uint32 Run() override;
    virtual void Stop() override;

    void SetAudioPlaybackTimeSeconds(double InAudioTimeS);
    void SetTargetBoneRestTransforms(const TMap<FName, FQuat>& InRestWorldUe, const TMap<FName, FQuat>& InRestLocalUe);
    void SetMaterialParameterCollections(UMaterialParameterCollection* InAffectMpc, UMaterialParameterCollection* InOcularMpc);

    bool SendAttentionTarget(const FVector& TargetWorldGltf, const FString& Space = TEXT("world"), float Salience = 1.0f, float DurationS = 2.5f);
    bool GetLatestPacket(FBioFramePacket& OutPacket) const;
    double GetLastAudioSyncErrorMs() const { return LastSyncErrorMs; }

private:
    void InitializeMappings();
    void PushStaticData();
    void PushFrameData(const FBioFramePacket& Packet);
    void PushMpcUpdatesGameThread(const FBioFramePacket& Packet);

    FString WsUrl;
    FString UdpBindAddress;
    int32 UdpPort = 9765;
    FName SubjectName = TEXT("BioFrameActor");
    bool bSuppressArkitBlink = true;
    double SyncToleranceSeconds = 0.0333;

    ILiveLinkClient* Client = nullptr;
    FGuid SourceGuid;
    FThreadSafeBool bStopping = false;
    FThreadSafeBool bInitialized = false;
    FRunnableThread* WorkerThread = nullptr;

    TSharedPtr<FBioFrameWebSocketClient, ESPMode::ThreadSafe> WsClient;
    TUniquePtr<FBioFrameUdpReceiver> UdpReceiver;

    TMap<FName, FName> JointToMetaHumanMap;
    TMap<FName, FQuat> NeutralPoseGltf;
    TMap<FName, FQuat> TargetRestWorldUe;
    TMap<FName, FQuat> TargetRestLocalUe;

    TWeakObjectPtr<UMaterialParameterCollection> AffectMpc;
    TWeakObjectPtr<UMaterialParameterCollection> OcularMpc;

    mutable FCriticalSection LatestPacketMutex;
    FBioFramePacket LatestPacket;
    bool bHasLatestPacket = false;
    double CurrentAudioTimeS = -1.0;
    double LastSyncErrorMs = 0.0;
};

UCLASS()
class BIOFRAMELIVELINK_API UBioFrameLiveLinkSourceFactory : public ULiveLinkSourceFactory
{
    GENERATED_BODY()

public:
    virtual FText GetSourceDisplayName() const override;
    virtual FText GetSourceTooltip() const override;
    virtual EMenuType GetMenuType() const override { return EMenuType::SubPanel; }
    virtual TSharedPtr<ILiveLinkSource> CreateSource(const FString& ConnectionString) const override;
};
