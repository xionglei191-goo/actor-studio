#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "BioFrameProtocol.h"
#include "BioFrameLiveLinkBridgeActor.generated.h"

class FBioFrameLiveLinkSource;
class UBioFrameAnimInstance;
class UMaterialParameterCollection;
class USkeletalMeshComponent;

/**
 * Self-wiring level bridge actor placed in L_BioFrameStudio.umap.
 * Automatically:
 *   1) Starts and registers FBioFrameLiveLinkSource (ws://127.0.0.1:8764/api/bioframe + UDP :9765)
 *   2) Binds MPC_BioFrameAffect & MPC_BioFrameOcular at 60 Hz
 *   3) Locks PlayerController ViewTarget to CineCamera_BioFrame85mm for Pixel Streaming 2
 *   4) Discovers tagged BioFrameCharacter SkeletalMeshComponents and drives UBioFrameAnimInstance live
 */
UCLASS(Blueprintable)
class BIOFRAMELIVELINK_API ABioFrameLiveLinkBridgeActor : public AActor
{
    GENERATED_BODY()

public:
    ABioFrameLiveLinkBridgeActor();

    virtual void BeginPlay() override;
    virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;
    virtual void Tick(float DeltaSeconds) override;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "BioFrame|Connection")
    FString WebSocketUrl = TEXT("ws://127.0.0.1:8764/api/bioframe");

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "BioFrame|Connection")
    FString UdpBindAddress = TEXT("0.0.0.0");

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "BioFrame|Connection")
    int32 UdpPort = 9765;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "BioFrame|Connection")
    FName LiveLinkSubjectName = TEXT("BioFrameActor");

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "BioFrame|Connection")
    bool bAutoConnectOnBeginPlay = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "BioFrame|Camera")
    bool bAutoLockPortraitCamera = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "BioFrame|Character")
    FName CharacterActorTag = TEXT("BioFrameCharacter");

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "BioFrame|MPC")
    TObjectPtr<UMaterialParameterCollection> AffectMpc;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "BioFrame|MPC")
    TObjectPtr<UMaterialParameterCollection> OcularMpc;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Diagnostics")
    int64 LastReceivedSeq = -1;

    UPROPERTY(BlueprintReadOnly, Category = "BioFrame|Diagnostics")
    int32 BoundSkeletalMeshCount = 0;

private:
    void EnsureLiveLinkConnected();
    void EnsurePortraitCameraLocked();
    void DiscoverAndBindCharacterMeshes();
    void PushMpcUpdates(const FBioFramePacket& Packet);

    TSharedPtr<FBioFrameLiveLinkSource> LiveLinkSource;
    FGuid LiveLinkSourceGuid;
    bool bCameraLocked = false;
    TArray<TWeakObjectPtr<USkeletalMeshComponent>> BoundMeshComponents;
};
