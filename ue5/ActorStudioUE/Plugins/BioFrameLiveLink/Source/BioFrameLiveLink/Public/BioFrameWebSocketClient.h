#pragma once

#include "CoreMinimal.h"
#include "BioFrameProtocol.h"
#include "HAL/CriticalSection.h"
#include "HAL/ThreadSafeBool.h"
#include "IWebSocket.h"

DECLARE_DELEGATE_OneParam(FOnBioFramePacketReceived, const FBioFramePacket&);

class BIOFRAMELIVELINK_API FBioFrameWebSocketClient : public TSharedFromThis<FBioFrameWebSocketClient, ESPMode::ThreadSafe>
{
public:
    explicit FBioFrameWebSocketClient(const FString& InUrl);
    ~FBioFrameWebSocketClient();

    void Connect();
    void Disconnect();
    bool IsConnected() const;

    void TickReconnect(float DeltaSeconds);

    bool SendAttentionTarget(const FVector& TargetCoords, const FString& Space = TEXT("world"), float Salience = 1.0f, float DurationS = 2.5f, const FString& Label = TEXT("ue5_raycast"));
    bool SendPerform(const FString& Text, const FString& Model = TEXT(""), const FString& History = TEXT(""), int32 Seed = 23);
    bool SendStop();

    FOnBioFramePacketReceived OnPacketReceived;

    int64 GetAcceptedCount() const;
    int64 GetDroppedCount() const;
    int64 GetStaleDroppedCount() const;
    FString GetLastError() const;

private:
    void ConnectOnGameThread();
    void DispatchConnectOnGameThread(uint64 ScheduledGeneration);
    bool SendJsonString(const FString& Payload);

    void HandleConnected();
    void HandleConnectionError(const FString& Error);
    void HandleClosed(int32 StatusCode, const FString& Reason, bool bWasClean);
    void HandleMessage(const FString& Message);

    mutable FCriticalSection Mutex;
    FString EndpointUrl;
    TSharedPtr<IWebSocket, ESPMode::ThreadSafe> Socket;
    FBioFrameSeqTracker SeqTracker;
    FThreadSafeBool bShouldReconnect = false;
    FThreadSafeBool bConnected = false;
    bool bConnectPending = false;
    uint64 ConnectGeneration = 0;
    float ReconnectDelaySeconds = 0.5f;
    float ReconnectCountdown = 0.0f;
    FString LastError;
};
