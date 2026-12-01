#include "BioFrameWebSocketClient.h"
#include "Async/Async.h"
#include "Misc/ScopeLock.h"
#include "WebSocketsModule.h"
#include "Dom/JsonObject.h"
#include "Serialization/JsonWriter.h"
#include "Serialization/JsonSerializer.h"

DEFINE_LOG_CATEGORY_STATIC(LogBioFrameWS, Log, All);

FBioFrameWebSocketClient::FBioFrameWebSocketClient(const FString& InUrl)
    : EndpointUrl(InUrl)
{
}

FBioFrameWebSocketClient::~FBioFrameWebSocketClient()
{
    Disconnect();
}

void FBioFrameWebSocketClient::Connect()
{
    uint64 ScheduledGeneration = 0;
    bool bDispatchAsync = false;
    {
        FScopeLock Lock(&Mutex);
        bShouldReconnect = true;
        if (!IsInGameThread())
        {
            if (!bConnectPending)
            {
                bConnectPending = true;
                ScheduledGeneration = ConnectGeneration;
                bDispatchAsync = true;
            }
            else
            {
                return;
            }
        }
        else
        {
            ++ConnectGeneration;
            bConnectPending = false;
        }
    }

    if (bDispatchAsync)
    {
        DispatchConnectOnGameThread(ScheduledGeneration);
        return;
    }

    ConnectOnGameThread();
}

void FBioFrameWebSocketClient::DispatchConnectOnGameThread(uint64 ScheduledGeneration)
{
    TWeakPtr<FBioFrameWebSocketClient, ESPMode::ThreadSafe> WeakSelf = AsWeak();
    AsyncTask(ENamedThreads::GameThread, [WeakSelf, ScheduledGeneration]()
    {
        if (const TSharedPtr<FBioFrameWebSocketClient, ESPMode::ThreadSafe> Pinned = WeakSelf.Pin())
        {
            bool bShouldRun = false;
            {
                FScopeLock Lock(&Pinned->Mutex);
                if (Pinned->ConnectGeneration == ScheduledGeneration && Pinned->bShouldReconnect)
                {
                    Pinned->bConnectPending = false;
                    bShouldRun = true;
                }
            }
            if (bShouldRun)
            {
                Pinned->ConnectOnGameThread();
            }
        }
    });
}

void FBioFrameWebSocketClient::ConnectOnGameThread()
{
    check(IsInGameThread());

    TSharedPtr<IWebSocket, ESPMode::ThreadSafe> LocalSocket;
    FString LocalUrl;
    {
        FScopeLock Lock(&Mutex);
        if (!bShouldReconnect)
        {
            return;
        }
        LocalSocket = Socket;
        LocalUrl = EndpointUrl;
    }

    if (LocalSocket.IsValid() && LocalSocket->IsConnected())
    {
        return;
    }

    if (LocalSocket.IsValid())
    {
        LocalSocket->OnConnected().Clear();
        LocalSocket->OnConnectionError().Clear();
        LocalSocket->OnClosed().Clear();
        LocalSocket->OnMessage().Clear();
        LocalSocket->Close();
        LocalSocket.Reset();
    }

    FWebSocketsModule& WsModule = FModuleManager::LoadModuleChecked<FWebSocketsModule>(TEXT("WebSockets"));
    TSharedPtr<IWebSocket, ESPMode::ThreadSafe> NewSocket = WsModule.CreateWebSocket(LocalUrl, TEXT(""));

    TWeakPtr<FBioFrameWebSocketClient, ESPMode::ThreadSafe> WeakSelf = AsWeak();
    NewSocket->OnConnected().AddLambda([WeakSelf]()
    {
        if (const TSharedPtr<FBioFrameWebSocketClient, ESPMode::ThreadSafe> Pinned = WeakSelf.Pin())
        {
            Pinned->HandleConnected();
        }
    });
    NewSocket->OnConnectionError().AddLambda([WeakSelf](const FString& Error)
    {
        if (const TSharedPtr<FBioFrameWebSocketClient, ESPMode::ThreadSafe> Pinned = WeakSelf.Pin())
        {
            Pinned->HandleConnectionError(Error);
        }
    });
    NewSocket->OnClosed().AddLambda([WeakSelf](int32 StatusCode, const FString& Reason, bool bWasClean)
    {
        if (const TSharedPtr<FBioFrameWebSocketClient, ESPMode::ThreadSafe> Pinned = WeakSelf.Pin())
        {
            Pinned->HandleClosed(StatusCode, Reason, bWasClean);
        }
    });
    NewSocket->OnMessage().AddLambda([WeakSelf](const FString& Message)
    {
        if (const TSharedPtr<FBioFrameWebSocketClient, ESPMode::ThreadSafe> Pinned = WeakSelf.Pin())
        {
            Pinned->HandleMessage(Message);
        }
    });

    bool bCommitted = false;
    {
        FScopeLock Lock(&Mutex);
        if (bShouldReconnect)
        {
            Socket = NewSocket;
            bCommitted = true;
        }
    }

    if (!bCommitted)
    {
        NewSocket->OnConnected().Clear();
        NewSocket->OnConnectionError().Clear();
        NewSocket->OnClosed().Clear();
        NewSocket->OnMessage().Clear();
        return;
    }

    NewSocket->Connect();
}

void FBioFrameWebSocketClient::Disconnect()
{
    TSharedPtr<IWebSocket, ESPMode::ThreadSafe> LocalSocket;
    {
        FScopeLock Lock(&Mutex);
        ++ConnectGeneration;
        bShouldReconnect = false;
        bConnected = false;
        bConnectPending = false;
        LocalSocket = MoveTemp(Socket);
    }

    if (LocalSocket.IsValid())
    {
        LocalSocket->OnConnected().Clear();
        LocalSocket->OnConnectionError().Clear();
        LocalSocket->OnClosed().Clear();
        LocalSocket->OnMessage().Clear();
        LocalSocket->Close();
    }
}

bool FBioFrameWebSocketClient::IsConnected() const
{
    if (!bConnected)
    {
        return false;
    }

    TSharedPtr<IWebSocket, ESPMode::ThreadSafe> LocalSocket;
    {
        FScopeLock Lock(&Mutex);
        LocalSocket = Socket;
    }
    return bConnected && LocalSocket.IsValid() && LocalSocket->IsConnected();
}

void FBioFrameWebSocketClient::TickReconnect(float DeltaSeconds)
{
    if (!bShouldReconnect || IsConnected())
    {
        return;
    }

    bool bRunOnGameThread = false;
    bool bDispatchAsync = false;
    uint64 ScheduledGeneration = 0;
    {
        FScopeLock Lock(&Mutex);
        if (!bShouldReconnect || bConnectPending)
        {
            return;
        }
        ReconnectCountdown -= DeltaSeconds;
        if (ReconnectCountdown <= 0.0f)
        {
            ReconnectCountdown = ReconnectDelaySeconds;
            ReconnectDelaySeconds = FMath::Min(5.0f, ReconnectDelaySeconds * 1.5f);
            if (IsInGameThread())
            {
                ++ConnectGeneration;
                bConnectPending = false;
                bRunOnGameThread = true;
            }
            else
            {
                bConnectPending = true;
                ScheduledGeneration = ConnectGeneration;
                bDispatchAsync = true;
            }
        }
    }

    if (bDispatchAsync)
    {
        DispatchConnectOnGameThread(ScheduledGeneration);
    }
    else if (bRunOnGameThread)
    {
        ConnectOnGameThread();
    }
}

int64 FBioFrameWebSocketClient::GetAcceptedCount() const
{
    FScopeLock Lock(&Mutex);
    return SeqTracker.AcceptedPackets;
}

int64 FBioFrameWebSocketClient::GetDroppedCount() const
{
    FScopeLock Lock(&Mutex);
    return SeqTracker.DroppedPackets;
}

int64 FBioFrameWebSocketClient::GetStaleDroppedCount() const
{
    FScopeLock Lock(&Mutex);
    return SeqTracker.StaleDroppedPackets;
}

FString FBioFrameWebSocketClient::GetLastError() const
{
    FScopeLock Lock(&Mutex);
    return LastError;
}

void FBioFrameWebSocketClient::HandleConnected()
{
    FString LocalUrl;
    {
        FScopeLock Lock(&Mutex);
        if (!bShouldReconnect)
        {
            return;
        }
        bConnected = true;
        ReconnectDelaySeconds = 0.5f;
        ReconnectCountdown = 0.0f;
        LastError.Empty();
        SeqTracker.Reset();
        LocalUrl = EndpointUrl;
    }
    UE_LOG(LogBioFrameWS, Log, TEXT("Connected to BioFrame WebSocket: %s"), *LocalUrl);
}

void FBioFrameWebSocketClient::HandleConnectionError(const FString& Error)
{
    FString LocalUrl;
    {
        FScopeLock Lock(&Mutex);
        bConnected = false;
        LastError = Error;
        LocalUrl = EndpointUrl;
    }
    UE_LOG(LogBioFrameWS, Warning, TEXT("BioFrame WebSocket connection error (%s): %s"), *LocalUrl, *Error);
}

void FBioFrameWebSocketClient::HandleClosed(int32 StatusCode, const FString& Reason, bool bWasClean)
{
    {
        FScopeLock Lock(&Mutex);
        bConnected = false;
    }
    UE_LOG(LogBioFrameWS, Log, TEXT("BioFrame WebSocket closed (%d, clean=%d): %s"), StatusCode, bWasClean ? 1 : 0, *Reason);
}

void FBioFrameWebSocketClient::HandleMessage(const FString& Message)
{
    FBioFramePacket Packet;
    FString ParseError;
    if (!FBioFramePacketParser::ParseJson(Message, Packet, ParseError))
    {
        UE_LOG(LogBioFrameWS, Verbose, TEXT("Ignored non-BioFrame or malformed WS message: %s"), *ParseError);
        return;
    }

    bool bAccepted = false;
    int64 LastSeqSnapshot = -1;
    {
        FScopeLock Lock(&Mutex);
        bAccepted = SeqTracker.AcceptSeq(Packet.Seq);
        LastSeqSnapshot = SeqTracker.LastSeq;
    }
    if (!bAccepted)
    {
        UE_LOG(LogBioFrameWS, Verbose, TEXT("Dropped stale WS BioFrame seq=%lld (last=%lld)"), Packet.Seq, LastSeqSnapshot);
        return;
    }
    OnPacketReceived.ExecuteIfBound(Packet);
}

bool FBioFrameWebSocketClient::SendJsonString(const FString& Payload)
{
    TSharedPtr<IWebSocket, ESPMode::ThreadSafe> LocalSocket;
    {
        FScopeLock Lock(&Mutex);
        if (!bConnected || !Socket.IsValid())
        {
            return false;
        }
        LocalSocket = Socket;
    }
    if (!LocalSocket->IsConnected())
    {
        return false;
    }
    LocalSocket->Send(Payload);
    return true;
}

bool FBioFrameWebSocketClient::SendAttentionTarget(const FVector& TargetCoords, const FString& Space, float Salience, float DurationS, const FString& Label)
{
    if (!IsConnected())
    {
        return false;
    }
    TSharedRef<FJsonObject> Payload = MakeShared<FJsonObject>();
    Payload->SetStringField(TEXT("type"), TEXT("attention"));
    Payload->SetStringField(TEXT("space"), Space);
    Payload->SetNumberField(TEXT("salience"), Salience);
    Payload->SetNumberField(TEXT("duration_s"), DurationS);
    Payload->SetStringField(TEXT("label"), Label);

    TArray<TSharedPtr<FJsonValue>> TargetArr;
    TargetArr.Add(MakeShared<FJsonValueNumber>(TargetCoords.X));
    TargetArr.Add(MakeShared<FJsonValueNumber>(TargetCoords.Y));
    TargetArr.Add(MakeShared<FJsonValueNumber>(TargetCoords.Z));
    Payload->SetArrayField(TEXT("target"), TargetArr);

    FString OutStr;
    const TSharedRef<TJsonWriter<>> Writer = TJsonWriterFactory<>::Create(&OutStr);
    FJsonSerializer::Serialize(Payload, Writer);
    return SendJsonString(OutStr);
}

bool FBioFrameWebSocketClient::SendPerform(const FString& Text, const FString& Model, const FString& History, int32 Seed)
{
    if (!IsConnected())
    {
        return false;
    }
    TSharedRef<FJsonObject> Payload = MakeShared<FJsonObject>();
    Payload->SetStringField(TEXT("type"), TEXT("perform"));
    Payload->SetStringField(TEXT("text"), Text);
    if (!Model.IsEmpty())
    {
        Payload->SetStringField(TEXT("model"), Model);
    }
    Payload->SetStringField(TEXT("history"), History);
    Payload->SetNumberField(TEXT("seed"), Seed >= 0 ? Seed : 23);

    FString OutStr;
    const TSharedRef<TJsonWriter<>> Writer = TJsonWriterFactory<>::Create(&OutStr);
    FJsonSerializer::Serialize(Payload, Writer);
    return SendJsonString(OutStr);
}

bool FBioFrameWebSocketClient::SendStop()
{
    return SendJsonString(TEXT("{\"type\":\"stop\"}"));
}
