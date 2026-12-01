#pragma once

#include "CoreMinimal.h"
#include "BioFrameProtocol.h"
#include "Common/UdpSocketReceiver.h"
#include "Sockets.h"

/**
 * Thread-safe jitter & audio-sample sync ring buffer holding validated BioFrame v1 packets.
 * Aligns playback against UAudioComponent audio_time_s within < 33.3 ms tolerance using SLERP/linear interpolation.
 */
class BIOFRAMELIVELINK_API FBioFrameAudioSyncBuffer
{
public:
    explicit FBioFrameAudioSyncBuffer(int32 InCapacity = 128);

    void Push(const FBioFramePacket& Packet);
    bool SampleForAudioTime(double TargetAudioTimeS, double SyncToleranceS, FBioFramePacket& OutPacket, double& OutSyncErrorMs) const;
    bool GetLatest(FBioFramePacket& OutPacket) const;
    int32 Num() const;
    void Clear();

private:
    static FBioFramePacket InterpolatePackets(const FBioFramePacket& A, const FBioFramePacket& B, double Alpha);

    mutable FCriticalSection Mutex;
    TArray<FBioFramePacket> Ring;
    int32 Capacity = 128;
};

class BIOFRAMELIVELINK_API FBioFrameUdpReceiver
{
public:
    FBioFrameUdpReceiver();
    ~FBioFrameUdpReceiver();

    bool Start(const FString& BindAddress = TEXT("0.0.0.0"), int32 Port = 9765);
    void Stop();
    bool IsRunning() const { return bRunning; }

    bool PopSyncedFrame(double AudioTimeS, double SyncToleranceS, FBioFramePacket& OutPacket, double& OutSyncErrorMs) const;
    bool GetLatestFrame(FBioFramePacket& OutPacket) const;
    void PushExternalPacket(const FBioFramePacket& Packet);

    int64 GetAcceptedPackets() const { return SeqTracker.AcceptedPackets; }
    int64 GetDroppedPackets() const { return SeqTracker.DroppedPackets; }
    int64 GetStaleDroppedPackets() const { return SeqTracker.StaleDroppedPackets; }

private:
    void HandleUdpData(const FArrayReaderPtr& DataPtr, const FIPv4Endpoint& Endpoint);

    FSocket* Socket = nullptr;
    TUniquePtr<FUdpSocketReceiver> UdpReceiver;
    FBioFrameSeqTracker SeqTracker;
    FBioFrameAudioSyncBuffer SyncBuffer;
    FThreadSafeBool bRunning = false;
};
