#include "BioFrameUdpReceiver.h"
#include "BioFrameCoordConvert.h"
#include "Common/UdpSocketBuilder.h"
#include "Interfaces/IPv4/IPv4Address.h"
#include "SocketSubsystem.h"

DEFINE_LOG_CATEGORY_STATIC(LogBioFrameUDP, Log, All);

FBioFrameAudioSyncBuffer::FBioFrameAudioSyncBuffer(int32 InCapacity)
    : Capacity(FMath::Max(8, InCapacity))
{
    Ring.Reserve(Capacity);
}

void FBioFrameAudioSyncBuffer::Push(const FBioFramePacket& Packet)
{
    FScopeLock Lock(&Mutex);
    if (Ring.Num() > 0)
    {
        const FBioFramePacket& Prev = Ring.Last();
        const bool bStreamRestarted = (Packet.Seq == 0 && Prev.Seq > 10);
        if (!bStreamRestarted && Packet.Seq <= Prev.Seq)
        {
            return;
        }
        const bool bUtteranceChanged = (Prev.Clock.UtteranceId != Packet.Clock.UtteranceId);
        const bool bAudioTimeRestarted = (Packet.Clock.AudioTimeS + 0.05) < Prev.Clock.AudioTimeS;
        if (bUtteranceChanged || bAudioTimeRestarted || bStreamRestarted)
        {
            Ring.Reset();
        }
    }
    if (Ring.Num() >= Capacity)
    {
        Ring.RemoveAt(0, 1, EAllowShrinking::No);
    }
    Ring.Add(Packet);
}

int32 FBioFrameAudioSyncBuffer::Num() const
{
    FScopeLock Lock(&Mutex);
    return Ring.Num();
}

void FBioFrameAudioSyncBuffer::Clear()
{
    FScopeLock Lock(&Mutex);
    Ring.Reset();
}

bool FBioFrameAudioSyncBuffer::GetLatest(FBioFramePacket& OutPacket) const
{
    FScopeLock Lock(&Mutex);
    if (Ring.Num() == 0)
    {
        return false;
    }
    OutPacket = Ring.Last();
    return true;
}

FBioFramePacket FBioFrameAudioSyncBuffer::InterpolatePackets(const FBioFramePacket& A, const FBioFramePacket& B, double Alpha)
{
    const double ClampedAlpha = FMath::Clamp(Alpha, 0.0, 1.0);
    const float FAlpha = static_cast<float>(ClampedAlpha);
    if (ClampedAlpha <= 1e-4)
    {
        return A;
    }
    if (ClampedAlpha >= 1.0 - 1e-4)
    {
        return B;
    }

    FBioFramePacket Out = B;
    Out.TimestampMs = FMath::Lerp(A.TimestampMs, B.TimestampMs, ClampedAlpha);
    Out.Clock.AudioTimeS = FMath::Lerp(A.Clock.AudioTimeS, B.Clock.AudioTimeS, ClampedAlpha);
    Out.Clock.SampleIndex = static_cast<int64>(FMath::RoundToDouble(FMath::Lerp(static_cast<double>(A.Clock.SampleIndex), static_cast<double>(B.Clock.SampleIndex), ClampedAlpha)));

    Out.L0Affect.Arousal = FMath::Lerp(A.L0Affect.Arousal, B.L0Affect.Arousal, FAlpha);
    Out.L0Affect.Valence = FMath::Lerp(A.L0Affect.Valence, B.L0Affect.Valence, FAlpha);
    Out.L0Affect.Restraint = FMath::Lerp(A.L0Affect.Restraint, B.L0Affect.Restraint, FAlpha);
    {
        constexpr double BioFramePi = 3.1415926535897932;
        constexpr double BioFrameTau = 6.283185307179586;
        double DeltaPhase = FMath::Fmod(
            static_cast<double>(B.L0Affect.BreathPhase) - static_cast<double>(A.L0Affect.BreathPhase),
            BioFrameTau);
        if (DeltaPhase > BioFramePi)
        {
            DeltaPhase -= BioFrameTau;
        }
        else if (DeltaPhase < -BioFramePi)
        {
            DeltaPhase += BioFrameTau;
        }
        double InterpPhase = FMath::Fmod(static_cast<double>(A.L0Affect.BreathPhase) + DeltaPhase * ClampedAlpha, BioFrameTau);
        if (InterpPhase < 0.0)
        {
            InterpPhase += BioFrameTau;
        }
        float InterpPhaseF = static_cast<float>(InterpPhase);
        if (InterpPhaseF >= static_cast<float>(BioFrameTau) || InterpPhaseF < 0.0f)
        {
            InterpPhaseF = 0.0f;
        }
        Out.L0Affect.BreathPhase = InterpPhaseF;
    }
    Out.L0Affect.NasalInhale = FMath::Lerp(A.L0Affect.NasalInhale, B.L0Affect.NasalInhale, FAlpha);
    Out.L0Affect.BreathHz = FMath::Lerp(A.L0Affect.BreathHz, B.L0Affect.BreathHz, FAlpha);
    Out.L0Affect.Vasodilation = FMath::Lerp(A.L0Affect.Vasodilation, B.L0Affect.Vasodilation, FAlpha);
    Out.L0Affect.Sweat = FMath::Lerp(A.L0Affect.Sweat, B.L0Affect.Sweat, FAlpha);
    Out.L0Affect.TearWetness = FMath::Lerp(A.L0Affect.TearWetness, B.L0Affect.TearWetness, FAlpha);

    // SLERP all 42 body joints
    for (const auto& PairA : A.L1Body)
    {
        if (const FQuat* QB = B.L1Body.Find(PairA.Key))
        {
            Out.L1Body.Add(PairA.Key, FQuat::Slerp(PairA.Value, *QB, FAlpha).GetNormalized());
        }
    }

    // Linear interpolation for 51 ARKit face weights
    const int32 FaceCount = FMath::Min(A.L2Face.Num(), B.L2Face.Num());
    Out.L2Face.SetNumUninitialized(FaceCount);
    for (int32 i = 0; i < FaceCount; ++i)
    {
        Out.L2Face[i] = FMath::Clamp(FMath::Lerp(A.L2Face[i], B.L2Face[i], FAlpha), 0.0f, 1.0f);
    }

    Out.L3Organs.GazeTargetMm = FMath::Lerp(A.L3Organs.GazeTargetMm, B.L3Organs.GazeTargetMm, ClampedAlpha);
    Out.L3Organs.GazeTargetWorld = FMath::Lerp(A.L3Organs.GazeTargetWorld, B.L3Organs.GazeTargetWorld, ClampedAlpha);
    Out.L3Organs.LeftEyeDir = FMath::Lerp(A.L3Organs.LeftEyeDir, B.L3Organs.LeftEyeDir, ClampedAlpha).GetSafeNormal();
    Out.L3Organs.RightEyeDir = FMath::Lerp(A.L3Organs.RightEyeDir, B.L3Organs.RightEyeDir, ClampedAlpha).GetSafeNormal();
    Out.L3Organs.PupilMm = FMath::Lerp(A.L3Organs.PupilMm, B.L3Organs.PupilMm, FAlpha);
    Out.L3Organs.UpperLidL = FMath::Lerp(A.L3Organs.UpperLidL, B.L3Organs.UpperLidL, FAlpha);
    Out.L3Organs.UpperLidR = FMath::Lerp(A.L3Organs.UpperLidR, B.L3Organs.UpperLidR, FAlpha);
    Out.L3Organs.LowerLidL = FMath::Lerp(A.L3Organs.LowerLidL, B.L3Organs.LowerLidL, FAlpha);
    Out.L3Organs.LowerLidR = FMath::Lerp(A.L3Organs.LowerLidR, B.L3Organs.LowerLidR, FAlpha);
    Out.L3Organs.BlinkPulse = FMath::Max(A.L3Organs.BlinkPulse, B.L3Organs.BlinkPulse);
    Out.L3Organs.TearFilm = FMath::Lerp(A.L3Organs.TearFilm, B.L3Organs.TearFilm, FAlpha);
    Out.L3Organs.TongueLateralAperture = FMath::Lerp(A.L3Organs.TongueLateralAperture, B.L3Organs.TongueLateralAperture, FAlpha);
    Out.L3Organs.bHasTongueTipHeight = A.L3Organs.bHasTongueTipHeight || B.L3Organs.bHasTongueTipHeight;
    Out.L3Organs.TongueTipHeightMm = FMath::Lerp(A.L3Organs.bHasTongueTipHeight ? A.L3Organs.TongueTipHeightMm : 0.f,
        B.L3Organs.bHasTongueTipHeight ? B.L3Organs.TongueTipHeightMm : 0.f, FAlpha);
    Out.L3Organs.Tongue.TongueDrop = FMath::Lerp(A.L3Organs.Tongue.TongueDrop, B.L3Organs.Tongue.TongueDrop, FAlpha);
    Out.L3Organs.Tongue.TongueTipUp = FMath::Lerp(A.L3Organs.Tongue.TongueTipUp, B.L3Organs.Tongue.TongueTipUp, FAlpha);
    Out.L3Organs.Tongue.TongueBladeArch = FMath::Lerp(A.L3Organs.Tongue.TongueBladeArch, B.L3Organs.Tongue.TongueBladeArch, FAlpha);
    Out.L3Organs.Tongue.TongueBackRetract = FMath::Lerp(A.L3Organs.Tongue.TongueBackRetract, B.L3Organs.Tongue.TongueBackRetract, FAlpha);
    Out.L3Organs.BilabialSeal = FMath::Lerp(A.L3Organs.BilabialSeal, B.L3Organs.BilabialSeal, FAlpha);

    return Out;
}

bool FBioFrameAudioSyncBuffer::SampleForAudioTime(double TargetAudioTimeS, double SyncToleranceS, FBioFramePacket& OutPacket, double& OutSyncErrorMs) const
{
    FScopeLock Lock(&Mutex);
    if (Ring.Num() == 0)
    {
        return false;
    }

    const FString& ActiveUtteranceId = Ring.Last().Clock.UtteranceId;

    // Scan backward so recent/restarted utterances are never shadowed by earlier utterance trailing frames
    for (int32 i = Ring.Num() - 2; i >= 0; --i)
    {
        const FBioFramePacket& P0 = Ring[i];
        const FBioFramePacket& P1 = Ring[i + 1];
        if (P0.Clock.UtteranceId != ActiveUtteranceId || P1.Clock.UtteranceId != ActiveUtteranceId)
        {
            break;
        }
        const double T0 = P0.Clock.AudioTimeS;
        const double T1 = P1.Clock.AudioTimeS;
        if (TargetAudioTimeS >= T0 && TargetAudioTimeS <= T1 && T1 > T0 + 1e-6)
        {
            const double Alpha = (TargetAudioTimeS - T0) / (T1 - T0);
            OutPacket = InterpolatePackets(P0, P1, Alpha);
            OutSyncErrorMs = FMath::Abs(OutPacket.Clock.AudioTimeS - TargetAudioTimeS) * 1000.0;
            return true;
        }
    }

    // Fallback to nearest packet within the active utterance if outside bracket, reporting sync delta
    int32 BestIdx = Ring.Num() - 1;
    double BestAbsDiff = FMath::Abs(Ring[BestIdx].Clock.AudioTimeS - TargetAudioTimeS);
    for (int32 i = Ring.Num() - 2; i >= 0; --i)
    {
        if (Ring[i].Clock.UtteranceId != ActiveUtteranceId)
        {
            break;
        }
        const double Diff = FMath::Abs(Ring[i].Clock.AudioTimeS - TargetAudioTimeS);
        if (Diff < BestAbsDiff)
        {
            BestAbsDiff = Diff;
            BestIdx = i;
        }
    }

    if (BestAbsDiff <= SyncToleranceS || TargetAudioTimeS <= 0.0)
    {
        OutPacket = Ring[BestIdx];
        OutSyncErrorMs = BestAbsDiff * 1000.0;
        return true;
    }

    // Drift exceeded SyncToleranceS; still return latest frame to avoid visual freeze and report error
    OutPacket = Ring.Last();
    OutSyncErrorMs = BestAbsDiff * 1000.0;
    return true;
}

FBioFrameUdpReceiver::FBioFrameUdpReceiver()
    : SyncBuffer(128)
{
}

FBioFrameUdpReceiver::~FBioFrameUdpReceiver()
{
    Stop();
}

bool FBioFrameUdpReceiver::Start(const FString& BindAddress, int32 Port)
{
    Stop();
    SeqTracker.Reset();

    FIPv4Address Addr;
    if (!FIPv4Address::Parse(BindAddress, Addr))
    {
        Addr = FIPv4Address::Any;
    }
    const FIPv4Endpoint Endpoint(Addr, static_cast<uint16>(Port));

    Socket = FUdpSocketBuilder(TEXT("BioFrameUdpSocket"))
        .AsNonBlocking()
        .AsReusable()
        .BoundToEndpoint(Endpoint)
        .WithReceiveBufferSize(FBioFramePacketParser::UdpMaxBytes * 32)
        .Build();

    if (!Socket)
    {
        UE_LOG(LogBioFrameUDP, Error, TEXT("Failed to bind BioFrame UDP socket on %s:%d"), *BindAddress, Port);
        return false;
    }

    UdpReceiver = MakeUnique<FUdpSocketReceiver>(Socket, FTimespan::FromMilliseconds(2.0), TEXT("BioFrameUdpReceiverThread"));
    UdpReceiver->OnDataReceived().BindRaw(this, &FBioFrameUdpReceiver::HandleUdpData);
    UdpReceiver->Start();
    bRunning = true;

    UE_LOG(LogBioFrameUDP, Log, TEXT("BioFrame UDP receiver listening on %s:%d (max %d bytes)"), *BindAddress, Port, FBioFramePacketParser::UdpMaxBytes);
    return true;
}

void FBioFrameUdpReceiver::Stop()
{
    bRunning = false;
    if (UdpReceiver.IsValid())
    {
        UdpReceiver->Stop();
        UdpReceiver.Reset();
    }
    if (Socket)
    {
        Socket->Close();
        ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM)->DestroySocket(Socket);
        Socket = nullptr;
    }
    SyncBuffer.Clear();
}

void FBioFrameUdpReceiver::HandleUdpData(const FArrayReaderPtr& DataPtr, const FIPv4Endpoint& Endpoint)
{
    if (!DataPtr.IsValid())
    {
        return;
    }
    const int32 NumBytes = DataPtr->Num();
    if (NumBytes <= 0 || NumBytes > FBioFramePacketParser::UdpMaxBytes)
    {
        UE_LOG(LogBioFrameUDP, Warning, TEXT("Dropped UDP BioFrame datagram with invalid size %d bytes"), NumBytes);
        return;
    }

    FUTF8ToTCHAR Converter(reinterpret_cast<const ANSICHAR*>(DataPtr->GetData()), NumBytes);
    const FString JsonStr(Converter.Length(), Converter.Get());

    FBioFramePacket Packet;
    FString ParseError;
    if (!FBioFramePacketParser::ParseJson(JsonStr, Packet, ParseError))
    {
        UE_LOG(LogBioFrameUDP, Warning, TEXT("Dropped invalid UDP BioFrame packet: %s"), *ParseError);
        return;
    }

    if (!SeqTracker.AcceptSeq(Packet.Seq))
    {
        UE_LOG(LogBioFrameUDP, Verbose, TEXT("Dropped stale UDP packet seq=%lld (last=%lld)"), Packet.Seq, SeqTracker.LastSeq);
        return;
    }

    SyncBuffer.Push(Packet);
}

void FBioFrameUdpReceiver::PushExternalPacket(const FBioFramePacket& Packet)
{
    SyncBuffer.Push(Packet);
}

bool FBioFrameUdpReceiver::PopSyncedFrame(double AudioTimeS, double SyncToleranceS, FBioFramePacket& OutPacket, double& OutSyncErrorMs) const
{
    return SyncBuffer.SampleForAudioTime(AudioTimeS, SyncToleranceS, OutPacket, OutSyncErrorMs);
}

bool FBioFrameUdpReceiver::GetLatestFrame(FBioFramePacket& OutPacket) const
{
    return SyncBuffer.GetLatest(OutPacket);
}
