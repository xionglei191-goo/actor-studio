#pragma once

#include "CoreMinimal.h"
#include "BioFrameProtocol.h"

/** Maps neutral-relative speaking gestures onto the studio bust, in glTF axes and radians. */
struct FBioFramePortraitMotion
{
    // Returns true after a seek or a gap, so an old angular velocity can be discarded.
    bool Observe(const FBioFramePacket& Packet, const TMap<FName, FQuat>& NeutralPose);
    FQuat MapJoint(FName Joint, const FQuat& Delta) const;
    static float SmoothingTime(FName Bone);
    /** Same rotation for both incoming gaze rays. All inputs are relative to the rig, not the camera. */
    static FQuat EyeSpaceDelta(const FQuat& InputHeadDelta, const FQuat& BindHeadComponent,
        const FQuat& ShownHeadComponent, bool bMeshFacesPlusY);

private:
    TOptional<double> LastTimeMs;
    TOptional<double> RestingPitch;
    double TrunkPitchCorrection = 0.0;
    double SpeechWeight = 0.0;
    TOptional<FQuat> PreviousHead, PreviousChest;
    double ListeningSupport = 0.0;
};

