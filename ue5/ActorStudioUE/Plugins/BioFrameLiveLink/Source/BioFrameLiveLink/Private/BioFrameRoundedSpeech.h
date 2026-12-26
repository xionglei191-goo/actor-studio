#pragma once

#include "CoreMinimal.h"
#include "BioFrameProtocol.h"

namespace BioFrameRoundedSpeech
{
    // Indices in FBioFramePacketParser::GetCanonicalFaceNames, checked in the rig test.
    enum EChannel : int32
    {
        Jaw = 24, Close = 26, Funnel = 31, DepressL = 33, DepressR = 34, PressL = 35, PressR = 36,
        Pucker = 37, Roll = 39, Chin = 41, RaiseL = 47, RaiseR = 48
    };

    // Evaluate once per new target, before RigLogic expansion and the animation-clock filter.
    // Keep the jaw and the lower teeth rigidly connected. The lip rides up over the
    // incisors while the mandible and upper lip give back most of the lost aperture.
    inline void Shape(TArray<float>& Face, const FBioFrameOrgans& Organs, EBioFrameStage Stage)
    {
        if (Stage != EBioFrameStage::Speaking || !Face.IsValidIndex(RaiseR))
        {
            return;
        }
        const float Round = FMath::Max(Face[Funnel], Face[Pucker]);
        const float Pressure = FMath::Max3(Organs.BilabialSeal, Face[PressL], Face[PressR]);
        const float Room = FMath::SmoothStep(.22f, .55f, Round) * FMath::SmoothStep(.07f, .18f, Face[Jaw]) *
            (1.f - FMath::SmoothStep(.32f, .49f, Face[Jaw])) *
            (1.f - FMath::SmoothStep(.13f, .33f, Pressure)) *
            (1.f - FMath::SmoothStep(.16f, .36f, Face[Roll])) *
            (1.f - FMath::SmoothStep(.18f, .32f, Face[Close])) *
            (1.f - FMath::SmoothStep(.16f, .37f, Face[Chin]));
        if (Room <= 0.f)
        {
            return;
        }

        // A new jaw angle changes the oral frame for the calibrated tongue targets.
        // Yield to tip, blade and side contact; keep the height and seal channels intact.
        const float Drive = Room * (1.f - FMath::SmoothStep(.08f, .30f, Organs.Tongue.TongueTipUp)) *
            (1.f - FMath::SmoothStep(.18f, .47f, Organs.Tongue.TongueBladeArch)) *
            (1.f - FMath::SmoothStep(.12f, .31f, FMath::Abs(Organs.TongueLateralAperture)));
        if (Drive <= 0.f)
        {
            return;
        }
        Face[Chin] += .30f * Drive;
        Face[DepressL] *= 1.f - .52f * Drive;
        Face[DepressR] *= 1.f - .52f * Drive;
        Face[RaiseL] = FMath::Min(1.f, Face[RaiseL] + .15f * Drive);
        Face[RaiseR] = FMath::Min(1.f, Face[RaiseR] + .15f * Drive);
        Face[Jaw] += .075f * Drive;
        Face[Close] *= 1.f - .42f * Drive;
    }

    inline float EdgeMargin(float Retraction, float Thin)
    {
        const float Back = FMath::SmoothStep(.04f, .20f, Retraction);
        // Deep retraction brings the side of the tongue close to the incisal corner
        // even when the central clearance looks sufficient. Use a second, bounded
        // ramp for that range, including the lateral compression of the tongue.
        const float Deep = FMath::SmoothStep(.15f, .31f, Retraction);
        return .58f * Back + Deep * (.26f + .08f * FMath::SmoothStep(.02f, .13f, Thin));
    }

    // Joint spacing includes lip thickness. Use the finalized mouth in local cm,
    // not a fixed screen region or the unfiltered jaw target. The material still
    // computes per-pixel attenuation from the surface distance to the lip opening.
    inline float Falloff(float Base, float Round, float Width, float Height)
    {
        const float Occlusion = FMath::SmoothStep(.18f, .48f, Round) *
            (1.f - FMath::SmoothStep(3.65f, 4.60f, Width)) *
            (1.f - FMath::SmoothStep(1.90f, 2.60f, Height));
        return Base + FMath::Min(.20f, FMath::Max(0.f, Base * .36f)) * Occlusion;
    }
}

