#include "BioFrameAnimInstance.h"
#include "Components/SkeletalMeshComponent.h"
#include "HAL/IConsoleManager.h"

namespace
{
TAutoConsoleVariable<int32> CVarOralShape(
    TEXT("a.BioFrame.OralShape"), 1,
    TEXT("Apply calibrated central lip and tongue deformations to the portrait after RigLogic."));
}

void UBioFrameAnimInstance::NativePostEvaluateAnimation()
{
    Super::NativePostEvaluateAnimation();
    // Post evaluation runs on the game thread after the facial rig has evaluated,
    // before the component flips its pose buffers. Never write the displayed pose.
    USkeletalMeshComponent* Mesh = GetSkelMeshComponent();
    if (!Mesh || !bDriveFaceCurves || !TongueClearance.bEnabled || !bHasPacket ||
        Mesh->GetAnimInstance() != this || Mesh->GetPredictedLODLevel() > 1 ||
        !GetWorld() || !GetWorld()->IsGameWorld() || !CVarOralShape.GetValueOnGameThread())
    {
        return;
    }
    auto Curve = [this](FName Name) { return CachedMorphCurves.FindRef(Name); };
    const float Pressure = FMath::Max3(Curve(TEXT("bilabial_seal")), Curve(TEXT("mouthPressLeft")),
                                        Curve(TEXT("mouthPressRight")));
    const float Free = (1.f - FMath::SmoothStep(.04f, .23f, Pressure)) *
        (1.f - FMath::SmoothStep(.18f, .38f, Curve(TEXT("mouthRollLower")))) *
        (1.f - FMath::SmoothStep(.09f, .21f, Curve(TEXT("mouthClose")))) *
        FMath::SmoothStep(.035f, .14f, Curve(TEXT("jawOpen")));
    if (Free <= 0.f || BilabialSeal > .25f)
    {
        return;
    }

    TArray<FTransform>& Pose = Mesh->GetEditableComponentSpaceTransforms();
    const int32 Left = Mesh->GetBoneIndex(TEXT("FACIAL_L_LipCorner"));
    const int32 Right = Mesh->GetBoneIndex(TEXT("FACIAL_R_LipCorner"));
    const int32 Lip = Mesh->GetBoneIndex(TEXT("FACIAL_C_LipLower"));
    const int32 Arch = Mesh->GetBoneIndex(TEXT("FACIAL_C_TeethLower"));
    const int32 Upper = Mesh->GetBoneIndex(TEXT("FACIAL_C_LipUpper"));
    if (!Pose.IsValidIndex(Left) || !Pose.IsValidIndex(Right) || !Pose.IsValidIndex(Lip) ||
        !Pose.IsValidIndex(Arch) || !Pose.IsValidIndex(Upper))
    {
        return;
    }
    const FVector Center = Pose[Lip].GetLocation();
    const FVector Across = (Pose[Left].GetLocation() - Pose[Right].GetLocation()).GetSafeNormal();
    const FVector Up = FVector::CrossProduct(Across, Center - Pose[Arch].GetLocation()).GetSafeNormal();
    const FVector Forward = FVector::CrossProduct(Up, Across);
    const double Height = FVector::DotProduct(Pose[Upper].GetLocation() - Center, Up);
    if (Height <= 1.25 || Height > 5.0 || Up.ContainsNaN() || Forward.ContainsNaN())
    {
        return;
    }
    // Offsets are in mm. A small set of component-space joints forms the
    // displacement field through the rig's skin weights. Moving a parent here
    // does not propagate a second displacement to its already posed children.
    auto Shift = [&](FName Joint, const FVector& DeltaMm, double Weight)
    {
        const int32 I = Mesh->GetBoneIndex(Joint);
        if (Pose.IsValidIndex(I) && !DeltaMm.ContainsNaN() &&
            FVector::DistSquared(Pose[I].GetLocation(), Center) < 64.)
        {
            Pose[I].AddToTranslation(DeltaMm * (.1 * Weight));
        }
    };
    const float Round = FMath::Max(Curve(TEXT("mouthPucker")), Curve(TEXT("mouthFunnel")));
    const float Open = Free * FMath::SmoothStep(1.30f, 1.88f, static_cast<float>(Height));
    const float Depress = .5f * (Curve(TEXT("mouthLowerDownLeft")) + Curve(TEXT("mouthLowerDownRight")));
    const float Flex = FMath::Clamp(2.2f * Depress - 1.4f * Curve(TEXT("mouthShrugLower")), -.55f, .85f);
    const float Depth = FMath::Clamp(Curve(TEXT("lowerLipForward")), -.35f, .35f);
    const FVector LipOffset = Open * (1.f - FMath::SmoothStep(.17f, .54f, Round)) *
        (Forward * (.65f * Depth + .16f * Flex) - Up * (.48f * Flex));
    Shift(TEXT("FACIAL_C_LipLower"), LipOffset, 1.);
    Shift(TEXT("FACIAL_C_LipLowerSkin"), LipOffset, .20);
    Shift(TEXT("FACIAL_L_12IPV_LipLower2"), LipOffset, .72);
    Shift(TEXT("FACIAL_R_12IPV_LipLower2"), LipOffset, .72);
    Shift(TEXT("FACIAL_L_12IPV_LipLower3"), LipOffset, .82);
    Shift(TEXT("FACIAL_R_12IPV_LipLower3"), LipOffset, .82);
    Shift(TEXT("FACIAL_L_12IPV_LipLower4"), LipOffset, .52);
    Shift(TEXT("FACIAL_R_12IPV_LipLower4"), LipOffset, .52);

    // Shape the dorsum independently of the dental support and the tongue tip.
    // Yield to an impending tip contact as well as the smoothed current one.
    const float Tip = FMath::Max(Tongue4Dof.TongueTipUp, Curve(TEXT("tongueTipUp")));
    const float Blade = FMath::Max(Tongue4Dof.TongueBladeArch, Curve(TEXT("tongueBladeArch")));
    const float Dorsum = Open * FMath::SmoothStep(.16f, .62f, Round) *
        (1.f - FMath::SmoothStep(.04f, .30f, Tip)) * (1.f - FMath::SmoothStep(.18f, .47f, Blade)) *
        (1.f - FMath::SmoothStep(.04f, .18f, FMath::Abs(L3Organs.TongueLateralAperture)));
    if (Dorsum <= 0.f)
    {
        return;
    }
    const FVector Bend = -Up * (Dorsum * (1.15f + .45f * Curve(TEXT("tongueDrop"))));
    Shift(TEXT("FACIAL_C_TongueUpper3"), Bend, 1.);
    Shift(TEXT("FACIAL_C_Tongue3"), Bend, .72);
    Shift(TEXT("FACIAL_C_TongueUpper2"), Bend, .40);
    Shift(TEXT("FACIAL_C_Tongue2"), Bend, .22);

    // Lowering only the back of the tongue has very little effect on the
    // surface seen through a round lip opening. Let a free anterior tongue
    // recede parallel to the bite plane. Keep the fitted tip height along
    // the upper/lower dental axis and never pull through an apical gesture.
    const int32 Roof = Mesh->GetBoneIndex(TEXT("FACIAL_C_TeethUpper"));
    const int32 Front = Mesh->GetBoneIndex(TEXT("FACIAL_C_Tongue4"));
    if (!Pose.IsValidIndex(Roof) || !Pose.IsValidIndex(Front))
    {
        return;
    }
    const FVector Occlusal = Pose[Roof].GetLocation() - Pose[Arch].GetLocation();
    const FVector Out = FVector::CrossProduct(Occlusal, Across).GetSafeNormal();
    if (FVector::DotProduct(Forward, Out) < .90)
    {
        return;
    }
    const float ReachMm = static_cast<float>(10. * FVector::DotProduct(
        Pose[Front].GetLocation() - Pose[Roof].GetLocation(), Out));
    const float Available = FMath::SmoothStep(5.f, 10.5f, ReachMm) *
        (1.f - FMath::SmoothStep(.025f, .15f, Tip)) *
        (1.f - FMath::SmoothStep(.12f, .30f, Blade));
    const FVector Recession = -Out * (1.85f * Dorsum * Available);
    Shift(TEXT("FACIAL_C_Tongue4"), Recession, 1.);
    Shift(TEXT("FACIAL_L_TongueSide4"), Recession, .78);
    Shift(TEXT("FACIAL_R_TongueSide4"), Recession, .78);
    Shift(TEXT("FACIAL_C_Tongue3"), Recession, .38);
    Shift(TEXT("FACIAL_C_TongueUpper3"), Recession, .36);
    Shift(TEXT("FACIAL_C_TongueLower3"), Recession, .22);
}

