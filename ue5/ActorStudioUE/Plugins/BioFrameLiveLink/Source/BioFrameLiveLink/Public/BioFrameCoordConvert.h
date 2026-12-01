#pragma once

#if defined(BIOFRAME_STANDALONE_TEST)
#include <cmath>

#ifndef BIOFRAMELIVELINK_API
#define BIOFRAMELIVELINK_API
#endif

#ifndef FORCEINLINE
#define FORCEINLINE inline
#endif

struct FVector
{
    double X = 0.0;
    double Y = 0.0;
    double Z = 0.0;

    FVector() = default;
    FVector(double InX, double InY, double InZ) : X(InX), Y(InY), Z(InZ) {}

    double SizeSquared() const { return X * X + Y * Y + Z * Z; }
    double Size() const { return std::sqrt(SizeSquared()); }
    bool ContainsNaN() const { return !std::isfinite(X) || !std::isfinite(Y) || !std::isfinite(Z); }

    FVector GetSafeNormal(double Tolerance = 1e-8) const
    {
        const double Len = Size();
        if (Len < Tolerance)
        {
            return FVector(1.0, 0.0, 0.0);
        }
        return FVector(X / Len, Y / Len, Z / Len);
    }
};

struct FQuat
{
    double X = 0.0;
    double Y = 0.0;
    double Z = 0.0;
    double W = 1.0;

    static const FQuat Identity;

    FQuat() = default;
    FQuat(double InX, double InY, double InZ, double InW) : X(InX), Y(InY), Z(InZ), W(InW) {}

    double SizeSquared() const { return X * X + Y * Y + Z * Z + W * W; }
    double Size() const { return std::sqrt(SizeSquared()); }
    bool ContainsNaN() const
    {
        return !std::isfinite(X) || !std::isfinite(Y) || !std::isfinite(Z) || !std::isfinite(W);
    }

    FQuat GetNormalized(double Tolerance = 1e-8) const
    {
        const double Len = Size();
        if (Len < Tolerance)
        {
            return FQuat(0.0, 0.0, 0.0, 1.0);
        }
        return FQuat(X / Len, Y / Len, Z / Len, W / Len);
    }

    FQuat Inverse() const
    {
        const double LenSq = SizeSquared();
        if (LenSq < 1e-12)
        {
            return FQuat(0.0, 0.0, 0.0, 1.0);
        }
        return FQuat(-X / LenSq, -Y / LenSq, -Z / LenSq, W / LenSq);
    }

    FQuat operator*(const FQuat& Rhs) const
    {
        return FQuat(
            W * Rhs.X + X * Rhs.W + Y * Rhs.Z - Z * Rhs.Y,
            W * Rhs.Y - X * Rhs.Z + Y * Rhs.W + Z * Rhs.X,
            W * Rhs.Z + X * Rhs.Y - Y * Rhs.X + Z * Rhs.W,
            W * Rhs.W - X * Rhs.X - Y * Rhs.Y - Z * Rhs.Z
        );
    }

    static FQuat Slerp(const FQuat& A, const FQuat& B, double Alpha)
    {
        const double T = Alpha < 0.0 ? 0.0 : (Alpha > 1.0 ? 1.0 : Alpha);
        FQuat Q1 = A.GetNormalized();
        FQuat Q2 = B.GetNormalized();
        double Dot = Q1.X * Q2.X + Q1.Y * Q2.Y + Q1.Z * Q2.Z + Q1.W * Q2.W;
        if (Dot < 0.0)
        {
            Q2 = FQuat(-Q2.X, -Q2.Y, -Q2.Z, -Q2.W);
            Dot = -Dot;
        }
        if (Dot > 0.9995)
        {
            return FQuat(
                Q1.X + T * (Q2.X - Q1.X),
                Q1.Y + T * (Q2.Y - Q1.Y),
                Q1.Z + T * (Q2.Z - Q1.Z),
                Q1.W + T * (Q2.W - Q1.W)
            ).GetNormalized();
        }
        const double ClampedDot = Dot > 1.0 ? 1.0 : Dot;
        const double Theta = std::acos(ClampedDot);
        const double SinTheta = std::sin(Theta);
        const double W0 = std::sin((1.0 - T) * Theta) / SinTheta;
        const double W1 = std::sin(T * Theta) / SinTheta;
        return FQuat(
            W0 * Q1.X + W1 * Q2.X,
            W0 * Q1.Y + W1 * Q2.Y,
            W0 * Q1.Z + W1 * Q2.Z,
            W0 * Q1.W + W1 * Q2.W
        ).GetNormalized();
    }
};

inline const FQuat FQuat::Identity = FQuat(0.0, 0.0, 0.0, 1.0);
#else
#include "CoreMinimal.h"
#endif

/**
 * Closed-form coordinate and quaternion conversions between:
 *   - glTF / Three.js canonical BioFrame v1 space: Right-handed Y-up (+X left, +Y up, +Z forward), metres, [x,y,z,w]
 *   - UE5 world/bone space: Left-handed Z-up (+X forward, +Y right, +Z up), centimetres, FQuat(X,Y,Z,W)
 *
 * Basis matrix M (det(M) = -1):
 *   X_ue =  100 * Z_gltf
 *   Y_ue = -100 * X_gltf
 *   Z_ue =  100 * Y_gltf
 *
 * Quaternion conjugation R_ue = M * R_gltf * M^T:
 *   q_ue = (-q_z, +q_x, -q_y, q_w)
 */
struct BIOFRAMELIVELINK_API FBioFrameCoordConvert
{
    static FORCEINLINE FQuat NormalizeSafe(const FQuat& Q, double Tolerance = 1e-8)
    {
        if (Q.ContainsNaN())
        {
            return FQuat::Identity;
        }
        const double LenSq = Q.SizeSquared();
        if (LenSq < Tolerance * Tolerance)
        {
            return FQuat::Identity;
        }
        return Q.GetNormalized();
    }

    static FORCEINLINE FVector GltfPosToUe5Cm(const FVector& PosM)
    {
        if (PosM.ContainsNaN())
        {
            return FVector(0.0, 0.0, 0.0);
        }
        return FVector(PosM.Z * 100.0, -PosM.X * 100.0, PosM.Y * 100.0);
    }

    static FORCEINLINE FVector Ue5CmToGltfPos(const FVector& PosCm)
    {
        if (PosCm.ContainsNaN())
        {
            return FVector(0.0, 0.0, 0.0);
        }
        return FVector(-PosCm.Y / 100.0, PosCm.Z / 100.0, PosCm.X / 100.0);
    }

    static FORCEINLINE FVector GltfDirToUe5(const FVector& Dir)
    {
        if (Dir.ContainsNaN())
        {
            return FVector(1.0, 0.0, 0.0);
        }
        return FVector(Dir.Z, -Dir.X, Dir.Y).GetSafeNormal();
    }

    static FORCEINLINE FQuat GltfQuatToUe5(const FQuat& QGltf)
    {
        const FQuat Q = NormalizeSafe(QGltf);
        return FQuat(-Q.Z, Q.X, -Q.Y, Q.W).GetNormalized();
    }

    static FORCEINLINE FQuat Ue5QuatToGltf(const FQuat& QUe)
    {
        const FQuat Q = NormalizeSafe(QUe);
        return FQuat(Q.Y, -Q.Z, -Q.X, Q.W).GetNormalized();
    }

    /** Neutral-subtracted delta rotation in glTF space: q_delta = q_gltf * q_neutral^-1 */
    static FORCEINLINE FQuat ComputeNeutralDeltaGltf(const FQuat& QGltf, const FQuat& QNeutralGltf)
    {
        const FQuat Q = NormalizeSafe(QGltf);
        const FQuat QN = NormalizeSafe(QNeutralGltf);
        return (Q * QN.Inverse()).GetNormalized();
    }

    /**
     * Step 3 of MetaHuman 3-step retargeting chain:
     *   q_local = B_ue_world^-1 * q_delta_ue * B_ue_world
     *   q_final = B_ue_rest_local * q_local
     */
    static FORCEINLINE FQuat RetargetToTargetBoneLocal(
        const FQuat& QDeltaUe,
        const FQuat& TargetBoneRestWorldUe,
        const FQuat& TargetBoneRestLocalUe)
    {
        const FQuat Delta = NormalizeSafe(QDeltaUe);
        const FQuat World = NormalizeSafe(TargetBoneRestWorldUe);
        const FQuat RestLocal = NormalizeSafe(TargetBoneRestLocalUe);
        const FQuat QConj = (World.Inverse() * Delta * World).GetNormalized();
        return (RestLocal * QConj).GetNormalized();
    }
};
