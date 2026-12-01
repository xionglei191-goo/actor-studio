#include "StudioShapeConchaCommandlet.h"

#include "AssetCompilingManager.h"
#include "Engine/SkeletalMesh.h"
#include "MeshDescription.h"
#include "Misc/FileHelper.h"
#include "Misc/PackageName.h"
#include "SkeletalMeshAttributes.h"
#include "UObject/MetaData.h"
#include "UObject/SavePackage.h"

namespace
{
const TCHAR* const FacePath = TEXT("/Game/BioHuman/MetaHumans/MHC_EastAsian_Host/Face/SKM_MHC_EastAsian_Host_FaceMesh.SKM_MHC_EastAsian_Host_FaceMesh");
const TCHAR* const ShapeKey = TEXT("StudioLeftConchaNeutral");

float Gaussian(float X, float Y)
{
    return FMath::Exp(-0.5f * (X * X + Y * Y));
}

struct FFold
{
    float Pad;
    float Border;
};

FFold FoldAt(const FVector2f UV)
{
    const float U = (1024 * UV.X - 109) / 89;
    const float V = (1024 * UV.Y - 370) / 210;
    const float Inside = FMath::SmoothStep(.354f, .427f, U) * (1 - FMath::SmoothStep(.765f, .836f, U))
                       * FMath::SmoothStep(.553f, .604f, V) * (1 - FMath::SmoothStep(.720f, .771f, V));
    const float LowerMargin = .627f + .15f * (U - .475f);
    return {Inside * Gaussian((U - .664f) / .099f, (V - .694f) / .040f),
            Inside * Gaussian((U - .491f) / .105f, (V - LowerMargin) / .031f)};
}

FVector3f GeometricNormal(const FMeshDescription& Mesh, FVertexID Vertex)
{
    const auto Positions = Mesh.VertexAttributes().GetAttributesRef<FVector3f>(MeshAttribute::Vertex::Position);
    FVector3f Total(0);
    for (FTriangleID Tri : Mesh.GetVertexConnectedTriangles(Vertex))
    {
        const auto V = Mesh.GetTriangleVertices(Tri);
        Total += FVector3f::CrossProduct(Positions[V[1]] - Positions[V[0]], Positions[V[2]] - Positions[V[0]]);
    }
    return Total.GetSafeNormal();
}

// Imported material names differ between assembled LODs. Resolve the group on the
// same skin surface at a point on the conchal wall, in neutral head space.
FPolygonGroupID EarSkinGroup(const FMeshDescription& Mesh)
{
    const auto Positions = Mesh.VertexAttributes().GetAttributesRef<FVector3f>(MeshAttribute::Vertex::Position);
    const FVector3f Anchor(-6.82f, -.044f, 152.59f);
    float Nearest = 4.f;
    FPolygonGroupID Skin = FPolygonGroupID::Invalid;
    for (FTriangleID Tri : Mesh.Triangles().GetElementIDs())
    {
        const auto V = Mesh.GetTriangleVertices(Tri);
        const FVector3f Center = (Positions[V[0]] + Positions[V[1]] + Positions[V[2]]) / 3.f;
        const float D = FVector3f::DistSquared(Anchor, Center);
        if (D < Nearest)
        {
            Nearest = D;
            Skin = Mesh.GetTrianglePolygonGroup(Tri);
        }
    }
    return Skin;
}

int32 ShapeLOD(FMeshDescription& Mesh, float Strength, float& MaxMM)
{
    FSkeletalMeshAttributes Attributes(Mesh);
    auto Positions = Attributes.GetVertexPositions();
    auto Normals = Attributes.GetVertexInstanceNormals();
    auto Tangents = Attributes.GetVertexInstanceTangents();
    const auto UVs = Attributes.GetVertexInstanceUVs();
    const FPolygonGroupID SkinGroup = EarSkinGroup(Mesh);
    if (SkinGroup == FPolygonGroupID::Invalid) return 0;
    TMap<FVertexID, FVector3f> Offsets;
    TSet<FVertexID> FrameVertices;
    for (FVertexID Vertex : Mesh.Vertices().GetElementIDs())
    {
        const FVector3f P = Positions[Vertex];
        if (P.X > -6.15f || P.Z < 149 || P.Z > 157 || FMath::Abs(P.Y) > 5) continue;
        const auto Instances = Mesh.GetVertexVertexInstanceIDs(Vertex);
        if (Instances.IsEmpty()) continue;
        const FFold W = FoldAt(UVs.Get(Instances[0], 0));
        if (FMath::Max(W.Pad, W.Border) < .002f) continue;
        bool bSkin = true;
        const auto Triangles = Mesh.GetVertexConnectedTriangles(Vertex);
        for (FTriangleID Tri : Triangles)
        {
            if (Mesh.GetTrianglePolygonGroup(Tri) != SkinGroup)
            {
                bSkin = false;
                break;
            }
        }
        if (!bSkin) continue;
        FVector3f N(0);
        for (FVertexInstanceID Corner : Instances) N += Normals[Corner];
        N.Normalize();
        FVector3f Mean(0);
        const auto Neighbors = Mesh.GetVertexAdjacentVertices(Vertex);
        for (FVertexID Neighbor : Neighbors) Mean += Positions[Neighbor];
        if (!Neighbors.IsEmpty()) Mean /= Neighbors.Num();
        const float Curvature = FMath::Clamp(FVector3f::DotProduct(Mean - P, N), -.045f, .045f);
        // Centimeters in the host's neutral mesh. Draw the antitragus slightly
        // up into the lower return and reduce the outward prominence of the pad.
        const float NormalOffset = -.105f * W.Pad - .028f * W.Border
                                 + .65f * (W.Pad + .60f * W.Border) * Curvature;
        const FVector3f Delta = Strength * (NormalOffset * N
            + FVector3f(0, -.024f * W.Pad, .149f * W.Pad + .055f * W.Border));
        if (Delta.SizeSquared() < 1.e-8f) continue;
        Offsets.Add(Vertex, Delta);
        MaxMM = FMath::Max(MaxMM, 10 * Delta.Size());
        for (FTriangleID Tri : Triangles)
            for (FVertexID Adjacent : Mesh.GetTriangleVertices(Tri)) FrameVertices.Add(Adjacent);
    }
    TMap<FVertexID, FVector3f> OriginalNormals;
    for (FVertexID Vertex : FrameVertices) OriginalNormals.Add(Vertex, GeometricNormal(Mesh, Vertex));
    for (const auto& Pair : Offsets) Positions[Pair.Key] += Pair.Value;
    for (const auto& Pair : OriginalNormals)
    {
        const FVector3f After = GeometricNormal(Mesh, Pair.Key);
        if (Pair.Value.IsNearlyZero() || After.IsNearlyZero() || After.Equals(Pair.Value, 1.e-6f)) continue;
        const FQuat4f Transport = FQuat4f::FindBetweenNormals(Pair.Value, After);
        for (FVertexInstanceID Corner : Mesh.GetVertexVertexInstanceIDs(Pair.Key))
        {
            Normals[Corner] = Transport.RotateVector(Normals[Corner]).GetSafeNormal();
            Tangents[Corner] = Transport.RotateVector(Tangents[Corner]).GetSafeNormal();
        }
    }
    return Offsets.Num();
}
}

int32 UStudioShapeConchaCommandlet::Main(const FString& Params)
{
    float Strength = .82f;
    FParse::Value(*Params, TEXT("Strength="), Strength);
    FString Report;
    if (!FParse::Value(*Params, TEXT("Report="), Report) || Strength <= 0 || Strength > 1.7f) return 1;
    USkeletalMesh* Head = LoadObject<USkeletalMesh>(nullptr, FacePath);
    if (!Head || Head->GetLODNum() != 4) return 2;
    UPackage* Package = Head->GetOutermost();
    FMetaData& Metadata = Package->GetMetaData();
    const FString Recipe = FString::Printf(TEXT("1:%.4f"), Strength);
    const FString Existing = Metadata.GetValue(Head, ShapeKey);
    if (!Existing.IsEmpty())
    {
        if (Existing != Recipe) return 3;
        return FFileHelper::SaveStringToFile(TEXT("Already applied\n"), *Report) ? 0 : 4;
    }
    Head->Modify();
    Head->PreEditChange(nullptr);
    FString Output(TEXT("lod,vertices_changed,maximum_offset_mm\n"));
    for (int32 LOD = 0; LOD < Head->GetLODNum(); ++LOD)
    {
        FMeshDescription* Description = Head->GetMeshDescription(LOD);
        if (!Description) return 5;
        Head->ModifyMeshDescription(LOD);
        float MaxMM = 0;
        const int32 Count = ShapeLOD(*Description, Strength, MaxMM);
        Output += FString::Printf(TEXT("%d,%d,%.6f\n"), LOD, Count, MaxMM);
        UE_LOG(LogTemp, Display, TEXT("Conchal sculpt: LOD %d, %d positions, peak %.4f mm"), LOD, Count, MaxMM);
        if (LOD == 0 && (Count < 20 || Count > 520 || MaxMM > 3.5f)) return 6;
        if (Count && !Head->CommitMeshDescription(LOD)) return 7;
    }
    Head->PostEditChange();
    FAssetCompilingManager::Get().FinishAllCompilation();
    Metadata.SetValue(Head, ShapeKey, *Recipe);
    Package->MarkPackageDirty();
    FSavePackageArgs SaveArgs;
    SaveArgs.TopLevelFlags = RF_Public | RF_Standalone;
    const FString Filename = FPackageName::LongPackageNameToFilename(Package->GetName(), FPackageName::GetAssetPackageExtension());
    if (!UPackage::SavePackage(Package, Head, *Filename, SaveArgs)) return 8;
    return FFileHelper::SaveStringToFile(Output, *Report) ? 0 : 9;
}
