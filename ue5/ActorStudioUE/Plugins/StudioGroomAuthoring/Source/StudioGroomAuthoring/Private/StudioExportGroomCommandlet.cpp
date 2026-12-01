#include "StudioExportGroomCommandlet.h"
#include "GroomAsset.h"
#include "GroomSettings.h"
#include "HairDescription.h"
#include "HAL/FileManager.h"
#include "Misc/Paths.h"
#include "Serialization/Archive.h"

int32 UStudioExportGroomCommandlet::Main(const FString& Params)
{
    FString AssetPath;
    if (!FParse::Value(*Params, TEXT("Groom="), AssetPath))
    {
        UE_LOG(LogTemp, Error, TEXT("Supply -Groom=/Package/Path/Asset.Asset"));
        return 1;
    }
    const UGroomAsset* Groom = LoadObject<UGroomAsset>(nullptr, *AssetPath);
    if (!Groom)
    {
        UE_LOG(LogTemp, Error, TEXT("Could not open groom %s"), *AssetPath);
        return 2;
    }
    const FHairDescription Hair = Groom->GetHairDescription();
    const auto Counts = Hair.StrandAttributes().GetAttributesRef<int32>(HairAttribute::Strand::VertexCount);
    const auto Groups = Hair.StrandAttributes().GetAttributesRef<int32>(HairAttribute::Strand::GroupID);
    const auto Guides = Hair.StrandAttributes().GetAttributesRef<int32>(HairAttribute::Strand::Guide);
    const auto Positions = Hair.VertexAttributes().GetAttributesRef<FVector3f>(HairAttribute::Vertex::Position);
    const auto VertexWidths = Hair.VertexAttributes().GetAttributesRef<float>(HairAttribute::Vertex::Width);
    const auto StrandWidths = Hair.StrandAttributes().GetAttributesRef<float>(HairAttribute::Strand::Width);
    const auto GroomWidths = Hair.GroomAttributes().GetAttributesRef<float>(HairAttribute::Groom::Width);
    if (!Hair.IsValid() || !Counts.IsValid() || !Positions.IsValid())
    {
        UE_LOG(LogTemp, Error, TEXT("No strand description in %s"), *AssetPath);
        return 3;
    }
    const FString Directory = FPaths::Combine(FPaths::ProjectDir(), TEXT("Staging/BioHumanGroom/Sources"));
    IFileManager::Get().MakeDirectory(*Directory, true);
    const FString Destination = FPaths::Combine(Directory, Groom->GetName() + TEXT(".curves"));
    const FString Temporary = Destination + TEXT(".partial");
    TUniquePtr<FArchive> Out(IFileManager::Get().CreateFileWriter(*Temporary));
    if (!Out) return 4;
    int32 StrandCount = Hair.GetNumStrands();
    int32 PointCount = Hair.GetNumVertices();
    uint32 Magic = 0x31434853; // SHC1, little endian
    *Out << Magic << StrandCount << PointCount;
    int32 VertexIndex = 0;
    for (int32 S = 0; S < StrandCount; ++S)
    {
        const FStrandID Strand(S);
        int32 Length = Counts[Strand];
        int32 Group = Groups.IsValid() ? Groups[Strand] : 0;
        int32 Guide = Guides.IsValid() ? Guides[Strand] : 0;
        *Out << Length << Group << Guide;
        VertexIndex += Length;
    }
    if (VertexIndex != PointCount) return 5;
    VertexIndex = 0;
    for (int32 S = 0; S < StrandCount; ++S)
    {
        const FStrandID Strand(S);
        const float DefaultWidth = StrandWidths.IsValid() ? StrandWidths[Strand]
            : GroomWidths.IsValid() ? GroomWidths[FGroomID(0)] : 0.006f;
        for (int32 I = 0; I < Counts[Strand]; ++I)
        {
            const FVertexID Vertex(VertexIndex++);
            FVector3f Position = Positions[Vertex];
            float Width = VertexWidths.IsValid() ? VertexWidths[Vertex] : DefaultWidth;
            *Out << Position.X << Position.Y << Position.Z << Width;
        }
    }
    if (!Out->Close() || Out->IsError()) return 6;
    Out.Reset();
    if (!IFileManager::Get().Move(*Destination, *Temporary, true)) return 7;
    UE_LOG(LogTemp, Display, TEXT("Saved %d strands, %d points to %s"), StrandCount, PointCount, *Destination);
    return 0;
}
