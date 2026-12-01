using UnrealBuildTool;

public class StudioGroomAuthoring : ModuleRules
{
    public StudioGroomAuthoring(ReadOnlyTargetRules target) : base(target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PrivateDependencyModuleNames.AddRange(new[] { "Core", "CoreUObject", "Engine", "HairStrandsCore", "MeshDescription", "StaticMeshDescription", "SkeletalMeshDescription", "UnrealEd" });
    }
}
