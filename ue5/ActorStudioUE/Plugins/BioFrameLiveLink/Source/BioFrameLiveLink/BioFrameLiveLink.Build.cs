using UnrealBuildTool;

public class BioFrameLiveLink : ModuleRules
{
    public BioFrameLiveLink(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

        PublicDependencyModuleNames.AddRange(new string[]
        {
            "Core",
            "CoreUObject",
            "Engine",
            "LiveLinkInterface",
            "AnimGraphRuntime",
            "ControlRig"
        });

        PrivateDependencyModuleNames.AddRange(new string[]
        {
            "WebSockets",
            "Networking",
            "Sockets",
            "Json",
            "JsonUtilities",
            "HTTP",
            "CinematicCamera"
        });
    }
}
