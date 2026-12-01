using UnrealBuildTool;
using System.Collections.Generic;

public class ActorStudioTarget : TargetRules
{
    public ActorStudioTarget(TargetInfo Target) : base(Target)
    {
        Type = TargetType.Game;
        DefaultBuildSettings = BuildSettingsVersion.Latest;
        IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
        ExtraModuleNames.Add("ActorStudio");
    }
}
