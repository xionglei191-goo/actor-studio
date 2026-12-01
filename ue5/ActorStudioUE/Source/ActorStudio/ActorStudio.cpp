#include "ActorStudio.h"
#include "Misc/Paths.h"
#include "ShaderCore.h"

IMPLEMENT_PRIMARY_GAME_MODULE(FActorStudioModule, ActorStudio, "ActorStudio");

void FActorStudioModule::StartupModule()
{
    const FString ShaderDir = FPaths::ConvertRelativePathToFull(FPaths::Combine(FPaths::ProjectDir(), TEXT("Shaders")));
    if (FPaths::DirectoryExists(ShaderDir) && !AllShaderSourceDirectoryMappings().Contains(TEXT("/Project")))
    {
        AddShaderSourceDirectoryMapping(TEXT("/Project"), ShaderDir);
    }
}

void FActorStudioModule::ShutdownModule()
{
}
