#include "CoreMinimal.h"
#include "Modules/ModuleManager.h"

class FBioFrameLiveLinkModule : public IModuleInterface
{
public:
    virtual void StartupModule() override {}
    virtual void ShutdownModule() override {}
};

IMPLEMENT_MODULE(FBioFrameLiveLinkModule, BioFrameLiveLink);
