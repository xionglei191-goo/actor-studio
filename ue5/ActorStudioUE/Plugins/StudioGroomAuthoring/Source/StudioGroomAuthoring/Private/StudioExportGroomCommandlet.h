#pragma once

#include "Commandlets/Commandlet.h"
#include "StudioExportGroomCommandlet.generated.h"

UCLASS()
class UStudioExportGroomCommandlet : public UCommandlet
{
    GENERATED_BODY()
public:
    virtual int32 Main(const FString& Params) override;
};
