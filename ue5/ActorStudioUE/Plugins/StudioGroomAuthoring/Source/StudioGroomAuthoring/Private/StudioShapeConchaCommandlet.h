#pragma once

#include "Commandlets/Commandlet.h"
#include "StudioShapeConchaCommandlet.generated.h"

UCLASS()
class UStudioShapeConchaCommandlet : public UCommandlet
{
    GENERATED_BODY()
public:
    virtual int32 Main(const FString& Params) override;
};
