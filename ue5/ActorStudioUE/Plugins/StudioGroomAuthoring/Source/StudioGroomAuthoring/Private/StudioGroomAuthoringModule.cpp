#include "Components/SkeletalMeshComponent.h"
#include "Containers/Ticker.h"
#include "Editor.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "GroomActor.h"
#include "GroomBindingAsset.h"
#include "GroomComponent.h"
#include "Modules/ModuleManager.h"
#include "Templates/UnrealTemplate.h"

namespace
{
UGroomComponent* FindStudioGroom()
{
    UWorld* World = GEditor ? GEditor->GetEditorWorldContext().World() : nullptr;
    if (!World || World->WorldType != EWorldType::Editor)
    {
        return nullptr;
    }
    for (TActorIterator<AGroomActor> Actor(World); Actor; ++Actor)
    {
        if (Actor->GetActorLabel() == TEXT("BioActor_MHC_Hair"))
        {
            return Actor->GetGroomComponent();
        }
    }
    return nullptr;
}
}

class FStudioGroomAuthoringModule final : public IModuleInterface
{
public:
    virtual void StartupModule() override
    {
        if (!IsRunningCommandlet())
        {
            MapOpened = FEditorDelegates::OnMapOpened.AddLambda(
                [this](const FString&, bool) { SchedulePreview(); });
            EditorReady = FEditorDelegates::OnEditorInitialized.AddLambda(
                [this](double) { SchedulePreview(); });
        }
    }

    virtual void ShutdownModule() override
    {
        FEditorDelegates::OnMapOpened.Remove(MapOpened);
        FEditorDelegates::OnEditorInitialized.Remove(EditorReady);
        FTSTicker::GetCoreTicker().RemoveTicker(PreviewTick);
    }

private:
    void SchedulePreview()
    {
        FTSTicker::GetCoreTicker().RemoveTicker(PreviewTick);
        Pending = FindStudioGroom();
        if (Pending.IsValid())
        {
            PreviewTick = FTSTicker::GetCoreTicker().AddTicker(
                FTickerDelegate::CreateRaw(this, &FStudioGroomAuthoringModule::PrimePreview));
        }
    }

    bool PrimePreview(float)
    {
        UGroomComponent* Groom = Pending.Get();
        USkeletalMeshComponent* Face = Groom ? Cast<USkeletalMeshComponent>(Groom->GetAttachParent()) : nullptr;
        if (!Face || !Groom->GetWorld() || Groom->GetWorld()->WorldType != EWorldType::Editor ||
            !Groom->GroomAsset || !Groom->BindingAsset)
        {
            return false;
        }
        if (!Face->IsRegistered() || !Groom->IsRegistered() || Groom->BindingAsset->IsCompiling())
        {
            return true;
        }
        Face->SetUpdateAnimationInEditor(true);
        // Build skinned rest strands for the level editor. PIE and game worlds register
        // their own components from the authored physics settings.
        FHairSimulationSettings Preview = Groom->SimulationSettings;
        Preview.bOverrideSettings = true;
        Preview.SolverSettings.bEnableSimulation = false;
        {
            TGuardValue<FHairSimulationSettings> ScopedPreview(Groom->SimulationSettings, Preview);
            Groom->InvalidateAndRecreate();
        }
        UE_LOG(LogTemp, Display, TEXT("Initialized skinned editor hair preview for %s"), *Groom->GetPathName());
        return false;
    }

    TWeakObjectPtr<UGroomComponent> Pending;
    FTSTicker::FDelegateHandle PreviewTick;
    FDelegateHandle MapOpened;
    FDelegateHandle EditorReady;
};

IMPLEMENT_MODULE(FStudioGroomAuthoringModule, StudioGroomAuthoring)
