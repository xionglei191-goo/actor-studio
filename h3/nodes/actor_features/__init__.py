"""Read-only instrumentation for the packed video tokens of ComfyUI MiniMax H3."""
import os
import re
from pathlib import Path

import numpy as np
import torch


class ActorFeatures:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"model":("MODEL",),"take":("STRING",{"default":"take_00"}),
                            "ablate_layer":("INT",{"default":-1,"min":-1,"max":127})}}

    RETURN_TYPES=("MODEL",)
    FUNCTION="instrument"
    CATEGORY="Actor Studio"

    def instrument(self, model, take, ablate_layer):
        if not re.fullmatch(r"[a-z0-9_-]{1,70}", take):
            raise ValueError("Invalid take identifier")
        directory=Path(os.environ["ACTOR_FEATURES"]).resolve()/take
        directory.mkdir(parents=True,exist_ok=True)
        patched=model.clone()
        layers=len(model.model.diffusion_model.blocks)
        chosen=sorted({max(0,layers//4-1),layers//2-1,3*layers//4-1,layers-1})
        def record(layer):
            step=0
            def wrapper(args,extra):
                nonlocal step
                # H3 updates the packed state in place. Skip the original block before it can mutate the input.
                output={"img":args["img"]} if layer==ablate_layer else extra["original_block"](args)
                current=step;step+=1
                if current not in (0,2,5):return output
                layout=args["layout"]
                a,b,_=next(s for s in layout.segments if s[2]=="video")
                coords=layout.position_ids[a:b]
                t,h,w=(int(torch.unique(coords[:,i]).numel()) for i in range(3))
                values=output["img"].reshape(-1,output["img"].shape[-1])[a:b]
                if t*h*w!=len(values):raise ValueError("Unexpected H3 target video layout")
                # Fixed spatial regions keep the readout independent of measured target landmarks.
                # Subsample fixed original channels before pooling to limit device memory and I/O.
                channels=torch.linspace(0,values.shape[-1]-1,64,device=values.device).long()
                grid=values.index_select(-1,channels).reshape(t,h,w,64).float()
                regions=[grid,grid[:,h//8:max(h//8+1,h//2),w//4:max(w//4+1,3*w//4)],
                         grid[:,h//3:max(h//3+1,2*h//3),w//3:max(w//3+1,2*w//3)],
                         grid[:,h//2:,w//6:max(w//6+1,5*w//6)]]
                pooled=torch.cat([zone.mean(dim=(1,2)) for zone in regions],-1)
                filename=directory/f"layer{layer:02}_step{current:02}.npz"
                scratch=filename.with_suffix(".part.npz")
                np.savez_compressed(scratch,features=pooled.to(torch.float16).cpu().numpy(),
                                    grid=np.asarray([t,h,w]),layer=layer,step=current)
                scratch.replace(filename)
                return output
            return wrapper
        for layer in sorted(set(chosen)|({ablate_layer} if ablate_layer>=0 else set())):
            patched.set_model_patch_replace(record(layer),"dit","double_block",layer)
        return (patched,)


NODE_CLASS_MAPPINGS={"ActorH3Features":ActorFeatures}
