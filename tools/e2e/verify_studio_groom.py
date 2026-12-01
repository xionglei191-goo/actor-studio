"""Read the saved MetaHuman groom, its binding and portrait lights from Epic's local MCP."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


def readback(style, output, url, spotlights=(), rectlights=()):
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    serial = 0

    def post(method, params, notification=False):
        nonlocal serial
        serial += 1
        envelope = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notification:
            envelope["id"] = serial
        request = Request(url, json.dumps(envelope).encode(), headers=headers)
        with urlopen(request, timeout=25) as response:
            raw = response.read().decode()
            if method == "initialize":
                headers["Mcp-Session-Id"] = response.headers["Mcp-Session-Id"]
        if notification:
            return None
        if raw.lstrip().startswith("event:"):
            raw = next(
                line[5:].strip()
                for line in raw.splitlines()
                if line.startswith("data:")
            )
        value = json.loads(raw)
        if "error" in value:
            raise RuntimeError(value["error"])
        return value["result"]

    def call(name, arguments):
        response = post("tools/call", {"name": name, "arguments": arguments})
        if response.get("isError"):
            raise ValueError(response["content"])
        return next(
            block["text"] for block in response["content"] if block["type"] == "text"
        )

    def engine(group, method, args):
        text = call(
            "call_tool",
            {
                "toolset_name": "editor_toolset.toolsets." + group,
                "tool_name": method,
                "arguments": args,
            },
        )
        return json.loads(text)["returnValue"]

    def component(label, hint):
        actors = engine(
            "scene.SceneTools",
            "find_actors",
            {"name": label, "tag": "", "collision_channels": []},
        )
        if len(actors) != 1:
            raise ValueError(f"{label} matched {len(actors)} actors")
        parts = engine("actor.ActorTools", "get_components", {"actor": actors[0]})
        return next(
            v
            for v in parts
            if hint in v["refPath"] and "NiagaraComponent" not in v["refPath"]
        )

    def props(subject, names):
        result = engine(
            "object.ObjectTools",
            "get_properties",
            {"instance": subject, "properties": names},
        )
        return json.loads(result) if isinstance(result, str) else result

    init = post(
        "initialize",
        {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "actor-studio-hairline-review", "version": "1"},
        },
    )
    headers["Mcp-Protocol-Version"] = init["protocolVersion"]
    post("notifications/initialized", {}, notification=True)
    sets = call("list_toolsets", {})
    scene = engine("scene.SceneTools", "get_current_level", {})
    hair = props(
        component("BioActor_MHC_Hair", "GroomComponent"),
        ["GroomAsset", "BindingAsset", "OverrideMaterials", "CastShadow"],
    )
    expected = "/Game/BioHuman/Grooms/"
    assert scene == "/Game/Maps/L_BioFrameStudio" and hair["CastShadow"]
    for key, tag in (("GroomAsset", "GA_"), ("BindingAsset", "GB_")):
        assert hair[key]["refPath"] == expected + tag + style + "." + tag + style
    assert expected + "MI_" + style in str(hair["OverrideMaterials"])
    binding = props(hair["BindingAsset"], ["Groom", "TargetSkeletalMesh"])
    assert (
        binding["Groom"] == hair["GroomAsset"]
        and "SKM_MHC_EastAsian_Host_FaceMesh"
        in binding["TargetSkeletalMesh"]["refPath"]
    )
    lamp = props(
        component("SpotLight_StudioLook_crestReturn", "LightComponent"),
        [
            "Intensity",
            "SpecularScale",
            "InnerConeAngle",
            "OuterConeAngle",
            "SourceRadius",
            "SoftSourceRadius",
            "CastShadows",
            "LightingChannels",
        ],
    )
    assert (
        abs(lamp["Intensity"] - 2.2) < 0.001
        and abs(lamp["OuterConeAngle"] - 12.3) < 0.001
        and lamp["CastShadows"]
    )
    camera = props(
        component("CineCamera_BioFrame85mm", "CameraComponent"),
        ["CurrentFocalLength", "CurrentAperture"],
    )
    assert camera["CurrentFocalLength"] == 85 and camera["CurrentAperture"] == 4
    result = {
        "server": init["serverInfo"],
        "protocol": init["protocolVersion"],
        "session_url": url,
        "toolset_count": sum(line.startswith("- ") for line in sets.splitlines()),
        "scene": scene,
        "hair": hair,
        "binding": binding,
        "returning_lock": lamp,
        "portrait_camera": camera,
    }
    common = ["RelativeLocation", "RelativeRotation", "LightColor", "Intensity", "SpecularScale",
              "AttenuationRadius", "CastShadows", "LightingChannels"]
    for group, labels, extra in (
        ("spotlights", spotlights, ["SourceRadius", "SoftSourceRadius", "InnerConeAngle", "OuterConeAngle"]),
        ("rectlights", rectlights, ["SourceWidth", "SourceHeight"]),
    ):
        if labels:
            result[group] = {
                label: props(component(label, "LightComponent"), common + extra)
                for label in labels
            }
    output.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(scene, hair["GroomAsset"]["refPath"], camera)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("style")
    cli.add_argument("output", type=Path)
    cli.add_argument("--url", default="http://127.0.0.1:18764/mcp")
    cli.add_argument("--spotlight", action="append", default=[])
    cli.add_argument("--rectlight", action="append", default=[])
    args = cli.parse_args()
    readback(args.style, args.output, args.url, args.spotlight, args.rectlight)
