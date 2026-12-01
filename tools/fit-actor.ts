import {DEFAULT_HUMAN, HumanAvatar, loadHumanPackage} from '../.cache/humanforge/src/human/runtime';
import {fitSelfie} from '../.cache/humanforge/src/human/fit';
import {FACE_MAP} from '../.cache/humanforge/src/human/faceMap';
import {GLTFExporter} from 'three/examples/jsm/exporters/GLTFExporter.js';
import {WebIO} from '@gltf-transform/core';
import {dedup,sparse} from '@gltf-transform/functions';
import {BufferAttribute,CanvasTexture, Color, SRGBColorSpace, TextureLoader,Vector3} from 'three';
import {unzipSync,strFromU8} from 'fflate';

let actor: HumanAvatar;

async function attachFaceUnits(pkg: Awaited<ReturnType<typeof loadHumanPackage>>) {
  const response=await fetch('/units');
  const files=unzipSync(new Uint8Array(await response.arrayBuffer()));
  const expressions: Record<string,string>={};
  for(const [path,data] of Object.entries(files)){
    if(!path.endsWith('.target')) continue;
    const name=path.split('/').pop()!.replace('.target','');
    const rows=strFromU8(data).trim().split(/\r?\n/).filter(line=>/^\d/.test(line.trim()))
      .map(line=>line.trim().split(/\s+/).map(Number));
    const idx=Uint16Array.from(rows.map(row=>row[0]));
    const values=rows.flatMap(r=>r.slice(1,4).map(v=>v*0.1));
    const peak=values.reduce((max,v)=>Math.max(max,Math.abs(v)),0);
    const scale=peak/32760||1;
    pkg.morphs.set('expr/'+name,{idx,d:Int16Array.from(values,v=>Math.round(v/scale)),scale});
    expressions[name]=name;
  }
  if(Object.keys(expressions).length!==52) throw Error('Incomplete MPFB faceunits01 pack');
  pkg.manifest.expressions=expressions;
}

async function fit() {
  const measured = await (await fetch('/landmarks')).json();
  const image = await createImageBitmap(await (await fetch('/portrait')).blob());
  const canvas = document.createElement('canvas');
  canvas.width = image.width;
  canvas.height = image.height;
  const context = canvas.getContext('2d', {willReadFrequently:true})!;
  context.drawImage(image, 0, 0);
  const pkg = await loadHumanPackage('/human');
  const landmarks = measured.landmarks.map(([x,y,z]: number[]) => ({x,y,z}));
  const fitted = fitSelfie(pkg, landmarks, measured, context.getImageData(0,0,image.width,image.height), {
    base:{...DEFAULT_HUMAN, asian:0.88, african:0.02, caucasian:0.10},
    hints:{gender:0, age:0.17}, macros:[], zWeight:0.17, iterations:8
  });
  const config = {...fitted.config, eyes:'brown', skin:'young_asian_female', skinTint:'#ffffff',
    eyebrows:'eyebrow004', eyebrowColor:'#3a2d2a', hair:'culturalibre_hair_01', hairColor:'#363032',
    clothes:['toigo_female_suit_2','shoes01']};
  await attachFaceUnits(pkg);
  actor = new HumanAvatar(pkg);
  await actor.setConfig(config);
  const eyes:any=actor.group.getObjectByName('eyes-high-poly');
  if(eyes){
    const geometry=eyes.geometry,position=geometry.attributes.position;
    const centers=[new Vector3(),new Vector3()],counts=[0,0],v=new Vector3(),axis=new Vector3();
    for(let i=0;i<position.count;i++){v.fromBufferAttribute(position,i);const s=Number(v.x>0);centers[s].add(v);counts[s]++;}
    centers.forEach((c,i)=>c.divideScalar(counts[i]));
    geometry.morphTargetsRelative=true;
    geometry.morphAttributes.position=actor.expressionNames.map(name=>{
      const delta=new Float32Array(position.count*3);
      const match=/^eyeLook(Up|Down|In|Out)(Left|Right)$/.exec(name);
      if(match){const side=Number(match[2]==='Left'), dir=match[1];
        const angle=dir==='Up'?-.31:dir==='Down'?.31:(dir==='In'?-1:1)*(side?1:-1)*.36;
        axis.set(dir==='Up'||dir==='Down'?1:0,dir==='Up'||dir==='Down'?0:1,0);
        for(let i=0;i<position.count;i++){
          v.fromBufferAttribute(position,i);if(Number(v.x>0)!==side)continue;
          v.sub(centers[side]).applyAxisAngle(axis,angle).add(centers[side]);
          delta[i*3]=v.x-position.getX(i);delta[i*3+1]=v.y-position.getY(i);delta[i*3+2]=v.z-position.getZ(i);
        }
      }
      return new BufferAttribute(delta,3);
    });
    eyes.updateMorphTargets();
  }
  const body = actor.body;
  const geo = body.geometry;
  const lookup = FACE_MAP.vertex.map((v: number) => v);
  const fittedVertices = (actor as any).positions;
  const mapping = Array.from(lookup, (v:number) => Array.from(fittedVertices.slice(3*v,3*v+3)));
  const material = body.material as any;
  const texture = material.map.image;
  const texCanvas = document.createElement('canvas');
  texCanvas.width=texture.width; texCanvas.height=texture.height;
  texCanvas.getContext('2d')!.drawImage(texture,0,0);
  return {config, initialError:fitted.initialError, fitError:fitted.error, mapping,
    position:Array.from(geo.getAttribute('position').array), uv:Array.from(geo.getAttribute('uv').array),
    index:Array.from(geo.index!.array), flipY:material.map.flipY,
    colorMap:texCanvas.toDataURL('image/png').split(',')[1], expressions:actor.expressionNames,
    bones:actor.bones.map(b=>b.name), meshes:actor.group.children.map(o=>o.name)};
}

async function exportActor() {
  const base = (actor.body.material as any).map;
  const replacement = await new TextureLoader().loadAsync('/baked');
  replacement.flipY=base.flipY; replacement.colorSpace=SRGBColorSpace;
  (actor.body.material as any).map=replacement;
  const trimmed=new Set();
  actor.group.traverse((o:any)=>{
    if(o.isMesh && o.name.startsWith('hair-culturalibre')){
      o.material.roughness=.86;
      if(o.material.normalScale)o.material.normalScale.set(.28,.28);
      const pos=o.geometry.attributes.position;
      const chin=1.32;
      if(!trimmed.has(pos)){
        for(let v=0;v<pos.count;v++){
          const y=pos.getY(v);
          if(y<chin)pos.setY(v,chin+(y-chin)*.62);
        }
        pos.needsUpdate=true;o.geometry.computeVertexNormals();trimmed.add(pos);
      }
    }
    if(o.isMesh && o.name.startsWith('eyebrows-'))o.visible=false;
    if(!o.isMesh || !o.name.includes('female_suit') || !o.material.map) return;
    const old=o.material.map;
    const canvas=document.createElement('canvas'), img=old.image;
    canvas.width=img.width;canvas.height=img.height;
    const ctx=canvas.getContext('2d')!;ctx.drawImage(img,0,0);
    const data=ctx.getImageData(0,0,canvas.width,canvas.height);
    for(let i=0;i<data.data.length;i+=4){
      const pix=data.data, light=(pix[i]*0.3+pix[i+1]*0.59+pix[i+2]*0.11)/255;
      const x=(i/4%canvas.width)/canvas.width,y=Math.floor(i/4/canvas.width)/canvas.height;
      const blouse=(Math.max(pix[i],pix[i+1],pix[i+2])-Math.min(pix[i],pix[i+1],pix[i+2])<29 && light>.53);
      const tie=x>.848 && x<.943 && y>.086 && y<.27;
      if(blouse || tie){
        const value=tie?.88+light*.11:.34+light*.64;
        pix[i]=245*value;pix[i+1]=241*value;pix[i+2]=236*value;
      }else{
        const value=.26+light*1.28;
        pix[i]=35*value;pix[i+1]=45*value;pix[i+2]=71*value;
      }
    }
    ctx.putImageData(data,0,0);const tex=new CanvasTexture(canvas);
    tex.colorSpace=SRGBColorSpace;tex.flipY=old.flipY;tex.wrapS=old.wrapS;tex.wrapT=old.wrapT;
    o.material.map=tex;o.material.color=new Color(0xffffff);
  });
  actor.group.traverse((o:any)=>{
    if(!o.isMesh)return;
    if(o.morphTargetInfluences)o.morphTargetDictionary=Object.fromEntries(actor.expressionNames.map((n,i)=>[n,i]));
    if(o.name.endsWith('-tips')&&!o.name.startsWith('hair-culturalibre'))o.visible=false;
    for(const tex of [o.material.map,o.material.normalMap])if(tex){
      tex.userData.mimeType=o.material.transparent||o.material.alphaTest>0?'image/png':'image/jpeg';
    }
  });
  actor.group.updateMatrixWorld(true);
  const raw=await new GLTFExporter().parseAsync(actor.group,{binary:true,onlyVisible:true}) as ArrayBuffer;
  const io=new WebIO(),doc=await io.readBinary(new Uint8Array(raw));
  await doc.transform(dedup(),sparse({ratio:.32}));
  const bytes=await io.writeBinary(doc);
  // Return an encoded local artifact. Chromium and node exchange bytes only on loopback.
  const response=await fetch('/export',{method:'POST',body:new Blob([bytes],{type:'model/gltf-binary'})});
  if(!response.ok) throw new Error(await response.text());
}
Object.assign(window,{fitActor:fit,exportActor});
