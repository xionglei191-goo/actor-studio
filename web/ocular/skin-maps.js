/** Small, shared material inputs. Generated pigment is a prior, not a scan of
 * the reference person. The measured relief donor is attributed with the asset. */
export async function loadSkinMaps(T){
  const loader=new T.TextureLoader()
  const [pigment,reliefSource]=await Promise.all([
    loader.loadAsync('/assets/detail/ocular/skin-pigment-v3.png'),
    loader.loadAsync('/assets/detail/ocular/lee-perry-smith/Infinite-Level_02_Disp_NoSmoothUV-4096.jpg')
  ])
  pigment.colorSpace=T.SRGBColorSpace; pigment.wrapS=pigment.wrapT=T.RepeatWrapping
  pigment.anisotropy=8
  // Preserve each source texel, with mirrored gutters for the band-pass mip
  // levels. Upload only these two small patches instead of a whole 4K head UV.
  const reliefCanvas=document.createElement('canvas');reliefCanvas.width=reliefCanvas.height=256
  const reliefContext=reliefCanvas.getContext('2d'),atlas=reliefContext.createImageData(256,256)
  const scratch=document.createElement('canvas');scratch.width=reliefSource.image.width;scratch.height=reliefSource.image.height
  const scratchContext=scratch.getContext('2d',{willReadFrequently:true});scratchContext.drawImage(reliefSource.image,0,0)
  const sourceBoxes=[[.55469,.65234,.59082,.66992],[.35645,.66797,.38672,.69238]]
  const positions=[[16,16],[16,120]],reliefBoxes=[]
  for(let index=0;index<sourceBoxes.length;index++){
    const [u0,v0,u1,v1]=sourceBoxes[index]
    const sx=Math.round(u0*scratch.width),sy=Math.round((1-v1)*scratch.height)
    const width=Math.round(u1*scratch.width)-sx,height=Math.round((1-v0)*scratch.height)-sy
    const pixels=scratchContext.getImageData(sx,sy,width,height).data,[dx,dy]=positions[index]
    const mirror=(n,limit)=>n<0?-n-1:n>=limit?2*limit-n-1:n
    for(let y=-16;y<height+16;y++)for(let x=-16;x<width+16;x++){
      const from=4*(mirror(y,height)*width+mirror(x,width)),to=4*((dy+y)*256+dx+x)
      atlas.data.set(pixels.subarray(from,from+4),to)
    }
    reliefBoxes.push(new T.Vector4(dx/256,1-(dy+height)/256,(dx+width)/256,1-dy/256))
  }
  reliefContext.putImageData(atlas,0,0)
  const relief=new T.CanvasTexture(reliefCanvas);relief.colorSpace=T.NoColorSpace;relief.anisotropy=8
  reliefSource.dispose();reliefSource.image=null;scratch.width=scratch.height=1
  // Normalize pigment so the donor swatch cannot replace the identity skin tone.
  const canvas=document.createElement('canvas');canvas.width=canvas.height=64
  const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.drawImage(pigment.image,0,0,64,64)
  const pixels=ctx.getImageData(0,0,64,64).data,mean=new T.Vector3()
  const linear=v=>(v/=255)<=.04045?v/12.92:((v+.055)/1.055)**2.4
  for(let i=0;i<pixels.length;i+=4){mean.x+=linear(pixels[i]);mean.y+=linear(pixels[i+1]);mean.z+=linear(pixels[i+2])}
  mean.multiplyScalar(1/(pixels.length/4))
  return {pigment,pigmentMean:mean,relief,reliefBoxes}
}
