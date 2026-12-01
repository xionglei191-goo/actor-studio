// Evaluate the gap at the actual rendered lip landmarks after the graph-to-mesh transfer.
import fs from 'node:fs'
import path from 'node:path'
import {pathToFileURL} from 'node:url'

const [input, output, decoder='assets/detail-graph/decoder.mjs'] = process.argv.slice(2)
const {unpackDetailGraph,decodeDetailGraph} = await import(pathToFileURL(path.resolve(decoder)).href)
const manifest = JSON.parse(fs.readFileSync('assets/detail-graph/model.json','utf8'))
const weights = fs.readFileSync(path.join('assets/detail-graph',manifest.weights))
const model = unpackDetailGraph(manifest, weights.buffer.slice(weights.byteOffset, weights.byteOffset+weights.byteLength))
const a = model.arrays, lip = model.channels.indexOf('mouthClose')
const render = new Map(Array.from(a.renderIds,(id,i)=>[id,i]))
function displacement(node, delta){
  const vertex = render.get(a.guideVertexIds[node])
  if(vertex===undefined)throw Error('Missing lip landmark')
  let dy=0
  for(let j=3*vertex;j<3*vertex+3;j++)dy+=a.renderWeights[j]*delta[3*a.renderGuides[j]+1]
  return dy*a.renderFade[vertex]
}
const measurements=[]
for(const take of JSON.parse(fs.readFileSync(input,'utf8'))){
  const gaps=[]
  for(let i=0;i<take.frames.length;i++){
    if(take.seals[i]<=.5)continue
    const face=take.frames[i]
    const delta=decodeDetailGraph(model,face,{dt:1/take.fps,previous:take.frames[Math.max(0,i-1)],bilabialSeal:take.seals[i]})
    for(let k=0;k<a.contactChannels.length;k++){
      if(a.contactChannels[k]!==lip)continue
      let gap=a.gapRest[k]
      for(let c=0;c<face.length;c++)gap+=a.gapMorph[k*face.length+c]*face[c]
      gap+=displacement(a.contactUpper[k],delta)-displacement(a.contactLower[k],delta)
      gaps.push(gap*1000)
    }
  }
  measurements.push({model:take.model,style:take.style,phrase:take.phrase,signedVerticalGapsMm:gaps})
}
fs.writeFileSync(output,JSON.stringify(measurements))
