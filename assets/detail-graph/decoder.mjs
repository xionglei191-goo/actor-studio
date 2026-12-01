// Decode a trained actor-specific local graph. Coordinates are mesh-local metres.
// No Three.js import is needed; a bound mesh must expose BufferGeometry attributes.
const typedArrays = { f32: Float32Array, u32: Uint32Array, u16: Uint16Array };

export function unpackDetailGraph(manifest, buffer) {
  if (manifest.schema !== 'actor.detail-graph.v1' || buffer.byteLength !== manifest.byteLength) {
    throw Error('Detail graph schema or binary length mismatch');
  }
  const arrays = {};
  for (const [name, entry] of Object.entries(manifest.arrays)) {
    const Type = typedArrays[entry.type];
    if (!Type) throw Error('Unknown detail graph scalar type');
    arrays[name] = new Type(buffer, entry.byteOffset, entry.length);
  }
  return { ...manifest, arrays };
}

async function sha256(buffer) {
  const bytes = new Uint8Array(await globalThis.crypto.subtle.digest('SHA-256', buffer));
  return Array.from(bytes, x => x.toString(16).padStart(2, '0')).join('');
}

export async function verifyDetailAsset(buffer, model) {
  if (await sha256(buffer) !== model.assetSha256) throw Error('Detailed GLB SHA-256 mismatch');
  return true;
}

export async function loadDetailGraph(baseURL = '/assets/detail-graph/') {
  const directory = new URL(baseURL.endsWith('/') ? baseURL : baseURL + '/', globalThis.location.href);
  const manifestResponse = await fetch(new URL('model.json', directory));
  if (!manifestResponse.ok) throw Error('Cannot load detail graph manifest: ' + manifestResponse.status);
  const model = await manifestResponse.json();
  const response = await fetch(new URL(model.weights, directory));
  if (!response.ok) throw Error('Cannot load detail graph weights: ' + response.status);
  const buffer = await response.arrayBuffer();
  if (globalThis.crypto?.subtle && await sha256(buffer) !== model.weightsSha256) {
    throw Error('Detail graph weights SHA-256 mismatch');
  }
  return unpackDetailGraph(model, buffer);
}

function workspace(model) {
  const size = model.nodeCount * 3;
  const groups = new Map();
  for (let i = 0; i < model.arrays.contactChannels.length; i++) {
    const channel = model.arrays.contactChannels[i];
    if (!groups.has(channel)) groups.set(channel, []);
    groups.get(channel).push(i);
  }
  return {
    feature: new Float32Array(model.channels.length * 4),
    hidden: new Float32Array(model.hidden),
    coefficient: new Float32Array(model.rank),
    corrections: new Float32Array(model.arrays.contactChannels.length),
    depthCorrections: new Float32Array(model.arrays.contactChannels.length),
    groups,
    delta: new Float32Array(size),
    rawSquared: 0,
  };
}

function curveMap(source, destination) {
  const order = source.map((_p, i) => i).sort((a, b) => source[a][0] - source[b][0]);
  return destination.map(([x]) => {
    let hi = 1;
    while (hi < order.length-1 && source[order[hi]][0] < x) hi++;
    const a = order[hi-1], b = order[hi];
    const t = Math.max(-.8, Math.min(1.8, (x-source[a][0]) / Math.max(1e-8, source[b][0]-source[a][0])));
    return [a,b,t];
  });
}

function slideRims(model, work) {
  const { groups, feature, delta } = work, a = model.arrays;
  if (!a.rimRest) return;
  const n = model.channels.length, pairCount = a.contactChannels.length;
  for (const [channel, pairs] of groups) {
    const fraction = Math.min(1, Math.max(0, (feature[channel]-.67)/.31));
    if (fraction === 0 || pairs.length < 2) continue;
    const gate = fraction*fraction*(3-2*fraction);
    const loops = [[],[]];
    for (const p of pairs) {
      for (let side=0; side<2; side++) {
        const id = side ? a.contactLower[p] : a.contactUpper[p];
        const point = new Float64Array(3);
        for (let dim=0; dim<3; dim++) {
          const row = (2*p+side)*3+dim;
          let v = a.rimRest[row] + delta[3*id+dim];
          for (let j=0; j<n; j++) v += a.rimMorph[row*n+j] * feature[j];
          point[dim] = v;
        }
        loops[side].push(point);
      }
    }
    const upper = loops[0], lower = loops[1];
    const readLower = curveMap(lower,upper), readUpper = curveMap(upper,lower);
    let u = upper.map(p => p.slice(1)), l = lower.map(p => p.slice(1));
    let nextU = u.map(p => p.slice()), nextL = l.map(p => p.slice());
    for (let step=0; step<8; step++) {
      for (let i=0; i<pairs.length; i++) {
        const [la,lb,lt] = readLower[i], [ua,ub,ut] = readUpper[i];
        for (let d=0; d<2; d++) {
          const epsilon = d === 0 ? .00012 : 0;
          nextU[i][d] = .28*u[i][d] + .72*((1-lt)*l[la][d]+lt*l[lb][d]+epsilon);
          nextL[i][d] = .72*l[i][d] + .28*((1-ut)*u[ua][d]+ut*u[ub][d]-epsilon);
        }
      }
      [u,nextU] = [nextU,u]; [l,nextL] = [nextL,l];
    }
    for (let i=0; i<pairs.length; i++) {
      const p = pairs[i];
      const uy = (u[i][0]-upper[i][1])*gate/.72, uz = (u[i][1]-upper[i][2])*gate/.72;
      const ly = (l[i][0]-lower[i][1])*gate/-.28, lz = (l[i][1]-lower[i][2])*gate/-.28;
      for (let node=0; node<model.nodeCount; node++) {
        const field = a.contactField[node*pairCount+p];
        if (field === 0) continue;
        delta[3*node+1] += field*(field>0 ? uy : ly);
        delta[3*node+2] += field*(field>0 ? uz : lz);
      }
    }
  }
}

function finiteChannel(value) {
  return Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0;
}

function multiply(matrix, input, output, add = false) {
  for (let row = 0; row < output.length; row++) {
    let sum = 0;
    const offset = row * input.length;
    for (let j = 0; j < input.length; j++) sum += matrix[offset + j] * input[j];
    output[row] = add ? output[row] + sum : sum;
  }
}

function decodeInto(model, current, state, work) {
  const a = model.arrays;
  const n = model.channels.length;
  if (!current || current.length < n) throw Error('Detail graph requires all facial controls');
  const previous = state?.previous || current;
  if (previous.length < n) throw Error('Previous detail graph state has missing facial controls');
  const dt = Number.isFinite(state?.dt) ? Math.max(1 / 120, Math.min(.25, state.dt)) : 1 / 30;
  const { feature, hidden, coefficient, corrections, depthCorrections, delta } = work;
  for (let j = 0; j < n; j++) {
    const c = finiteChannel(current[j]);
    const speed = Math.min(.5, Math.max(-.5, (c - finiteChannel(previous[j])) / (dt * 30)));
    feature[j] = c;
    feature[n + j] = c * c;
    feature[2 * n + j] = speed;
    feature[3 * n + j] = c * speed;
  }
  multiply(a.encode, feature, hidden);
  for (let j = 0; j < hidden.length; j++) {
    const h = Math.max(-3, Math.min(3, hidden[j]));
    hidden[j] = h * h;
  }
  multiply(a.skip, feature, coefficient);
  multiply(a.decode, hidden, coefficient, true);
  multiply(a.basis, coefficient, delta);
  let rawSquared = 0;
  for (const value of delta) rawSquared += value * value;
  work.rawSquared = rawSquared;
  let hasCorrection = false;
  for (let pair = 0; pair < corrections.length; pair++) {
    let gap = a.gapRest[pair] + delta[3 * a.contactUpper[pair] + 1] - delta[3 * a.contactLower[pair] + 1];
    for (let j = 0; j < n; j++) gap += a.gapMorph[pair * n + j] * feature[j];
    const channel = a.contactChannels[pair];
    const facialClose = (feature[channel] - .67) / .31;
    const lipSeal = model.channels[channel] === 'mouthClose' ? ((state?.bilabialSeal ?? 0) - .20) / .30 : 0;
    const close = Math.min(1, Math.max(0, facialClose, lipSeal));
    const positive = Math.max(Math.min(0, a.gapRest[pair]), gap);
    const desired = positive + close * close * (3 - 2 * close) * (Math.min(positive, .00012) - positive);
    corrections[pair] = desired - gap;
    depthCorrections[pair] = 0;
    if (close > 0 && a.depthAxis) {
      const u = 3 * a.contactUpper[pair], l = 3 * a.contactLower[pair];
      let depth = a.depthRest[pair] + a.depthAxis[3*pair] * (delta[u] - delta[l])
        + a.depthAxis[3*pair+2] * (delta[u+2] - delta[l+2]);
      for (let j = 0; j < n; j++) depth += a.depthMorph[pair*n+j] * feature[j];
      depthCorrections[pair] = close * close * (3 - 2 * close) * (Math.max(-.00014, Math.min(.00014, depth)) - depth);
    }
    if (corrections[pair] !== 0 || depthCorrections[pair] !== 0) hasCorrection = true;
  }
  if (hasCorrection) {
    for (let node = 0; node < model.nodeCount; node++) {
      let x = 0, y = 0, z = 0;
      for (let pair = 0; pair < corrections.length; pair++) {
        const field = a.contactField[node * corrections.length + pair];
        y += field * corrections[pair];
        if (depthCorrections[pair] !== 0) {
          x += field * depthCorrections[pair] * a.depthAxis[3*pair];
          z += field * depthCorrections[pair] * a.depthAxis[3*pair+2];
        }
      }
      delta[node * 3] += x; delta[node * 3 + 1] += y; delta[node * 3 + 2] += z;
    }
  }
  slideRims(model, work);
  return delta;
}

export function decodeDetailGraph(model, current, state) {
  return decodeInto(model, current, state, workspace(model));
}

function geometrySignature(position, index) {
  const bytes = new Uint8Array(4);
  const float = new Float32Array(bytes.buffer);
  const uint = new Uint32Array(bytes.buffer);
  let h = 2166136261;
  function consume() {
    for (let b = 0; b < 4; b++) h = Math.imul(h ^ bytes[b], 16777619);
  }
  for (let i = 0; i < position.count; i++) {
    float[0] = position.getX(i); consume();
    float[0] = position.getY(i); consume();
    float[0] = position.getZ(i); consume();
  }
  for (let i = 0; i < index.count; i++) { uint[0] = index.getX(i); consume(); }
  return (h >>> 0).toString(16).padStart(8, '0');
}

function bindLocalNormals(geometry, renderIds) {
  const position = geometry.attributes.position, normal = geometry.attributes.normal;
  if (!normal) return { faces: 0, apply() {}, reset() {} };
  const active = new Uint8Array(position.count);
  for (const id of renderIds) active[id] = 1;
  const total = new Float32Array(position.count * 3), triangles = [], restFace = [];
  const face = new Float64Array(3);
  function cross(a, b, c) {
    const x = position.getX(a), y = position.getY(a), z = position.getZ(a);
    const ux = position.getX(b) - x, uy = position.getY(b) - y, uz = position.getZ(b) - z;
    const vx = position.getX(c) - x, vy = position.getY(c) - y, vz = position.getZ(c) - z;
    face[0] = uy*vz - uz*vy; face[1] = uz*vx - ux*vz; face[2] = ux*vy - uy*vx;
  }
  const index = geometry.index;
  for (let j = 0; j < index.count; j += 3) {
    const a = index.getX(j), b = index.getX(j+1), c = index.getX(j+2);
    cross(a, b, c);
    for (const id of [a, b, c]) {
      for (let axis = 0; axis < 3; axis++) total[3*id + axis] += face[axis];
    }
    if (active[a] || active[b] || active[c]) {
      triangles.push(a, b, c); restFace.push(face[0], face[1], face[2]);
    }
  }
  const ids = Uint32Array.from(new Set(triangles)), slots = new Uint32Array(position.count);
  const base = new Float32Array(ids.length*3), restUnit = new Float32Array(base.length);
  const fan = new Float32Array(base.length), mirror = new Float32Array(base.length);
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i]; slots[id] = i;
    base[3*i] = normal.getX(id); base[3*i+1] = normal.getY(id); base[3*i+2] = normal.getZ(id);
    const norm = Math.hypot(total[3*id], total[3*id+1], total[3*id+2]) || 1;
    for (let axis = 0; axis < 3; axis++) {
      mirror[3*i+axis] = total[3*id+axis];
      restUnit[3*i+axis] = mirror[3*i+axis] / norm;
    }
  }
  const corners = Uint32Array.from(triangles), local = Uint32Array.from(triangles, id => 3*slots[id]);
  const initial = Float32Array.from(restFace);
  return {
    faces: corners.length / 3,
    apply() {
      fan.set(mirror);
      for (let j = 0; j < corners.length; j += 3) {
        cross(corners[j], corners[j+1], corners[j+2]);
        for (let axis = 0; axis < 3; axis++) {
          const diff = face[axis] - initial[j+axis];
          fan[local[j]+axis] += diff; fan[local[j+1]+axis] += diff; fan[local[j+2]+axis] += diff;
        }
      }
      // Add only the change in local area normals to the authored/split neutral normal.
      // Existing relative normal morphs and skinning are still applied by Three.js.
      for (let i = 0; i < ids.length; i++) {
        const j = 3*i;
        const norm = Math.sqrt(fan[j]**2 + fan[j+1]**2 + fan[j+2]**2) || 1;
        const x = base[j] + fan[j]/norm - restUnit[j];
        const y = base[j+1] + fan[j+1]/norm - restUnit[j+1];
        const z = base[j+2] + fan[j+2]/norm - restUnit[j+2];
        const scale = 1 / (Math.sqrt(x*x+y*y+z*z) || 1);
        normal.setXYZ(ids[i], x*scale, y*scale, z*scale);
      }
      normal.needsUpdate = true;
    },
    reset() {
      for (let i = 0; i < ids.length; i++) normal.setXYZ(ids[i], base[3*i], base[3*i+1], base[3*i+2]);
      normal.needsUpdate = true;
    }
  };
}

function bindMappedLayers(root, skinGeometry) {
  const layers = [];
  root.traverse(node => {
    const geom = node.geometry, mapping = geom?.getAttribute('_dh_skin_index') || geom?.getAttribute('_DH_SKIN_INDEX');
    if (!mapping) return;
    if (mapping.count !== geom.attributes.position.count || mapping.itemSize !== 1) throw Error('Invalid skin overlay mapping');
    const ids = new Uint32Array(mapping.count);
    for (let i=0; i<ids.length; i++) {
      const id = mapping.getX(i);
      if (!Number.isInteger(id) || id < 0 || id >= skinGeometry.attributes.position.count) throw Error('Unknown master vertex on skin overlay');
      ids[i] = id;
    }
    const attributes=[];
    for (const key of ['position','normal']) {
      const target=geom.getAttribute(key), source=skinGeometry.getAttribute(key);
      if (!target || !source) continue;
      const rest=new Float32Array(3*ids.length), offset=new Float64Array(rest.length);
      for (let i=0; i<ids.length; i++) {
        const id=ids[i], j=3*i;
        rest[j]=target.getX(i); rest[j+1]=target.getY(i); rest[j+2]=target.getZ(i);
        offset[j]=rest[j]-source.getX(id); offset[j+1]=rest[j+1]-source.getY(id); offset[j+2]=rest[j+2]-source.getZ(id);
      }
      attributes.push({target,source,rest,offset});
    }
    layers.push({name:node.name,ids,attributes});
  });
  return {
    names:layers.map(layer => layer.name), vertices:layers.reduce((s,l) => s+l.ids.length,0),
    apply() {
      for (const {ids,attributes} of layers) for (const {target,source,offset} of attributes) {
        for (let i=0; i<ids.length; i++) {
          const j=3*i,id=ids[i];
          target.setXYZ(i, source.getX(id)+offset[j], source.getY(id)+offset[j+1], source.getZ(id)+offset[j+2]);
        }
        target.needsUpdate=true;
      }
    },
    reset() {
      for (const {ids,attributes} of layers) for (const {target,rest} of attributes) {
        for (let i=0; i<ids.length; i++) target.setXYZ(i, rest[3*i], rest[3*i+1], rest[3*i+2]);
        target.needsUpdate=true;
      }
    }
  };
}

export function bindDetailGraph(root, model) {
  const mesh = root.getObjectByName(model.mesh);
  const geom = mesh?.geometry, pos = geom?.attributes?.position;
  if (!pos || pos.count !== model.vertexCount || geom.index?.count !== model.indexCount ||
      (mesh.morphTargetDictionary && model.channels.some(name => !(name in mesh.morphTargetDictionary))) ||
      geom.morphTargetsRelative !== true || geometrySignature(pos, geom.index) !== model.geometryFNV32) {
    throw Error('Detailed skin name, relative morphs or topology fingerprint mismatch');
  }
  const a = model.arrays, work = workspace(model), normals = bindLocalNormals(geom, a.renderIds);
  const layers = bindMappedLayers(root, geom);
  const neutral = new Float32Array(a.renderIds.length * 3);
  const last = new Float32Array(model.channels.length);
  let hasLast = false;
  for (let i = 0; i < a.renderIds.length; i++) {
    const id = a.renderIds[i];
    neutral[3 * i] = pos.getX(id);
    neutral[3 * i + 1] = pos.getY(id);
    neutral[3 * i + 2] = pos.getZ(id);
  }
  const stats = { nodeCount: model.nodeCount, coarseCount: model.coarseCount, vertexCount: pos.count,
    renderVertices: a.renderIds.length, normalTriangles: normals.faces, contactPairs: a.contactChannels.length,
    overlayMeshes: layers.names, overlayVertices: layers.vertices,
    geometryFNV32: model.geometryFNV32, assetSha256: model.assetSha256, frames: 0,
    lastRmsMm: 0, lastPeakMm: 0, lastRawRmsMm: 0, lastMs: 0 };
  return {
    stats,
    apply(current, state = {}) {
      const start = performance.now();
      const delta = decodeInto(model, current, { dt: state.dt, bilabialSeal: state.bilabialSeal, previous: state.previous || (hasLast ? last : current) }, work);
      let peakSq = 0, total = 0;
      for (let j = 0; j < delta.length; j += 3) {
        const sq = delta[j] ** 2 + delta[j + 1] ** 2 + delta[j + 2] ** 2;
        peakSq = Math.max(peakSq, sq);
        total += sq;
      }
      for (let i = 0; i < a.renderIds.length; i++) {
        const offset = 3 * i, fade = a.renderFade[i];
        let x = neutral[offset], y = neutral[offset + 1], z = neutral[offset + 2];
        for (let link = 0; link < 3; link++) {
          const node = 3 * a.renderGuides[offset + link];
          const w = a.renderWeights[offset + link] * fade;
          x += delta[node] * w;
          y += delta[node + 1] * w;
          z += delta[node + 2] * w;
        }
        pos.setXYZ(a.renderIds[i], x, y, z);
      }
      pos.needsUpdate = true;
      normals.apply();
      layers.apply();
      for (let i = 0; i < last.length; i++) last[i] = finiteChannel(current[i]);
      hasLast = true;
      stats.frames++;
      stats.lastRmsMm = Math.sqrt(total / model.nodeCount) * 1000;
      stats.lastPeakMm = Math.sqrt(peakSq) * 1000;
      stats.lastRawRmsMm = Math.sqrt(work.rawSquared / model.nodeCount) * 1000;
      stats.lastMs = performance.now() - start;
      return delta;
    },
    reset() {
      for (let i = 0; i < a.renderIds.length; i++) {
        pos.setXYZ(a.renderIds[i], neutral[3*i], neutral[3*i+1], neutral[3*i+2]);
      }
      pos.needsUpdate = true;
      normals.reset();
      layers.reset();
      hasLast = false;
      stats.lastRmsMm = stats.lastPeakMm = stats.lastRawRmsMm = stats.lastMs = 0;
    }
  };
}
