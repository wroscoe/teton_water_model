// Zero-dependency ES module for FF3D v1 3-level groundwater velocity fields
// (25 ft Shallow / 95 ft Well Zone / 320 ft Deep) with strict vadose-zone
// satBits masking, zero-GC bilinear sampling, and active-cell random seeding.

const M_TO_FT = 3.280839895013123;
const CM_TO_FT = M_TO_FT / 100.0;
const RAD_TO_DEG = 180 / Math.PI;
const HEADER_BYTES = 64;

const IS_LITTLE_ENDIAN = (() => {
  const u32 = new Uint32Array([0x0a0b0c0d]);
  return new Uint8Array(u32.buffer)[0] === 0x0d;
})();

export const FLOW_3D_LEVELS = Object.freeze([
  Object.freeze({
    index: 0,
    id: "shallow",
    key: "shallow",
    depthFt: 25,
    label: "25 ft Shallow",
    shortLabel: "25 ft",
    role: "Shallow Water Table / Septic Horizon",
    colorLight: "#c97a00",
    colorDark: "#f0b429",
  }),
  Object.freeze({
    index: 1,
    id: "mid",
    key: "mid",
    depthFt: 95,
    label: "95 ft Well Zone",
    shortLabel: "95 ft",
    role: "Primary Alluvial Aquifer (Domestic Wells)",
    colorLight: "#1472a4",
    colorDark: "#38bdf8",
  }),
  Object.freeze({
    index: 2,
    id: "deep",
    key: "deep",
    depthFt: 320,
    label: "320 ft Deep",
    shortLabel: "320 ft",
    role: "Deep Basin Fill & Bedrock Transition",
    colorLight: "#a62c6f",
    colorDark: "#f472b6",
  }),
]);

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function makeInt16View(baseBuf, absOffset, count) {
  const byteLen = count * 2;
  if (IS_LITTLE_ENDIAN && absOffset % 2 === 0) {
    return new Int16Array(baseBuf, absOffset, count);
  }
  if (IS_LITTLE_ENDIAN) {
    const copy = baseBuf.slice(absOffset, absOffset + byteLen);
    return new Int16Array(copy);
  }
  const dv = new DataView(baseBuf, absOffset, byteLen);
  const out = new Int16Array(count);
  for (let i = 0; i < count; i++) {
    out[i] = dv.getInt16(i * 2, true);
  }
  return out;
}

/**
 * Parse an FF3D v1 binary ArrayBuffer or TypedArray view into a zero-copy
 * 3-level groundwater flow field sampler.
 *
 * Binary layout (little-endian):
 *   Header (64 B, <4sHHHHfffffHHH26x):
 *     0..4   magic "FF3D"
 *     4..12  version (u16), nLevels (u16=3), nx (u16=174), ny (u16=240)
 *     12..32 west, south, east, north, scaleCmDay (5 x f32)
 *     32..38 depthsFt[0..2] (3 x u16, e.g. [25, 95, 320])
 *     38..64 reserved padding (26 B)
 *   Payload:
 *     64 .. 64 + nx*ny: satBits (Uint8Array, bit k = active/saturated at level k)
 *     for k = 0..nLevels-1:
 *       vx[k]: Int16Array(nx*ny) (+East, scaled by scaleCmDay -> cm/day)
 *       vy[k]: Int16Array(nx*ny) (+North, scaled by scaleCmDay -> cm/day)
 */
export function createFlowField3D(arrayBuffer) {
  if (!arrayBuffer) {
    throw new Error("createFlowField3D requires an ArrayBuffer or TypedArray view");
  }

  const isView = ArrayBuffer.isView(arrayBuffer);
  const baseBuf = isView ? arrayBuffer.buffer : arrayBuffer;
  const baseOffset = isView ? arrayBuffer.byteOffset : 0;
  const baseLength = isView ? arrayBuffer.byteLength : arrayBuffer.byteLength;

  if (!baseBuf || typeof baseLength !== "number" || baseLength < HEADER_BYTES) {
    throw new Error(`FF3D buffer too small: need at least ${HEADER_BYTES} bytes, got ${baseLength}`);
  }

  const headerView = new DataView(baseBuf, baseOffset, HEADER_BYTES);
  const magic =
    String.fromCharCode(
      headerView.getUint8(0),
      headerView.getUint8(1),
      headerView.getUint8(2),
      headerView.getUint8(3)
    );
  if (magic !== "FF3D") {
    throw new Error(`Invalid FF3D magic "${magic}" (expected "FF3D")`);
  }

  const version = headerView.getUint16(4, true);
  const nLevels = headerView.getUint16(6, true);
  const nx = headerView.getUint16(8, true);
  const ny = headerView.getUint16(10, true);

  if (version < 1) {
    throw new Error(`Unsupported FF3D version: ${version}`);
  }
  if (nLevels < 1 || nLevels > 8) {
    throw new Error(`Invalid FF3D nLevels: ${nLevels} (expected 1..8)`);
  }
  if (nx < 1 || ny < 1) {
    throw new Error(`Invalid FF3D grid dimensions: ${nx}x${ny}`);
  }

  const west = headerView.getFloat32(12, true);
  const south = headerView.getFloat32(16, true);
  const east = headerView.getFloat32(20, true);
  const north = headerView.getFloat32(24, true);
  const rawScale = headerView.getFloat32(28, true);
  const scaleCmDay = Number.isFinite(rawScale) && rawScale > 0 ? rawScale : 1.0;

  if (!Number.isFinite(west) || !Number.isFinite(south) || !Number.isFinite(east) || !Number.isFinite(north) || !(east > west) || !(north > south)) {
    throw new Error(`Invalid FF3D bbox: [${west}, ${south}, ${east}, ${north}]`);
  }

  const depthsFt = [];
  for (let k = 0; k < nLevels; k++) {
    if (k < 3) {
      depthsFt.push(headerView.getUint16(32 + k * 2, true));
    } else {
      depthsFt.push(FLOW_3D_LEVELS[k]?.depthFt ?? 0);
    }
  }

  const cellCount = nx * ny;
  const levelPlaneBytes = cellCount * 2;
  const expectedBytes = HEADER_BYTES + cellCount + nLevels * 2 * levelPlaneBytes;
  if (baseLength < expectedBytes) {
    throw new Error(
      `FF3D buffer truncated: expected at least ${expectedBytes} bytes for ${nLevels} levels (${nx}x${ny}), got ${baseLength}`
    );
  }

  const satBits = new Uint8Array(baseBuf, baseOffset + HEADER_BYTES, cellCount);
  const vxLevels = new Array(nLevels);
  const vyLevels = new Array(nLevels);

  let relOff = HEADER_BYTES + cellCount;
  for (let k = 0; k < nLevels; k++) {
    vxLevels[k] = makeInt16View(baseBuf, baseOffset + relOff, cellCount);
    relOff += levelPlaneBytes;
    vyLevels[k] = makeInt16View(baseBuf, baseOffset + relOff, cellCount);
    relOff += levelPlaneBytes;
  }

  const bbox = [west, south, east, north];
  const dxDeg = (east - west) / nx;
  const dyDeg = (north - south) / ny;
  const invDx = 1.0 / dxDeg;
  const invDy = 1.0 / dyDeg;

  // Precompute active cell indices per level for O(1) full-domain seeding & fast metadata
  const activeCounts = new Array(nLevels).fill(0);
  for (let i = 0; i < cellCount; i++) {
    const mask = satBits[i];
    if (mask === 0) continue;
    for (let k = 0; k < nLevels; k++) {
      if ((mask & (1 << k)) !== 0) activeCounts[k]++;
    }
  }

  const activeIndicesByLevel = new Array(nLevels);
  const writePtrs = new Int32Array(nLevels);
  for (let k = 0; k < nLevels; k++) {
    activeIndicesByLevel[k] = new Int32Array(activeCounts[k]);
  }
  for (let i = 0; i < cellCount; i++) {
    const mask = satBits[i];
    if (mask === 0) continue;
    for (let k = 0; k < nLevels; k++) {
      if ((mask & (1 << k)) !== 0) {
        activeIndicesByLevel[k][writePtrs[k]++] = i;
      }
    }
  }

  const levels = depthsFt.map((depthFt, k) => {
    const base = FLOW_3D_LEVELS[k] || {
      index: k,
      id: `level_${k}`,
      key: `level_${k}`,
      label: `${depthFt} ft`,
      shortLabel: `${depthFt} ft`,
      role: "",
      colorLight: "#1472a4",
      colorDark: "#38bdf8",
    };
    return Object.freeze({
      ...base,
      index: k,
      depthFt,
      activeCount: activeCounts[k],
    });
  });

  // Reusable scratch buffer for sampleLevel() to keep _sampleLevelFast zero-GC
  const _sampleScratch = new Float64Array(3);

  /**
   * Zero-GC velocity sampler for RK2 streamline animation.
   * Writes [vxCmDay, vyCmDay, speedCmDay] into out3 (Float64Array(3)).
   * Returns true if saturated at (lon, lat), false if outside bbox or vadose/dry.
   */
  function _sampleLevelFast(levelIdx, lon, lat, out3) {
    if (
      levelIdx < 0 ||
      levelIdx >= nLevels ||
      !Number.isFinite(lon) ||
      !Number.isFinite(lat) ||
      lon < west ||
      lon > east ||
      lat < south ||
      lat > north
    ) {
      out3[0] = 0;
      out3[1] = 0;
      out3[2] = 0;
      return false;
    }

    const colF = (lon - west) * invDx;
    const rowF = (north - lat) * invDy;
    const cNN = clamp(Math.floor(colF), 0, nx - 1);
    const rNN = clamp(Math.floor(rowF), 0, ny - 1);
    const nnIdx = rNN * nx + cNN;
    const bit = 1 << levelIdx;

    // Strict satBits vadose/dry mask check on the containing cell
    if ((satBits[nnIdx] & bit) === 0) {
      out3[0] = 0;
      out3[1] = 0;
      out3[2] = 0;
      return false;
    }

    const vxArr = vxLevels[levelIdx];
    const vyArr = vyLevels[levelIdx];

    // Cell-center bilinear interpolation over saturated corners only
    const fx = colF - 0.5;
    const fy = rowF - 0.5;
    const c0 = Math.floor(fx);
    const r0 = Math.floor(fy);
    const tx = fx - c0;
    const ty = fy - r0;
    const c1 = c0 + 1;
    const r1 = r0 + 1;

    let wSum = 0;
    let vxSum = 0;
    let vySum = 0;

    if (r0 >= 0 && r0 < ny) {
      const rowOff0 = r0 * nx;
      if (c0 >= 0 && c0 < nx) {
        const idx = rowOff0 + c0;
        if ((satBits[idx] & bit) !== 0) {
          const w = (1 - tx) * (1 - ty);
          wSum += w;
          vxSum += w * vxArr[idx];
          vySum += w * vyArr[idx];
        }
      }
      if (c1 >= 0 && c1 < nx) {
        const idx = rowOff0 + c1;
        if ((satBits[idx] & bit) !== 0) {
          const w = tx * (1 - ty);
          wSum += w;
          vxSum += w * vxArr[idx];
          vySum += w * vyArr[idx];
        }
      }
    }

    if (r1 >= 0 && r1 < ny) {
      const rowOff1 = r1 * nx;
      if (c0 >= 0 && c0 < nx) {
        const idx = rowOff1 + c0;
        if ((satBits[idx] & bit) !== 0) {
          const w = (1 - tx) * ty;
          wSum += w;
          vxSum += w * vxArr[idx];
          vySum += w * vyArr[idx];
        }
      }
      if (c1 >= 0 && c1 < nx) {
        const idx = rowOff1 + c1;
        if ((satBits[idx] & bit) !== 0) {
          const w = tx * ty;
          wSum += w;
          vxSum += w * vxArr[idx];
          vySum += w * vyArr[idx];
        }
      }
    }

    let vxCmDay;
    let vyCmDay;
    if (wSum > 0) {
      const invW = scaleCmDay / wSum;
      vxCmDay = vxSum * invW;
      vyCmDay = vySum * invW;
    } else {
      vxCmDay = vxArr[nnIdx] * scaleCmDay;
      vyCmDay = vyArr[nnIdx] * scaleCmDay;
    }

    const speedCmDay = Math.hypot(vxCmDay, vyCmDay);
    out3[0] = vxCmDay;
    out3[1] = vyCmDay;
    out3[2] = speedCmDay;
    return true;
  }

  /**
   * Sample velocity, speed (ft/day), and compass azimuth (0°=N, 90°=E, 180°=S, 270°=W)
   * at a specific depth level index (0=25 ft, 1=95 ft, 2=320 ft).
   */
  function sampleLevel(levelIdx, lon, lat) {
    if (!_sampleLevelFast(levelIdx, lon, lat, _sampleScratch)) {
      return {
        active: false,
        vxCmDay: 0,
        vyCmDay: 0,
        speedCmDay: 0,
        speedFtDay: 0,
        azimuthDeg: 0,
      };
    }
    const vxCmDay = _sampleScratch[0];
    const vyCmDay = _sampleScratch[1];
    const speedCmDay = _sampleScratch[2];
    const speedFtDay = speedCmDay * CM_TO_FT;
    const azimuthDeg =
      speedCmDay > 1e-12
        ? ((Math.atan2(vxCmDay, vyCmDay) * RAD_TO_DEG) + 360) % 360
        : 0;
    return {
      active: true,
      vxCmDay,
      vyCmDay,
      speedCmDay,
      speedFtDay,
      azimuthDeg,
    };
  }

  /**
   * Sample a uniform random { lon, lat } among saturated cells of levelIdx
   * inside viewBbox (array [west, south, east, north] or { west, south, east, north }).
   * Returns null if no active cells exist for levelIdx in viewBbox.
   */
  function sampleLevelActiveRandom(levelIdx, rng = Math.random, viewBbox = null) {
    if (levelIdx < 0 || levelIdx >= nLevels || activeCounts[levelIdx] === 0) {
      return null;
    }
    const rand = typeof rng === "function" ? rng : Math.random;
    const bit = 1 << levelIdx;

    if (!viewBbox) {
      const indices = activeIndicesByLevel[levelIdx];
      const idx = indices[Math.floor(rand() * indices.length)];
      const row = Math.floor(idx / nx);
      const col = idx - row * nx;
      const lon = west + (col + rand()) * dxDeg;
      const lat = north - (row + rand()) * dyDeg;
      return { lon, lat };
    }

    let minLon = west;
    let minLat = south;
    let maxLon = east;
    let maxLat = north;
    if (Array.isArray(viewBbox) && viewBbox.length === 4) {
      minLon = Math.max(west, Number(viewBbox[0]));
      minLat = Math.max(south, Number(viewBbox[1]));
      maxLon = Math.min(east, Number(viewBbox[2]));
      maxLat = Math.min(north, Number(viewBbox[3]));
    } else if (viewBbox && typeof viewBbox === "object") {
      minLon = Math.max(west, Number(viewBbox.west ?? west));
      minLat = Math.max(south, Number(viewBbox.south ?? south));
      maxLon = Math.min(east, Number(viewBbox.east ?? east));
      maxLat = Math.min(north, Number(viewBbox.north ?? north));
    }

    if (!(maxLon > minLon && maxLat > minLat)) return null;

    const spanLon = maxLon - minLon;
    const spanLat = maxLat - minLat;

    // Fast rejection sampling inside viewport bbox
    const maxAttempts = 48;
    for (let k = 0; k < maxAttempts; k++) {
      const lon = minLon + rand() * spanLon;
      const lat = minLat + rand() * spanLat;
      const col = clamp(Math.floor((lon - west) * invDx), 0, nx - 1);
      const row = clamp(Math.floor((north - lat) * invDy), 0, ny - 1);
      if ((satBits[row * nx + col] & bit) !== 0) {
        return { lon, lat };
      }
    }

    // Exact reservoir-sampling fallback for sparse or tightly zoomed viewports
    const cMin = clamp(Math.floor((minLon - west) * invDx), 0, nx - 1);
    const cMax = clamp(Math.floor((maxLon - west) * invDx), 0, nx - 1);
    const rMin = clamp(Math.floor((north - maxLat) * invDy), 0, ny - 1);
    const rMax = clamp(Math.floor((north - minLat) * invDy), 0, ny - 1);

    let chosenIdx = -1;
    let seen = 0;
    for (let r = rMin; r <= rMax; r++) {
      const rowOff = r * nx;
      for (let c = cMin; c <= cMax; c++) {
        const idx = rowOff + c;
        if ((satBits[idx] & bit) !== 0) {
          seen++;
          if (rand() * seen < 1) chosenIdx = idx;
        }
      }
    }
    if (chosenIdx < 0) return null;

    const row = Math.floor(chosenIdx / nx);
    const col = chosenIdx - row * nx;
    const cellWest = west + col * dxDeg;
    const cellEast = cellWest + dxDeg;
    const cellNorth = north - row * dyDeg;
    const cellSouth = cellNorth - dyDeg;

    const epsLon = dxDeg * 1e-4;
    const epsLat = dyDeg * 1e-4;
    const loLon = Math.max(minLon, cellWest + epsLon);
    const hiLon = Math.min(maxLon, cellEast - epsLon);
    const loLat = Math.max(minLat, cellSouth + epsLat);
    const hiLat = Math.min(maxLat, cellNorth - epsLat);

    const lon = hiLon > loLon ? loLon + rand() * (hiLon - loLon) : clamp(cellWest + 0.5 * dxDeg, minLon, maxLon);
    const lat = hiLat > loLat ? loLat + rand() * (hiLat - loLat) : clamp(cellNorth - 0.5 * dyDeg, minLat, maxLat);
    return { lon, lat };
  }

  return {
    version,
    nx,
    ny,
    nLevels,
    bbox,
    dxDeg,
    dyDeg,
    scaleCmDay,
    depthsFt,
    satBits,
    vxLevels,
    vyLevels,
    activeCounts,
    levels,
    sampleLevel,
    _sampleLevelFast,
    sampleLevelActiveRandom,
  };
}

const _flowField3DPromiseCache = new Map();

/**
 * Fetch and parse data/flow_field_3d.bin (memoized per URL).
 */
export function loadFlowField3D(baseUrlOrBinUrl = "") {
  const raw = String(baseUrlOrBinUrl || "").trim();
  let binUrl;
  if (!raw) {
    binUrl = new URL("./data/flow_field_3d.bin", import.meta.url).href;
  } else if (/\.bin(?:[?#]|$)/i.test(raw)) {
    binUrl = raw;
  } else {
    binUrl = `${raw.replace(/\/+$/, "")}/data/flow_field_3d.bin`;
  }

  if (_flowField3DPromiseCache.has(binUrl)) {
    return _flowField3DPromiseCache.get(binUrl);
  }

  const promise = fetch(binUrl)
    .then((resp) => {
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${binUrl}`);
      return resp.arrayBuffer();
    })
    .then((buf) => createFlowField3D(buf))
    .catch((err) => {
      _flowField3DPromiseCache.delete(binUrl);
      throw err;
    });

  _flowField3DPromiseCache.set(binUrl, promise);
  return promise;
}
