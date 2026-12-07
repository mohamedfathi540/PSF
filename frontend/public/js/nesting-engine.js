import { state, getOrderItem, calcItemLayers } from './state.js';

export function polygonAreaNorm(poly) {
  let a = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x1, y1] = poly[i];
    const [x2, y2] = poly[(i + 1) % poly.length];
    a += x1 * y2 - x2 * y1;
  }
  return Math.abs(a) / 2;
}

export function transformPoly(poly, w, h, angleDeg) {
  if (angleDeg === 180) {
    return poly.map(([nx, ny]) => [(1 - nx) * w, (1 - ny) * h]);
  }
  return poly.map(([nx, ny]) => [nx * w, ny * h]);
}

function buildMaskSpans(poly, wCm, hCm, angleDeg, spacingCm, res, truePoly) {
  const pad = Math.max(0, spacingCm);
  const pw = Math.max(1, Math.ceil((wCm + pad) * res));
  const ph = Math.max(1, Math.ceil((hCm + pad) * res));
  if (!truePoly) {
    const spans = [];
    for (let y = 0; y < ph; y++) spans.push([y, 0, pw - 1]);
    return { pw, ph, spans };
  }
  const c = document.createElement('canvas');
  c.width = pw;
  c.height = ph;
  const ctx = c.getContext('2d');
  const offset = (pad * res) / 2;
  const pts = transformPoly(poly, wCm * res, hCm * res, angleDeg);
  ctx.fillStyle = '#000';
  ctx.strokeStyle = '#000';
  ctx.lineWidth = Math.max(1, pad * res);
  ctx.lineJoin = 'round';
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x + offset, y + offset) : ctx.lineTo(x + offset, y + offset)));
  ctx.closePath();
  ctx.fill();
  if (pad > 0) ctx.stroke();

  const imgData = ctx.getImageData(0, 0, pw, ph).data;
  const spans = [];
  for (let y = 0; y < ph; y++) {
    let inRun = false;
    let runStart = 0;
    const rowOff = y * pw;
    for (let x = 0; x < pw; x++) {
      const filled = imgData[(rowOff + x) * 4 + 3] > 20;
      if (filled && !inRun) {
        inRun = true;
        runStart = x;
      } else if (!filled && inRun) {
        spans.push([y, runStart, x - 1]);
        inRun = false;
      }
    }
    if (inRun) spans.push([y, runStart, pw - 1]);
  }
  return { pw, ph, spans };
}

export function nestBatch(mode, groupKey, rollWidthCm, selvageCm, spacingCm, truePoly, allow180Global) {
  const usableW = Math.max(10, rollWidthCm - 2 * selvageCm);
  const res = 2; // 0.5 cm grid precision
  const gridH = Math.floor(usableW * res);

  let matchingPatterns = [];
  let label = groupKey;
  let activeOrdersForBatch = [];

  if (mode === 'product') {
    if (groupKey === '__ALL__') {
      activeOrdersForBatch = state.orderItems.filter(o => calcItemLayers(o).layers > 0);
      const prodSet = new Set(activeOrdersForBatch.map(o => o.product));
      matchingPatterns = state.patterns.filter(p => prodSet.has(p.product));
      label = 'All Ordered Products (Merged)';
    } else {
      const ord = getOrderItem(groupKey);
      if (ord) activeOrdersForBatch = [ord];
      matchingPatterns = state.patterns.filter(p => p.product === groupKey);
      label = `${groupKey} (All Parts Merged)`;
    }
  } else {
    matchingPatterns = state.patterns.filter(p => p.fabric === groupKey && getOrderItem(p.product));
    const prodSet = new Set(matchingPatterns.map(p => p.product));
    activeOrdersForBatch = state.orderItems.filter(o => prodSet.has(o.product) && calcItemLayers(o).layers > 0);
  }

  let layers = 0;
  let totalUnitsCut = 0;
  const setsSummaryParts = [];
  for (const ord of activeOrdersForBatch) {
    const c = calcItemLayers(ord);
    if (c.layers > layers) layers = c.layers;
    totalUnitsCut += c.unitsCut;
    setsSummaryParts.push(`${ord.product}: ${c.setsPerLayer}/lay`);
  }
  const setsSummary = setsSummaryParts.length === 1
    ? `${calcItemLayers(activeOrdersForBatch[0]).setsPerLayer} sets/lay`
    : (setsSummaryParts.join(' · ') || '0 sets/lay');

  const instances = [];
  for (const p of matchingPatterns) {
    const ord = getOrderItem(p.product);
    if (!ord) continue;
    const c = calcItemLayers(ord);
    if (c.layers <= 0 || p.heightCm > usableW) continue;
    const pcsPerLayer = c.setsPerLayer * p.qtyPerUnit;
    const area = p.widthCm * p.heightCm * polygonAreaNorm(p.poly);
    for (let i = 0; i < pcsPerLayer; i++) {
      instances.push({ pattern: p, area, idx: i });
    }
  }

  if (instances.length === 0 || layers <= 0) {
    return {
      mode, groupKey, label, rollWidthCm, usableW, selvageCm,
      placed: [], markerLengthCm: 0, totalRollLengthCm: 0,
      layers: 0, setsSummary, unitsCut: 0, trueAreaCm2: 0, utilization: 0, waste: 0,
      unfitCount: matchingPatterns.filter(p => p.heightCm > usableW).length
    };
  }

  const maskCache = new Map();
  for (const p of matchingPatterns) {
    const angles = (allow180Global && p.allow180) ? [0, 180] : [0];
    maskCache.set(p.id, angles.map(ang => ({
      angle: ang,
      ...buildMaskSpans(p.poly, p.widthCm, p.heightCm, ang, spacingCm, res, truePoly)
    })));
  }

  const strategies = [
    (a, b) => b.pattern.heightCm - a.pattern.heightCm || b.area - a.area,
    (a, b) => b.area - a.area,
    (a, b) => b.pattern.widthCm - a.pattern.widthCm || b.pattern.heightCm - a.pattern.heightCm
  ];

  let bestRun = null;
  const totalWidthEst = instances.reduce((s, it) => s + it.pattern.widthCm + spacingCm, 0);
  const maxGridW = Math.max(400, Math.ceil(totalWidthEst * res) + 200);

  for (const sortFn of strategies) {
    const ordered = [...instances].sort(sortFn);
    const grid = new Uint8Array(maxGridW * gridH);
    const placed = [];
    let maxUsedX = 0;

    const collides = (spans, gx, gy) => {
      for (let s = 0; s < spans.length; s++) {
        const [dy, x0, x1] = spans[s];
        const rowBase = (gy + dy) * maxGridW + gx;
        for (let x = x0; x <= x1; x++) if (grid[rowBase + x]) return true;
      }
      return false;
    };

    const stamp = (spans, gx, gy) => {
      for (let s = 0; s < spans.length; s++) {
        const [dy, x0, x1] = spans[s];
        const rowBase = (gy + dy) * maxGridW + gx;
        for (let x = x0; x <= x1; x++) grid[rowBase + x] = 1;
      }
    };

    for (const item of ordered) {
      const variants = maskCache.get(item.pattern.id);
      let bestSpot = null;
      for (const v of variants) {
        if (v.ph > gridH) continue;
        const searchLimitX = Math.min(maxGridW - v.pw - 1, maxUsedX + v.pw + 4);
        let found = false;
        for (let gx = 0; gx <= searchLimitX && !found; gx += 2) {
          if (bestSpot && gx + v.pw >= bestSpot.rightX) break;
          for (let gy = 0; gy <= gridH - v.ph; gy += 2) {
            if (!collides(v.spans, gx, gy)) {
              let fx = gx, fy = gy;
              while (fx > 0 && !collides(v.spans, fx - 1, fy)) fx--;
              while (fy > 0 && !collides(v.spans, fx, fy - 1)) fy--;
              const rightX = fx + v.pw;
              if (!bestSpot || rightX < bestSpot.rightX || (rightX === bestSpot.rightX && fy < bestSpot.fy)) {
                bestSpot = { fx, fy, rightX, variant: v };
              }
              found = true;
              break;
            }
          }
        }
      }
      if (bestSpot) {
        stamp(bestSpot.variant.spans, bestSpot.fx, bestSpot.fy);
        maxUsedX = Math.max(maxUsedX, bestSpot.rightX);
        placed.push({ pattern: item.pattern, xCm: bestSpot.fx / res, yCm: bestSpot.fy / res, angle: bestSpot.variant.angle, areaCm2: item.area });
      }
    }

    const markerLengthCm = Math.max(0, (maxUsedX / res) - spacingCm / 2);
    if (!bestRun || markerLengthCm < bestRun.markerLengthCm) {
      bestRun = { placed, markerLengthCm };
    }
  }

  const trueAreaCm2 = bestRun.placed.reduce((s, p) => s + p.areaCm2, 0);
  const totalRollAreaCm2 = Math.max(1, bestRun.markerLengthCm * rollWidthCm);
  const utilization = Math.min(99, (trueAreaCm2 / totalRollAreaCm2) * 100);
  const waste = Math.max(0, 100 - utilization);

  return {
    mode, groupKey, label, rollWidthCm, usableW, selvageCm,
    placed: bestRun.placed,
    markerLengthCm: bestRun.markerLengthCm,
    totalRollLengthCm: bestRun.markerLengthCm * layers,
    layers, setsSummary, unitsCut: totalUnitsCut,
    trueAreaCm2, utilization, waste,
    unfitCount: matchingPatterns.filter(p => p.heightCm > usableW).length
  };
}
