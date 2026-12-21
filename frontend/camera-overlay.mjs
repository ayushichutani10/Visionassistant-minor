/**
 * Evidence-grounded camera bounding-box and region overlay renderer (Phases L1.7 & L1.8).
 *
 * Projects actual model-generated coordinates onto the live camera overlay canvas,
 * handles front-facing mirrored webcam coordinate inversion accurately, and never
 * fabricates attention heatmaps or unverified boxes.
 */

export function projectBoxToCanvas(box, imageSize, canvasSize, { mirrored = false } = {}) {
  if (!box || !imageSize?.width || !imageSize?.height || !canvasSize?.width || !canvasSize?.height) {
    return null;
  }
  const scaleX = canvasSize.width / imageSize.width;
  const scaleY = canvasSize.height / imageSize.height;
  const rawX1 = box.x_min * scaleX;
  const rawX2 = box.x_max * scaleX;
  const y = box.y_min * scaleY;
  const width = Math.max(2, rawX2 - rawX1);
  const height = Math.max(2, (box.y_max - box.y_min) * scaleY);
  const x = mirrored ? Math.max(0, canvasSize.width - rawX2) : Math.max(0, rawX1);
  return { x, y, width, height };
}

export function clearOverlayCanvas(canvas) {
  if (!canvas) return;
  const ctx = canvas.getContext?.("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, canvas.width || 0, canvas.height || 0);
}

export function renderEvidenceOverlay(canvas, {
  imageSize,
  objects = [],
  focusRegion = null,
  handRegions = [],
  mirrored = false
} = {}) {
  if (!canvas) return 0;
  const ctx = canvas.getContext?.("2d");
  if (!ctx) return 0;

  const cw = canvas.clientWidth || canvas.width || 640;
  const ch = canvas.clientHeight || canvas.height || 480;
  if (canvas.width !== cw) canvas.width = cw;
  if (canvas.height !== ch) canvas.height = ch;
  ctx.clearRect(0, 0, cw, ch);

  if (!imageSize?.width || !imageSize?.height) return 0;
  const canvasSize = { width: cw, height: ch };
  let drawn = 0;

  // 1. Hand regions (dashed cyan) — only when actually detected by backend.
  ctx.save();
  ctx.setLineDash([6, 4]);
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#65ffff";
  for (const hbox of handRegions || []) {
    const rect = projectBoxToCanvas(hbox, imageSize, canvasSize, { mirrored });
    if (!rect) continue;
    ctx.strokeRect(rect.x, rect.y, rect.width, rect.height);
    drawn += 1;
  }
  ctx.restore();

  // 2. Selected focus/analysis region (solid amber/accent border) — only when actually used.
  if (focusRegion) {
    const rect = projectBoxToCanvas(focusRegion, imageSize, canvasSize, { mirrored });
    if (rect) {
      ctx.save();
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#ffed00";
      ctx.strokeRect(rect.x, rect.y, rect.width, rect.height);
      ctx.fillStyle = "rgba(12, 18, 32, 0.85)";
      const label = "Analysis Region";
      ctx.font = "600 12px system-ui, sans-serif";
      const tw = ctx.measureText(label).width + 10;
      const lx = Math.max(0, Math.min(cw - tw, rect.x + rect.width - tw - 4));
      const ly = Math.max(2, rect.y + 4);
      ctx.fillRect(lx, ly, tw, 18);
      ctx.fillStyle = "#ffed00";
      ctx.fillText(label, lx + 5, ly + 13);
      ctx.restore();
      drawn += 1;
    }
  }

  // 3. Actual model-generated detection boxes & labels.
  for (const obj of objects || []) {
    if (!obj?.bounding_box) continue;
    const rect = projectBoxToCanvas(obj.bounding_box, imageSize, canvasSize, { mirrored });
    if (!rect) continue;
    const confident = Number(obj.confidence) >= 0.65;
    const stroke = confident ? "#d7fb91" : "#ffb2ae";
    ctx.save();
    ctx.lineWidth = confident ? 2.5 : 2;
    ctx.strokeStyle = stroke;
    ctx.strokeRect(rect.x, rect.y, rect.width, rect.height);

    const confPct = Number.isFinite(obj.confidence) ? ` ${Math.round(obj.confidence * 100)}%` : "";
    const tag = `${obj.label}${confPct}`;
    ctx.font = "700 12px system-ui, sans-serif";
    const tw = ctx.measureText(tag).width + 10;
    const ty = Math.max(0, rect.y - 20);
    ctx.fillStyle = "rgba(12, 18, 32, 0.88)";
    ctx.fillRect(rect.x, ty, tw, 18);
    ctx.fillStyle = stroke;
    ctx.fillText(tag, rect.x + 5, ty + 13);
    ctx.restore();
    drawn += 1;
  }

  return drawn;
}
