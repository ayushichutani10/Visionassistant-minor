/**
 * Lightweight Conservative Object Tracker & Temporal Change Classifier (Phases L5.5, L6.4, L6.5).
 *
 * Tracks objects conservatively across consecutive frames using bounding-box IoU and center
 * proximity. Never assumes two objects are identical solely because their class labels match,
 * and never claims an object "disappeared" when it may simply have moved outside the camera view.
 */

function boxArea(b) {
  if (!b) return 0;
  return Math.max(0, b.x_max - b.x_min) * Math.max(0, b.y_max - b.y_min);
}

function boxIoU(a, b) {
  if (!a || !b) return 0;
  const x1 = Math.max(a.x_min, b.x_min);
  const y1 = Math.max(a.y_min, b.y_min);
  const x2 = Math.min(a.x_max, b.x_max);
  const y2 = Math.min(a.y_max, b.y_max);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = boxArea(a) + boxArea(b) - inter;
  return union > 0 ? inter / union : 0;
}

function boxCenter(b) {
  return {
    x: (b.x_min + b.x_max) / 2,
    y: (b.y_min + b.y_max) / 2
  };
}

export function createObjectTracker({ iouThreshold = 0.22, maxCenterShiftRatio = 0.25 } = {}) {
  let nextTrackId = 1;
  let tracks = [];
  let searchTarget = null;
  let lastSearchFoundAt = -Infinity;

  return {
    setSearchTarget(label) {
      searchTarget = label ? String(label).trim().toLowerCase() : null;
      lastSearchFoundAt = -Infinity;
    },

    getSearchTarget() {
      return searchTarget;
    },

    reset() {
      tracks = [];
      nextTrackId = 1;
      lastSearchFoundAt = -Infinity;
    },

    update(detections = [], { imageSize = { width: 640, height: 480 }, now = Date.now(), cameraMoved = false } = {}) {
      const diag = Math.hypot(imageSize.width || 640, imageSize.height || 480) || 800;
      const matchedPrevIds = new Set();
      const nextTracks = [];
      const events = [];

      for (const det of detections) {
        if (!det?.label) continue;
        let bestTrack = null;
        let bestScore = 0;

        for (const prev of tracks) {
          if (matchedPrevIds.has(prev.id) || prev.label !== det.label) continue;
          if (!det.bounding_box || !prev.bounding_box) continue;
          const iou = boxIoU(prev.bounding_box, det.bounding_box);
          const cPrev = boxCenter(prev.bounding_box);
          const cCurr = boxCenter(det.bounding_box);
          const shift = Math.hypot(cCurr.x - cPrev.x, cCurr.y - cPrev.y) / diag;
          if (iou >= iouThreshold || shift <= maxCenterShiftRatio) {
            const score = iou + (1 - Math.min(1, shift));
            if (score > bestScore) {
              bestScore = score;
              bestTrack = prev;
            }
          }
        }

        if (bestTrack) {
          matchedPrevIds.add(bestTrack.id);
          const cPrev = boxCenter(bestTrack.bounding_box);
          const cCurr = boxCenter(det.bounding_box);
          const shift = Math.hypot(cCurr.x - cPrev.x, cCurr.y - cPrev.y) / diag;
          if (!cameraMoved && shift >= 0.10) {
            events.push({ kind: "moved", label: det.label, trackId: bestTrack.id, position: det.position });
          }
          nextTracks.push({
            id: bestTrack.id,
            label: det.label,
            position: det.position,
            confidence: det.confidence,
            bounding_box: det.bounding_box,
            seenFrames: bestTrack.seenFrames + 1,
            lastSeenAt: now
          });
        } else {
          const id = nextTrackId++;
          events.push({ kind: "appeared", label: det.label, trackId: id, position: det.position });
          nextTracks.push({
            id,
            label: det.label,
            position: det.position,
            confidence: det.confidence,
            bounding_box: det.bounding_box ?? null,
            seenFrames: 1,
            lastSeenAt: now
          });
        }
      }

      // Conservative wording: never assert disappearance when an object may simply be outside view.
      for (const prev of tracks) {
        if (!matchedPrevIds.has(prev.id)) {
          events.push({
            kind: cameraMoved ? "camera_moved_out_of_view" : "outside_view_possible",
            label: prev.label,
            trackId: prev.id,
            position: prev.position
          });
        }
      }

      tracks = nextTracks;

      // Requested object search hit (Phase L6.4)
      let searchHit = null;
      if (searchTarget && now - lastSearchFoundAt >= 6000) {
        const hit = nextTracks.find(t =>
          t.label.toLowerCase().includes(searchTarget) || searchTarget.includes(t.label.toLowerCase())
        );
        if (hit) {
          lastSearchFoundAt = now;
          searchHit = {
            label: hit.label,
            position: hit.position ?? "center",
            message: `I can see a ${hit.label} ${hit.position === "left" ? "on your left" : hit.position === "right" ? "on your right" : "in the center"} of the camera view.`
          };
        }
      }

      return { tracks: [...tracks], events, searchHit };
    }
  };
}
