import * as faceapi from '@vladmandic/face-api';
import { env, pipeline, RawImage } from '@huggingface/transformers';
import { applyConditionalLogic } from './logicEngine.ts';
import type { AnalysisResult, GenderLabel, HairLength, NormalizedBox } from '../types.ts';

env.allowLocalModels = false;
env.useBrowserCache = true;

let modelsLoadPromise: Promise<void> | null = null;
type GenderClassifier = (
  input: RawImage
) => Promise<Array<{ label: string; score: number }>>;
let fairFacePromise: Promise<GenderClassifier | null> | null = null;

async function getFairFaceGenderClassifier(): Promise<GenderClassifier | null> {
  if (!fairFacePromise) {
    fairFacePromise = (async () => {
      const clf = await pipeline(
        'image-classification',
        'onnx-community/fairface_gender_image_detection-ONNX',
        { dtype: 'q8' }
      );
      return clf as unknown as GenderClassifier;
    })().catch(() => {
      // Allow retry later if transient network error, while falling back to face-api now
      fairFacePromise = null;
      return null;
    });
  }
  return fairFacePromise;
}

function getModelBaseUrl(): string {
  const base = import.meta.env.BASE_URL || '/';
  const normalized = base.endsWith('/') ? base : `${base}/`;
  return `${normalized}models`;
}

export async function ensureBrowserModelsLoaded(): Promise<void> {
  if (!modelsLoadPromise) {
    const modelUrl = getModelBaseUrl();
    modelsLoadPromise = (async () => {
      const tfAny = faceapi.tf as unknown as {
        setBackend?: (backend: string) => Promise<boolean>;
        ready?: () => Promise<void>;
      };
      if (tfAny?.ready) {
        try {
          await tfAny.ready();
        } catch {
          if (tfAny.setBackend) {
            await tfAny.setBackend('cpu');
            await tfAny.ready();
          }
        }
      }
      await Promise.all([
        faceapi.nets.tinyFaceDetector.loadFromUri(modelUrl),
        faceapi.nets.faceLandmark68TinyNet.loadFromUri(modelUrl),
        faceapi.nets.ageGenderNet.loadFromUri(modelUrl),
      ]);
    })().catch((err) => {
      modelsLoadPromise = null;
      throw err;
    });
  }
  return modelsLoadPromise;
}

type RGB = [number, number, number];

function rgbDist(a: RGB, b: RGB): number {
  const dr = a[0] - b[0];
  const dg = a[1] - b[1];
  const db = a[2] - b[2];
  return Math.sqrt(dr * dr + dg * dg + db * db);
}

function isSkinPixel(r: number, g: number, b: number): boolean {
  // Standard YCbCr skin-tone cluster
  const y = 0.299 * r + 0.587 * g + 0.114 * b;
  const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
  const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
  return y > 45 && cb >= 77 && cb <= 127 && cr >= 133 && cr <= 173;
}

function luminance(r: number, g: number, b: number): number {
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

function medianRGB(pixels: RGB[]): RGB {
  if (pixels.length === 0) return [128, 128, 128];
  const rs = pixels.map((p) => p[0]).sort((a, b) => a - b);
  const gs = pixels.map((p) => p[1]).sort((a, b) => a - b);
  const bs = pixels.map((p) => p[2]).sort((a, b) => a - b);
  const mid = Math.floor(pixels.length / 2);
  return [rs[mid], gs[mid], bs[mid]];
}

function buildHairPalette(samples: RGB[]): RGB[] {
  if (samples.length === 0) return [[45, 35, 30]];
  // Sort by luminance and keep up to 6 quantile prototypes so wavy/highlighted/graying hair matches
  const sorted = [...samples].sort((a, b) => luminance(...a) - luminance(...b));
  const palette: RGB[] = [];
  const buckets = Math.min(6, Math.max(2, Math.floor(sorted.length / 18)));
  for (let i = 0; i < buckets; i++) {
    const start = Math.floor((i * sorted.length) / buckets);
    const end = Math.max(start + 1, Math.floor(((i + 1) * sorted.length) / buckets));
    palette.push(medianRGB(sorted.slice(start, end)));
  }
  return palette;
}

function minDistToPalette(pixel: RGB, palette: RGB[]): number {
  let best = Infinity;
  for (let i = 0; i < palette.length; i++) {
    const d = rgbDist(pixel, palette[i]);
    if (d < best) best = d;
  }
  return best;
}

interface HairAnalysis {
  hairLength: HairLength;
  hairConfidence: number;
  hairDescription: string;
  hairBox: NormalizedBox;
}

function analyzeHairLength(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  faceBoxPx: { x: number; y: number; width: number; height: number },
  jawPoints: Array<{ x: number; y: number }>
): HairAnalysis {
  const imageData = ctx.getImageData(0, 0, width, height);
  const data = imageData.data;

  const getPixel = (x: number, y: number): RGB => {
    const cx = Math.max(0, Math.min(width - 1, Math.round(x)));
    const cy = Math.max(0, Math.min(height - 1, Math.round(y)));
    const idx = (cy * width + cx) * 4;
    return [data[idx], data[idx + 1], data[idx + 2]];
  };

  const getLuma = (x: number, y: number): number => {
    const [r, g, b] = getPixel(x, y);
    return luminance(r, g, b);
  };

  const getEdgeMag = (x: number, y: number): number => {
    if (x <= 1 || y <= 1 || x >= width - 2 || y >= height - 2) return 0;
    const gx =
      -getLuma(x - 1, y - 1) + getLuma(x + 1, y - 1) -
      2 * getLuma(x - 1, y) + 2 * getLuma(x + 1, y) -
      getLuma(x - 1, y + 1) + getLuma(x + 1, y + 1);
    const gy =
      -getLuma(x - 1, y - 1) - 2 * getLuma(x, y - 1) - getLuma(x + 1, y - 1) +
      getLuma(x - 1, y + 1) + 2 * getLuma(x, y + 1) + getLuma(x + 1, y + 1);
    return Math.min(1, Math.sqrt(gx * gx + gy * gy) / 380);
  };

  const fx = faceBoxPx.x;
  const fy = faceBoxPx.y;
  const fw = faceBoxPx.width;
  const fh = faceBoxPx.height;

  // Use 68-point jawline landmarks when available for tight ear/chin anchors
  const hasJaw = jawPoints.length >= 17;
  const jawLeftX = hasJaw ? Math.min(jawPoints[0].x, jawPoints[1].x, jawPoints[2].x) : fx;
  const jawRightX = hasJaw ? Math.max(jawPoints[14].x, jawPoints[15].x, jawPoints[16].x) : fx + fw;
  const earY = hasJaw ? (jawPoints[1].y + jawPoints[15].y) / 2 : fy + fh * 0.48;
  const midCheekY = hasJaw ? (jawPoints[3].y + jawPoints[13].y) / 2 : fy + fh * 0.68;
  const chinY = hasJaw ? jawPoints[8].y : fy + fh;

  // 1. Sample background reference colors from outermost upper strips (top-left & top-right)
  const bgLeftSamples: RGB[] = [];
  const bgRightSamples: RGB[] = [];
  const marginW = Math.max(8, Math.floor(width * 0.12));
  const bgBottom = Math.max(24, Math.min(height - 1, Math.floor(midCheekY)));
  for (let y = 4; y < bgBottom; y += 4) {
    for (let x = 4; x < marginW; x += 4) {
      bgLeftSamples.push(getPixel(x, y));
    }
    for (let x = width - marginW; x < width - 4; x += 4) {
      bgRightSamples.push(getPixel(x, y));
    }
  }
  const bgLeft = medianRGB(bgLeftSamples);
  const bgRight = medianRGB(bgRightSamples);
  const bgGlobal = medianRGB([...bgLeftSamples, ...bgRightSamples]);

  // 2. Sample head hair color from the crown band right above forehead + upper temples
  const hairSamples: RGB[] = [];
  const crownTop = Math.max(2, Math.floor(fy - fh * 0.30));
  const crownBottom = Math.max(crownTop + 4, Math.floor(fy + fh * 0.04));
  const crownLeft = Math.max(2, Math.floor(fx + fw * 0.12));
  const crownRight = Math.min(width - 2, Math.floor(fx + fw * 0.88));
  for (let y = crownTop; y < crownBottom; y += 3) {
    for (let x = crownLeft; x < crownRight; x += 3) {
      const p = getPixel(x, y);
      if (isSkinPixel(p[0], p[1], p[2])) continue;
      if (rgbDist(p, bgGlobal) < 22) continue;
      hairSamples.push(p);
    }
  }
  // Include upper temple bands just outside the eyes/ears
  const templeTop = Math.max(2, Math.floor(fy + fh * 0.08));
  const templeBottom = Math.min(height - 2, Math.floor(earY + fh * 0.06));
  const leftTempleX1 = Math.max(2, Math.floor(jawLeftX - fw * 0.24));
  const leftTempleX2 = Math.max(leftTempleX1 + 2, Math.floor(jawLeftX + fw * 0.02));
  const rightTempleX1 = Math.min(width - 3, Math.floor(jawRightX - fw * 0.02));
  const rightTempleX2 = Math.min(width - 2, Math.floor(jawRightX + fw * 0.24));
  for (let y = templeTop; y < templeBottom; y += 3) {
    for (let x = leftTempleX1; x < leftTempleX2; x += 3) {
      const p = getPixel(x, y);
      if (!isSkinPixel(p[0], p[1], p[2]) && rgbDist(p, bgLeft) > 28) {
        hairSamples.push(p);
      }
    }
    for (let x = rightTempleX1; x < rightTempleX2; x += 3) {
      const p = getPixel(x, y);
      if (!isSkinPixel(p[0], p[1], p[2]) && rgbDist(p, bgRight) > 28) {
        hairSamples.push(p);
      }
    }
  }

  const hairPalette = buildHairPalette(hairSamples);

  const isHairLike = (x: number, y: number, sideBg: RGB): boolean => {
    const p = getPixel(x, y);
    if (isSkinPixel(p[0], p[1], p[2])) return false;
    const dHair = minDistToPalette(p, hairPalette);
    const dBg = rgbDist(p, sideBg);
    const dBgGlobal = rgbDist(p, bgGlobal);
    const effectiveBgDist = Math.min(dBg, dBgGlobal);
    if (effectiveBgDist < 20) return false;
    if (dHair < 56 && dHair < effectiveBgDist * 0.92) return true;
    const edge = getEdgeMag(x, y);
    if (dHair < 68 && edge > 0.10 && effectiveBgDist > 26) return true;
    // Also detect strongly textured strand zones beside the neck/jaw differing from background
    if (edge > 0.18 && dHair < 85 && effectiveBgDist > 38) return true;
    return false;
  };

  // 3. Measure hair coverage & vertical continuity in left & right lower flanking corridors
  const scanTop = Math.max(0, Math.floor(earY));
  const scanLowerStart = Math.max(scanTop + 1, Math.floor(midCheekY + fh * 0.04));
  const scanBottom = Math.min(height - 2, Math.floor(chinY + fh * 0.44));
  const stepY = Math.max(2, Math.floor((scanBottom - scanTop) / 52));
  const stepX = Math.max(2, Math.floor(fw * 0.03));

  const analyzeSide = (side: 'left' | 'right') => {
    const sideBg = side === 'left' ? bgLeft : bgRight;
    const innerOffset = fw * 0.02;
    const outerOffset = fw * 0.56;

    let upperHits = 0;
    let upperTotal = 0;
    let lowerHits = 0;
    let lowerTotal = 0;
    let edgeSum = 0;
    let continuousRows = 0;
    let totalLowerRows = 0;
    let furthestX = side === 'left' ? jawLeftX : jawRightX;
    let lowestY = scanTop;

    // Require upper ear region presence before crediting vertical flow (prevents dark shirts triggering!)
    for (let y = scanTop; y < scanBottom; y += stepY) {
      const progress = (y - scanTop) / Math.max(1, scanBottom - scanTop);
      // Narrow slightly near the neck to hug flowing hair without grabbing shoulders far out
      const effectiveOuter = outerOffset * (0.95 - 0.12 * progress);
      const x1 =
        side === 'left'
          ? Math.max(1, Math.floor(jawLeftX - effectiveOuter))
          : Math.min(width - 2, Math.floor(jawRightX + innerOffset));
      const x2 =
        side === 'left'
          ? Math.max(x1 + 1, Math.floor(jawLeftX - innerOffset))
          : Math.min(width - 1, Math.floor(jawRightX + effectiveOuter));

      let rowHits = 0;
      let rowTotal = 0;
      for (let x = x1; x < x2; x += stepX) {
        rowTotal++;
        if (isHairLike(x, y, sideBg)) {
          rowHits++;
          edgeSum += getEdgeMag(x, y);
          if (side === 'left' && x < furthestX) furthestX = x;
          if (side === 'right' && x > furthestX) furthestX = x;
          if (y > lowestY) lowestY = y;
        }
      }

      if (y < scanLowerStart) {
        upperHits += rowHits;
        upperTotal += rowTotal;
      } else {
        lowerHits += rowHits;
        lowerTotal += rowTotal;
        totalLowerRows++;
        if (rowTotal > 0 && rowHits / rowTotal >= 0.24) {
          continuousRows++;
        }
      }
    }

    const upperRatio = upperTotal > 0 ? upperHits / upperTotal : 0;
    const lowerRatio = lowerTotal > 0 ? lowerHits / lowerTotal : 0;
    const flowRatio = totalLowerRows > 0 ? continuousRows / totalLowerRows : 0;
    const meanEdge = lowerHits + upperHits > 0 ? edgeSum / (lowerHits + upperHits) : 0;

    // Gate lower coverage gently by upper-side presence so bare-eared faces + dark collars score Short
    const connectivityGate = upperRatio >= 0.14 ? 1.0 : 0.45;
    const sideScore =
      (lowerRatio * 0.50 + flowRatio * 0.35 + Math.min(1, meanEdge * 3.0) * 0.15) *
      connectivityGate;

    return { sideScore, lowerRatio, upperRatio, flowRatio, furthestX, lowestY };
  };

  const leftStats = analyzeSide('left');
  const rightStats = analyzeSide('right');

  // Use average blended with stronger side (handles side-swept long hair over one shoulder!)
  const avgScore = (leftStats.sideScore + rightStats.sideScore) / 2;
  const maxSide = Math.max(leftStats.sideScore, rightStats.sideScore);
  const combinedScore = avgScore * 0.65 + maxSide * 0.35;

  const isLong = combinedScore >= 0.30;
  const rawMargin = Math.abs(combinedScore - 0.30);
  const hairConfidence = Number(
    Math.max(0.56, Math.min(0.96, 0.58 + rawMargin * 1.15)).toFixed(3)
  );

  // Build tight hair-inclusive bounding box normalized to 0..1000
  const hx1Px = Math.max(
    0,
    isLong
      ? Math.min(leftStats.furthestX - fw * 0.04, fx - fw * 0.22)
      : fx - fw * 0.16
  );
  const hx2Px = Math.min(
    width,
    isLong
      ? Math.max(rightStats.furthestX + fw * 0.04, fx + fw * 1.22)
      : fx + fw * 1.16
  );
  const hy1Px = Math.max(0, fy - fh * 0.34);
  const hy2Px = Math.min(
    height,
    isLong
      ? Math.max(leftStats.lowestY, rightStats.lowestY, chinY + fh * 0.34)
      : Math.max(earY + fh * 0.08, fy + fh * 0.42)
  );

  const hairBox: NormalizedBox = {
    ymin: Math.max(0, Math.min(999, Math.round((hy1Px / height) * 1000))),
    xmin: Math.max(0, Math.min(999, Math.round((hx1Px / width) * 1000))),
    ymax: Math.max(1, Math.min(1000, Math.round((hy2Px / height) * 1000))),
    xmax: Math.max(1, Math.min(1000, Math.round((hx2Px / width) * 1000))),
  };

  const hairDescription = isLong
    ? `Continuous hair mass detected below jawline (${Math.round(combinedScore * 100)}% flank index)`
    : `Minimal hair coverage past ear and jawline level (${Math.round(combinedScore * 100)}% flank index)`;

  return {
    hairLength: isLong ? 'Long' : 'Short',
    hairConfidence,
    hairDescription,
    hairBox,
  };
}

interface FacialHairAnalysis {
  hasFacialHair: boolean;
  facialHairConfidence: number;
  facialHairDescription: string;
}

interface ZoneStats {
  hpMean: number;
  lumaMean: number;
  crMean: number;
  nonSkinFrac: number;
  darkFrac: number;
  count: number;
}

function getCb(r: number, g: number, b: number): number {
  return 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
}

function getCr(r: number, g: number, b: number): number {
  return 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
}

function trimmedMean(values: number[], keepRatio = 0.7): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const end = Math.max(1, Math.floor(sorted.length * keepRatio));
  let sum = 0;
  for (let i = 0; i < end; i++) sum += sorted[i];
  return sum / end;
}

function percentile(values: number[], q: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.max(0, Math.min(sorted.length - 1, Math.floor(sorted.length * q)));
  return sorted[idx];
}

function analyzeFacialHair(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  faceBoxPx: { x: number; y: number; width: number; height: number },
  landmarks: faceapi.FaceLandmarks68
): FacialHairAnalysis {
  const imageData = ctx.getImageData(0, 0, width, height);
  const data = imageData.data;

  const getPixel = (x: number, y: number): RGB => {
    const cx = Math.max(0, Math.min(width - 1, Math.round(x)));
    const cy = Math.max(0, Math.min(height - 1, Math.round(y)));
    const idx = (cy * width + cx) * 4;
    return [data[idx], data[idx + 1], data[idx + 2]];
  };

  const getLuma = (x: number, y: number): number => {
    const [r, g, b] = getPixel(x, y);
    return luminance(r, g, b);
  };

  // 3x3 high-pass micro-texture residual (stubble, dark beard edges, and gray beard strands spike strongly)
  const getHighPass = (x: number, y: number): number => {
    const cx = Math.round(x);
    const cy = Math.round(y);
    if (cx <= 1 || cy <= 1 || cx >= width - 2 || cy >= height - 2) return 0;
    const center = getLuma(cx, cy);
    const avgNeighbor =
      (getLuma(cx - 1, cy - 1) +
        getLuma(cx, cy - 1) +
        getLuma(cx + 1, cy - 1) +
        getLuma(cx - 1, cy) +
        getLuma(cx + 1, cy) +
        getLuma(cx - 1, cy + 1) +
        getLuma(cx, cy + 1) +
        getLuma(cx + 1, cy + 1)) /
      8;
    return Math.abs(center - avgNeighbor);
  };

  const jaw = landmarks.getJawOutline();
  const nose = landmarks.getNose();
  const mouth = landmarks.getMouth();
  const leftEye = landmarks.getLeftEye();
  const rightEye = landmarks.getRightEye();

  if (jaw.length < 17 || nose.length < 9 || mouth.length < 12) {
    return {
      hasFacialHair: false,
      facialHairConfidence: 0.5,
      facialHairDescription: 'Insufficient landmarks for facial hair scan',
    };
  }

  const fw = faceBoxPx.width;
  const fh = faceBoxPx.height;

  const leftEyeBottomY = Math.max(...leftEye.map((p) => p.y));
  const rightEyeBottomY = Math.max(...rightEye.map((p) => p.y));
  const leftEyeInnerX = Math.max(...leftEye.map((p) => p.x));
  const leftEyeOuterX = Math.min(...leftEye.map((p) => p.x));
  const rightEyeInnerX = Math.min(...rightEye.map((p) => p.x));
  const rightEyeOuterX = Math.max(...rightEye.map((p) => p.x));

  const noseTipY = nose[3].y;
  const noseBottomY = Math.max(nose[4].y, nose[6].y, nose[8].y);
  const noseLeftX = nose[4].x;
  const noseRightX = nose[8].x;

  const mouthLeftX = mouth[0].x;
  const mouthRightX = mouth[6].x;
  const mouthW = Math.max(12, mouthRightX - mouthLeftX);
  const upperLipTopY = Math.min(mouth[2].y, mouth[3].y, mouth[4].y);
  const lowerLipBottomY = Math.max(mouth[8].y, mouth[9].y, mouth[10].y);
  const chinTipY = jaw[8].y;

  // 1. Sample INNER upper cheeks (under the eyes, away from hair hanging over the outer jaw/sideburns)
  const refPixels: RGB[] = [];
  const refHPs: number[] = [];
  const refLumas: number[] = [];
  const refCrs: number[] = [];

  const sampleRefRect = (x1: number, y1: number, x2: number, y2: number, requireSkin: boolean) => {
    const sx1 = Math.max(2, Math.floor(Math.min(x1, x2)));
    const sx2 = Math.min(width - 3, Math.ceil(Math.max(x1, x2)));
    const sy1 = Math.max(2, Math.floor(Math.min(y1, y2)));
    const sy2 = Math.min(height - 3, Math.ceil(Math.max(y1, y2)));
    const step = Math.max(1, Math.floor(Math.min(sx2 - sx1, sy2 - sy1) / 10));
    for (let y = sy1; y <= sy2; y += step) {
      for (let x = sx1; x <= sx2; x += step) {
        const p = getPixel(x, y);
        const yv = luminance(p[0], p[1], p[2]);
        const cbv = getCb(p[0], p[1], p[2]);
        const crv = getCr(p[0], p[1], p[2]);
        if (requireSkin && !(yv > 50 && cbv >= 74 && cbv <= 132 && crv >= 130 && crv <= 176)) {
          continue;
        }
        refPixels.push(p);
        refHPs.push(getHighPass(x, y));
        refLumas.push(yv);
        refCrs.push(crv);
      }
    }
  };

  // Strict inner cheek zones aligned strictly under the eyes, never touching outer hair
  sampleRefRect(
    leftEyeOuterX + (leftEyeInnerX - leftEyeOuterX) * 0.12,
    leftEyeBottomY + fh * 0.08,
    noseLeftX - fw * 0.03,
    noseTipY - fh * 0.02,
    true
  );
  sampleRefRect(
    noseRightX + fw * 0.03,
    rightEyeBottomY + fh * 0.08,
    rightEyeOuterX - (rightEyeOuterX - rightEyeInnerX) * 0.12,
    noseTipY - fh * 0.02,
    true
  );

  // Add nose bridge center as backup (always hair-free!)
  if (refPixels.length < 16) {
    sampleRefRect(
      noseLeftX + (noseRightX - noseLeftX) * 0.2,
      Math.min(leftEyeBottomY, rightEyeBottomY) - fh * 0.04,
      noseRightX - (noseRightX - noseLeftX) * 0.2,
      noseTipY - fh * 0.02,
      false
    );
  }

  // Last-resort inner cheek fallback without skin filter (for very dark/cool lighting)
  if (refPixels.length < 10) {
    sampleRefRect(
      leftEyeOuterX,
      leftEyeBottomY + fh * 0.08,
      noseLeftX,
      noseTipY,
      false
    );
    sampleRefRect(
      noseRightX,
      rightEyeBottomY + fh * 0.08,
      rightEyeOuterX,
      noseTipY,
      false
    );
  }

  if (refPixels.length === 0) {
    return {
      hasFacialHair: false,
      facialHairConfidence: 0.5,
      facialHairDescription: 'No smooth skin baseline available',
    };
  }

  const refSkin = medianRGB(refPixels);
  const refLuma = percentile(refLumas, 0.5);
  const refCr = percentile(refCrs, 0.5);
  // Trimmed mean ignores stray eyebrow/hair edges so refHP stays pure smooth skin (typically 1.2–3.0)
  const refHP = Math.max(1.4, Math.min(3.8, trimmedMean(refHPs, 0.65) * 1.08));

  const measurePoints = (points: Array<[number, number]>, excludeLips: boolean): ZoneStats => {
    const hps: number[] = [];
    let lumaSum = 0;
    let crSum = 0;
    let nonSkin = 0;
    let dark = 0;
    let count = 0;

    for (const [rawX, rawY] of points) {
      const x = Math.round(rawX);
      const y = Math.round(rawY);
      if (x < 2 || y < 2 || x >= width - 2 || y >= height - 2) continue;
      const p = getPixel(x, y);
      const l = luminance(p[0], p[1], p[2]);
      const cr = getCr(p[0], p[1], p[2]);

      // Skip pink/red lip pixels so clean-shaven mouth edges never skew mustache/chin scores
      if (excludeLips && cr > refCr + 7.5) continue;

      const hp = getHighPass(x, y);
      const dSkin = rgbDist(p, refSkin);

      hps.push(hp);
      lumaSum += l;
      crSum += cr;
      if (dSkin > 30 || cr < refCr - 5.5) nonSkin++;
      if (l < refLuma - 18) dark++;
      count++;
    }

    if (count === 0) {
      return { hpMean: 0, lumaMean: refLuma, crMean: refCr, nonSkinFrac: 0, darkFrac: 0, count: 0 };
    }
    // Blend mean high-pass with 75th percentile so dense beards & patchy stubble both register strongly
    const hpMean = hps.reduce((a, b) => a + b, 0) / count;
    const hpP75 = percentile(hps, 0.75);
    return {
      hpMean: hpMean * 0.55 + hpP75 * 0.45,
      lumaMean: lumaSum / count,
      crMean: crSum / count,
      nonSkinFrac: nonSkin / count,
      darkFrac: dark / count,
      count,
    };
  };

  const buildRectGrid = (
    x1: number,
    y1: number,
    x2: number,
    y2: number,
    maxCols = 18,
    maxRows = 10
  ): Array<[number, number]> => {
    const lx = Math.min(x1, x2);
    const rx = Math.max(x1, x2);
    const ty = Math.min(y1, y2);
    const by = Math.max(y1, y2);
    const stepX = Math.max(1, (rx - lx) / maxCols);
    const stepY = Math.max(1, (by - ty) / maxRows);
    const pts: Array<[number, number]> = [];
    for (let y = ty; y <= by; y += stepY) {
      for (let x = lx; x <= rx; x += stepX) {
        pts.push([x, y]);
      }
    }
    return pts;
  };

  // Zone A: Mustache / philtrum band strictly between nose base and top lip
  const philtrumGap = Math.max(4, upperLipTopY - noseBottomY);
  const mustachePts = buildRectGrid(
    mouthLeftX + mouthW * 0.06,
    noseBottomY + philtrumGap * 0.16,
    mouthRightX - mouthW * 0.06,
    upperLipTopY - philtrumGap * 0.22,
    18,
    7
  );
  const mustache = measurePoints(mustachePts, true);

  // Zone B: Chin / goatee band strictly below lower lip down to chin tip
  const chinGap = Math.max(6, chinTipY - lowerLipBottomY);
  const chinPts = buildRectGrid(
    mouthLeftX + mouthW * 0.06,
    lowerLipBottomY + chinGap * 0.22,
    mouthRightX - mouthW * 0.06,
    chinTipY - chinGap * 0.06,
    18,
    10
  );
  const chin = measurePoints(chinPts, true);

  // Zone C: Lower jawline contour (inward from jaw[4..7] and jaw[9..12])
  const jawPts: Array<[number, number]> = [];
  const sampleJawIndices = (indices: number[], dir: 1 | -1) => {
    for (const i of indices) {
      const p = jaw[i];
      const next = jaw[i + (i < 8 ? 1 : -1)];
      for (let t = 0; t <= 0.75; t += 0.25) {
        const bx = p.x + (next.x - p.x) * t;
        const by = p.y + (next.y - p.y) * t;
        for (const inward of [0.05, 0.09, 0.13, 0.17]) {
          jawPts.push([bx + dir * fw * inward, by - fh * 0.02]);
        }
      }
    }
  };
  sampleJawIndices([4, 5, 6], 1);
  sampleJawIndices([10, 11, 12], -1);
  const jawBand = measurePoints(jawPts, true);

  // Score each zone using BOTH normalized texture ratio AND absolute micro-texture (immune to dark/gray beard flatness)
  const scoreZone = (z: ZoneStats): number => {
    if (z.count < 8) return 0;
    const hpRatio = z.hpMean / refHP;
    const lumaDrop = Math.max(0, refLuma - z.lumaMean);
    const crDrop = Math.max(0, refCr - z.crMean);

    const texRatioScore = Math.max(0, Math.min(1, (hpRatio - 1.30) / 1.40));
    const texAbsScore = Math.max(0, Math.min(1, (z.hpMean - 3.1) / 3.8));
    const texScore = Math.max(texRatioScore, texAbsScore * 0.95);

    const chromaScore = Math.max(0, Math.min(1, (z.nonSkinFrac - 0.22) / 0.50));
    const darkScore = Math.max(
      0,
      Math.min(1, (lumaDrop - 14) / 38) * 0.6 + Math.min(1, z.darkFrac / 0.55) * 0.4
    );
    const desatScore = Math.max(0, Math.min(1, (crDrop - 3.5) / 10.0));

    // Only lightly discount pure smooth shadows (when BOTH ratio and absolute texture are low)
    const smoothShadow = hpRatio < 1.25 && z.hpMean < 3.0;
    const shadowDiscount = smoothShadow ? 0.42 : 1.0;

    return Math.min(
      1,
      (texScore * 0.52 + chromaScore * 0.22 + darkScore * 0.16 + desatScore * 0.10) *
        shadowDiscount
    );
  };

  const mustacheScore = scoreZone(mustache);
  const chinScore = scoreZone(chin);
  const jawScore = scoreZone(jawBand);

  const zoneScores = [mustacheScore, chinScore, jawScore].sort((a, b) => b - a);
  const avgTopTwo = (zoneScores[0] + zoneScores[1]) / 2;
  const combinedScore = avgTopTwo * 0.72 + zoneScores[2] * 0.28;

  const hasFacialHair =
    combinedScore >= 0.30 || (zoneScores[0] >= 0.52 && zoneScores[1] >= 0.22);

  const margin = Math.abs(combinedScore - 0.30);
  const facialHairConfidence = Number(
    Math.max(0.58, Math.min(0.97, 0.62 + margin * 1.1)).toFixed(3)
  );

  let facialHairDescription = 'Clean-shaven lower face (no beard or stubble detected)';
  if (hasFacialHair) {
    const style =
      combinedScore >= 0.60
        ? 'Full beard / thick mustache'
        : mustacheScore > jawScore && mustacheScore > chinScore
          ? 'Visible mustache / upper-lip stubble'
          : 'Visible beard stubble along jaw and chin';
    facialHairDescription = `${style} (${Math.round(combinedScore * 100)}% index)`;
  }

  return {
    hasFacialHair,
    facialHairConfidence,
    facialHairDescription,
  };
}

function loadHtmlImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Could not decode image for browser analysis.'));
    img.src = src;
  });
}

export async function analyzePortraitInBrowser(imageUrl: string): Promise<AnalysisResult> {
  const startTime = performance.now();
  await ensureBrowserModelsLoaded();

  const img = await loadHtmlImage(imageUrl);
  const maxDim = 640;
  const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
  const width = Math.max(64, Math.round(img.naturalWidth * scale));
  const height = Math.max(64, Math.round(img.naturalHeight * scale));

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Could not initialize 2D canvas context for analysis.');
  }
  ctx.drawImage(img, 0, 0, width, height);

  // Detect face with landmarks, age & biological gender
  let detection = await faceapi
    .detectSingleFace(
      canvas,
      new faceapi.TinyFaceDetectorOptions({ inputSize: 416, scoreThreshold: 0.35 })
    )
    .withFaceLandmarks(true)
    .withAgeAndGender();

  if (!detection) {
    detection = await faceapi
      .detectSingleFace(
        canvas,
        new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.2 })
      )
      .withFaceLandmarks(true)
      .withAgeAndGender();
  }

  if (!detection) {
    throw new Error(
      'No clear frontal face was detected in this photo. Please try a well-lit front-facing portrait.'
    );
  }

  const box = detection.detection.box;
  const faceBox: NormalizedBox = {
    ymin: Math.max(0, Math.min(999, Math.round((box.y / height) * 1000))),
    xmin: Math.max(0, Math.min(999, Math.round((box.x / width) * 1000))),
    ymax: Math.max(1, Math.min(1000, Math.round(((box.y + box.height) / height) * 1000))),
    xmax: Math.max(1, Math.min(1000, Math.round(((box.x + box.width) / width) * 1000))),
  };

  const rawMaleProb = (
    gender: string,
    prob: number
  ): number => (gender === 'male' ? prob : 1 - prob);

  const maleProbs: number[] = [rawMaleProb(detection.gender, detection.genderProbability)];
  const ageEstimates: number[] = [detection.age];

  // Multi-pass test-time augmentation (padded crop + horizontally mirrored crop) stabilizes side-profile & B&W lighting
  try {
    const padX = box.width * 0.22;
    const padY = box.height * 0.22;
    const cx1 = Math.max(0, Math.floor(box.x - padX));
    const cy1 = Math.max(0, Math.floor(box.y - padY));
    const cx2 = Math.min(width, Math.ceil(box.x + box.width + padX));
    const cy2 = Math.min(height, Math.ceil(box.y + box.height + padY));
    const cw = Math.max(32, cx2 - cx1);
    const ch = Math.max(32, cy2 - cy1);

    const cropCanvas = document.createElement('canvas');
    cropCanvas.width = cw;
    cropCanvas.height = ch;
    const cropCtx = cropCanvas.getContext('2d');

    const flipCanvas = document.createElement('canvas');
    flipCanvas.width = cw;
    flipCanvas.height = ch;
    const flipCtx = flipCanvas.getContext('2d');

    if (cropCtx && flipCtx) {
      cropCtx.drawImage(canvas, cx1, cy1, cw, ch, 0, 0, cw, ch);
      flipCtx.translate(cw, 0);
      flipCtx.scale(-1, 1);
      flipCtx.drawImage(cropCanvas, 0, 0);

      const [cropPred, flipPred] = await Promise.all([
        faceapi.nets.ageGenderNet.predictAgeAndGender(cropCanvas),
        faceapi.nets.ageGenderNet.predictAgeAndGender(flipCanvas),
      ]);

      const cropRes = Array.isArray(cropPred) ? cropPred[0] : cropPred;
      const flipRes = Array.isArray(flipPred) ? flipPred[0] : flipPred;

      if (cropRes && typeof cropRes.genderProbability === 'number') {
        maleProbs.push(rawMaleProb(cropRes.gender, cropRes.genderProbability));
        if (typeof cropRes.age === 'number') ageEstimates.push(cropRes.age);
      }
      if (flipRes && typeof flipRes.genderProbability === 'number') {
        maleProbs.push(rawMaleProb(flipRes.gender, flipRes.genderProbability));
        if (typeof flipRes.age === 'number') ageEstimates.push(flipRes.age);
      }
    }
  } catch {
    // Gracefully fall back to the primary aligned detection pass
  }

  const avgMaleProb = maleProbs.reduce((sum, p) => sum + p, 0) / maleProbs.length;
  const avgAge = ageEstimates.reduce((sum, a) => sum + a, 0) / ageEstimates.length;

  const predictedAge = Math.max(1, Math.min(100, Math.round(avgAge)));
  const ageConfidence = Number(
    Math.max(0.65, Math.min(0.95, detection.detection.score)).toFixed(3)
  );
  let actualGender: GenderLabel = avgMaleProb >= 0.5 ? 'Male' : 'Female';
  let genderConfidence = Number(
    Math.max(0.5, Math.min(0.99, Math.max(avgMaleProb, 1 - avgMaleProb))).toFixed(3)
  );

  // Primary high-accuracy gender pass: FairFace ViT (ONNX q8) on the tight face crop
  // (strong accuracy on side profiles, B&W lighting, and long-haired men).
  try {
    const fairFace = await getFairFaceGenderClassifier();
    if (fairFace) {
      const fPadX = box.width * 0.06;
      const fPadY = box.height * 0.06;
      const fx1 = Math.max(0, Math.floor(box.x - fPadX));
      const fy1 = Math.max(0, Math.floor(box.y - fPadY));
      const fx2 = Math.min(width, Math.ceil(box.x + box.width + fPadX));
      const fy2 = Math.min(height, Math.ceil(box.y + box.height + fPadY));
      const fw = Math.max(32, fx2 - fx1);
      const fh = Math.max(32, fy2 - fy1);

      const ffCanvas = document.createElement('canvas');
      ffCanvas.width = fw;
      ffCanvas.height = fh;
      const ffCtx = ffCanvas.getContext('2d');
      if (ffCtx) {
        ffCtx.drawImage(canvas, fx1, fy1, fw, fh, 0, 0, fw, fh);
        const rawImg = RawImage.fromCanvas(ffCanvas);
        const outputs = await fairFace(rawImg);
        if (Array.isArray(outputs) && outputs.length > 0) {
          const top = outputs[0];
          const isFemale = top.label.toLowerCase().includes('female');
          actualGender = isFemale ? 'Female' : 'Male';
          genderConfidence = Number(Math.max(0.5, Math.min(0.99, top.score)).toFixed(3));
        }
      }
    }
  } catch {
    // Gracefully keep multi-pass face-api gender prediction if offline or blocked
  }

  const jawPoints = detection.landmarks.getJawOutline();
  const hair = analyzeHairLength(ctx, width, height, box, jawPoints);
  const facialHair = analyzeFacialHair(ctx, width, height, box, detection.landmarks);
  const decision = applyConditionalLogic(
    predictedAge,
    hair.hairLength,
    actualGender,
    facialHair.hasFacialHair
  );

  return {
    faceDetected: true,
    faceBox,
    hairBox: hair.hairBox,
    predictedAge,
    ageConfidence,
    hairLength: hair.hairLength,
    hairConfidence: hair.hairConfidence,
    hairDescription: hair.hairDescription,
    hasFacialHair: facialHair.hasFacialHair,
    facialHairConfidence: facialHair.facialHairConfidence,
    facialHairDescription: facialHair.facialHairDescription,
    actualGender,
    genderConfidence,
    decision,
    latencyMs: Math.round(performance.now() - startTime),
  };
}
