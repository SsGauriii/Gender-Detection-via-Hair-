import * as faceapi from '@vladmandic/face-api';
import { applyConditionalLogic } from './logicEngine.ts';
import type { AnalysisResult, GenderLabel, HairLength, NormalizedBox } from '../types.ts';

let modelsLoadPromise: Promise<void> | null = null;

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
  const scanBottom = Math.min(height - 2, Math.floor(chinY + fh * 0.34));
  const stepY = Math.max(2, Math.floor((scanBottom - scanTop) / 48));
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
      ? Math.max(leftStats.lowestY, rightStats.lowestY, chinY + fh * 0.28)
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

  const predictedAge = Math.max(1, Math.min(100, Math.round(detection.age)));
  const ageConfidence = Number(
    Math.max(0.65, Math.min(0.95, detection.detection.score)).toFixed(3)
  );
  const actualGender: GenderLabel = detection.gender === 'female' ? 'Female' : 'Male';
  const genderConfidence = Number(
    Math.max(0.5, Math.min(0.99, detection.genderProbability)).toFixed(3)
  );

  const jawPoints = detection.landmarks.getJawOutline();
  const hair = analyzeHairLength(ctx, width, height, box, jawPoints);
  const decision = applyConditionalLogic(predictedAge, hair.hairLength, actualGender);

  return {
    faceDetected: true,
    faceBox,
    hairBox: hair.hairBox,
    predictedAge,
    ageConfidence,
    hairLength: hair.hairLength,
    hairConfidence: hair.hairConfidence,
    hairDescription: hair.hairDescription,
    actualGender,
    genderConfidence,
    decision,
    latencyMs: Math.round(performance.now() - startTime),
  };
}
