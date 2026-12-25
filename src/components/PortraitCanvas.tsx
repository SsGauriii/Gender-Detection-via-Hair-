import { useEffect, useRef, useState } from 'react';
import { ScanFace } from 'lucide-react';
import type { AnalysisResult, NormalizedBox } from '../types.ts';

interface PortraitCanvasProps {
  imageUrl: string | null;
  imageLabel: string;
  isAnalyzing: boolean;
  result: AnalysisResult | null;
  showFaceBox: boolean;
  showHairBox: boolean;
}

function HairCropPreview({
  imageUrl,
  box,
}: {
  imageUrl: string;
  box: NormalizedBox | null;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const targetSize = 112;
      canvas.width = targetSize;
      canvas.height = targetSize;
      ctx.clearRect(0, 0, targetSize, targetSize);

      const iw = img.naturalWidth;
      const ih = img.naturalHeight;

      const sx = box ? (box.xmin / 1000) * iw : 0;
      const sy = box ? (box.ymin / 1000) * ih : 0;
      const sw = box ? ((box.xmax - box.xmin) / 1000) * iw : iw;
      const sh = box ? ((box.ymax - box.ymin) / 1000) * ih : ih;

      // Center-fit aspect preserve onto square 112x112 preview
      const scale = Math.max(targetSize / Math.max(1, sw), targetSize / Math.max(1, sh));
      const drawW = sw * scale;
      const drawH = sh * scale;
      const dx = (targetSize - drawW) / 2;
      const dy = (targetSize - drawH) / 2;

      ctx.fillStyle = '#E2E8F0';
      ctx.fillRect(0, 0, targetSize, targetSize);
      ctx.drawImage(img, sx, sy, sw, sh, dx, dy, drawW, drawH);
    };
    img.src = imageUrl;
  }, [imageUrl, box]);

  return (
    <canvas
      ref={canvasRef}
      width={112}
      height={112}
      className="h-16 w-16 shrink-0 border border-[#CBD5E1] bg-[#E2E8F0] object-cover"
      aria-label="Cropped hair-inclusive region sent to neural network"
    />
  );
}

export function PortraitCanvas({
  imageUrl,
  imageLabel,
  isAnalyzing,
  result,
  showFaceBox,
  showHairBox,
}: PortraitCanvasProps) {
  const [imgFailed, setImgFailed] = useState(false);

  useEffect(() => {
    setImgFailed(false);
  }, [imageUrl]);

  if (!imageUrl) {
    return (
      <div className="flex aspect-[3/4] max-h-[520px] w-full flex-col items-center justify-center border border-dashed border-[#CBD5E1] bg-[#F1F5F9]/60 p-8 text-center">
        <ScanFace className="mb-3 h-8 w-8 text-[#64748B]" strokeWidth={1.5} />
        <p className="text-sm font-medium text-[#0F172A]">No portrait loaded</p>
        <p className="mt-1 max-w-xs text-xs leading-relaxed text-[#64748B]">
          Upload a JPG, PNG, or WebP portrait, or pick one of the four sample cases on the left to
          run detection and rule evaluation.
        </p>
      </div>
    );
  }

  const faceBox = result?.faceBox ?? null;
  const hairBox = result?.hairBox ?? null;
  const finalLabel = result
    ? `${result.decision.finalGender} · ${result.predictedAge}y · ${result.hairLength}`
    : '';

  return (
    <div className="space-y-3">
      <div className="relative overflow-hidden border border-[#CBD5E1] bg-[#E2E8F0]">
        <div className="relative aspect-[3/4] max-h-[520px] w-full">
          {!imgFailed ? (
            <img
              src={imageUrl}
              alt={imageLabel}
              referrerPolicy="no-referrer"
              onError={() => setImgFailed(true)}
              className={`h-full w-full object-cover object-top transition-opacity duration-200 ${
                isAnalyzing ? 'opacity-70' : 'opacity-100'
              }`}
            />
          ) : (
            <div className="flex h-full w-full flex-col items-center justify-center bg-[#F1F5F9] p-6 text-center">
              <ScanFace className="mb-2 h-8 w-8 text-[#64748B]" strokeWidth={1.5} />
              <p className="text-xs font-medium text-[#334155]">Portrait preview unavailable</p>
            </div>
          )}

          {/* SVG Detection Overlay */}
          {result && !isAnalyzing && (
            <svg
              viewBox="0 0 1000 1000"
              preserveAspectRatio="none"
              className="pointer-events-none absolute inset-0 h-full w-full"
              aria-hidden="true"
            >
              {/* Hair-inclusive ROI box */}
              {showHairBox && hairBox && (
                <g>
                  <rect
                    x={hairBox.xmin}
                    y={hairBox.ymin}
                    width={hairBox.xmax - hairBox.xmin}
                    height={hairBox.ymax - hairBox.ymin}
                    fill="rgba(14, 116, 144, 0.06)"
                    stroke="#0E7490"
                    strokeWidth="3"
                    strokeDasharray="10 6"
                  />
                </g>
              )}

              {/* Tight Face Bounding Box */}
              {showFaceBox && faceBox && (
                <g>
                  <rect
                    x={faceBox.xmin}
                    y={faceBox.ymin}
                    width={faceBox.xmax - faceBox.xmin}
                    height={faceBox.ymax - faceBox.ymin}
                    fill="rgba(29, 78, 216, 0.05)"
                    stroke="#1D4ED8"
                    strokeWidth="3.5"
                  />
                  {/* Calibration corner ticks */}
                  <path
                    d={`M ${faceBox.xmin} ${faceBox.ymin + 36} L ${faceBox.xmin} ${faceBox.ymin} L ${faceBox.xmin + 36} ${faceBox.ymin}`}
                    fill="none"
                    stroke="#1D4ED8"
                    strokeWidth="7"
                  />
                  <path
                    d={`M ${faceBox.xmax - 36} ${faceBox.ymin} L ${faceBox.xmax} ${faceBox.ymin} L ${faceBox.xmax} ${faceBox.ymin + 36}`}
                    fill="none"
                    stroke="#1D4ED8"
                    strokeWidth="7"
                  />
                  <path
                    d={`M ${faceBox.xmin} ${faceBox.ymax - 36} L ${faceBox.xmin} ${faceBox.ymax} L ${faceBox.xmin + 36} ${faceBox.ymax}`}
                    fill="none"
                    stroke="#1D4ED8"
                    strokeWidth="7"
                  />
                  <path
                    d={`M ${faceBox.xmax - 36} ${faceBox.ymax} L ${faceBox.xmax} ${faceBox.ymax} L ${faceBox.xmax} ${faceBox.ymax - 36}`}
                    fill="none"
                    stroke="#1D4ED8"
                    strokeWidth="7"
                  />
                </g>
              )}
            </svg>
          )}

          {/* Crisp HTML Overlay Label matching face box top edge */}
          {result && !isAnalyzing && showFaceBox && faceBox && (
            <div
              className="pointer-events-none absolute bg-[#1D4ED8] px-2 py-0.5 font-mono text-[11px] font-medium tracking-tight text-white tabular-nums"
              style={{
                left: `${Math.max(2, Math.min(72, faceBox.xmin / 10))}%`,
                top: `${Math.max(2, faceBox.ymin / 10 - 5.2)}%`,
              }}
            >
              {finalLabel}
            </div>
          )}

          {/* Bottom Scrim Metadata */}
          <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-[#0F172A]/80 via-[#0F172A]/35 to-transparent px-3.5 pb-2.5 pt-8">
            <div className="flex items-center justify-between gap-2 text-xs text-white">
              <span className="truncate font-medium">{imageLabel}</span>
              <span className="shrink-0 font-mono text-[11px] text-white/90 tabular-nums">
                {isAnalyzing
                  ? 'Analyzing...'
                  : result
                    ? result.faceDetected
                      ? `${result.latencyMs} ms`
                      : 'No face found'
                    : 'Ready'}
              </span>
            </div>
          </div>

          {/* Subtle Analyzing Sweep */}
          {isAnalyzing && (
            <div className="absolute inset-0 flex items-center justify-center bg-[#0F172A]/20">
              <div className="border border-white/40 bg-[#0F172A]/85 px-4 py-2 text-xs font-medium text-white">
                Running face detection and multi-task inference...
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Model Input Crop Preview Strip */}
      {result && !isAnalyzing && (
        <div className="flex items-center gap-3.5 border border-[#E2E8F0] bg-white p-3">
          <HairCropPreview imageUrl={imageUrl} box={hairBox ?? faceBox} />
          <div className="min-w-0 flex-1 space-y-1">
            <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs">
              <span className="font-semibold text-[#0F172A]">224 × 224 CNN Input Crop</span>
              <span aria-hidden="true" className="text-[#CBD5E1]">
                ·
              </span>
              <span className="font-mono text-[11px] text-[#475569] tabular-nums">
                {result.faceDetected ? 'Asymmetric hair-inclusive ROI' : 'Full frame fallback'}
              </span>
            </div>
            <p className="text-xs leading-relaxed text-[#64748B]">
              {result.hairDescription}. Asymmetric bottom padding preserves hair extending below
              the jawline and shoulders before entering the MobileNetV2 / ResNet50 backbone.
            </p>
            {faceBox && (
              <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5 font-mono text-[11px] text-[#64748B] tabular-nums">
                <span>
                  Face box: [{faceBox.xmin}, {faceBox.ymin}, {faceBox.xmax}, {faceBox.ymax}]
                </span>
                {hairBox && (
                  <>
                    <span aria-hidden="true" className="text-[#CBD5E1]">
                      /
                    </span>
                    <span>
                      Hair ROI: [{hairBox.xmin}, {hairBox.ymin}, {hairBox.xmax}, {hairBox.ymax}]
                    </span>
                  </>
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
