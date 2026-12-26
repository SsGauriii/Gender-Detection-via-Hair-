import { useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  RotateCcw,
  Trash2,
  Upload,
} from 'lucide-react';
import { PortraitCanvas } from './PortraitCanvas.tsx';
import { SAMPLE_PORTRAITS } from '../data/samples.ts';
import type { AnalysisResult, EvaluationHistoryItem, SamplePortrait } from '../types.ts';

interface EvaluatorViewProps {
  activeImageUrl: string | null;
  activeLabel: string;
  activeResult: AnalysisResult | null;
  isAnalyzing: boolean;
  errorMessage: string | null;
  history: EvaluationHistoryItem[];
  onSelectSample: (sample: SamplePortrait) => void;
  onUploadFile: (file: File) => void;
  onRestoreHistory: (item: EvaluationHistoryItem) => void;
  onClearHistory: () => void;
  onRetryActive: () => void;
}

function AgeWindowBar({ age }: { age: number }) {
  const maxAge = 65;
  const clamped = Math.max(0, Math.min(maxAge, age));
  const minPct = (20 / maxAge) * 100;
  const maxPct = (30 / maxAge) * 100;
  const markerPct = (clamped / maxAge) * 100;
  const inside = age >= 20 && age <= 30;

  return (
    <div className="space-y-1.5">
      <div className="relative h-6 w-full bg-[#F0F1F3]">
        {/* Shaded [20, 30] inclusive override zone */}
        <div
          className="absolute inset-y-0 border-x border-[#27272A]/60 bg-[#526D7A]/10"
          style={{ left: `${minPct}%`, width: `${maxPct - minPct}%` }}
        />
        {/* Active Age Marker */}
        <div
          className={`absolute top-0 bottom-0 w-0.5 transition-all duration-200 ${
            inside ? 'bg-[#855A1F]' : 'bg-[#2F6652]'
          }`}
          style={{ left: `${markerPct}%` }}
        />
        <div
          className={`absolute -top-1 h-2 w-2 -translate-x-1/2 rotate-45 ${
            inside ? 'bg-[#855A1F]' : 'bg-[#2F6652]'
          }`}
          style={{ left: `${markerPct}%` }}
        />
      </div>
      <div className="flex items-center justify-between font-mono text-[11px] text-[#71717A] tabular-nums">
        <span>0</span>
        <span className="font-medium text-[#27272A]">Override window: 20 – 30 yrs</span>
        <span>65+</span>
      </div>
    </div>
  );
}

export function EvaluatorView({
  activeImageUrl,
  activeLabel,
  activeResult,
  isAnalyzing,
  errorMessage,
  history,
  onSelectSample,
  onUploadFile,
  onRestoreHistory,
  onClearHistory,
  onRetryActive,
}: EvaluatorViewProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [showFaceBox, setShowFaceBox] = useState(true);
  const [showHairBox, setShowHairBox] = useState(true);

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const file = files[0];
    if (!file.type.startsWith('image/')) return;
    onUploadFile(file);
  };

  return (
    <div className="space-y-8">
      {/* Main Asymmetric Split Console */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left Control Column */}
        <aside className="flex flex-col gap-5 lg:col-span-4">
          {/* Upload Surface */}
          <div className="border border-[#E4E6E9] bg-white p-5">
            <div className="mb-3 flex items-baseline justify-between gap-2">
              <h2 className="text-sm font-semibold text-[#18181B]">Portrait Input</h2>
              <span className="font-mono text-[11px] text-[#71717A]">JPG / PNG / WebP</span>
            </div>

            <div
              role="button"
              tabIndex={0}
              onClick={() => fileInputRef.current?.click()}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                handleFiles(e.dataTransfer.files);
              }}
              className={`flex flex-col items-center justify-center border border-dashed px-4 py-6 text-center transition-colors ${
                isDragging
                  ? 'border-[#27272A] bg-[#27272A]/5'
                  : 'border-[#D4D7DC] bg-[#F6F7F8] hover:border-[#71717A]'
              }`}
            >
              <Upload className="mb-2 h-5 w-5 text-[#52525B]" strokeWidth={1.75} />
              <p className="text-xs font-medium text-[#18181B]">
                Drop a portrait here, or click to browse
              </p>
              <p className="mt-1 text-[11px] text-[#71717A]">
                Frontal portraits yield the clearest hair length crop
              </p>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp"
                className="sr-only"
                onChange={(e) => {
                  handleFiles(e.target.files);
                  e.target.value = '';
                }}
              />
            </div>

            {/* Overlay Controls */}
            <div className="mt-4 flex items-center justify-between gap-4 border-t border-[#F0F1F3] pt-3.5 text-xs text-[#3F3F46]">
              <label className="flex cursor-pointer items-center gap-2 select-none">
                <input
                  type="checkbox"
                  checked={showFaceBox}
                  onChange={(e) => setShowFaceBox(e.target.checked)}
                  className="h-3.5 w-3.5 accent-[#27272A]"
                />
                <span>Face box</span>
              </label>
              <label className="flex cursor-pointer items-center gap-2 select-none">
                <input
                  type="checkbox"
                  checked={showHairBox}
                  onChange={(e) => setShowHairBox(e.target.checked)}
                  className="h-3.5 w-3.5 accent-[#526D7A]"
                />
                <span>Hair ROI box</span>
              </label>
            </div>
          </div>

          {/* One-Click Sample Portraits */}
          <div className="border border-[#E4E6E9] bg-white p-5">
            <div className="mb-3 flex items-baseline justify-between gap-2">
              <h2 className="text-sm font-semibold text-[#18181B]">Sample Test Cases</h2>
              <span className="text-[11px] text-[#71717A]">One-click evaluation</span>
            </div>

            <div className="grid grid-cols-2 gap-3">
              {SAMPLE_PORTRAITS.map((sample) => {
                const isSelected = activeImageUrl === sample.imageUrl;
                return (
                  <button
                    key={sample.id}
                    type="button"
                    disabled={isAnalyzing}
                    onClick={() => onSelectSample(sample)}
                    className={`group flex flex-col overflow-hidden border text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#27272A] disabled:opacity-60 ${
                      isSelected
                        ? 'border-[#27272A] bg-[#F2F4F5]/40'
                        : 'border-[#E4E6E9] bg-white hover:border-[#9CA3AF]'
                    }`}
                  >
                    <div className="aspect-[3/4] w-full overflow-hidden bg-[#E4E6E9]">
                      <img
                        src={sample.imageUrl}
                        alt={sample.label}
                        referrerPolicy="no-referrer"
                        className="h-full w-full object-cover object-top transition-transform duration-200 group-hover:scale-[1.03]"
                      />
                    </div>
                    <div className="p-2.5">
                      <p className="truncate text-xs font-semibold text-[#18181B]">
                        {sample.shortLabel}
                      </p>
                      <p className="mt-0.5 truncate text-[11px] text-[#71717A]">
                        {sample.expectedCase}
                      </p>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </aside>

        {/* Main Viewport & Prediction Readout */}
        <div className="grid grid-cols-1 gap-6 lg:col-span-8 xl:grid-cols-12">
          {/* Annotated Portrait Canvas */}
          <div className="xl:col-span-6">
            <PortraitCanvas
              imageUrl={activeImageUrl}
              imageLabel={activeLabel}
              isAnalyzing={isAnalyzing}
              result={activeResult}
              showFaceBox={showFaceBox}
              showHairBox={showHairBox}
            />
          </div>

          {/* Decision Breakdown Panel */}
          <div className="flex flex-col gap-5 xl:col-span-6">
            {errorMessage && (
              <div
                role="alert"
                className="flex flex-col gap-3 border border-[#DFC5C5] bg-[#FAF3F3] p-4 text-xs text-[#7F2E2E]"
              >
                <div className="flex items-start gap-2">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <div className="space-y-1">
                    <p className="font-semibold">Inference request failed</p>
                    <p className="leading-relaxed text-[#8F3A3A]">{errorMessage}</p>
                  </div>
                </div>
                <div>
                  <button
                    type="button"
                    onClick={onRetryActive}
                    className="inline-flex items-center gap-1.5 border border-[#DFC5C5] bg-white px-3 py-1.5 font-medium text-[#7F2E2E] hover:bg-[#F3E5E5]"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    Retry evaluation
                  </button>
                </div>
              </div>
            )}

            {/* Intermediate Model Heads */}
            <div className="border border-[#E4E6E9] bg-white p-5">
              <div className="mb-4 flex items-baseline justify-between gap-2 border-b border-[#F0F1F3] pb-3">
                <h2 className="text-sm font-semibold text-[#18181B]">Intermediate Predictions</h2>
                <span className="text-[11px] text-[#71717A]">Raw model heads</span>
              </div>

              {!activeResult ? (
                <div className="grid grid-cols-2 gap-x-4 gap-y-4 py-3">
                  <div className="border-r border-[#F0F1F3] pr-3">
                    <p className="text-[11px] text-[#71717A]">Detected Age</p>
                    <p className="mt-1 font-mono text-2xl font-semibold text-[#D4D7DC] tabular-nums">
                      —
                    </p>
                  </div>
                  <div className="pl-1">
                    <p className="text-[11px] text-[#71717A]">Hair Length</p>
                    <p className="mt-1 font-mono text-2xl font-semibold text-[#D4D7DC]">—</p>
                  </div>
                  <div className="border-r border-t border-[#F0F1F3] pr-3 pt-3">
                    <p className="text-[11px] text-[#71717A]">Facial Hair</p>
                    <p className="mt-1 font-mono text-2xl font-semibold text-[#D4D7DC]">—</p>
                  </div>
                  <div className="border-t border-[#F0F1F3] pl-1 pt-3">
                    <p className="text-[11px] text-[#71717A]">Actual Gender</p>
                    <p className="mt-1 font-mono text-2xl font-semibold text-[#D4D7DC]">—</p>
                  </div>
                </div>
              ) : (
                <div className="space-y-5">
                  <div className="grid grid-cols-2">
                    <div className="border-r border-[#E4E6E9] pb-3.5 pr-4">
                      <p className="text-[11px] text-[#71717A]">Detected Age</p>
                      <p className="mt-1 font-mono text-3xl font-semibold tracking-tight text-[#18181B] tabular-nums">
                        {activeResult.predictedAge}
                        <span className="ml-1 text-xs font-normal text-[#71717A]">yrs</span>
                      </p>
                      <p className="mt-1 font-mono text-[11px] text-[#71717A] tabular-nums">
                        {(activeResult.ageConfidence * 100).toFixed(0)}% conf
                      </p>
                    </div>
                    <div className="pb-3.5 pl-4">
                      <p className="text-[11px] text-[#71717A]">Hair Length</p>
                      <p className="mt-1 text-2xl font-semibold tracking-tight text-[#18181B]">
                        {activeResult.hairLength}
                      </p>
                      <p className="mt-1 font-mono text-[11px] text-[#71717A] tabular-nums">
                        {(activeResult.hairConfidence * 100).toFixed(0)}% conf
                      </p>
                    </div>
                    <div className="border-r border-t border-[#E4E6E9] pr-4 pt-3.5">
                      <p className="text-[11px] text-[#71717A]">Facial Hair</p>
                      <p
                        className={`mt-1 text-2xl font-semibold tracking-tight ${
                          activeResult.hasFacialHair ? 'text-[#2F6652]' : 'text-[#18181B]'
                        }`}
                      >
                        {activeResult.hasFacialHair ? 'Detected' : 'None'}
                      </p>
                      <p className="mt-1 font-mono text-[11px] text-[#71717A] tabular-nums">
                        {(activeResult.facialHairConfidence * 100).toFixed(0)}% conf
                      </p>
                    </div>
                    <div className="border-t border-[#E4E6E9] pl-4 pt-3.5">
                      <p className="text-[11px] text-[#71717A]">Actual Gender</p>
                      <p className="mt-1 text-2xl font-semibold tracking-tight text-[#18181B]">
                        {activeResult.actualGender}
                      </p>
                      <p className="mt-1 font-mono text-[11px] text-[#71717A] tabular-nums">
                        {(activeResult.genderConfidence * 100).toFixed(0)}% conf
                      </p>
                    </div>
                  </div>
                  <p className="border-t border-[#F0F1F3] pt-3 text-[11px] leading-relaxed text-[#71717A]">
                    <span className="font-medium text-[#3F3F46]">Lower-face scan:</span>{' '}
                    {activeResult.facialHairDescription}
                  </p>

                  {/* Inclusive 20-30 Age Range Scale */}
                  <div className="border-t border-[#F0F1F3] pt-4">
                    <div className="mb-2 flex items-center justify-between text-xs">
                      <span className="font-medium text-[#3F3F46]">Age Gate Evaluation</span>
                      <span className="font-mono text-[11px] text-[#71717A] tabular-nums">
                        {activeResult.decision.ageBoundaryNote}
                      </span>
                    </div>
                    <AgeWindowBar age={activeResult.predictedAge} />
                  </div>
                </div>
              )}
            </div>

            {/* Final Logic-Adjusted Output */}
            <div className="flex-1 border border-[#E4E6E9] bg-white p-5">
              <div className="mb-4 flex items-baseline justify-between gap-2 border-b border-[#F0F1F3] pb-3">
                <h2 className="text-sm font-semibold text-[#18181B]">Final Logic-Adjusted Output</h2>
                <span className="text-[11px] text-[#71717A]">Conditional rule</span>
              </div>

              {!activeResult ? (
                <div className="space-y-2 py-4 text-xs text-[#71717A]">
                  <p className="font-medium text-[#3F3F46]">Decision rule summary</p>
                  <p className="leading-relaxed">
                    If facial hair (beard, mustache, or stubble) is detected, the output is always{' '}
                    <span className="font-medium text-[#18181B]">Male</span>—even for ages{' '}
                    <span className="font-mono tabular-nums">20–30</span> with long hair.
                    Otherwise, ages <span className="font-mono tabular-nums">20–30</span> use hair
                    length (Long → Female, Short → Male), and ages outside that window return actual
                    gender.
                  </p>
                </div>
              ) : (
                <div className="space-y-4">
                  <div className="flex items-end justify-between gap-4">
                    <div>
                      <p className="text-xs text-[#71717A]">Final Prediction</p>
                      <p className="mt-0.5 text-4xl font-bold tracking-tight text-[#18181B]">
                        {activeResult.decision.finalGender}
                      </p>
                    </div>
                    <div className="text-right">
                      {activeResult.decision.facialHairConfirmed ? (
                        <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#2F6652]">
                          <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                          <span>Confirmed by facial hair</span>
                        </div>
                      ) : activeResult.decision.overrideApplied ? (
                        <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#855A1F]">
                          <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                          <span>
                            {activeResult.decision.genderFlipped
                              ? 'Gender overridden'
                              : 'Hair rule applied'}
                          </span>
                        </div>
                      ) : (
                        <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#2F6652]">
                          <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                          <span>Actual gender passthrough</span>
                        </div>
                      )}
                      <p className="mt-0.5 font-mono text-[11px] text-[#71717A]">
                        {activeResult.decision.ruleId}
                      </p>
                    </div>
                  </div>

                  {/* Exact Boolean Expression */}
                  <div className="border border-[#E4E6E9] bg-[#F6F7F8] px-3.5 py-2.5 font-mono text-xs text-[#27272A] tabular-nums">
                    {activeResult.decision.ruleExpression}
                  </div>

                  {/* Human-readable explanation */}
                  <p className="text-xs leading-relaxed text-[#3F3F46]">
                    {activeResult.decision.explanation}
                  </p>

                  {/* Actual -> Final compact diff line */}
                  <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 border-t border-[#F0F1F3] pt-3 text-xs text-[#71717A]">
                    <span>
                      Biological:{' '}
                      <strong className="font-medium text-[#18181B]">
                        {activeResult.actualGender}
                      </strong>
                    </span>
                    <span aria-hidden="true">→</span>
                    <span>
                      Final:{' '}
                      <strong className="font-medium text-[#18181B]">
                        {activeResult.decision.finalGender}
                      </strong>
                    </span>
                    <span aria-hidden="true">·</span>
                    <span>
                      {activeResult.decision.facialHairConfirmed
                        ? 'Facial hair blocked long-hair override'
                        : activeResult.decision.genderFlipped
                          ? 'Flipped by hair length'
                          : 'Unchanged'}
                    </span>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* Session Evaluation Log Table */}
      <section className="border border-[#E4E6E9] bg-white">
        <div className="flex items-center justify-between gap-4 border-b border-[#E4E6E9] px-5 py-3.5">
          <div className="flex items-baseline gap-2.5">
            <h2 className="text-sm font-semibold text-[#18181B]">Evaluation History</h2>
            <span className="font-mono text-xs text-[#71717A] tabular-nums">
              {history.length} {history.length === 1 ? 'run' : 'runs'}
            </span>
          </div>
          {history.length > 0 && (
            <button
              type="button"
              onClick={onClearHistory}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-[#71717A] hover:text-[#18181B] whitespace-nowrap shrink-0"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear log
            </button>
          )}
        </div>

        {history.length === 0 ? (
          <div className="px-5 py-8 text-center text-xs text-[#71717A]">
            Completed portrait evaluations appear here so you can compare intermediate head outputs
            across sample and uploaded images.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[720px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[#E4E6E9] bg-[#F6F7F8] text-[11px] font-semibold text-[#52525B]">
                  <th className="px-5 py-2.5">Portrait</th>
                  <th className="px-3 py-2.5">Source</th>
                  <th className="px-3 py-2.5 text-right">Age</th>
                  <th className="px-3 py-2.5">Hair Length</th>
                  <th className="px-3 py-2.5">Facial Hair</th>
                  <th className="px-3 py-2.5">Actual</th>
                  <th className="px-3 py-2.5">Rule Triggered</th>
                  <th className="px-3 py-2.5">Final Output</th>
                  <th className="px-5 py-2.5 text-right">Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F0F1F3]">
                {history.map((item) => (
                  <tr
                    key={item.id}
                    onClick={() => onRestoreHistory(item)}
                    className="cursor-pointer transition-colors hover:bg-[#F6F7F8]"
                  >
                    <td className="px-5 py-2.5">
                      <div className="flex items-center gap-2.5">
                        <img
                          src={item.thumbnailUrl}
                          alt={item.label}
                          referrerPolicy="no-referrer"
                          className="h-8 w-8 shrink-0 border border-[#E4E6E9] object-cover object-top"
                        />
                        <span className="max-w-[180px] truncate font-medium text-[#18181B]">
                          {item.label}
                        </span>
                      </div>
                    </td>
                    <td className="px-3 py-2.5 text-[#71717A]">{item.source}</td>
                    <td className="px-3 py-2.5 text-right font-mono font-medium text-[#18181B] tabular-nums">
                      {item.result.predictedAge}
                    </td>
                    <td className="px-3 py-2.5 text-[#3F3F46]">{item.result.hairLength}</td>
                    <td
                      className={`px-3 py-2.5 font-medium ${
                        item.result.hasFacialHair ? 'text-[#2F6652]' : 'text-[#71717A]'
                      }`}
                    >
                      {item.result.hasFacialHair ? 'Detected' : 'None'}
                    </td>
                    <td className="px-3 py-2.5 text-[#3F3F46]">{item.result.actualGender}</td>
                    <td className="px-3 py-2.5">
                      <span
                        className={
                          item.result.decision.facialHairConfirmed
                            ? 'font-medium text-[#2F6652]'
                            : item.result.decision.overrideApplied
                              ? 'font-medium text-[#855A1F]'
                              : 'font-medium text-[#2F6652]'
                        }
                      >
                        {item.result.decision.facialHairConfirmed
                          ? 'Facial hair → Male'
                          : item.result.decision.overrideApplied
                            ? item.result.decision.genderFlipped
                              ? 'Override (Flipped)'
                              : 'Override (Matched)'
                            : 'Passthrough'}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 font-semibold text-[#18181B]">
                      {item.result.decision.finalGender}
                    </td>
                    <td className="px-5 py-2.5 text-right font-mono text-[11px] text-[#71717A] tabular-nums">
                      {item.timestamp}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
