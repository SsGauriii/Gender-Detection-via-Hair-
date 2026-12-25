import { useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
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
  onOpenRuleSimulator: () => void;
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
      <div className="relative h-6 w-full bg-[#F1F5F9]">
        {/* Shaded [20, 30] inclusive override zone */}
        <div
          className="absolute inset-y-0 border-x border-[#1D4ED8]/60 bg-[#1D4ED8]/12"
          style={{ left: `${minPct}%`, width: `${maxPct - minPct}%` }}
        />
        {/* Active Age Marker */}
        <div
          className={`absolute top-0 bottom-0 w-0.5 transition-all duration-200 ${
            inside ? 'bg-[#B45309]' : 'bg-[#047857]'
          }`}
          style={{ left: `${markerPct}%` }}
        />
        <div
          className={`absolute -top-1 h-2 w-2 -translate-x-1/2 rotate-45 ${
            inside ? 'bg-[#B45309]' : 'bg-[#047857]'
          }`}
          style={{ left: `${markerPct}%` }}
        />
      </div>
      <div className="flex items-center justify-between font-mono text-[11px] text-[#64748B] tabular-nums">
        <span>0</span>
        <span className="font-medium text-[#1D4ED8]">Override window: 20 – 30 yrs</span>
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
  onOpenRuleSimulator,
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
          <div className="border border-[#E2E8F0] bg-white p-5">
            <div className="mb-3 flex items-baseline justify-between gap-2">
              <h2 className="text-sm font-semibold text-[#0F172A]">Portrait Input</h2>
              <span className="font-mono text-[11px] text-[#64748B]">JPG / PNG / WebP</span>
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
                  ? 'border-[#1D4ED8] bg-[#1D4ED8]/5'
                  : 'border-[#CBD5E1] bg-[#F8FAFC] hover:border-[#64748B]'
              }`}
            >
              <Upload className="mb-2 h-5 w-5 text-[#475569]" strokeWidth={1.75} />
              <p className="text-xs font-medium text-[#0F172A]">
                Drop a portrait here, or click to browse
              </p>
              <p className="mt-1 text-[11px] text-[#64748B]">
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
            <div className="mt-4 flex items-center justify-between gap-4 border-t border-[#F1F5F9] pt-3.5 text-xs text-[#334155]">
              <label className="flex cursor-pointer items-center gap-2 select-none">
                <input
                  type="checkbox"
                  checked={showFaceBox}
                  onChange={(e) => setShowFaceBox(e.target.checked)}
                  className="h-3.5 w-3.5 accent-[#1D4ED8]"
                />
                <span>Face box</span>
              </label>
              <label className="flex cursor-pointer items-center gap-2 select-none">
                <input
                  type="checkbox"
                  checked={showHairBox}
                  onChange={(e) => setShowHairBox(e.target.checked)}
                  className="h-3.5 w-3.5 accent-[#0E7490]"
                />
                <span>Hair ROI box</span>
              </label>
            </div>
          </div>

          {/* One-Click Sample Portraits */}
          <div className="border border-[#E2E8F0] bg-white p-5">
            <div className="mb-3 flex items-baseline justify-between gap-2">
              <h2 className="text-sm font-semibold text-[#0F172A]">Sample Test Cases</h2>
              <span className="text-[11px] text-[#64748B]">One-click evaluation</span>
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
                    className={`group flex flex-col overflow-hidden border text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] disabled:opacity-60 ${
                      isSelected
                        ? 'border-[#1D4ED8] bg-[#EFF6FF]/40'
                        : 'border-[#E2E8F0] bg-white hover:border-[#94A3B8]'
                    }`}
                  >
                    <div className="aspect-[3/4] w-full overflow-hidden bg-[#E2E8F0]">
                      <img
                        src={sample.imageUrl}
                        alt={sample.label}
                        referrerPolicy="no-referrer"
                        className="h-full w-full object-cover object-top transition-transform duration-200 group-hover:scale-[1.03]"
                      />
                    </div>
                    <div className="p-2.5">
                      <p className="truncate text-xs font-semibold text-[#0F172A]">
                        {sample.shortLabel}
                      </p>
                      <p className="mt-0.5 truncate text-[11px] text-[#64748B]">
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
                className="flex flex-col gap-3 border border-[#FCA5A5] bg-[#FEF2F2] p-4 text-xs text-[#991B1B]"
              >
                <div className="flex items-start gap-2">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <div className="space-y-1">
                    <p className="font-semibold">Inference request failed</p>
                    <p className="leading-relaxed text-[#B91C1C]">{errorMessage}</p>
                  </div>
                </div>
                <div>
                  <button
                    type="button"
                    onClick={onRetryActive}
                    className="inline-flex items-center gap-1.5 border border-[#FCA5A5] bg-white px-3 py-1.5 font-medium text-[#991B1B] hover:bg-[#FEE2E2]"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    Retry evaluation
                  </button>
                </div>
              </div>
            )}

            {/* Intermediate Model Heads */}
            <div className="border border-[#E2E8F0] bg-white p-5">
              <div className="mb-4 flex items-baseline justify-between gap-2 border-b border-[#F1F5F9] pb-3">
                <h2 className="text-sm font-semibold text-[#0F172A]">Intermediate Predictions</h2>
                <span className="text-[11px] text-[#64748B]">Raw model heads</span>
              </div>

              {!activeResult ? (
                <div className="grid grid-cols-3 divide-x divide-[#F1F5F9] py-4">
                  <div className="pr-3">
                    <p className="text-[11px] text-[#64748B]">Detected Age</p>
                    <p className="mt-1 font-mono text-2xl font-semibold text-[#CBD5E1] tabular-nums">
                      —
                    </p>
                  </div>
                  <div className="px-3">
                    <p className="text-[11px] text-[#64748B]">Hair Length</p>
                    <p className="mt-1 font-mono text-2xl font-semibold text-[#CBD5E1]">—</p>
                  </div>
                  <div className="pl-3">
                    <p className="text-[11px] text-[#64748B]">Actual Gender</p>
                    <p className="mt-1 font-mono text-2xl font-semibold text-[#CBD5E1]">—</p>
                  </div>
                </div>
              ) : (
                <div className="space-y-5">
                  <div className="grid grid-cols-3 divide-x divide-[#E2E8F0]">
                    <div className="pr-3">
                      <p className="text-[11px] text-[#64748B]">Detected Age</p>
                      <p className="mt-1 font-mono text-3xl font-semibold tracking-tight text-[#0F172A] tabular-nums">
                        {activeResult.predictedAge}
                        <span className="ml-1 text-xs font-normal text-[#64748B]">yrs</span>
                      </p>
                      <p className="mt-1 font-mono text-[11px] text-[#64748B] tabular-nums">
                        {(activeResult.ageConfidence * 100).toFixed(0)}% conf
                      </p>
                    </div>
                    <div className="px-3">
                      <p className="text-[11px] text-[#64748B]">Hair Length</p>
                      <p className="mt-1 text-2xl font-semibold tracking-tight text-[#0F172A]">
                        {activeResult.hairLength}
                      </p>
                      <p className="mt-1 font-mono text-[11px] text-[#64748B] tabular-nums">
                        {(activeResult.hairConfidence * 100).toFixed(0)}% conf
                      </p>
                    </div>
                    <div className="pl-3">
                      <p className="text-[11px] text-[#64748B]">Actual Gender</p>
                      <p className="mt-1 text-2xl font-semibold tracking-tight text-[#0F172A]">
                        {activeResult.actualGender}
                      </p>
                      <p className="mt-1 font-mono text-[11px] text-[#64748B] tabular-nums">
                        {(activeResult.genderConfidence * 100).toFixed(0)}% conf
                      </p>
                    </div>
                  </div>

                  {/* Inclusive 20-30 Age Range Scale */}
                  <div className="border-t border-[#F1F5F9] pt-4">
                    <div className="mb-2 flex items-center justify-between text-xs">
                      <span className="font-medium text-[#334155]">Age Gate Evaluation</span>
                      <span className="font-mono text-[11px] text-[#64748B] tabular-nums">
                        {activeResult.decision.ageBoundaryNote}
                      </span>
                    </div>
                    <AgeWindowBar age={activeResult.predictedAge} />
                  </div>
                </div>
              )}
            </div>

            {/* Final Logic-Adjusted Output */}
            <div className="flex-1 border border-[#E2E8F0] bg-white p-5">
              <div className="mb-4 flex items-baseline justify-between gap-2 border-b border-[#F1F5F9] pb-3">
                <h2 className="text-sm font-semibold text-[#0F172A]">Final Logic-Adjusted Output</h2>
                <button
                  type="button"
                  onClick={onOpenRuleSimulator}
                  className="inline-flex items-center gap-1 text-xs font-medium text-[#1D4ED8] hover:underline whitespace-nowrap shrink-0"
                >
                  Open simulator
                  <ArrowRight className="h-3 w-3" />
                </button>
              </div>

              {!activeResult ? (
                <div className="space-y-2 py-4 text-xs text-[#64748B]">
                  <p className="font-medium text-[#334155]">Decision rule summary</p>
                  <p className="leading-relaxed">
                    When predicted age is between <span className="font-mono tabular-nums">20</span>{' '}
                    and <span className="font-mono tabular-nums">30</span> inclusive, biological
                    gender is overridden strictly by hair length (Long → Female, Short → Male).
                    Outside this window, hair length is ignored completely.
                  </p>
                </div>
              ) : (
                <div className="space-y-4">
                  <div className="flex items-end justify-between gap-4">
                    <div>
                      <p className="text-xs text-[#64748B]">Final Prediction</p>
                      <p className="mt-0.5 text-4xl font-bold tracking-tight text-[#0F172A]">
                        {activeResult.decision.finalGender}
                      </p>
                    </div>
                    <div className="text-right">
                      {activeResult.decision.overrideApplied ? (
                        <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#B45309]">
                          <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                          <span>
                            {activeResult.decision.genderFlipped
                              ? 'Gender overridden'
                              : 'Hair rule applied'}
                          </span>
                        </div>
                      ) : (
                        <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#047857]">
                          <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                          <span>Actual gender passthrough</span>
                        </div>
                      )}
                      <p className="mt-0.5 font-mono text-[11px] text-[#64748B]">
                        {activeResult.decision.ruleId}
                      </p>
                    </div>
                  </div>

                  {/* Exact Boolean Expression */}
                  <div className="border border-[#E2E8F0] bg-[#F8FAFC] px-3.5 py-2.5 font-mono text-xs text-[#1E293B] tabular-nums">
                    {activeResult.decision.ruleExpression}
                  </div>

                  {/* Human-readable explanation */}
                  <p className="text-xs leading-relaxed text-[#334155]">
                    {activeResult.decision.explanation}
                  </p>

                  {/* Actual -> Final compact diff line */}
                  <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 border-t border-[#F1F5F9] pt-3 text-xs text-[#64748B]">
                    <span>
                      Biological:{' '}
                      <strong className="font-medium text-[#0F172A]">
                        {activeResult.actualGender}
                      </strong>
                    </span>
                    <span aria-hidden="true">→</span>
                    <span>
                      Final:{' '}
                      <strong className="font-medium text-[#0F172A]">
                        {activeResult.decision.finalGender}
                      </strong>
                    </span>
                    <span aria-hidden="true">·</span>
                    <span>
                      {activeResult.decision.genderFlipped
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
      <section className="border border-[#E2E8F0] bg-white">
        <div className="flex items-center justify-between gap-4 border-b border-[#E2E8F0] px-5 py-3.5">
          <div className="flex items-baseline gap-2.5">
            <h2 className="text-sm font-semibold text-[#0F172A]">Evaluation History</h2>
            <span className="font-mono text-xs text-[#64748B] tabular-nums">
              {history.length} {history.length === 1 ? 'run' : 'runs'}
            </span>
          </div>
          {history.length > 0 && (
            <button
              type="button"
              onClick={onClearHistory}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-[#64748B] hover:text-[#0F172A] whitespace-nowrap shrink-0"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear log
            </button>
          )}
        </div>

        {history.length === 0 ? (
          <div className="px-5 py-8 text-center text-xs text-[#64748B]">
            Completed portrait evaluations appear here so you can compare intermediate head outputs
            across sample and uploaded images.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[720px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[#E2E8F0] bg-[#F8FAFC] text-[11px] font-semibold text-[#475569]">
                  <th className="px-5 py-2.5">Portrait</th>
                  <th className="px-3 py-2.5">Source</th>
                  <th className="px-3 py-2.5 text-right">Age</th>
                  <th className="px-3 py-2.5">Hair Length</th>
                  <th className="px-3 py-2.5">Actual</th>
                  <th className="px-3 py-2.5">Rule Triggered</th>
                  <th className="px-3 py-2.5">Final Output</th>
                  <th className="px-5 py-2.5 text-right">Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F1F5F9]">
                {history.map((item) => (
                  <tr
                    key={item.id}
                    onClick={() => onRestoreHistory(item)}
                    className="cursor-pointer transition-colors hover:bg-[#F8FAFC]"
                  >
                    <td className="px-5 py-2.5">
                      <div className="flex items-center gap-2.5">
                        <img
                          src={item.thumbnailUrl}
                          alt={item.label}
                          referrerPolicy="no-referrer"
                          className="h-8 w-8 shrink-0 border border-[#E2E8F0] object-cover object-top"
                        />
                        <span className="max-w-[180px] truncate font-medium text-[#0F172A]">
                          {item.label}
                        </span>
                      </div>
                    </td>
                    <td className="px-3 py-2.5 text-[#64748B]">{item.source}</td>
                    <td className="px-3 py-2.5 text-right font-mono font-medium text-[#0F172A] tabular-nums">
                      {item.result.predictedAge}
                    </td>
                    <td className="px-3 py-2.5 text-[#334155]">{item.result.hairLength}</td>
                    <td className="px-3 py-2.5 text-[#334155]">{item.result.actualGender}</td>
                    <td className="px-3 py-2.5">
                      <span
                        className={
                          item.result.decision.overrideApplied
                            ? 'font-medium text-[#B45309]'
                            : 'font-medium text-[#047857]'
                        }
                      >
                        {item.result.decision.overrideApplied
                          ? item.result.decision.genderFlipped
                            ? 'Override (Flipped)'
                            : 'Override (Matched)'
                          : 'Passthrough'}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 font-semibold text-[#0F172A]">
                      {item.result.decision.finalGender}
                    </td>
                    <td className="px-5 py-2.5 text-right font-mono text-[11px] text-[#64748B] tabular-nums">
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
