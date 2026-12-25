import { useCallback, useEffect, useRef, useState } from 'react';
import { Download } from 'lucide-react';
import { EvaluatorView } from './components/EvaluatorView.tsx';
import { RuleEngineView } from './components/RuleEngineView.tsx';
import { RepoView } from './components/RepoView.tsx';
import { DeployGuideView } from './components/DeployGuideView.tsx';
import { SAMPLE_PORTRAITS } from './data/samples.ts';
import { downloadRepoAsZip } from './lib/exportBundle.ts';
import { applyConditionalLogic } from './lib/logicEngine.ts';
import type {
  AnalysisResult,
  EvaluationHistoryItem,
  SamplePortrait,
} from './types.ts';

type TabId = 'evaluator' | 'rules' | 'repo' | 'deploy';

const IS_STATIC_PAGES = import.meta.env.VITE_STATIC_DEMO === 'true';

const NAV_ITEMS: { id: TabId; label: string }[] = [
  { id: 'evaluator', label: 'Evaluator' },
  { id: 'rules', label: 'Rule Engine' },
  { id: 'repo', label: 'Python Repo' },
  { id: 'deploy', label: 'Deploy Guide' },
];

async function blobToBase64(blob: Blob): Promise<{ base64: string; mimeType: string }> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      const result = typeof reader.result === 'string' ? reader.result : '';
      const commaIdx = result.indexOf(',');
      const base64 = commaIdx >= 0 ? result.slice(commaIdx + 1) : result;
      resolve({
        base64,
        mimeType: blob.type || 'image/jpeg',
      });
    };
    reader.onerror = () => reject(new Error('Failed to read image data.'));
    reader.readAsDataURL(blob);
  });
}

function formatTime(): string {
  return new Date().toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('evaluator');
  const [activeImageUrl, setActiveImageUrl] = useState<string | null>(null);
  const [activeLabel, setActiveLabel] = useState<string>('');
  const [activeSource, setActiveSource] = useState<'Sample' | 'Upload'>('Sample');
  const [activeResult, setActiveResult] = useState<AnalysisResult | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [history, setHistory] = useState<EvaluationHistoryItem[]>([]);
  const [zipBusy, setZipBusy] = useState(false);

  const lastPayloadRef = useRef<{
    base64: string;
    mimeType: string;
    imageUrl: string;
    label: string;
    source: 'Sample' | 'Upload';
  } | null>(null);
  const initializedRef = useRef(false);

  const recordResult = useCallback(
    (imageUrl: string, label: string, source: 'Sample' | 'Upload', data: AnalysisResult) => {
      setActiveResult(data);
      setHistory((prev) => [
        {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          label,
          thumbnailUrl: imageUrl,
          timestamp: formatTime(),
          source,
          result: data,
        },
        ...prev.slice(0, 19),
      ]);
    },
    []
  );

  const runInference = useCallback(
    async (
      base64: string,
      mimeType: string,
      imageUrl: string,
      label: string,
      source: 'Sample' | 'Upload'
    ) => {
      lastPayloadRef.current = { base64, mimeType, imageUrl, label, source };
      setActiveImageUrl(imageUrl);
      setActiveLabel(label);
      setActiveSource(source);
      setErrorMessage(null);
      setIsAnalyzing(true);

      try {
        const res = await fetch('/api/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ imageBase64: base64, mimeType }),
        });
        const data = (await res.json()) as AnalysisResult & { error?: string };
        if (!res.ok) {
          throw new Error(data.error || `Server responded with status ${res.status}.`);
        }

        recordResult(imageUrl, label, source, data);
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : 'Unable to analyze portrait image.';
        setErrorMessage(msg);
      } finally {
        setIsAnalyzing(false);
      }
    },
    [recordResult]
  );

  const handleSelectSample = useCallback(
    async (sample: SamplePortrait) => {
      setActiveTab('evaluator');
      setErrorMessage(null);
      setActiveImageUrl(sample.imageUrl);
      setActiveLabel(sample.label);
      setActiveSource('Sample');

      // On static GitHub Pages builds, evaluate bundled samples deterministically client-side
      if (IS_STATIC_PAGES) {
        const sp = sample.staticPreview;
        const decision = applyConditionalLogic(
          sp.predictedAge,
          sp.hairLength,
          sp.actualGender
        );
        const result: AnalysisResult = {
          faceDetected: true,
          faceBox: sp.faceBox,
          hairBox: sp.hairBox,
          predictedAge: sp.predictedAge,
          ageConfidence: 0.94,
          hairLength: sp.hairLength,
          hairConfidence: 0.96,
          hairDescription: sp.hairDescription,
          actualGender: sp.actualGender,
          genderConfidence: 0.95,
          decision,
          latencyMs: 18,
        };
        recordResult(sample.imageUrl, sample.label, 'Sample', result);
        return;
      }

      setIsAnalyzing(true);
      try {
        const resp = await fetch(sample.imageUrl);
        if (!resp.ok) {
          throw new Error(`Could not load sample image (${resp.status}).`);
        }
        const blob = await resp.blob();
        const { base64, mimeType } = await blobToBase64(blob);
        await runInference(base64, mimeType, sample.imageUrl, sample.label, 'Sample');
      } catch (err: unknown) {
        setIsAnalyzing(false);
        setErrorMessage(err instanceof Error ? err.message : 'Failed to load sample portrait.');
      }
    },
    [recordResult, runInference]
  );

  const handleUploadFile = useCallback(
    async (file: File) => {
      setActiveTab('evaluator');
      const dataUrl = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(typeof reader.result === 'string' ? reader.result : '');
        reader.onerror = () => reject(new Error('Failed to read uploaded file.'));
        reader.readAsDataURL(file);
      });

      if (IS_STATIC_PAGES) {
        setActiveImageUrl(dataUrl);
        setActiveLabel(file.name);
        setActiveSource('Upload');
        setActiveResult(null);
        setErrorMessage(
          'Live vision inference requires a backend server. On static GitHub Pages, test the four built-in sample portraits, use the Rule Engine simulator, or click Download ZIP to run the full PyTorch + Streamlit app on Streamlit Community Cloud.'
        );
        return;
      }

      const commaIdx = dataUrl.indexOf(',');
      const base64 = commaIdx >= 0 ? dataUrl.slice(commaIdx + 1) : dataUrl;
      await runInference(base64, file.type || 'image/jpeg', dataUrl, file.name, 'Upload');
    },
    [runInference]
  );

  const handleRetryActive = useCallback(() => {
    const payload = lastPayloadRef.current;
    if (!payload) return;
    void runInference(
      payload.base64,
      payload.mimeType,
      payload.imageUrl,
      payload.label,
      payload.source
    );
  }, [runInference]);

  const handleRestoreHistory = useCallback((item: EvaluationHistoryItem) => {
    setActiveImageUrl(item.thumbnailUrl);
    setActiveLabel(item.label);
    setActiveSource(item.source);
    setActiveResult(item.result);
    setErrorMessage(null);
  }, []);

  const handleDownloadZip = useCallback(async () => {
    setZipBusy(true);
    try {
      await downloadRepoAsZip();
    } finally {
      setZipBusy(false);
    }
  }, []);

  // Automatically evaluate the first canonical override case on mount
  useEffect(() => {
    if (initializedRef.current) return;
    initializedRef.current = true;
    void handleSelectSample(SAMPLE_PORTRAITS[0]);
  }, [handleSelectSample]);

  return (
    <div className="min-h-screen bg-[#F6F7F8] text-[#18181B]">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-30 border-b border-[#E4E6E9] bg-white/95 backdrop-blur-sm">
        <div className="mx-auto flex h-14 max-w-[1360px] items-center justify-between gap-8 px-4 sm:px-6 lg:px-8">
          {/* Zone 1: Single-line brand wordmark */}
          <button
            type="button"
            onClick={() => setActiveTab('evaluator')}
            className="text-base font-bold tracking-tight text-[#18181B] whitespace-nowrap shrink-0"
          >
            HairLogic Lab
          </button>

          {/* Zone 2: 4 concise single-line nav links */}
          <nav className="hidden items-center gap-6 md:flex" aria-label="Primary navigation">
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`border-b-2 py-4 text-sm font-medium transition-colors whitespace-nowrap shrink-0 ${
                    active
                      ? 'border-[#27272A] text-[#18181B]'
                      : 'border-transparent text-[#71717A] hover:text-[#18181B]'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: 1 primary action */}
          <button
            type="button"
            onClick={handleDownloadZip}
            disabled={zipBusy}
            className="inline-flex items-center gap-2 bg-[#27272A] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-[#3F3F46] disabled:opacity-60 whitespace-nowrap shrink-0"
          >
            <Download className="h-3.5 w-3.5" />
            {zipBusy ? 'Exporting...' : 'Download ZIP'}
          </button>
        </div>

        {/* Mobile Secondary Nav Row */}
        <nav
          className="flex items-center gap-1 overflow-x-auto border-t border-[#F0F1F3] px-4 md:hidden"
          aria-label="Mobile navigation"
        >
          {NAV_ITEMS.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`border-b-2 px-3 py-2.5 text-xs font-medium whitespace-nowrap shrink-0 ${
                  active
                    ? 'border-[#27272A] text-[#18181B]'
                    : 'border-transparent text-[#71717A]'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>
      </header>

      {/* Main Content Container */}
      <main className="mx-auto max-w-[1360px] px-4 py-7 sm:px-6 lg:px-8">
        {/* Compact View Lead-in on Evaluator */}
        {activeTab === 'evaluator' && (
          <div className="mb-6 flex flex-wrap items-end justify-between gap-4 border-b border-[#E4E6E9] pb-4">
            <div className="space-y-1">
              <h1 className="text-2xl font-bold tracking-tight text-[#18181B] text-balance">
                Long Hair Identification Workbench
              </h1>
              <p className="max-w-2xl text-xs leading-relaxed text-[#71717A]">
                Detects faces, estimates age, hair length, and biological gender, then overrides
                gender strictly by hair length only for ages{' '}
                <span className="font-mono text-[#18181B] tabular-nums">20–30</span> inclusive.
                {IS_STATIC_PAGES &&
                  ' Static GitHub Pages mode evaluates built-in sample portraits directly in your browser.'}
              </p>
            </div>
            <div className="flex items-center gap-2 text-xs text-[#71717A]">
              <span>Active source:</span>
              <span className="font-medium text-[#18181B]">{activeSource}</span>
              <span aria-hidden="true">·</span>
              <button
                type="button"
                onClick={() => setActiveTab('repo')}
                className="font-medium text-[#27272A] hover:underline whitespace-nowrap shrink-0"
              >
                Inspect Python code
              </button>
            </div>
          </div>
        )}

        {activeTab === 'evaluator' && (
          <EvaluatorView
            activeImageUrl={activeImageUrl}
            activeLabel={activeLabel}
            activeResult={activeResult}
            isAnalyzing={isAnalyzing}
            errorMessage={errorMessage}
            history={history}
            onSelectSample={handleSelectSample}
            onUploadFile={handleUploadFile}
            onRestoreHistory={handleRestoreHistory}
            onClearHistory={() => setHistory([])}
            onRetryActive={handleRetryActive}
            onOpenRuleSimulator={() => setActiveTab('rules')}
          />
        )}

        {activeTab === 'rules' && <RuleEngineView />}
        {activeTab === 'repo' && <RepoView />}
        {activeTab === 'deploy' && <DeployGuideView />}
      </main>

      {/* Quiet Footer */}
      <footer className="mt-10 border-t border-[#E4E6E9] bg-white">
        <div className="mx-auto flex max-w-[1360px] flex-wrap items-center justify-between gap-4 px-4 py-4 text-xs text-[#71717A] sm:px-6 lg:px-8">
          <span>HairLogic Lab · Conditional age-gated hair length classification</span>
          <div className="flex items-center gap-3">
            <span>PyTorch</span>
            <span aria-hidden="true">·</span>
            <span>OpenCV</span>
            <span aria-hidden="true">·</span>
            <span>Streamlit Ready</span>
          </div>
        </div>
      </footer>
    </div>
  );
}
