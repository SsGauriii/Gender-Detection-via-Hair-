import { useCallback, useEffect, useRef, useState } from 'react';
import { EvaluatorView } from './components/EvaluatorView.tsx';
import { SAMPLE_PORTRAITS } from './data/samples.ts';
import { analyzePortraitInBrowser } from './lib/browserVision.ts';
import { applyConditionalLogic } from './lib/logicEngine.ts';
import type {
  AnalysisResult,
  EvaluationHistoryItem,
  SamplePortrait,
} from './types.ts';

const IS_STATIC_PAGES = import.meta.env.VITE_STATIC_DEMO === 'true';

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
  const [activeImageUrl, setActiveImageUrl] = useState<string | null>(null);
  const [activeLabel, setActiveLabel] = useState<string>('');
  const [activeSource, setActiveSource] = useState<'Sample' | 'Upload'>('Sample');
  const [activeResult, setActiveResult] = useState<AnalysisResult | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [history, setHistory] = useState<EvaluationHistoryItem[]>([]);

  const lastPayloadRef = useRef<{
    base64?: string;
    mimeType?: string;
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

  const runBrowserInference = useCallback(
    async (imageUrl: string, label: string, source: 'Sample' | 'Upload') => {
      lastPayloadRef.current = { imageUrl, label, source };
      setActiveImageUrl(imageUrl);
      setActiveLabel(label);
      setActiveSource(source);
      setErrorMessage(null);
      setIsAnalyzing(true);
      try {
        const result = await analyzePortraitInBrowser(imageUrl);
        recordResult(imageUrl, label, source, result);
      } catch (err: unknown) {
        setActiveResult(null);
        setErrorMessage(
          err instanceof Error ? err.message : 'Unable to analyze portrait in browser.'
        );
      } finally {
        setIsAnalyzing(false);
      }
    },
    [recordResult]
  );

  const runServerInference = useCallback(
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
      setErrorMessage(null);
      setActiveImageUrl(sample.imageUrl);
      setActiveLabel(sample.label);
      setActiveSource('Sample');

      if (IS_STATIC_PAGES) {
        const sp = sample.staticPreview;
        const genderConfidence = 0.95;
        const decision = applyConditionalLogic(
          sp.predictedAge,
          sp.hairLength,
          sp.actualGender,
          sp.hasFacialHair,
          genderConfidence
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
          hasFacialHair: sp.hasFacialHair,
          facialHairConfidence: sp.facialHairConfidence,
          facialHairDescription: sp.facialHairDescription,
          actualGender: sp.actualGender,
          genderConfidence,
          modelName: 'Static sample reference',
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
        await runServerInference(base64, mimeType, sample.imageUrl, sample.label, 'Sample');
      } catch (err: unknown) {
        setIsAnalyzing(false);
        setErrorMessage(err instanceof Error ? err.message : 'Failed to load sample portrait.');
      }
    },
    [recordResult, runServerInference]
  );

  const handleUploadFile = useCallback(
    async (file: File) => {
      const dataUrl = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(typeof reader.result === 'string' ? reader.result : '');
        reader.onerror = () => reject(new Error('Failed to read uploaded file.'));
        reader.readAsDataURL(file);
      });

      if (IS_STATIC_PAGES) {
        await runBrowserInference(dataUrl, file.name, 'Upload');
        return;
      }

      const commaIdx = dataUrl.indexOf(',');
      const base64 = commaIdx >= 0 ? dataUrl.slice(commaIdx + 1) : dataUrl;
      await runServerInference(base64, file.type || 'image/jpeg', dataUrl, file.name, 'Upload');
    },
    [runBrowserInference, runServerInference]
  );

  const handleRetryActive = useCallback(() => {
    const payload = lastPayloadRef.current;
    if (!payload) return;
    if (IS_STATIC_PAGES || !payload.base64) {
      void runBrowserInference(payload.imageUrl, payload.label, payload.source);
      return;
    }
    void runServerInference(
      payload.base64,
      payload.mimeType || 'image/jpeg',
      payload.imageUrl,
      payload.label,
      payload.source
    );
  }, [runBrowserInference, runServerInference]);

  const handleRestoreHistory = useCallback((item: EvaluationHistoryItem) => {
    setActiveImageUrl(item.thumbnailUrl);
    setActiveLabel(item.label);
    setActiveSource(item.source);
    setActiveResult(item.result);
    setErrorMessage(null);
  }, []);

  useEffect(() => {
    if (initializedRef.current) return;
    initializedRef.current = true;
    void handleSelectSample(SAMPLE_PORTRAITS[0]);
  }, [handleSelectSample]);

  return (
    <div className="min-h-screen bg-[#F6F7F8] text-[#18181B]">
      {/* Minimal Focused Top Bar */}
      <header className="sticky top-0 z-30 border-b border-[#E4E6E9] bg-white/95 backdrop-blur-sm">
        <div className="mx-auto flex h-14 max-w-[1360px] items-center justify-between gap-6 px-4 sm:px-6 lg:px-8">
          <span className="text-base font-bold tracking-tight text-[#18181B] whitespace-nowrap shrink-0">
            HairLogic Lab
          </span>
          <span className="text-xs text-[#71717A] whitespace-nowrap shrink-0">
            Facial-feature gender & hair classifier
          </span>
        </div>
      </header>

      {/* Main Evaluator Workspace */}
      <main className="mx-auto max-w-[1360px] px-4 py-7 sm:px-6 lg:px-8">
        <div className="mb-6 flex flex-wrap items-end justify-between gap-4 border-b border-[#E4E6E9] pb-4">
          <div className="space-y-1">
            <h1 className="text-2xl font-bold tracking-tight text-[#18181B] text-balance">
              Long Hair Identification
            </h1>
            <p className="max-w-2xl text-xs leading-relaxed text-[#71717A]">
              Uses a tight <span className="font-medium text-[#18181B]">face crop</span> for
              predicted gender and age range, and a separate wide{' '}
              <span className="font-medium text-[#18181B]">hair ROI</span> for hair length.
              Facial hair confirms <span className="font-medium text-[#18181B]">Male</span>;
              predictions below <span className="font-mono text-[#18181B]">80%</span> return{' '}
              <span className="font-medium text-[#855A1F]">Uncertain</span>.
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs text-[#71717A]">
            <span>Active source:</span>
            <span className="font-medium text-[#18181B]">{activeSource}</span>
          </div>
        </div>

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
        />
      </main>

      <footer className="mt-10 border-t border-[#E4E6E9] bg-white">
        <div className="mx-auto flex max-w-[1360px] flex-wrap items-center justify-between gap-4 px-4 py-4 text-xs text-[#71717A] sm:px-6 lg:px-8">
          <span>HairLogic Lab · Facial-feature gender, age, hair length & facial hair detection</span>
          <span className="font-mono text-[11px]">Mode: Facial Features + Facial Hair</span>
        </div>
      </footer>
    </div>
  );
}
