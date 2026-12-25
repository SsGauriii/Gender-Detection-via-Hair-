import { useState } from 'react';
import { Check, Copy, Download, FileCode2, FileText } from 'lucide-react';
import { PYTHON_REPO_FILES } from '../data/pythonRepo.ts';
import { downloadRepoAsZip, downloadSingleFile } from '../lib/exportBundle.ts';

export function RepoView() {
  const [selectedPath, setSelectedPath] = useState<string>(PYTHON_REPO_FILES[0].path);
  const [copiedPath, setCopiedPath] = useState<string | null>(null);
  const [downloadingZip, setDownloadingZip] = useState(false);

  const activeFile =
    PYTHON_REPO_FILES.find((f) => f.path === selectedPath) ?? PYTHON_REPO_FILES[0];

  const lineCount = activeFile.content.split('\n').length;
  const lines = activeFile.content.split('\n');

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopiedPath(activeFile.path);
      setTimeout(() => setCopiedPath(null), 1800);
    } catch {
      // Clipboard API unavailable in restricted iframe contexts
    }
  };

  const handleZip = async () => {
    setDownloadingZip(true);
    try {
      await downloadRepoAsZip();
    } finally {
      setDownloadingZip(false);
    }
  };

  const categories = ['Application', 'Model & Training', 'Configuration'] as const;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#E2E8F0] pb-4">
        <div>
          <h2 className="text-lg font-semibold text-[#0F172A]">
            PyTorch &amp; Streamlit Source Repository
          </h2>
          <p className="mt-1 max-w-2xl text-xs leading-relaxed text-[#64748B]">
            Complete, deployment-ready Python codebase with a custom multi-task MobileNetV2 /
            ResNet50 architecture, masked UTKFace + CelebA training loop, OpenCV hair-inclusive
            cropping, and pinned <span className="font-mono">opencv-python-headless</span> cloud
            requirements.
          </p>
        </div>
        <button
          type="button"
          onClick={handleZip}
          disabled={downloadingZip}
          className="inline-flex items-center gap-2 bg-[#1D4ED8] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-[#1E40AF] disabled:opacity-60 whitespace-nowrap shrink-0"
        >
          <Download className="h-3.5 w-3.5" />
          {downloadingZip ? 'Packaging ZIP...' : 'Download All (ZIP)'}
        </button>
      </div>

      <div className="grid grid-cols-1 border border-[#E2E8F0] bg-white lg:grid-cols-12">
        {/* File Explorer */}
        <aside className="border-b border-[#E2E8F0] bg-[#F8FAFC] lg:col-span-3 lg:border-r lg:border-b-0">
          <div className="px-4 py-3 text-[11px] font-semibold text-[#475569]">
            Repository Files ({PYTHON_REPO_FILES.length})
          </div>
          <nav className="divide-y divide-[#E2E8F0]" aria-label="Repository files">
            {categories.map((category) => (
              <div key={category} className="py-2">
                <p className="px-4 pb-1.5 text-[11px] font-medium text-[#64748B]">{category}</p>
                {PYTHON_REPO_FILES.filter((f) => f.category === category).map((file) => {
                  const active = file.path === activeFile.path;
                  const Icon = file.language === 'python' ? FileCode2 : FileText;
                  return (
                    <button
                      key={file.path}
                      type="button"
                      onClick={() => setSelectedPath(file.path)}
                      className={`flex w-full items-center gap-2.5 px-4 py-2 text-left text-xs transition-colors ${
                        active
                          ? 'bg-white font-semibold text-[#1D4ED8]'
                          : 'text-[#334155] hover:bg-white/70 hover:text-[#0F172A]'
                      }`}
                    >
                      <Icon className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
                      <span className="truncate font-mono text-[11.5px]">{file.path}</span>
                    </button>
                  );
                })}
              </div>
            ))}
          </nav>
        </aside>

        {/* Code Viewer */}
        <div className="flex min-w-0 flex-col lg:col-span-9">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E2E8F0] bg-white px-4 py-3">
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <span className="truncate font-mono text-xs font-semibold text-[#0F172A]">
                  {activeFile.path}
                </span>
                <span aria-hidden="true" className="text-[#CBD5E1]">
                  ·
                </span>
                <span className="font-mono text-[11px] text-[#64748B] tabular-nums">
                  {lineCount} lines
                </span>
              </div>
              <p className="mt-0.5 text-[11px] text-[#64748B]">{activeFile.summary}</p>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1.5 border border-[#E2E8F0] bg-white px-3 py-1.5 text-xs font-medium text-[#334155] hover:border-[#94A3B8] hover:text-[#0F172A] whitespace-nowrap shrink-0"
              >
                {copiedPath === activeFile.path ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-[#047857]" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5" />
                    Copy
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={() => downloadSingleFile(activeFile.name, activeFile.content)}
                className="inline-flex items-center gap-1.5 border border-[#E2E8F0] bg-white px-3 py-1.5 text-xs font-medium text-[#334155] hover:border-[#94A3B8] hover:text-[#0F172A] whitespace-nowrap shrink-0"
              >
                <Download className="h-3.5 w-3.5" />
                Save file
              </button>
            </div>
          </div>

          <div className="code-scroll max-h-[600px] overflow-auto bg-[#0F172A] p-4 font-mono text-[12px] leading-[1.6] text-[#E2E8F0]">
            <table className="w-full border-collapse">
              <tbody>
                {lines.map((line, i) => (
                  <tr key={i} className="hover:bg-white/[0.04]">
                    <td className="w-10 select-none pr-4 text-right align-top text-[11px] text-[#64748B] tabular-nums">
                      {i + 1}
                    </td>
                    <td className="whitespace-pre align-top text-[#F1F5F9]">{line || ' '}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
