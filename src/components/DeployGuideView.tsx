import { useState } from 'react';
import { Check, Copy } from 'lucide-react';

interface DeployStep {
  number: string;
  title: string;
  description: string;
  command: string;
}

const DEPLOY_STEPS: DeployStep[] = [
  {
    number: '01',
    title: 'Extract bundle & create a Python virtual environment',
    description:
      'Download the ZIP archive from the top bar, unzip it into your project folder, and install the pinned cloud dependencies.',
    command: `unzip long-hair-identification-python.zip -d long-hair-identification
cd long-hair-identification
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt`,
  },
  {
    number: '02',
    title: 'Verify boundary unit tests & create demo checkpoint',
    description:
      'Run the built-in conditional rule test suite (ages 19, 20, 25, 30, 31) and optionally generate an initialized MobileNetV2 checkpoint so Streamlit boots smoothly before custom training.',
    command: `python utils.py
python train.py --create-demo-checkpoint --out checkpoints/hairlogic_multitask.pth`,
  },
  {
    number: '03',
    title: 'Train on UTKFace / CelebA data (optional for production weights)',
    description:
      'Point train.py to your unified CSV manifest (image_path, age, hair_length, gender) or UTKFace directory. Missing labels encoded as -1 are masked automatically.',
    command: `python train.py \\
  --csv data/manifest.csv \\
  --utkface-dir data/UTKFace \\
  --backbone mobilenet_v2 \\
  --epochs 15 \\
  --batch-size 32 \\
  --out checkpoints/hairlogic_multitask.pth`,
  },
  {
    number: '04',
    title: 'Test the Streamlit GUI locally',
    description:
      'Confirm face bounding boxes, asymmetric hair-inclusive cropping, and the boundary simulator render correctly in your browser.',
    command: `streamlit run app.py`,
  },
  {
    number: '05',
    title: 'Push the project to GitHub',
    description:
      'Replace <your-username> with your GitHub handle after creating an empty repository named long-hair-identification.',
    command: `git init
git add .
git commit -m "Initial commit: Long Hair Identification multi-task ML app"
git branch -M main
git remote add origin https://github.com/<your-username>/long-hair-identification.git
git push -u origin main`,
  },
];

function CommandBlock({ command }: { command: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(command);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard API unavailable
    }
  };

  return (
    <div className="relative bg-[#18181B] px-4 py-3.5 pr-20 font-mono text-xs leading-relaxed text-[#F0F1F3]">
      <pre className="overflow-x-auto whitespace-pre">{command}</pre>
      <button
        type="button"
        onClick={handleCopy}
        className="absolute top-2.5 right-2.5 inline-flex items-center gap-1 border border-white/15 bg-white/10 px-2.5 py-1 font-sans text-[11px] font-medium text-white transition-colors hover:bg-white/20"
      >
        {copied ? (
          <>
            <Check className="h-3 w-3" />
            Copied
          </>
        ) : (
          <>
            <Copy className="h-3 w-3" />
            Copy
          </>
        )}
      </button>
    </div>
  );
}

export function DeployGuideView() {
  return (
    <div className="space-y-8">
      <div className="border-b border-[#E4E6E9] pb-4">
        <h2 className="text-lg font-semibold text-[#18181B]">
          GitHub &amp; Streamlit Community Cloud Deployment
        </h2>
        <p className="mt-1 max-w-2xl text-xs leading-relaxed text-[#71717A]">
          Follow these terminal steps to push the complete PyTorch + Streamlit codebase to GitHub
          and publish a live public URL with zero server configuration.
        </p>
      </div>

      {/* Numbered Steps */}
      <div className="divide-y divide-[#E4E6E9] border border-[#E4E6E9] bg-white">
        {DEPLOY_STEPS.map((step) => (
          <div
            key={step.number}
            className="grid grid-cols-1 gap-4 p-5 lg:grid-cols-12 lg:items-start"
          >
            <div className="lg:col-span-5">
              <div className="flex items-baseline gap-2.5">
                <span className="font-mono text-xs font-semibold text-[#27272A] tabular-nums">
                  {step.number}.
                </span>
                <h3 className="text-sm font-semibold text-[#18181B]">{step.title}</h3>
              </div>
              <p className="mt-1.5 pl-6 text-xs leading-relaxed text-[#71717A]">
                {step.description}
              </p>
            </div>
            <div className="lg:col-span-7">
              <CommandBlock command={step.command} />
            </div>
          </div>
        ))}
      </div>

      {/* Cloud Hosting Target Notes */}
      <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
        <section className="border border-[#E4E6E9] bg-white p-5">
          <h3 className="text-sm font-semibold text-[#18181B]">Streamlit Community Cloud</h3>
          <ol className="mt-3 list-decimal space-y-2 pl-4 text-xs leading-relaxed text-[#3F3F46]">
            <li>Sign in at share.streamlit.io using your GitHub account.</li>
            <li>
              Click <strong>New app</strong>, choose repository{' '}
              <span className="font-mono text-[11px]">long-hair-identification</span>, and branch{' '}
              <span className="font-mono text-[11px]">main</span>.
            </li>
            <li>
              Set <strong>Main file path</strong> to{' '}
              <span className="font-mono text-[11px]">app.py</span>.
            </li>
            <li>
              Click <strong>Deploy</strong>. Dependencies install cleanly using{' '}
              <span className="font-mono text-[11px]">opencv-python-headless</span> (no X11 library
              errors).
            </li>
          </ol>
        </section>

        <section className="border border-[#E4E6E9] bg-white p-5">
          <h3 className="text-sm font-semibold text-[#18181B]">Hugging Face Spaces</h3>
          <ol className="mt-3 list-decimal space-y-2 pl-4 text-xs leading-relaxed text-[#3F3F46]">
            <li>
              Create a new Space on huggingface.co/spaces and pick <strong>Streamlit</strong> as the
              SDK.
            </li>
            <li>Upload the extracted repository files (or mirror from GitHub).</li>
            <li>
              If your fine-tuned <span className="font-mono text-[11px]">.pth</span> file exceeds
              10 MB, track it with Git LFS or load it from the Hugging Face Hub inside{' '}
              <span className="font-mono text-[11px]">model.py</span>.
            </li>
            <li>
              Copy your live Space URL into the placeholder at the top of{' '}
              <span className="font-mono text-[11px]">README.md</span>.
            </li>
          </ol>
        </section>
      </div>
    </div>
  );
}
