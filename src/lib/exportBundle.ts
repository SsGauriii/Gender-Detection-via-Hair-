import JSZip from 'jszip';
import { PYTHON_REPO_FILES } from '../data/pythonRepo.ts';
import { SAMPLE_PORTRAITS } from '../data/samples.ts';

const SAMPLE_ZIP_NAMES: Record<string, string> = {
  'man-25-long': 'samples/sample_man_long_hair.jpg',
  'woman-25-short': 'samples/sample_woman_short_hair.jpg',
  'man-48-long': 'samples/sample_senior_man_long_hair.jpg',
  'girl-15-short': 'samples/sample_teen_girl_short_hair.jpg',
};

export async function downloadRepoAsZip(): Promise<void> {
  const zip = new JSZip();

  for (const file of PYTHON_REPO_FILES) {
    zip.file(file.path, file.content);
  }

  zip.file('checkpoints/.gitkeep', '');

  // Include the 4 real photorealistic sample portraits inside samples/
  await Promise.all(
    SAMPLE_PORTRAITS.map(async (sample) => {
      const targetPath = SAMPLE_ZIP_NAMES[sample.id];
      if (!targetPath) return;
      try {
        const res = await fetch(sample.imageUrl);
        if (!res.ok) return;
        const blob = await res.blob();
        zip.file(targetPath, blob);
      } catch {
        // Ignore individual fetch failure so ZIP still downloads cleanly
      }
    })
  );

  const blob = await zip.generateAsync({ type: 'blob' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'long-hair-identification-python.zip';
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export function downloadSingleFile(filename: string, content: string): void {
  const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
