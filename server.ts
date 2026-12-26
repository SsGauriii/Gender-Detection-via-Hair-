import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';
import { applyConditionalLogic } from './src/lib/logicEngine.ts';
import type { GenderLabel, HairLength, NormalizedBox } from './src/types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const ALLOWED_MIME_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp', 'image/jpg']);

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
});

interface VisionModelPayload {
  faceDetected: boolean;
  faceBox?: { ymin: number; xmin: number; ymax: number; xmax: number };
  hairBox?: { ymin: number; xmin: number; ymax: number; xmax: number };
  predictedAge: number;
  ageConfidence: number;
  hairLength: string;
  hairConfidence: number;
  hairDescription: string;
  hasFacialHair: boolean;
  facialHairConfidence: number;
  facialHairDescription: string;
  actualGender: string;
  genderConfidence: number;
}

function clampBox(box?: NormalizedBox | null): NormalizedBox | null {
  if (!box) return null;
  const ymin = Math.max(0, Math.min(999, Math.round(Number(box.ymin) || 0)));
  const xmin = Math.max(0, Math.min(999, Math.round(Number(box.xmin) || 0)));
  const ymax = Math.max(ymin + 1, Math.min(1000, Math.round(Number(box.ymax) || 0)));
  const xmax = Math.max(xmin + 1, Math.min(1000, Math.round(Number(box.xmax) || 0)));
  return { ymin, xmin, ymax, xmax };
}

function clampConfidence(val: unknown): number {
  const n = Number(val);
  if (Number.isNaN(n)) return 0.5;
  return Math.max(0, Math.min(1, Number(n.toFixed(3))));
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '15mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({ ok: true });
  });

  app.post('/api/analyze', async (req: Request, res: Response) => {
    const startTime = Date.now();
    try {
      if (!process.env.GEMINI_API_KEY) {
        res.status(503).json({
          error: 'GEMINI_API_KEY is not configured in the server environment.',
        });
        return;
      }

      const { imageBase64, mimeType } = req.body ?? {};
      if (typeof imageBase64 !== 'string' || imageBase64.length < 32) {
        res.status(400).json({ error: 'Missing or invalid image payload.' });
        return;
      }

      const normalizedMime =
        typeof mimeType === 'string' && ALLOWED_MIME_TYPES.has(mimeType.toLowerCase())
          ? mimeType.toLowerCase() === 'image/jpg'
            ? 'image/jpeg'
            : mimeType.toLowerCase()
          : 'image/jpeg';

      // Strip optional data URI prefix if caller passed one
      const cleanBase64 = imageBase64.includes(',')
        ? imageBase64.slice(imageBase64.indexOf(',') + 1)
        : imageBase64;

      if (cleanBase64.length > 14_000_000) {
        res.status(413).json({ error: 'Image is too large. Please upload a file under 8 MB.' });
        return;
      }

      const prompt = [
        'Analyze the primary human portrait in this image for a computer-vision research pipeline.',
        'Estimate strictly factual, independent intermediate attributes (do NOT apply any override logic yourself):',
        '1. faceDetected: true if a clear human face is visible.',
        '2. faceBox: tight bounding box around the face (forehead hairline to chin, cheek to cheek) using normalized 0-1000 integer coordinates {ymin, xmin, ymax, xmax}.',
        '3. hairBox: bounding box enclosing the visible head hair region including any length extending past ears or shoulders, normalized 0-1000 {ymin, xmin, ymax, xmax}.',
        '4. predictedAge: best integer estimate of the person’s biological age in years (use facial skin texture, jawline maturity, eye wrinkles, forehead lines).',
        '5. ageConfidence: float between 0 and 1 indicating confidence in the age estimate.',
        '6. hairLength: "Long" if the hair visibly extends to or past the jawline/neck/shoulders; "Short" if cropped above the chin/ears.',
        '7. hairConfidence: float between 0 and 1.',
        '8. hairDescription: concise 5-10 word objective description of the hair length and style.',
        '9. hasFacialHair: true if the person has any visible beard, mustache, goatee, or stubble on the lower face; false if clean-shaven.',
        '10. facialHairConfidence: float between 0 and 1 indicating confidence in facial hair detection.',
        '11. facialHairDescription: concise objective note (e.g., "Visible beard stubble along jaw and chin" or "Clean-shaven lower face").',
        '12. actualGender: best estimate of biological sex/presentation strictly from facial features and bone structure (ignore hair length and hairstyle — use jawline angle, brow ridge, chin shape, nose bridge, neck/Adam’s apple, facial hair, including on side-profile or black-and-white photos). Return exactly "Male" or "Female".',
        '13. genderConfidence: float between 0 and 1.',
      ].join('\n');

      const interaction = await ai.interactions.create({
        model: 'gemini-helium',
        store: false,
        system_instruction:
          'You are a precise computer vision annotation model returning calibrated JSON measurements for face detection, age estimation, hair length classification, and facial-feature gender classification. Return only valid JSON matching the schema.',
        generation_config: {
          thinking_level: 'low',
        },
        input: [
          {
            type: 'image',
            mime_type: normalizedMime as 'image/jpeg' | 'image/png' | 'image/webp',
            data: cleanBase64,
          },
          {
            type: 'text',
            text: prompt,
          },
        ],
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: {
            type: 'object',
            properties: {
              faceDetected: { type: 'boolean' },
              faceBox: {
                type: 'object',
                properties: {
                  ymin: { type: 'integer' },
                  xmin: { type: 'integer' },
                  ymax: { type: 'integer' },
                  xmax: { type: 'integer' },
                },
                required: ['ymin', 'xmin', 'ymax', 'xmax'],
              },
              hairBox: {
                type: 'object',
                properties: {
                  ymin: { type: 'integer' },
                  xmin: { type: 'integer' },
                  ymax: { type: 'integer' },
                  xmax: { type: 'integer' },
                },
                required: ['ymin', 'xmin', 'ymax', 'xmax'],
              },
              predictedAge: { type: 'integer' },
              ageConfidence: { type: 'number' },
              hairLength: { type: 'string', enum: ['Long', 'Short'] },
              hairConfidence: { type: 'number' },
              hairDescription: { type: 'string' },
              hasFacialHair: { type: 'boolean' },
              facialHairConfidence: { type: 'number' },
              facialHairDescription: { type: 'string' },
              actualGender: { type: 'string', enum: ['Male', 'Female'] },
              genderConfidence: { type: 'number' },
            },
            required: [
              'faceDetected',
              'predictedAge',
              'ageConfidence',
              'hairLength',
              'hairConfidence',
              'hairDescription',
              'hasFacialHair',
              'facialHairConfidence',
              'facialHairDescription',
              'actualGender',
              'genderConfidence',
            ],
          },
        },
      });

      const rawText = interaction.output_text?.trim();
      if (!rawText) {
        res.status(502).json({ error: 'Vision model returned an empty response.' });
        return;
      }

      const parsed = JSON.parse(rawText) as VisionModelPayload;
      const predictedAge = Math.max(1, Math.min(100, Math.round(Number(parsed.predictedAge) || 25)));
      const hairLength: HairLength = parsed.hairLength === 'Long' ? 'Long' : 'Short';
      const hasFacialHair = Boolean(parsed.hasFacialHair);
      const actualGender: GenderLabel = parsed.actualGender === 'Female' ? 'Female' : 'Male';
      const genderConfidence = clampConfidence(parsed.genderConfidence);
      const decision = applyConditionalLogic(
        predictedAge,
        hairLength,
        actualGender,
        hasFacialHair,
        genderConfidence
      );

      res.json({
        faceDetected: Boolean(parsed.faceDetected),
        faceBox: parsed.faceDetected ? clampBox(parsed.faceBox) : null,
        hairBox: parsed.faceDetected ? clampBox(parsed.hairBox) : null,
        predictedAge,
        ageConfidence: clampConfidence(parsed.ageConfidence),
        hairLength,
        hairConfidence: clampConfidence(parsed.hairConfidence),
        hairDescription:
          typeof parsed.hairDescription === 'string' && parsed.hairDescription.trim()
            ? parsed.hairDescription.trim()
            : `${hairLength} hair detected`,
        hasFacialHair,
        facialHairConfidence: clampConfidence(parsed.facialHairConfidence),
        facialHairDescription:
          typeof parsed.facialHairDescription === 'string' && parsed.facialHairDescription.trim()
            ? parsed.facialHairDescription.trim()
            : hasFacialHair
              ? 'Facial hair detected'
              : 'Clean-shaven lower face',
        actualGender,
        genderConfidence,
        modelName: 'Gemini Vision (server /api/analyze)',
        decision,
        latencyMs: Date.now() - startTime,
      });
    } catch (error: unknown) {
      console.error('Analysis error:', error);
      const message =
        error instanceof Error ? error.message : 'Unexpected server error while analyzing image.';
      res.status(500).json({ error: message });
    }
  });

  // Mount Vite in dev, static dist in production
  const isProduction = process.env.NODE_ENV === 'production';
  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req: Request, res: Response) => {
      const indexFile = path.join(distPath, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output not found. Run npm run build first.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`HairLogic Lab server running at http://localhost:${PORT}`);
  });
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
