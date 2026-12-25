export type HairLength = 'Long' | 'Short';
export type GenderLabel = 'Male' | 'Female';

export interface NormalizedBox {
  ymin: number; // 0-1000
  xmin: number; // 0-1000
  ymax: number; // 0-1000
  xmax: number; // 0-1000
}

export type RuleId =
  | 'OVERRIDE_LONG_TO_FEMALE'
  | 'OVERRIDE_SHORT_TO_MALE'
  | 'PASSTHROUGH_BELOW_20'
  | 'PASSTHROUGH_ABOVE_30';

export interface ConditionalDecision {
  inTargetAgeRange: boolean;
  overrideApplied: boolean;
  genderFlipped: boolean;
  finalGender: GenderLabel;
  ruleId: RuleId;
  ruleLabel: string;
  ruleExpression: string;
  explanation: string;
  ageBoundaryNote: string;
}

export interface AnalysisResult {
  faceDetected: boolean;
  faceBox: NormalizedBox | null;
  hairBox: NormalizedBox | null;
  predictedAge: number;
  ageConfidence: number;
  hairLength: HairLength;
  hairConfidence: number;
  hairDescription: string;
  actualGender: GenderLabel;
  genderConfidence: number;
  decision: ConditionalDecision;
  latencyMs: number;
}

export interface EvaluationHistoryItem {
  id: string;
  label: string;
  thumbnailUrl: string;
  timestamp: string;
  source: 'Sample' | 'Upload';
  result: AnalysisResult;
}

export interface SamplePortrait {
  id: string;
  label: string;
  shortLabel: string;
  expectedCase: string;
  description: string;
  imageUrl: string;
  staticPreview: {
    predictedAge: number;
    hairLength: HairLength;
    hairDescription: string;
    actualGender: GenderLabel;
    faceBox: NormalizedBox;
    hairBox: NormalizedBox;
  };
}

export interface RepoFile {
  path: string;
  name: string;
  language: 'python' | 'markdown' | 'text' | 'toml' | 'gitignore';
  category: 'Application' | 'Model & Training' | 'Configuration';
  summary: string;
  content: string;
}
