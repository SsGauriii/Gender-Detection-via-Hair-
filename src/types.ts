export type HairLength = 'Long' | 'Short';
export type GenderLabel = 'Male' | 'Female';
export type FinalGenderLabel = 'Male' | 'Female' | 'Uncertain';

export interface NormalizedBox {
  ymin: number; // 0-1000
  xmin: number; // 0-1000
  ymax: number; // 0-1000
  xmax: number; // 0-1000
}

export type RuleId =
  | 'FACIAL_HAIR_MALE'
  | 'LOW_CONFIDENCE_UNCERTAIN'
  | 'ACTUAL_GENDER_PASSTHROUGH'
  | 'OVERRIDE_LONG_TO_FEMALE'
  | 'OVERRIDE_SHORT_TO_MALE'
  | 'PASSTHROUGH_BELOW_20'
  | 'PASSTHROUGH_ABOVE_30';

export interface ConditionalDecision {
  inTargetAgeRange: boolean;
  overrideApplied: boolean;
  genderFlipped: boolean;
  facialHairConfirmed: boolean;
  isUncertain: boolean;
  finalGender: FinalGenderLabel;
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
  hasFacialHair: boolean;
  facialHairConfidence: number;
  facialHairDescription: string;
  actualGender: GenderLabel;
  genderConfidence: number;
  modelName?: string;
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
    hasFacialHair: boolean;
    facialHairConfidence: number;
    facialHairDescription: string;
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
