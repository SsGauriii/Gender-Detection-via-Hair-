import type { ConditionalDecision, GenderLabel, HairLength } from '../types.ts';

export const TARGET_AGE_MIN = 20;
export const TARGET_AGE_MAX = 30;

/**
 * Core Decision Engine (Tight Face Crop + Confidence-Gated Gender)
 *
 * Rules:
 * 1. IF hasFacialHair == true:
 *     return "Male"
 * 2. ELSE IF p_female >= 0.80:
 *     return "Female"
 * 3. ELSE IF p_female <= 0.20:
 *     return "Male"
 * 4. ELSE (0.20 < p_female < 0.80):
 *     return "Uncertain"
 *
 * Hair length and age never override gender.
 */
export const HIGH_CONFIDENCE_THRESHOLD = 0.8;

export function applyConditionalLogic(
  predictedAge: number,
  hairLength: HairLength,
  actualGender: GenderLabel,
  hasFacialHair = false,
  genderConfidence = 1.0
): ConditionalDecision {
  const age = Math.round(predictedAge);
  const inTargetAgeRange = age >= TARGET_AGE_MIN && age <= TARGET_AGE_MAX;
  const pFemale =
    actualGender === 'Female'
      ? Math.max(0, Math.min(1, genderConfidence))
      : Math.max(0, Math.min(1, 1 - genderConfidence));
  const pFemalePct = (pFemale * 100).toFixed(0);

  if (hasFacialHair) {
    return {
      inTargetAgeRange,
      overrideApplied: false,
      genderFlipped: actualGender !== 'Male',
      facialHairConfirmed: true,
      isUncertain: false,
      finalGender: 'Male',
      ruleId: 'FACIAL_HAIR_MALE',
      ruleLabel: 'Facial Hair Detected → Male',
      ruleExpression: `has_beard == true → "Male" (p_female = ${(pFemale).toFixed(2)}, hair ignored)`,
      explanation: `Facial hair (beard, mustache, or stubble) was detected on the lower face, confirming the final prediction as Male regardless of hair length (${hairLength.toLowerCase()}) or age.`,
      ageBoundaryNote: `p_female = ${pFemalePct}% (overridden by facial hair)`,
    };
  }

  if (pFemale >= HIGH_CONFIDENCE_THRESHOLD) {
    return {
      inTargetAgeRange,
      overrideApplied: false,
      genderFlipped: false,
      facialHairConfirmed: false,
      isUncertain: false,
      finalGender: 'Female',
      ruleId: 'ACTUAL_GENDER_PASSTHROUGH',
      ruleLabel: 'High-Confidence Face Prediction → Female',
      ruleExpression: `p_female (${pFemale.toFixed(2)}) >= 0.80 → "Female" (hair ignored)`,
      explanation: `Predicted strictly from the tight face crop with high confidence (p_female = ${pFemalePct}%). Hair length (${hairLength.toLowerCase()}) and age are ignored.`,
      ageBoundaryNote: `p_female = ${pFemalePct}% (≥ 80% threshold)`,
    };
  }

  if (pFemale <= 1 - HIGH_CONFIDENCE_THRESHOLD) {
    return {
      inTargetAgeRange,
      overrideApplied: false,
      genderFlipped: false,
      facialHairConfirmed: false,
      isUncertain: false,
      finalGender: 'Male',
      ruleId: 'ACTUAL_GENDER_PASSTHROUGH',
      ruleLabel: 'High-Confidence Face Prediction → Male',
      ruleExpression: `p_female (${pFemale.toFixed(2)}) <= 0.20 → "Male" (hair ignored)`,
      explanation: `Predicted strictly from the tight face crop with high confidence (p_male = ${(100 - pFemale * 100).toFixed(0)}%). Hair length (${hairLength.toLowerCase()}) and age are ignored.`,
      ageBoundaryNote: `p_female = ${pFemalePct}% (≤ 20% threshold)`,
    };
  }

  return {
    inTargetAgeRange,
    overrideApplied: false,
    genderFlipped: false,
    facialHairConfirmed: false,
    isUncertain: true,
    finalGender: 'Uncertain',
    ruleId: 'LOW_CONFIDENCE_UNCERTAIN',
    ruleLabel: 'Low Confidence → Uncertain',
    ruleExpression: `0.20 < p_female (${pFemale.toFixed(2)}) < 0.80 → "Uncertain"`,
    explanation: `No facial hair was detected and face-crop confidence fell below 80% (p_female = ${pFemalePct}%). Rather than guessing Female or Male on an ambiguous or side-profile angle, the result is marked Uncertain.`,
    ageBoundaryNote: `p_female = ${pFemalePct}% (between 20% and 80%)`,
  };
}
