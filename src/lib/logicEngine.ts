import type { ConditionalDecision, GenderLabel, HairLength } from '../types.ts';

export const TARGET_AGE_MIN = 20;
export const TARGET_AGE_MAX = 30;

/**
 * Core Decision Engine (Accurate Facial-Feature Mode)
 *
 * Rules:
 * 1. IF hasFacialHair == true (beard, mustache, goatee, or visible stubble):
 *     Confirm classification as Male.
 * 2. ELSE:
 *     Return the facial-feature gender prediction (actualGender) directly,
 *     ignoring hair length across all ages.
 */
export function applyConditionalLogic(
  predictedAge: number,
  hairLength: HairLength,
  actualGender: GenderLabel,
  hasFacialHair = false
): ConditionalDecision {
  const age = Math.round(predictedAge);
  const inTargetAgeRange = age >= TARGET_AGE_MIN && age <= TARGET_AGE_MAX;

  if (hasFacialHair) {
    return {
      inTargetAgeRange,
      overrideApplied: false,
      genderFlipped: actualGender !== 'Male',
      facialHairConfirmed: true,
      finalGender: 'Male',
      ruleId: 'FACIAL_HAIR_MALE',
      ruleLabel: 'Facial Hair Detected → Male',
      ruleExpression: `facialHair == true → "Male" (age ${age}, hair "${hairLength}" ignored)`,
      explanation: `Facial hair (beard, mustache, or stubble) was detected on the lower face, confirming the final prediction as Male regardless of hair length (${hairLength.toLowerCase()}) or age (${age}).`,
      ageBoundaryNote: `Age ${age} yrs (no age-based hair override)`,
    };
  }

  return {
    inTargetAgeRange,
    overrideApplied: false,
    genderFlipped: false,
    facialHairConfirmed: false,
    finalGender: actualGender,
    ruleId: 'ACTUAL_GENDER_PASSTHROUGH',
    ruleLabel: 'Facial Features → Actual Gender',
    ruleExpression: `hair ("${hairLength}") ignored → actualGender == "${actualGender}"`,
    explanation: `Predicted strictly from facial features (jawline, brow, eyes, and face structure). Hair length (${hairLength.toLowerCase()}) and age (${age}) do not override the subject's gender.`,
    ageBoundaryNote: `Age ${age} yrs (hair length ignored)`,
  };
}
