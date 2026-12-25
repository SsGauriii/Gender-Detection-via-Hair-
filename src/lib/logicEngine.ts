import type { ConditionalDecision, GenderLabel, HairLength } from '../types.ts';

export const TARGET_AGE_MIN = 20;
export const TARGET_AGE_MAX = 30;

/**
 * Core Business & Conditional Logic Engine
 *
 * Rules:
 * - IF 20 <= predicted_age <= 30:
 *     Override biological gender strictly based on hair length:
 *     - Long Hair  -> Female
 *     - Short Hair -> Male
 * - IF predicted_age < 20 OR predicted_age > 30:
 *     Ignore hair length completely and return actual biological gender.
 */
export function applyConditionalLogic(
  predictedAge: number,
  hairLength: HairLength,
  actualGender: GenderLabel
): ConditionalDecision {
  const age = Math.round(predictedAge);
  const inTargetAgeRange = age >= TARGET_AGE_MIN && age <= TARGET_AGE_MAX;

  if (inTargetAgeRange) {
    const finalGender: GenderLabel = hairLength === 'Long' ? 'Female' : 'Male';
    const genderFlipped = finalGender !== actualGender;
    const ruleId =
      hairLength === 'Long' ? 'OVERRIDE_LONG_TO_FEMALE' : 'OVERRIDE_SHORT_TO_MALE';

    const distToLower = age - TARGET_AGE_MIN;
    const distToUpper = TARGET_AGE_MAX - age;
    const ageBoundaryNote =
      distToLower === 0
        ? 'On inclusive lower boundary (20 yrs)'
        : distToUpper === 0
          ? 'On inclusive upper boundary (30 yrs)'
          : `Inside window (${distToLower}y above min 20, ${distToUpper}y below max 30)`;

    return {
      inTargetAgeRange: true,
      overrideApplied: true,
      genderFlipped,
      finalGender,
      ruleId,
      ruleLabel:
        hairLength === 'Long'
          ? 'Age 20–30 Override: Long Hair → Female'
          : 'Age 20–30 Override: Short Hair → Male',
      ruleExpression: `20 <= ${age} <= 30 AND hair == "${hairLength}" → "${finalGender}"`,
      explanation: genderFlipped
        ? `Predicted age (${age}) falls inside the inclusive 20–30 target window. Biological gender (${actualGender}) was overridden strictly by detected hair length (${hairLength}), outputting ${finalGender}.`
        : `Predicted age (${age}) falls inside the inclusive 20–30 target window. Hair-length rule (${hairLength} → ${finalGender}) was applied and matched the subject's biological gender (${actualGender}).`,
      ageBoundaryNote,
    };
  }

  const belowMin = age < TARGET_AGE_MIN;
  const delta = belowMin ? TARGET_AGE_MIN - age : age - TARGET_AGE_MAX;

  return {
    inTargetAgeRange: false,
    overrideApplied: false,
    genderFlipped: false,
    finalGender: actualGender,
    ruleId: belowMin ? 'PASSTHROUGH_BELOW_20' : 'PASSTHROUGH_ABOVE_30',
    ruleLabel: belowMin
      ? 'Age < 20 Passthrough: Actual Gender'
      : 'Age > 30 Passthrough: Actual Gender',
    ruleExpression: belowMin
      ? `${age} < 20 → ignore hair ("${hairLength}") → "${actualGender}"`
      : `${age} > 30 → ignore hair ("${hairLength}") → "${actualGender}"`,
    explanation: belowMin
      ? `Predicted age (${age}) is below the 20-year lower threshold. Hair length (${hairLength}) is ignored completely and the subject's actual biological gender (${actualGender}) is returned.`
      : `Predicted age (${age}) exceeds the 30-year upper threshold. Hair length (${hairLength}) is ignored completely and the subject's actual biological gender (${actualGender}) is returned.`,
    ageBoundaryNote: belowMin
      ? `${delta}y below lower threshold (20 yrs)`
      : `${delta}y above upper threshold (30 yrs)`,
  };
}
