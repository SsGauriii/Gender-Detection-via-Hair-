import type { ConditionalDecision, GenderLabel, HairLength } from '../types.ts';

export const TARGET_AGE_MIN = 20;
export const TARGET_AGE_MAX = 30;

/**
 * Core Business & Conditional Logic Engine
 *
 * Rules:
 * 1. IF hasFacialHair == true (beard, mustache, goatee, or visible stubble):
 *     Classify as Male even if age is 20–30 with Long hair.
 * 2. ELSE IF 20 <= predicted_age <= 30:
 *     Override biological gender strictly based on hair length:
 *     - Long Hair  -> Female
 *     - Short Hair -> Male
 * 3. ELSE (predicted_age < 20 OR predicted_age > 30):
 *     Ignore hair length completely and return actual biological gender.
 */
export function applyConditionalLogic(
  predictedAge: number,
  hairLength: HairLength,
  actualGender: GenderLabel,
  hasFacialHair = false
): ConditionalDecision {
  const age = Math.round(predictedAge);
  const inTargetAgeRange = age >= TARGET_AGE_MIN && age <= TARGET_AGE_MAX;

  const distToLower = age - TARGET_AGE_MIN;
  const distToUpper = TARGET_AGE_MAX - age;
  const belowMin = age < TARGET_AGE_MIN;
  const delta = belowMin ? TARGET_AGE_MIN - age : age - TARGET_AGE_MAX;

  const ageBoundaryNote = inTargetAgeRange
    ? distToLower === 0
      ? 'On inclusive lower boundary (20 yrs)'
      : distToUpper === 0
        ? 'On inclusive upper boundary (30 yrs)'
        : `Inside window (${distToLower}y above min 20, ${distToUpper}y below max 30)`
    : belowMin
      ? `${delta}y below lower threshold (20 yrs)`
      : `${delta}y above upper threshold (30 yrs)`;

  // Rule 1: Facial hair always confirms Male (blocks the 20–30 long-hair Female override)
  if (hasFacialHair) {
    const blockedOverride = inTargetAgeRange && hairLength === 'Long';
    return {
      inTargetAgeRange,
      overrideApplied: false,
      genderFlipped: actualGender !== 'Male',
      facialHairConfirmed: true,
      finalGender: 'Male',
      ruleId: 'FACIAL_HAIR_MALE',
      ruleLabel: blockedOverride
        ? 'Facial Hair Detected: Male (Long-Hair Override Blocked)'
        : 'Facial Hair Detected: Male',
      ruleExpression: blockedOverride
        ? `20 <= ${age} <= 30 AND hair == "${hairLength}" AND facialHair == true → "Male"`
        : `facialHair == true → "Male" (age ${age}, hair "${hairLength}")`,
      explanation: blockedOverride
        ? `Facial hair (beard/stubble/mustache) was detected. Even though predicted age (${age}) is inside 20–30 with ${hairLength.toLowerCase()} hair, the long-hair Female override is skipped and the subject is classified as Male.`
        : `Facial hair (beard/stubble/mustache) was detected on the lower face, confirming the final classification as Male.`,
      ageBoundaryNote,
    };
  }

  // Rule 2: Inside [20, 30] without facial hair -> override by hair length
  if (inTargetAgeRange) {
    const finalGender: GenderLabel = hairLength === 'Long' ? 'Female' : 'Male';
    const genderFlipped = finalGender !== actualGender;
    const ruleId =
      hairLength === 'Long' ? 'OVERRIDE_LONG_TO_FEMALE' : 'OVERRIDE_SHORT_TO_MALE';

    return {
      inTargetAgeRange: true,
      overrideApplied: true,
      genderFlipped,
      facialHairConfirmed: false,
      finalGender,
      ruleId,
      ruleLabel:
        hairLength === 'Long'
          ? 'Age 20–30 Override: Long Hair → Female'
          : 'Age 20–30 Override: Short Hair → Male',
      ruleExpression: `20 <= ${age} <= 30 AND facialHair == false AND hair == "${hairLength}" → "${finalGender}"`,
      explanation: genderFlipped
        ? `No facial hair detected and predicted age (${age}) falls inside the inclusive 20–30 target window. Biological gender (${actualGender}) was overridden strictly by detected hair length (${hairLength}), outputting ${finalGender}.`
        : `No facial hair detected and predicted age (${age}) falls inside the inclusive 20–30 target window. Hair-length rule (${hairLength} → ${finalGender}) matched the subject's biological gender (${actualGender}).`,
      ageBoundaryNote,
    };
  }

  // Rule 3: Outside [20, 30] without facial hair -> passthrough actual gender
  return {
    inTargetAgeRange: false,
    overrideApplied: false,
    genderFlipped: false,
    facialHairConfirmed: false,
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
    ageBoundaryNote,
  };
}
