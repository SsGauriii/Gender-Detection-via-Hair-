export function formatAgeRange(age: number, spread = 3): string {
  const rounded = Math.round(age);
  const low = Math.max(1, rounded - spread);
  const high = Math.min(100, rounded + spread);
  return `${low}–${high}`;
}

export function getAgeGroup(age: number): string {
  const rounded = Math.round(age);
  if (rounded <= 12) return '0–12';
  if (rounded <= 19) return '13–19';
  if (rounded <= 30) return '20–30';
  if (rounded <= 45) return '31–45';
  if (rounded <= 60) return '46–60';
  return '60+';
}
