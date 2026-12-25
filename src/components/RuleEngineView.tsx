import { useState } from 'react';
import { applyConditionalLogic } from '../lib/logicEngine.ts';
import type { GenderLabel, HairLength } from '../types.ts';

const BOUNDARY_PRESETS = [
  { label: 'Age 19', age: 19, hair: 'Long' as HairLength, gender: 'Male' as GenderLabel },
  { label: 'Age 20', age: 20, hair: 'Long' as HairLength, gender: 'Male' as GenderLabel },
  { label: 'Age 25', age: 25, hair: 'Short' as HairLength, gender: 'Female' as GenderLabel },
  { label: 'Age 30', age: 30, hair: 'Short' as HairLength, gender: 'Female' as GenderLabel },
  { label: 'Age 31', age: 31, hair: 'Long' as HairLength, gender: 'Male' as GenderLabel },
];

interface TruthRow {
  ageRange: string;
  hair: string;
  actual: string;
  action: string;
  output: string;
  matches: (age: number, hair: HairLength, actual: GenderLabel) => boolean;
}

const TRUTH_TABLE: TruthRow[] = [
  {
    ageRange: '20 ≤ age ≤ 30',
    hair: 'Long',
    actual: 'Male',
    action: 'Override by hair length (flipped)',
    output: 'Female',
    matches: (a, h, g) => a >= 20 && a <= 30 && h === 'Long' && g === 'Male',
  },
  {
    ageRange: '20 ≤ age ≤ 30',
    hair: 'Long',
    actual: 'Female',
    action: 'Override by hair length (matched)',
    output: 'Female',
    matches: (a, h, g) => a >= 20 && a <= 30 && h === 'Long' && g === 'Female',
  },
  {
    ageRange: '20 ≤ age ≤ 30',
    hair: 'Short',
    actual: 'Female',
    action: 'Override by hair length (flipped)',
    output: 'Male',
    matches: (a, h, g) => a >= 20 && a <= 30 && h === 'Short' && g === 'Female',
  },
  {
    ageRange: '20 ≤ age ≤ 30',
    hair: 'Short',
    actual: 'Male',
    action: 'Override by hair length (matched)',
    output: 'Male',
    matches: (a, h, g) => a >= 20 && a <= 30 && h === 'Short' && g === 'Male',
  },
  {
    ageRange: 'age < 20',
    hair: 'Long / Short',
    actual: 'Male / Female',
    action: 'Passthrough (hair ignored)',
    output: 'Actual Gender',
    matches: (a) => a < 20,
  },
  {
    ageRange: 'age > 30',
    hair: 'Long / Short',
    actual: 'Male / Female',
    action: 'Passthrough (hair ignored)',
    output: 'Actual Gender',
    matches: (a) => a > 30,
  },
];

export function RuleEngineView() {
  const [age, setAge] = useState<number>(25);
  const [hairLength, setHairLength] = useState<HairLength>('Long');
  const [actualGender, setActualGender] = useState<GenderLabel>('Male');

  const decision = applyConditionalLogic(age, hairLength, actualGender);
  const inRange = decision.inTargetAgeRange;
  const hairLongActive = inRange && hairLength === 'Long';
  const hairShortActive = inRange && hairLength === 'Short';
  const passthroughActive = !inRange;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Controls Column */}
        <section className="space-y-5 border border-[#E2E8F0] bg-white p-6 lg:col-span-5">
          <div className="border-b border-[#F1F5F9] pb-3">
            <h2 className="text-base font-semibold text-[#0F172A]">Interactive Boundary Simulator</h2>
            <p className="mt-1 text-xs text-[#64748B]">
              Adjust intermediate CNN head outputs to verify exact boundary behavior around ages 20
              and 30.
            </p>
          </div>

          {/* Age Slider */}
          <div className="space-y-2.5">
            <div className="flex items-baseline justify-between">
              <label htmlFor="sim-age" className="text-xs font-semibold text-[#0F172A]">
                Predicted Age
              </label>
              <span className="font-mono text-2xl font-semibold text-[#0F172A] tabular-nums">
                {age} <span className="text-xs font-normal text-[#64748B]">yrs</span>
              </span>
            </div>
            <input
              id="sim-age"
              type="range"
              min={5}
              max={75}
              value={age}
              onChange={(e) => setAge(Number(e.target.value))}
              className="w-full accent-[#1D4ED8]"
            />
            <div className="flex justify-between font-mono text-[11px] text-[#64748B] tabular-nums">
              <span>5</span>
              <span className="text-[#1D4ED8]">20</span>
              <span className="text-[#1D4ED8]">30</span>
              <span>75</span>
            </div>
          </div>

          {/* Quick Edge Case Buttons */}
          <div className="space-y-2">
            <p className="text-xs font-medium text-[#475569]">Boundary edge presets</p>
            <div className="flex flex-wrap gap-1.5">
              {BOUNDARY_PRESETS.map((preset) => {
                const active =
                  age === preset.age &&
                  hairLength === preset.hair &&
                  actualGender === preset.gender;
                return (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() => {
                      setAge(preset.age);
                      setHairLength(preset.hair);
                      setActualGender(preset.gender);
                    }}
                    className={`border px-2.5 py-1.5 font-mono text-[11px] font-medium tabular-nums transition-colors whitespace-nowrap shrink-0 ${
                      active
                        ? 'border-[#1D4ED8] bg-[#1D4ED8] text-white'
                        : 'border-[#E2E8F0] bg-[#F8FAFC] text-[#334155] hover:border-[#94A3B8]'
                    }`}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Hair Length Segmented Toggle */}
          <div className="space-y-2">
            <p className="text-xs font-semibold text-[#0F172A]">Detected Hair Length</p>
            <div className="grid grid-cols-2 gap-1 bg-[#F1F5F9] p-1">
              {(['Long', 'Short'] as HairLength[]).map((opt) => (
                <button
                  key={opt}
                  type="button"
                  onClick={() => setHairLength(opt)}
                  className={`px-3 py-2 text-xs font-medium transition-colors whitespace-nowrap ${
                    hairLength === opt
                      ? 'bg-white text-[#0F172A] shadow-sm'
                      : 'text-[#64748B] hover:text-[#0F172A]'
                  }`}
                >
                  {opt} Hair
                </button>
              ))}
            </div>
          </div>

          {/* Biological Gender Segmented Toggle */}
          <div className="space-y-2">
            <p className="text-xs font-semibold text-[#0F172A]">Actual Biological Gender</p>
            <div className="grid grid-cols-2 gap-1 bg-[#F1F5F9] p-1">
              {(['Male', 'Female'] as GenderLabel[]).map((opt) => (
                <button
                  key={opt}
                  type="button"
                  onClick={() => setActualGender(opt)}
                  className={`px-3 py-2 text-xs font-medium transition-colors whitespace-nowrap ${
                    actualGender === opt
                      ? 'bg-white text-[#0F172A] shadow-sm'
                      : 'text-[#64748B] hover:text-[#0F172A]'
                  }`}
                >
                  {opt}
                </button>
              ))}
            </div>
          </div>

          {/* Live Computed Output */}
          <div className="border-t border-[#E2E8F0] pt-4">
            <div className="flex items-baseline justify-between gap-2">
              <span className="text-xs text-[#64748B]">Simulated Final Output</span>
              <span
                className={`text-xs font-semibold ${
                  decision.overrideApplied ? 'text-[#B45309]' : 'text-[#047857]'
                }`}
              >
                {decision.overrideApplied
                  ? decision.genderFlipped
                    ? 'Override (Flipped)'
                    : 'Override (Matched)'
                  : 'Passthrough'}
              </span>
            </div>
            <p className="mt-1 text-3xl font-bold tracking-tight text-[#0F172A]">
              {decision.finalGender}
            </p>
            <p className="mt-2 font-mono text-[11px] text-[#334155] tabular-nums">
              {decision.ruleExpression}
            </p>
            <p className="mt-2 text-xs leading-relaxed text-[#64748B]">{decision.explanation}</p>
          </div>
        </section>

        {/* Live Decision Tree SVG */}
        <section className="flex flex-col border border-[#E2E8F0] bg-white p-6 lg:col-span-7">
          <div className="mb-4 border-b border-[#F1F5F9] pb-3">
            <h2 className="text-base font-semibold text-[#0F172A]">Execution Flow Diagram</h2>
            <p className="mt-1 text-xs text-[#64748B]">
              The active branch highlights in real time matching the inputs on the left.
            </p>
          </div>

          <div className="flex flex-1 items-center justify-center py-2">
            <svg viewBox="0 0 640 340" className="w-full max-w-[640px]" role="img" aria-label="Conditional decision flow diagram">
              {/* Connectors */}
              <path d="M 320 56 L 320 96" stroke="#1D4ED8" strokeWidth="2.5" fill="none" />

              {/* Age gate -> Override branch (left) */}
              <path
                d="M 240 132 L 175 132 L 175 186"
                stroke={inRange ? '#B45309' : '#CBD5E1'}
                strokeWidth={inRange ? '3' : '1.5'}
                fill="none"
              />
              {/* Age gate -> Passthrough branch (right) */}
              <path
                d="M 400 132 L 490 132 L 490 186"
                stroke={passthroughActive ? '#047857' : '#CBD5E1'}
                strokeWidth={passthroughActive ? '3' : '1.5'}
                fill="none"
              />

              {/* Hair gate -> Long / Short */}
              <path
                d="M 125 234 L 95 234 L 95 272"
                stroke={hairLongActive ? '#B45309' : '#CBD5E1'}
                strokeWidth={hairLongActive ? '3' : '1.5'}
                fill="none"
              />
              <path
                d="M 225 234 L 265 234 L 265 272"
                stroke={hairShortActive ? '#B45309' : '#CBD5E1'}
                strokeWidth={hairShortActive ? '3' : '1.5'}
                fill="none"
              />

              {/* Node 1: CNN Output */}
              <rect x="190" y="10" width="260" height="46" fill="#0F172A" />
              <text x="320" y="30" textAnchor="middle" fill="#FFFFFF" fontSize="12" fontWeight="600">
                Multi-Task CNN Predictions
              </text>
              <text
                x="320"
                y="46"
                textAnchor="middle"
                fill="#CBD5E1"
                fontSize="11"
                fontFamily="IBM Plex Mono, monospace"
              >
                age={age} · hair={hairLength} · gender={actualGender}
              </text>

              {/* Node 2: Age Gate */}
              <rect
                x="230"
                y="96"
                width="180"
                height="52"
                fill="#EFF6FF"
                stroke="#1D4ED8"
                strokeWidth="2"
              />
              <text x="320" y="119" textAnchor="middle" fill="#0F172A" fontSize="12" fontWeight="600">
                20 ≤ age ≤ 30 ?
              </text>
              <text
                x="320"
                y="136"
                textAnchor="middle"
                fill="#1D4ED8"
                fontSize="11"
                fontFamily="IBM Plex Mono, monospace"
              >
                {inRange ? 'TRUE (inside window)' : 'FALSE (outside window)'}
              </text>

              {/* Branch labels */}
              <text
                x="198"
                y="124"
                textAnchor="middle"
                fill={inRange ? '#B45309' : '#64748B'}
                fontSize="10"
                fontWeight="600"
              >
                YES
              </text>
              <text
                x="445"
                y="124"
                textAnchor="middle"
                fill={passthroughActive ? '#047857' : '#64748B'}
                fontSize="10"
                fontWeight="600"
              >
                NO
              </text>

              {/* Node 3A: Hair Length Decision */}
              <rect
                x="100"
                y="186"
                width="150"
                height="48"
                fill={inRange ? '#FFFBEB' : '#F8FAFC'}
                stroke={inRange ? '#B45309' : '#CBD5E1'}
                strokeWidth={inRange ? '2' : '1.25'}
              />
              <text
                x="175"
                y="207"
                textAnchor="middle"
                fill={inRange ? '#0F172A' : '#64748B'}
                fontSize="12"
                fontWeight="600"
              >
                Check Hair Length
              </text>
              <text
                x="175"
                y="223"
                textAnchor="middle"
                fill={inRange ? '#B45309' : '#94A3B8'}
                fontSize="10"
                fontFamily="IBM Plex Mono, monospace"
              >
                ignore actual gender
              </text>

              {/* Node 3B: Passthrough Output */}
              <rect
                x="400"
                y="186"
                width="180"
                height="62"
                fill={passthroughActive ? '#ECFDF5' : '#F8FAFC'}
                stroke={passthroughActive ? '#047857' : '#CBD5E1'}
                strokeWidth={passthroughActive ? '2.5' : '1.25'}
              />
              <text
                x="490"
                y="207"
                textAnchor="middle"
                fill={passthroughActive ? '#047857' : '#64748B'}
                fontSize="11"
                fontWeight="600"
              >
                Hair Ignored
              </text>
              <text
                x="490"
                y="227"
                textAnchor="middle"
                fill={passthroughActive ? '#0F172A' : '#64748B'}
                fontSize="14"
                fontWeight="700"
              >
                Output: {actualGender}
              </text>
              <text
                x="490"
                y="241"
                textAnchor="middle"
                fill={passthroughActive ? '#047857' : '#94A3B8'}
                fontSize="10"
                fontFamily="IBM Plex Mono, monospace"
              >
                actual_gender passthrough
              </text>

              {/* Node 4A: Long Hair -> Female */}
              <rect
                x="20"
                y="272"
                width="150"
                height="56"
                fill={hairLongActive ? '#FFFBEB' : '#F8FAFC'}
                stroke={hairLongActive ? '#B45309' : '#CBD5E1'}
                strokeWidth={hairLongActive ? '2.5' : '1.25'}
              />
              <text
                x="95"
                y="293"
                textAnchor="middle"
                fill={hairLongActive ? '#B45309' : '#64748B'}
                fontSize="11"
                fontWeight="600"
              >
                Long Hair
              </text>
              <text
                x="95"
                y="314"
                textAnchor="middle"
                fill={hairLongActive ? '#0F172A' : '#64748B'}
                fontSize="14"
                fontWeight="700"
              >
                Output: Female
              </text>

              {/* Node 4B: Short Hair -> Male */}
              <rect
                x="190"
                y="272"
                width="150"
                height="56"
                fill={hairShortActive ? '#FFFBEB' : '#F8FAFC'}
                stroke={hairShortActive ? '#B45309' : '#CBD5E1'}
                strokeWidth={hairShortActive ? '2.5' : '1.25'}
              />
              <text
                x="265"
                y="293"
                textAnchor="middle"
                fill={hairShortActive ? '#B45309' : '#64748B'}
                fontSize="11"
                fontWeight="600"
              >
                Short Hair
              </text>
              <text
                x="265"
                y="314"
                textAnchor="middle"
                fill={hairShortActive ? '#0F172A' : '#64748B'}
                fontSize="14"
                fontWeight="700"
              >
                Output: Male
              </text>
            </svg>
          </div>
        </section>
      </div>

      {/* Complete Truth Table Matrix */}
      <section className="border border-[#E2E8F0] bg-white">
        <div className="border-b border-[#E2E8F0] px-5 py-3.5">
          <h2 className="text-sm font-semibold text-[#0F172A]">Complete Decision Truth Table</h2>
          <p className="mt-0.5 text-xs text-[#64748B]">
            Exhaustive coverage of all conditional rule branches. The highlighted row matches the
            simulator above.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[680px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[#E2E8F0] bg-[#F8FAFC] text-[11px] font-semibold text-[#475569]">
                <th className="px-5 py-2.5">Age Condition</th>
                <th className="px-3 py-2.5">Hair Length</th>
                <th className="px-3 py-2.5">Biological Gender</th>
                <th className="px-3 py-2.5">Rule Behavior</th>
                <th className="px-5 py-2.5">Final Output</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F1F5F9]">
              {TRUTH_TABLE.map((row) => {
                const isActive = row.matches(age, hairLength, actualGender);
                return (
                  <tr
                    key={`${row.ageRange}-${row.hair}-${row.actual}`}
                    className={isActive ? 'bg-[#EFF6FF]/70 font-medium text-[#0F172A]' : 'text-[#334155]'}
                  >
                    <td className="px-5 py-2.5 font-mono text-[11px] tabular-nums">{row.ageRange}</td>
                    <td className="px-3 py-2.5">{row.hair}</td>
                    <td className="px-3 py-2.5">{row.actual}</td>
                    <td className="px-3 py-2.5">{row.action}</td>
                    <td className="px-5 py-2.5 font-semibold text-[#0F172A]">
                      {row.output}
                      {isActive && (
                        <span className="ml-2 font-mono text-[10px] font-semibold text-[#1D4ED8]">
                          ACTIVE
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
