import type { SamplePortrait } from '../types.ts';

export const SAMPLE_PORTRAITS: SamplePortrait[] = [
  {
    id: 'man-25-long',
    label: '25yo Man · Long Hair',
    shortLabel: '25M · Long',
    expectedCase: 'Override → Female',
    description: 'Inside 20–30 window with long hair; overrides biological Male to Female.',
    imageUrl: '/src/assets/images/sample_man_long_hair_1798184968814.jpg',
  },
  {
    id: 'woman-25-short',
    label: '25yo Woman · Short Hair',
    shortLabel: '25F · Short',
    expectedCase: 'Override → Male',
    description: 'Inside 20–30 window with short hair; overrides biological Female to Male.',
    imageUrl: '/src/assets/images/sample_woman_short_hair_1798184969247.jpg',
  },
  {
    id: 'man-48-long',
    label: '48yo Man · Long Hair',
    shortLabel: '48M · Long',
    expectedCase: 'Passthrough → Male',
    description: 'Above 30 threshold; ignores long hair and keeps biological Male.',
    imageUrl: '/src/assets/images/sample_senior_man_long_hair_1798184970188.jpg',
  },
  {
    id: 'girl-15-short',
    label: '15yo Girl · Short Hair',
    shortLabel: '15F · Short',
    expectedCase: 'Passthrough → Female',
    description: 'Below 20 threshold; ignores short hair and keeps biological Female.',
    imageUrl: '/src/assets/images/sample_teen_girl_short_hair_1798184969081.jpg',
  },
];
