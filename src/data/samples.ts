import sampleManLong from '../assets/images/sample_man_long_hair_1798184968814.jpg';
import sampleWomanShort from '../assets/images/sample_woman_short_hair_1798184969247.jpg';
import sampleSeniorManLong from '../assets/images/sample_senior_man_long_hair_1798184970188.jpg';
import sampleTeenGirlShort from '../assets/images/sample_teen_girl_short_hair_1798184969081.jpg';
import type { SamplePortrait } from '../types.ts';

export const SAMPLE_PORTRAITS: SamplePortrait[] = [
  {
    id: 'man-25-long',
    label: '25yo Man · Long Hair',
    shortLabel: '25M · Long',
    expectedCase: 'Facial hair → Male',
    description: 'Inside 20–30 window with long hair and beard stubble; facial hair confirms Male.',
    imageUrl: sampleManLong,
    staticPreview: {
      predictedAge: 25,
      hairLength: 'Long',
      hairDescription: 'Long dark wavy hair flowing past shoulders',
      hasFacialHair: true,
      facialHairConfidence: 0.92,
      facialHairDescription: 'Visible beard stubble along jaw, chin, and upper lip',
      actualGender: 'Male',
      faceBox: { ymin: 185, xmin: 295, ymax: 615, xmax: 705 },
      hairBox: { ymin: 55, xmin: 95, ymax: 760, xmax: 905 },
    },
  },
  {
    id: 'woman-25-short',
    label: '25yo Woman · Short Hair',
    shortLabel: '25F · Short',
    expectedCase: 'Override → Male',
    description: 'Inside 20–30 window, no facial hair, short hair; overrides biological Female to Male.',
    imageUrl: sampleWomanShort,
    staticPreview: {
      predictedAge: 25,
      hairLength: 'Short',
      hairDescription: 'Short cropped pixie cut above ears and chin',
      hasFacialHair: false,
      facialHairConfidence: 0.95,
      facialHairDescription: 'Clean-shaven lower face (no beard or stubble detected)',
      actualGender: 'Female',
      faceBox: { ymin: 195, xmin: 300, ymax: 605, xmax: 700 },
      hairBox: { ymin: 60, xmin: 255, ymax: 440, xmax: 750 },
    },
  },
  {
    id: 'man-48-long',
    label: '48yo Man · Long Hair',
    shortLabel: '48M · Long',
    expectedCase: 'Facial hair → Male',
    description: 'Above 30 threshold with graying beard; confirms biological Male.',
    imageUrl: sampleSeniorManLong,
    staticPreview: {
      predictedAge: 48,
      hairLength: 'Long',
      hairDescription: 'Long graying wavy hair flowing past shoulders',
      hasFacialHair: true,
      facialHairConfidence: 0.96,
      facialHairDescription: 'Full graying beard and mustache detected',
      actualGender: 'Male',
      faceBox: { ymin: 185, xmin: 295, ymax: 625, xmax: 705 },
      hairBox: { ymin: 55, xmin: 80, ymax: 755, xmax: 920 },
    },
  },
  {
    id: 'girl-15-short',
    label: '15yo Girl · Short Hair',
    shortLabel: '15F · Short',
    expectedCase: 'Passthrough → Female',
    description: 'Below 20 threshold, no facial hair; keeps biological Female.',
    imageUrl: sampleTeenGirlShort,
    staticPreview: {
      predictedAge: 15,
      hairLength: 'Short',
      hairDescription: 'Short dark pixie cut well above jawline',
      hasFacialHair: false,
      facialHairConfidence: 0.96,
      facialHairDescription: 'Clean-shaven lower face (no beard or stubble detected)',
      actualGender: 'Female',
      faceBox: { ymin: 195, xmin: 305, ymax: 585, xmax: 695 },
      hairBox: { ymin: 65, xmin: 270, ymax: 420, xmax: 730 },
    },
  },
];
