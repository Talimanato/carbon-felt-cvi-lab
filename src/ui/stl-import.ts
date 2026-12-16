import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js';
import { t } from '../i18n.ts';

export async function readCenteredStl(file: File, millimeters: number, up: string): Promise<number[]> {
  if (file.size > 2 * 1024 * 1024) throw new Error(t('import.stlSize'));
  const geometry = new STLLoader().parse(await file.arrayBuffer());
  try {
    const positions = geometry.getAttribute('position');
    if (!positions || positions.count < 12 || positions.count > 15000) throw new Error(t('import.stlSolid'));
    if (up === 'z') geometry.rotateX(-Math.PI / 2);
    geometry.center();
    // Weld tiny differences introduced by ASCII rounding and the axis transform.
    return Array.from(positions.array, coordinate => Math.round(coordinate * millimeters * 1e6) / 1e6);
  } finally {
    geometry.dispose();
  }
}
