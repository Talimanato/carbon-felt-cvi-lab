import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js';

export async function readCenteredStl(file: File, millimeters: number, up: string): Promise<number[]> {
  if (file.size > 2 * 1024 * 1024) throw new Error('STL 文件最大为 2 MB。');
  const geometry = new STLLoader().parse(await file.arrayBuffer());
  try {
    const positions = geometry.getAttribute('position');
    if (!positions || positions.count < 12 || positions.count > 15000) throw new Error('STL 须为闭合实体，最多 5000 个三角面。');
    if (up === 'z') geometry.rotateX(-Math.PI / 2);
    geometry.center();
    // Weld tiny differences introduced by ASCII rounding and the axis transform.
    return Array.from(positions.array, coordinate => Math.round(coordinate * millimeters * 1e6) / 1e6);
  } finally {
    geometry.dispose();
  }
}
