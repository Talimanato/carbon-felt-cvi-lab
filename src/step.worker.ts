import loadOcct from 'occt-import-js';
import wasmUrl from 'occt-import-js/dist/occt-import-js.wasm?url';

self.onmessage = async (event: MessageEvent<{ data: ArrayBuffer; up: string }>) => {
  try {
    const occt = await loadOcct({ locateFile: () => wasmUrl });
    const result = occt.ReadStepFile(new Uint8Array(event.data.data), { linearUnit: 'millimeter' });
    if (!result.success || !result.meshes?.length) throw new Error('STEP 文件未生成可用实体。');
    const vertexCount = result.meshes.reduce((total, mesh) => total + mesh.index.array.length, 0);
    if (vertexCount < 12 || vertexCount > 15000) throw new Error('STEP 须为闭合实体，最多 5000 个三角面。');

    const { up } = event.data;
    const positions: number[] = [];
    const minimum = [Infinity, Infinity, Infinity];
    const maximum = [-Infinity, -Infinity, -Infinity];
    for (const mesh of result.meshes) {
      const vertices = mesh.attributes.position.array;
      for (const index of mesh.index.array) {
        const x = vertices[3 * index];
        const y = vertices[3 * index + 1];
        const z = vertices[3 * index + 2];
        const point = up === 'z' ? [x, z, -y] : [x, y, z];
        for (let axis = 0; axis < 3; axis++) {
          minimum[axis] = Math.min(minimum[axis], point[axis]);
          maximum[axis] = Math.max(maximum[axis], point[axis]);
          positions.push(point[axis]);
        }
      }
    }
    const center = minimum.map((value, axis) => (value + maximum[axis]) / 2);
    const vertices = positions.map((coordinate, i) => Math.round((coordinate - center[i % 3]) * 1e6) / 1e6);
    self.postMessage({ vertices });
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.message : '无法读取 STEP 实体。' });
  }
};
