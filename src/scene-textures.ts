import * as THREE from 'three';

export type ColormapName = 'inferno' | 'viridis' | 'plasma' | 'turbo' | 'magma';

const STOPS: Record<ColormapName, [number, [number, number, number]][]> = {
  inferno: [
    [0.0, [20, 11, 52]],
    [0.25, [104, 24, 110]],
    [0.5, [188, 55, 84]],
    [0.75, [249, 142, 9]],
    [1.0, [252, 255, 164]],
  ],
  viridis: [
    [0.0, [68, 1, 84]],
    [0.25, [59, 82, 139]],
    [0.5, [33, 145, 140]],
    [0.75, [94, 201, 98]],
    [1.0, [253, 231, 37]],
  ],
  plasma: [
    [0.0, [13, 8, 135]],
    [0.25, [126, 3, 168]],
    [0.5, [204, 71, 120]],
    [0.75, [248, 149, 64]],
    [1.0, [240, 249, 33]],
  ],
  magma: [
    [0.0, [10, 8, 34]],
    [0.25, [81, 18, 124]],
    [0.5, [183, 55, 121]],
    [0.75, [252, 137, 97]],
    [1.0, [252, 253, 191]],
  ],
  turbo: [
    [0.0, [48, 18, 59]],
    [0.25, [40, 188, 235]],
    [0.5, [164, 252, 60]],
    [0.75, [251, 126, 33]],
    [1.0, [122, 4, 3]],
  ],
};

export function sampleColormapRgb(t: number, name: ColormapName): [number, number, number] {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
  const table = STOPS[name];
  for (let i = 0; i < table.length - 1; i++) {
    const [t0, c0] = table[i];
    const [t1, c1] = table[i + 1];
    if (clamped <= t1 || i === table.length - 2) {
      const f = Math.max(0, Math.min(1, (clamped - t0) / Math.max(t1 - t0, 1e-6)));
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * f),
        Math.round(c0[1] + (c1[1] - c0[1]) * f),
        Math.round(c0[2] + (c1[2] - c0[2]) * f),
      ];
    }
  }
  return table[table.length - 1][1];
}

export function sampleColormapColor(t: number, name: ColormapName, out = new THREE.Color()): THREE.Color {
  const [r, g, b] = sampleColormapRgb(t, name);
  return out.setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace);
}

export function colormapCssGradient(name: ColormapName): string {
  const stops = STOPS[name].map(([pos, [r, g, b]]) => `rgb(${r},${g},${b}) ${Math.round(pos * 100)}%`).join(', ');
  return `linear-gradient(90deg, ${stops})`;
}

/** Realistic blackbody incandescent color for high-temperature furnace internals (650 °C .. 1400 °C). */
export function temperatureToBlackbodyColor(tempC: number, out = new THREE.Color()): THREE.Color {
  if (!Number.isFinite(tempC) || tempC < 520) return out.setRGB(0.08, 0.08, 0.09);
  const t = Math.max(0, Math.min(1, (tempC - 520) / 880));
  // Dark cherry red -> bright orange -> golden yellow -> incandescent white
  let r = 0;
  let g = 0;
  let b = 0;
  if (t < 0.35) {
    const k = t / 0.35;
    r = 0.25 + 0.75 * k;
    g = 0.03 * k;
    b = 0.01 * k;
  } else if (t < 0.72) {
    const k = (t - 0.35) / 0.37;
    r = 1.0 + 0.45 * k;
    g = 0.03 + 0.55 * k;
    b = 0.01 + 0.09 * k;
  } else {
    const k = (t - 0.72) / 0.28;
    r = 1.45 + 0.55 * k;
    g = 0.58 + 0.72 * k;
    b = 0.10 + 0.65 * k;
  }
  return out.setRGB(r, g, b);
}

function hash2d(x: number, y: number): number {
  const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

export interface MaterialTextureSet {
  feltRoughness: THREE.CanvasTexture;
  feltBump: THREE.CanvasTexture;
  brushedMetalRoughness: THREE.CanvasTexture;
  graphiteRoughness: THREE.CanvasTexture;
  dispose: () => void;
}

export function createProceduralPbrTextures(): MaterialTextureSet {
  // 1) Needle-punched carbon felt fibrous texture (bump + roughness)
  const size = 256;
  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = size;
  bumpCanvas.height = size;
  const bCtx = bumpCanvas.getContext('2d')!;
  bCtx.fillStyle = '#787878';
  bCtx.fillRect(0, 0, size, size);

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext('2d')!;
  rCtx.fillStyle = '#dcdcdc';
  rCtx.fillRect(0, 0, size, size);

  // Draw dense entangled micro-fibers + needle-punch dimples
  for (let i = 0; i < 2400; i++) {
    const x = hash2d(i, 1.3) * size;
    const y = hash2d(i, 7.9) * size;
    const angle = hash2d(i, 13.7) * Math.PI * 2;
    const len = 6 + hash2d(i, 21.1) * 18;
    const shade = 90 + Math.floor(hash2d(i, 33.4) * 130);
    bCtx.strokeStyle = `rgb(${shade},${shade},${shade})`;
    bCtx.lineWidth = 0.8 + hash2d(i, 45.2) * 1.1;
    bCtx.beginPath();
    bCtx.moveTo(x, y);
    bCtx.lineTo(x + Math.cos(angle) * len, y + Math.sin(angle) * len);
    bCtx.stroke();

    const rVal = 175 + Math.floor(hash2d(i, 57.8) * 75);
    rCtx.strokeStyle = `rgb(${rVal},${rVal},${rVal})`;
    rCtx.lineWidth = 1.0;
    rCtx.beginPath();
    rCtx.moveTo(x, y);
    rCtx.lineTo(x + Math.cos(angle) * len, y + Math.sin(angle) * len);
    rCtx.stroke();
  }
  for (let p = 0; p < 120; p++) {
    const x = hash2d(p, 91.2) * size;
    const y = hash2d(p, 99.6) * size;
    bCtx.fillStyle = 'rgba(28, 28, 28, 0.35)';
    bCtx.beginPath();
    bCtx.arc(x, y, 2.2 + hash2d(p, 105.1) * 2.0, 0, Math.PI * 2);
    bCtx.fill();
  }

  const feltBump = new THREE.CanvasTexture(bumpCanvas);
  feltBump.wrapS = THREE.RepeatWrapping;
  feltBump.wrapT = THREE.RepeatWrapping;
  feltBump.repeat.set(3, 3);

  const feltRoughness = new THREE.CanvasTexture(roughCanvas);
  feltRoughness.wrapS = THREE.RepeatWrapping;
  feltRoughness.wrapT = THREE.RepeatWrapping;
  feltRoughness.repeat.set(3, 3);

  // 2) Brushed stainless steel directional grain
  const steelCanvas = document.createElement('canvas');
  steelCanvas.width = size;
  steelCanvas.height = size;
  const sCtx = steelCanvas.getContext('2d')!;
  sCtx.fillStyle = '#707070';
  sCtx.fillRect(0, 0, size, size);
  for (let y = 0; y < size; y++) {
    const g = 88 + Math.floor(hash2d(y, 3.1) * 58);
    sCtx.fillStyle = `rgb(${g},${g},${g})`;
    sCtx.fillRect(0, y, size, 1);
  }
  const brushedMetalRoughness = new THREE.CanvasTexture(steelCanvas);
  brushedMetalRoughness.wrapS = THREE.RepeatWrapping;
  brushedMetalRoughness.wrapT = THREE.RepeatWrapping;
  brushedMetalRoughness.repeat.set(4, 2);

  // 3) Machined isostatic graphite micro-grain
  const graphCanvas = document.createElement('canvas');
  graphCanvas.width = size;
  graphCanvas.height = size;
  const gCtx = graphCanvas.getContext('2d')!;
  gCtx.fillStyle = '#b0b0b0';
  gCtx.fillRect(0, 0, size, size);
  for (let i = 0; i < 3200; i++) {
    const x = hash2d(i, 2.7) * size;
    const y = hash2d(i, 6.4) * size;
    const v = 135 + Math.floor(hash2d(i, 19.3) * 90);
    gCtx.fillStyle = `rgb(${v},${v},${v})`;
    gCtx.fillRect(x, y, 2, 2);
  }
  const graphiteRoughness = new THREE.CanvasTexture(graphCanvas);
  graphiteRoughness.wrapS = THREE.RepeatWrapping;
  graphiteRoughness.wrapT = THREE.RepeatWrapping;
  graphiteRoughness.repeat.set(3, 3);

  return {
    feltRoughness,
    feltBump,
    brushedMetalRoughness,
    graphiteRoughness,
    dispose: () => {
      feltRoughness.dispose();
      feltBump.dispose();
      brushedMetalRoughness.dispose();
      graphiteRoughness.dispose();
    },
  };
}
