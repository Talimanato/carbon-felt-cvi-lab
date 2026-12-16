import { t } from '../i18n.ts';

// Minimal D3Q19 lattice-Boltzmann solver for laminar reactor-scale gas flow.
// Lattice units are deliberate: results are normalized flow topology, not calibrated physical velocities.
export const Q = 19;
export const DIRECTIONS: readonly (readonly [number, number, number])[] = [
  [0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
  [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
  [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
  [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1],
];
export const WEIGHTS = [1 / 3, ...Array(6).fill(1 / 18), ...Array(12).fill(1 / 36)];
export const OPPOSITE = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17];

export interface FlowBoundary {
  axis: 'x' | 'y' | 'z';
  inletAt: 'min' | 'max';
  inletVelocity: number;
  // Optional localized port positions in fractional plane coordinates [0,1].
  inletA?: number; inletB?: number; outletA?: number; outletB?: number;
  inletRadiusA?: number; inletRadiusB?: number; outletRadiusA?: number; outletRadiusB?: number;
  rectangular?: boolean;
}

export function boundaryCoordinates(
  grid: { nx: number; ny: number; nz: number; solid: Uint8Array; solidFraction?: Uint8Array },
  boundary: FlowBoundary,
  inlet: boolean,
): [number, number, number][] {
  const { nx, ny, nz, solid, solidFraction } = grid;
  const { axis, inletAt, rectangular } = boundary;
  const atMin = (inletAt === 'min') === inlet;
  const plane = atMin ? 0 : { x: nx, y: ny, z: nz }[axis] - 1;
  const aMax = axis === 'x' ? ny : nx;
  const bMax = axis === 'z' ? ny : nz;
  const centerA = inlet ? boundary.inletA : boundary.outletA;
  const centerB = inlet ? boundary.inletB : boundary.outletB;
  const radiusA = (inlet ? boundary.inletRadiusA : boundary.outletRadiusA) ?? 0.18;
  const radiusB = (inlet ? boundary.inletRadiusB : boundary.outletRadiusB) ?? 0.18;
  const points: [number, number, number][] = [];
  for (let a = 0; a < aMax; a++) for (let b = 0; b < bMax; b++) {
    if (centerA != null && centerB != null) {
      const da = Math.abs((a + 0.5) / aMax - centerA) / radiusA;
      const db = Math.abs((b + 0.5) / bMax - centerB) / radiusB;
      if (rectangular ? Math.max(da, db) > 1 : da ** 2 + db ** 2 > 1) continue;
    }
    let x = axis === 'x' ? plane : a;
    const y = axis === 'y' ? plane : axis === 'x' ? a : b;
    const z = axis === 'z' ? plane : b;
    const offset = (z * ny + y) * nx;
    if (axis === 'x') {
      const inward = atMin ? 1 : -1;
      while (x >= 0 && x < nx && solid[offset + x]) x += inward;
    }
    // The first chamber cell is the wall face. A fixture can close it, but must not move the port inward.
    if (x >= 0 && x < nx && !solid[offset + x] && solidFraction?.[offset + x] !== 255) points.push([x, y, z]);
  }
  return points;
}

export function boundaryPorts(grid: Parameters<typeof boundaryCoordinates>[0], boundary: FlowBoundary) {
  return { inlet: boundaryCoordinates(grid, boundary, true), outlet: boundaryCoordinates(grid, boundary, false) };
}

export interface FlowResult {
  nx: number; ny: number; nz: number;
  velocity: Float32Array;
  density: Float32Array;
  solid: Uint8Array;
  porous: Uint8Array;
  iterations: number;
  massImbalance: number;
}

function equilibrium(rho: number, ux: number, uy: number, uz: number, q: number): number {
  const [cx, cy, cz] = DIRECTIONS[q];
  const cu = 3 * (cx * ux + cy * uy + cz * uz);
  const uu = 1.5 * (ux * ux + uy * uy + uz * uz);
  return WEIGHTS[q] * rho * (1 + cu + 0.5 * cu * cu - uu);
}

export class LatticeBoltzmannFlow {
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
  readonly solid: Uint8Array;
  readonly porous: Uint8Array;
  readonly solidFraction?: Uint8Array;
  private drag: Float32Array;
  private distributions: Float32Array;
  private next: Float32Array;
  readonly velocity: Float32Array;
  readonly density: Float32Array;
  iterations = 0;

  constructor(nx: number, ny: number, nz: number, solid: Uint8Array, porous: Uint8Array,
    solidFraction?: Uint8Array, drag?: Float32Array) {
    if (solid.length !== nx * ny * nz || porous.length !== solid.length) throw new Error(t('physics.flowMaskSize'));
    this.nx = nx; this.ny = ny; this.nz = nz;
    this.solid = solid; this.porous = porous;
    this.solidFraction = solidFraction;
    this.drag = drag ?? new Float32Array(solid.length);
    if (!drag) for (let cell = 0; cell < solid.length; cell++) {
      const obstacle = solidFraction?.[cell] ?? 0;
      this.drag[cell] = porous[cell] / 255 * 0.35 + obstacle / 255 * 1.8;
    }
    const count = nx * ny * nz * Q;
    this.distributions = new Float32Array(count);
    this.next = new Float32Array(count);
    this.velocity = new Float32Array(nx * ny * nz * 3);
    this.density = new Float32Array(nx * ny * nz).fill(1);
    for (let cell = 0; cell < nx * ny * nz; cell++) {
      for (let q = 0; q < Q; q++) this.distributions[cell * Q + q] = equilibrium(1, 0, 0, 0, q);
    }
  }

  cellIndex(x: number, y: number, z: number): number { return (z * this.ny + y) * this.nx + x; }

  private equilibriumAt(cell: number, rho: number, ux: number, uy: number, uz: number): void {
    for (let q = 0; q < Q; q++) this.distributions[cell * Q + q] = equilibrium(rho, ux, uy, uz, q);
  }

  applyBoundary(boundary: FlowBoundary, ports = boundaryPorts(this, boundary)): void {
    const { inlet, outlet } = ports;
    const sign = boundary.inletAt === 'min' ? 1 : -1;
    // Faces normal to the same axis have equal area. The smaller opening limits flow
    // so even a single-cell port stays within the same lattice-speed limit.
    const flux = sign * boundary.inletVelocity * Math.min(inlet.length, outlet.length);
    for (const points of [inlet, outlet]) {
      const speed = flux / Math.max(1, points.length);
      const ux = boundary.axis === 'x' ? speed : 0;
      const uy = boundary.axis === 'y' ? speed : 0;
      const uz = boundary.axis === 'z' ? speed : 0;
      for (const [x, y, z] of points) {
        const cell = this.cellIndex(x, y, z);
        this.equilibriumAt(cell, 1, ux, uy, uz);
        this.density[cell] = 1;
        this.velocity[cell * 3] = ux;
        this.velocity[cell * 3 + 1] = uy;
        this.velocity[cell * 3 + 2] = uz;
      }
    }
  }

  step(omega = 1.35): void {
    const { nx, ny, nz } = this;
    this.next.fill(0);
    for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
      const cell = this.cellIndex(x, y, z);
      if (this.solid[cell]) continue;
      const base = cell * Q;
      let rho = 0; let mx = 0; let my = 0; let mz = 0;
      for (let q = 0; q < Q; q++) {
        const value = this.distributions[base + q];
        const [cx, cy, cz] = DIRECTIONS[q];
        rho += value; mx += value * cx; my += value * cy; mz += value * cz;
      }
      rho = Math.max(rho, 1e-9);
      const damp = 1 / (1 + this.drag[cell]);
      const ux = mx / rho * damp;
      const uy = my / rho * damp;
      const uz = mz / rho * damp;
      this.density[cell] = rho;
      this.velocity[cell * 3] = ux;
      this.velocity[cell * 3 + 1] = uy;
      this.velocity[cell * 3 + 2] = uz;
      for (let q = 0; q < Q; q++) {
        const value = this.distributions[base + q];
        const collided = value + omega * (equilibrium(rho, ux, uy, uz, q) - value);
        const [cx, cy, cz] = DIRECTIONS[q];
        const tx = x + cx; const ty = y + cy; const tz = z + cz;
        if (tx < 0 || tx >= nx || ty < 0 || ty >= ny || tz < 0 || tz >= nz) {
          this.next[base + OPPOSITE[q]] += collided;
          continue;
        }
        const target = this.cellIndex(tx, ty, tz);
        if (this.solid[target]) this.next[base + OPPOSITE[q]] += collided;
        else this.next[target * Q + q] += collided;
      }
    }
    const swap = this.distributions;
    this.distributions = this.next;
    this.next = swap;
    this.iterations++;
  }

  result(boundary: FlowBoundary, ports = boundaryPorts(this, boundary)): FlowResult {
    const component = { x: 0, y: 1, z: 2 }[boundary.axis];
    const fluxAt = (points: ReturnType<typeof boundaryCoordinates>) => Math.abs(points.reduce((total, [x, y, z]) => {
      const cell = this.cellIndex(x, y, z);
      return total + this.density[cell] * this.velocity[cell * 3 + component];
    }, 0));
    const inlet = fluxAt(ports.inlet);
    const outlet = fluxAt(ports.outlet);
    return { nx: this.nx, ny: this.ny, nz: this.nz, velocity: this.velocity, density: this.density,
      solid: this.solid, porous: this.porous, iterations: this.iterations,
      massImbalance: inlet > 1e-12 ? Math.abs(inlet - outlet) / inlet : 0 };
  }
}
