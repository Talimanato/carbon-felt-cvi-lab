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
  private drag: Float32Array;
  private distributions: Float32Array;
  private next: Float32Array;
  readonly velocity: Float32Array;
  readonly density: Float32Array;
  iterations = 0;

  constructor(nx: number, ny: number, nz: number, solid: Uint8Array, porous: Uint8Array, solidFraction?: Uint8Array, drag?: Float32Array) {
    if (solid.length !== nx * ny * nz || porous.length !== solid.length) throw new Error('流场网格标签尺寸不一致');
    this.nx = nx; this.ny = ny; this.nz = nz;
    this.solid = solid; this.porous = porous;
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

  applyBoundary(boundary: FlowBoundary): void {
    const axisSize = { x: this.nx, y: this.ny, z: this.nz }[boundary.axis];
    const inletPlane = boundary.inletAt === 'min' ? 0 : axisSize - 1;
    const outletPlane = boundary.inletAt === 'min' ? axisSize - 1 : 0;
    const sign = boundary.inletAt === 'min' ? 1 : -1;
    // Wind-tunnel boundary: both planes carry the same directed velocity. This simple
    // continuation boundary avoids reflecting the outlet plane back into a closed cavity.
    for (const plane of [inletPlane, outletPlane]) {
      const isInlet = plane === inletPlane;
      const aMax = boundary.axis === 'x' ? this.ny : this.nx;
      const bMax = boundary.axis === 'z' ? this.ny : this.nz;
      const centerA = isInlet ? boundary.inletA : boundary.outletA;
      const centerB = isInlet ? boundary.inletB : boundary.outletB;
      const radiusA = isInlet ? boundary.inletRadiusA : boundary.outletRadiusA;
      const radiusB = isInlet ? boundary.inletRadiusB : boundary.outletRadiusB;
      for (let a = 0; a < aMax; a++) {
        for (let b = 0; b < bMax; b++) {
          if (centerA != null && centerB != null) {
            const fa = aMax > 1 ? a / (aMax - 1) : 0.5;
            const fb = bMax > 1 ? b / (bMax - 1) : 0.5;
            const ra = Math.max(radiusA ?? 0.18, 1 / Math.max(aMax - 1, 1));
            const rb = Math.max(radiusB ?? 0.18, 1 / Math.max(bMax - 1, 1));
            if (((fa - centerA) / ra) ** 2 + ((fb - centerB) / rb) ** 2 > 1) continue;
          }
          let x = boundary.axis === 'x' ? plane : a;
          const y = boundary.axis === 'y' ? plane : (boundary.axis === 'x' ? a : b);
          const z = boundary.axis === 'z' ? plane : b;
          if (boundary.axis === 'x') {
            const indices = Array.from({ length: this.nx }, (_, i) => isInlet ? i : this.nx - 1 - i);
            x = indices.find(ix => !this.solid[this.cellIndex(ix, y, z)]) ?? plane;
          }
          const cell = this.cellIndex(x, y, z);
          if (this.solid[cell]) continue;
          const ux = boundary.axis === 'x' ? sign * boundary.inletVelocity : 0;
          const uy = boundary.axis === 'y' ? sign * boundary.inletVelocity : 0;
          const uz = boundary.axis === 'z' ? sign * boundary.inletVelocity : 0;
          this.equilibriumAt(cell, 1, ux, uy, uz);
        }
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

  result(boundary: FlowBoundary): FlowResult {
    let inlet = 0; let outlet = 0;
    const axisSize = { x: this.nx, y: this.ny, z: this.nz }[boundary.axis];
    const inletPlane = boundary.inletAt === 'min' ? 0 : axisSize - 1;
    const outletPlane = boundary.inletAt === 'min' ? axisSize - 1 : 0;
    const fluxAt = (plane: number): number => {
      let total = 0;
      for (let a = 0; a < (boundary.axis === 'x' ? this.ny : this.nx); a++) {
        for (let b = 0; b < (boundary.axis === 'z' ? this.ny : this.nz); b++) {
          let x = boundary.axis === 'x' ? plane : a;
          const y = boundary.axis === 'y' ? plane : (boundary.axis === 'x' ? a : b);
          const z = boundary.axis === 'z' ? plane : b;
          if (boundary.axis === 'x') {
            const inward = plane === 0 ? 1 : -1;
            while (x >= 0 && x < this.nx && this.solid[this.cellIndex(x, y, z)]) x += inward;
          }
          if (x < 0 || x >= this.nx) continue;
          const cell = this.cellIndex(x, y, z);
          if (!this.solid[cell]) total += this.velocity[cell * 3 + { x: 0, y: 1, z: 2 }[boundary.axis]];
        }
      }
      return total;
    };
    inlet = Math.abs(fluxAt(inletPlane));
    outlet = Math.abs(fluxAt(outletPlane));
    return { nx: this.nx, ny: this.ny, nz: this.nz, velocity: this.velocity, density: this.density,
      solid: this.solid, porous: this.porous, iterations: this.iterations,
      massImbalance: inlet > 1e-12 ? Math.abs(inlet - outlet) / inlet : 0 };
  }
}
