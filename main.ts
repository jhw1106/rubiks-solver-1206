// Rubik's Cube solver for make.fun's rubiks-cube-solver-01-run-20261206.
//
// My own implementation of Herbert Kociemba's two-phase algorithm, written
// for this entry from the algorithm's published description: phase 1 drives
// the cube into the subgroup <U, D, R2, F2, L2, B2> with an IDA* search over
// the edge-orientation, corner-orientation and UD-slice coordinates, guided
// by breadth-first pruning tables; phase 2 finishes inside that subgroup
// over the corner, UD-edge and slice-edge permutation coordinates. The whole
// search is budgeted by nodes, never by the wall clock, so two runs of the
// program write the same bytes. Node 22 runs this file as-is: plain
// JavaScript in a .ts file (erasable syntax only), Node's built-in modules
// only, no network, nothing read outside /input and /bot.
//
// Scoring note: a cube scrambled in L moves has par L - 2 (14..16), and a
// solution of M moves earns 200 + 800 * min(1, par / M)^2 of 1,000 points,
// so shorter is worth chasing: this solver first finds any solution of at
// most 24 moves, then keeps looking for a shorter one while its node
// budget for the cube lasts.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ------------------------------------------------------------------ cube
//
// A cube is four arrays: cp/co for the 8 corners, ep/eo for the 12 edges.
// Corner slots: 0 URF, 1 UFL, 2 ULB, 3 UBR, 4 DFR, 5 DLF, 6 DBL, 7 DRB.
// Edge slots: 0 UR, 1 UF, 2 UL, 3 UB, 4 DR, 5 DF, 6 DL, 7 DB, 8 FR, 9 FL,
// 10 BL, 11 BR. cp[i] / ep[i] name the cubie sitting in slot i; co[i] is
// 0..2, eo[i] is 0..1. A clockwise quarter turn of face f sends slot i to
// the cubie that was in slot P[f][i], adding the orientation O[f][i].

const FACE_LETTER = 'URFDLB';

// One clockwise quarter turn of each face, in face order U, R, F, D, L, B.
const TURN_CP = [
  [3, 0, 1, 2, 4, 5, 6, 7],
  [4, 1, 2, 0, 7, 5, 6, 3],
  [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4],
  [0, 2, 6, 3, 4, 1, 5, 7],
  [0, 1, 3, 7, 4, 5, 2, 6],
];
const TURN_CO = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const TURN_EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11],
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11],
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const TURN_EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

// A move is face * 3 + power: power 0 quarter turn, 1 half turn,
// 2 counter-quarter. 18 moves in all.
const moveFace = (m) => (m / 3) | 0;
const moveName = (m) => FACE_LETTER[(m / 3) | 0] + ['', '2', "'"][m % 3];

// The facelet string is Kociemba's: faces U, R, F, D, L, B, nine facelets
// each, read row by row as the face is seen from outside. Facelet index
// is face * 9 + (number - 1). f() below builds those indices.
const fidx = (face, n) => 9 * FACE_LETTER.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [fidx('U', 9), fidx('R', 1), fidx('F', 3)],
  [fidx('U', 7), fidx('F', 1), fidx('L', 3)],
  [fidx('U', 1), fidx('L', 1), fidx('B', 3)],
  [fidx('U', 3), fidx('B', 1), fidx('R', 3)],
  [fidx('D', 3), fidx('F', 9), fidx('R', 7)],
  [fidx('D', 1), fidx('L', 9), fidx('F', 7)],
  [fidx('D', 7), fidx('B', 9), fidx('L', 7)],
  [fidx('D', 9), fidx('R', 9), fidx('B', 7)],
];
const EDGE_FACELET = [
  [fidx('U', 6), fidx('R', 2)],
  [fidx('U', 8), fidx('F', 2)],
  [fidx('U', 4), fidx('L', 2)],
  [fidx('U', 2), fidx('B', 2)],
  [fidx('D', 6), fidx('R', 8)],
  [fidx('D', 2), fidx('F', 8)],
  [fidx('D', 4), fidx('L', 8)],
  [fidx('D', 8), fidx('B', 8)],
  [fidx('F', 6), fidx('R', 4)],
  [fidx('F', 4), fidx('L', 6)],
  [fidx('B', 6), fidx('L', 4)],
  [fidx('B', 4), fidx('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// A fresh solved cube, as four plain arrays.
function solvedCube() {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

// One clockwise quarter turn of face f, applied in place.
function quarterTurn(c, f) {
  const pcp = TURN_CP[f], pco = TURN_CO[f], pep = TURN_EP[f], peo = TURN_EO[f];
  const ocp = c.cp, oco = c.co, oep = c.ep, oeo = c.eo;
  const ncp = new Array(8), nco = new Array(8);
  const nep = new Array(12), neo = new Array(12);
  for (let i = 0; i < 8; i++) {
    ncp[i] = ocp[pcp[i]];
    nco[i] = (oco[pcp[i]] + pco[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    nep[i] = oep[pep[i]];
    neo[i] = (oeo[pep[i]] + peo[i]) % 2;
  }
  c.cp = ncp; c.co = nco; c.ep = nep; c.eo = neo;
}

// Move m (0..17) applied in place: the face turn repeated power + 1 times.
function applyMove(c, m) {
  const times = (m % 3) + 1;
  const face = (m / 3) | 0;
  for (let k = 0; k < times; k++) quarterTurn(c, face);
}

function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// Parse a 54-letter facelet string into cubie form. A corner slot's three
// facelets, read in the slot's order, name the cubie there up to rotation;
// the rotation that lines the colours up with the cubie's own order is
// the orientation. An edge slot's two facelets name the edge and its flip.
function cubeFromFacelets(s) {
  const c = solvedCube();
  for (let i = 0; i < 8; i++) {
    const a = s[CORNER_FACELET[i][0]];
    const b = s[CORNER_FACELET[i][1]];
    const d = s[CORNER_FACELET[i][2]];
    let placed = false;
    for (let j = 0; j < 8 && !placed; j++) {
      const col = CORNER_COLOR[j];
      for (let ori = 0; ori < 3; ori++) {
        if (col[ori] === a && col[(ori + 1) % 3] === b && col[(ori + 2) % 3] === d) {
          c.cp[i] = j;
          // The U/D colour of the cubie sits at facelet (ori + co) % 3 of
          // the slot in toFacelets order, so ori is (-co) mod 3 here.
          c.co[i] = (3 - ori) % 3;
          placed = true;
          break;
        }
      }
    }
    if (!placed) return null;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    const col = a + b;
    const rev = b + a;
    let placed = false;
    for (let j = 0; j < 12; j++) {
      if (EDGE_COLOR[j] === col) { c.ep[i] = j; c.eo[i] = 0; placed = true; break; }
      if (EDGE_COLOR[j] === rev) { c.ep[i] = j; c.eo[i] = 1; placed = true; break; }
    }
    if (!placed) return null;
  }
  return c;
}

// ------------------------------------------------------- coordinates
//
// Phase 1 works in three coordinates: corner twist (2187), edge flip
// (2048) and the UD-slice coordinate (495: which 4 of the 12 edge slots
// hold slice edges, and in what order). Phase 2 works in corner
// permutation (40320), UD-edge permutation (40320) and slice-edge
// permutation (24). Each coordinate has a move table built by decoding
// the coordinate into cubies, turning the face, and encoding again.

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880];
const N_TWIST = 2187, N_FLIP = 2048, N_SLICE = 495;
const N_CPERM = 40320, N_UDPERM = 40320, N_SPERM = 24;

// Binomial coefficients up to 12.
const CNK = (() => {
  const t = [];
  for (let n = 0; n <= 12; n++) {
    t[n] = [];
    for (let k = 0; k <= 12; k++) {
      if (k === 0 || k === n) t[n][k] = 1;
      else if (k > n) t[n][k] = 0;
      else t[n][k] = t[n - 1][k - 1] + t[n - 1][k];
    }
  }
  return t;
})();
const cnk = (n, k) => (n < 0 || k < 0 || k > n ? 0 : CNK[n][k]);

// Factorial rank of a permutation of 0..n-1, and its inverse.
function permRank(a) {
  const n = a.length;
  let r = 0;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (a[j] < a[i]) smaller++;
    r += smaller * FACT[n - 1 - i];
  }
  return r;
}
function permUnrank(r, n, out) {
  const pool = [];
  for (let i = 0; i < n; i++) pool.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (r / f) | 0;
    r -= q * f;
    out[i] = pool.splice(q, 1)[0];
  }
}

// Twist: co[0..6] in base 3; co[7] follows from the twist sum being 0.
function twistOf(co) {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + co[i];
  return t;
}
function twistToCo(t, co) {
  let sum = 0;
  for (let i = 0; i < 7; i++) { co[i] = t % 3; sum += co[i]; t = (t / 3) | 0; }
  co[7] = (3 - (sum % 3)) % 3;
}

// Flip: eo[0..10] in base 2; eo[11] follows from the flip sum being even.
function flipOf(eo) {
  let f = 0;
  for (let i = 10; i >= 0; i--) f = f * 2 + eo[i];
  return f;
}
function flipToEo(f, eo) {
  let sum = 0;
  for (let i = 0; i < 11; i++) { eo[i] = f & 1; sum += eo[i]; f >>= 1; }
  eo[11] = sum % 2;
}

// UD-slice coordinate: the sorted positions p0 < p1 < p2 < p3 of the four
// slice edges (ep 8..11) among the 12 edge slots give a combination rank
// 0..494. The order of the slice edges among those slots is not part of
// this coordinate: phase 1 only needs to know which slots hold slice
// edges, so the coordinate has 495 values. The rank is flipped so the
// solved cube — slice edges in slots 8, 9, 10, 11 — is coordinate 0,
// which is also the origin the pruning tables grow from.
function sliceOf(ep) {
  const pos = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  const comb = cnk(pos[0], 1) + cnk(pos[1], 2) + cnk(pos[2], 3) + cnk(pos[3], 4);
  return 494 - comb;
}
function sliceToEp(s, ep) {
  // Unrank the combination: the largest p3 with C(p3,4) <= 494 - s.
  const pos = [0, 0, 0, 0];
  let rest = 494 - s;
  for (let k = 3; k >= 0; k--) {
    let p = k;
    while (cnk(p + 1, k + 1) <= rest) p++;
    pos[k] = p;
    rest -= cnk(p, k + 1);
  }
  // Place the slice edges in fixed order; fill the rest with UD edges.
  for (let i = 0; i < 12; i++) ep[i] = -1;
  for (let k = 0; k < 4; k++) ep[pos[k]] = 8 + k;
  let next = 0;
  for (let i = 0; i < 12; i++) if (ep[i] === -1) ep[i] = next++;
}

// Corner permutation: factorial rank of cp. UD-edge permutation: factorial
// rank of the eight UD edges (ep 0..7) as they sit in slots 0..7. Slice
// permutation: factorial rank of the four slice edges as they sit in
// slots 8..11.
function cpermOf(cp) { return permRank(cp); }
function cpermToCp(r, cp) { permUnrank(r, 8, cp); }
function udpermOf(ep) { return permRank(ep.slice(0, 8)); }
function udpermToEp(r, ep) {
  const a = new Array(8);
  permUnrank(r, 8, a);
  for (let i = 0; i < 8; i++) ep[i] = a[i];
}
function spermOf(ep) {
  return permRank([ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8]);
}
function spermToEp(r, ep) {
  const a = new Array(4);
  permUnrank(r, 4, a);
  for (let i = 0; i < 4; i++) ep[8 + i] = a[i] + 8;
}

// Apply one quarter turn of face f to plain orientation/permutation
// arrays, the same rule quarterTurn uses, but on the arrays given.
function turnCpCp(cp, f) {
  const p = TURN_CP[f];
  const old = cp.slice();
  for (let i = 0; i < 8; i++) cp[i] = old[p[i]];
}
function turnEp(ep, f) {
  const p = TURN_EP[f];
  const old = ep.slice();
  for (let i = 0; i < 12; i++) ep[i] = old[p[i]];
}

// Move tables. Each is a flat Int32Array indexed [coord * nMoves + move].
// Phase 1 tables cover all 18 moves; phase 2 tables cover the 10 moves
// of the subgroup <U, D, R2, F2, L2, B2>: U, U2, U', D, D2, D', R2, L2,
// F2, B2, i.e. move numbers 0, 1, 2, 9, 10, 11, 4, 7, 13, 16.
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];
const P2_FACE = P2_MOVES.map(moveFace);

function buildMoveTables() {
  const tw = new Int32Array(N_TWIST * 18);
  const fl = new Int32Array(N_FLIP * 18);
  const sl = new Int32Array(N_SLICE * 18);
  const co = new Array(8), eo = new Array(12), ep = new Array(12);
  for (let t = 0; t < N_TWIST; t++) {
    twistToCo(t, co);
    for (let m = 0; m < 18; m++) {
      const c2 = co.slice();
      const times = (m % 3) + 1, face = (m / 3) | 0;
      for (let k = 0; k < times; k++) {
        const oc = c2.slice();
        const p = TURN_CP[face], o = TURN_CO[face];
        for (let i = 0; i < 8; i++) c2[i] = (oc[p[i]] + o[i]) % 3;
        // cp is untouched here only because twist does not need it; the
        // orientation update above is the whole twist move.
      }
      tw[t * 18 + m] = twistOf(c2);
    }
  }
  for (let f = 0; f < N_FLIP; f++) {
    flipToEo(f, eo);
    for (let m = 0; m < 18; m++) {
      const e2 = eo.slice();
      const times = (m % 3) + 1, face = (m / 3) | 0;
      for (let k = 0; k < times; k++) {
        const oe = e2.slice();
        const p = TURN_EP[face], o = TURN_EO[face];
        for (let i = 0; i < 12; i++) e2[i] = (oe[p[i]] + o[i]) % 2;
      }
      fl[f * 18 + m] = flipOf(e2);
    }
  }
  for (let s = 0; s < N_SLICE; s++) {
    sliceToEp(s, ep);
    // Fill the non-slice slots with the UD edges in order; only which
    // slots hold slice edges matters for this coordinate, so any fixed
    // filling of the rest decodes and re-encodes consistently.
    {
      let next = 0;
      for (let i = 0; i < 12; i++) if (ep[i] === -1) ep[i] = next++;
    }
    for (let m = 0; m < 18; m++) {
      const e2 = ep.slice();
      const times = (m % 3) + 1, face = (m / 3) | 0;
      for (let k = 0; k < times; k++) turnEp(e2, face);
      sl[s * 18 + m] = sliceOf(e2);
    }
  }
  const cp = new Int32Array(N_CPERM * 10);
  const ud = new Int32Array(N_UDPERM * 10);
  const se = new Int32Array(N_SPERM * 10);
  const cpa = new Array(8), epa = new Array(12);
  for (let r = 0; r < N_CPERM; r++) {
    cpermToCp(r, cpa);
    for (let mi = 0; mi < 10; mi++) {
      const m = P2_MOVES[mi];
      const c2 = cpa.slice();
      const times = (m % 3) + 1, face = (m / 3) | 0;
      for (let k = 0; k < times; k++) turnCpCp(c2, face);
      cp[r * 10 + mi] = permRank(c2);
    }
  }
  for (let r = 0; r < N_UDPERM; r++) {
    udpermToEp(r, epa);
    for (let i = 8; i < 12; i++) epa[i] = i; // slice edges stay put
    for (let mi = 0; mi < 10; mi++) {
      const m = P2_MOVES[mi];
      const e2 = epa.slice();
      const times = (m % 3) + 1, face = (m / 3) | 0;
      for (let k = 0; k < times; k++) turnEp(e2, face);
      ud[r * 10 + mi] = permRank(e2.slice(0, 8));
    }
  }
  for (let r = 0; r < N_SPERM; r++) {
    spermToEp(r, epa);
    for (let i = 0; i < 8; i++) epa[i] = i; // UD edges stay put
    for (let mi = 0; mi < 10; mi++) {
      const m = P2_MOVES[mi];
      const e2 = epa.slice();
      const times = (m % 3) + 1, face = (m / 3) | 0;
      for (let k = 0; k < times; k++) turnEp(e2, face);
      se[r * 10 + mi] = permRank([e2[8] - 8, e2[9] - 8, e2[10] - 8, e2[11] - 8]);
    }
  }
  return { tw, fl, sl, cp, ud, se };
}

// ------------------------------------------------------- pruning tables
//
// Four breadth-first tables, each an Int8Array of exact distances in a
// projection of the cube: (slice, twist), (slice, flip), (corner perm,
// slice perm) and (UD-edge perm, slice perm). A table entry is a lower
// bound on the moves still needed, so the search uses the max of the two
// tables that apply to its phase. Built once at startup; the sizes are
// about 1.1M, 1.0M, 1.0M and 1.0M bytes.

// BFS over a product of two coordinates. next1[a][m] and next2[b][m] are
// the move tables; size is n1 * n2, indexed a * n2 + b.
function buildPrune(n1, n2, next1, next2, moves) {
  const size = n1 * n2;
  const table = new Int8Array(size).fill(-1);
  const queue = new Int32Array(size);
  table[0] = 0;
  queue[0] = 0;
  let head = 0, tail = 1;
  const nm = moves.length;
  while (head < tail) {
    const s = queue[head++];
    const d = table[s];
    const a = (s / n2) | 0, b = s % n2;
    const base1 = a * nm, base2 = b * nm;
    for (let mi = 0; mi < nm; mi++) {
      const ns = next1[base1 + mi] * n2 + next2[base2 + mi];
      if (table[ns] === -1) {
        table[ns] = d + 1;
        queue[tail++] = ns;
      }
    }
  }
  return table;
}

function buildPruningTables(M) {
  const all18 = [];
  for (let m = 0; m < 18; m++) all18.push(m);
  const p2 = [];
  for (let mi = 0; mi < 10; mi++) p2.push(mi);
  // (slice, twist): next1 indexes by slice with 18 moves, next2 by twist.
  const sliceTwist = buildPrune(N_SLICE, N_TWIST, M.sl, M.tw, all18);
  const sliceFlip = buildPrune(N_SLICE, N_FLIP, M.sl, M.fl, all18);
  const cornerSlice = buildPrune(N_CPERM, N_SPERM, M.cp, M.se, p2);
  const udSlice = buildPrune(N_UDPERM, N_SPERM, M.ud, M.se, p2);
  return { sliceTwist, sliceFlip, cornerSlice, udSlice };
}

// ------------------------------------------------------- search
//
// Node budgets, never the clock: the whole run may spend this many
// search nodes, each cube this many, so the answer is a pure function
// of the input. A cube that spends its budget keeps the best solution
// found for it so far.
const NODE_BUDGET_TOTAL = 120000000;
const NODE_BUDGET_PER_CUBE = 30000000;

let M = null; // move tables
let P = null; // pruning tables
let nodes = 0; // nodes spent in the current cube
let nodeLimit = 0; // nodes allowed for the current cube
let aborted = false; // node budget spent
let stopLeaves = false; // leaf cap for this phase-1 pass spent
let leavesTried = 0;
let leafCap = 0;
let phase2Limit = 0; // longest phase 2 allowed in this pass
let p1Path = new Array(14);
let p2Path = new Array(24);
let bestMoves = null; // best solution found for the current cube
let attemptMoves = null; // solution found by the attempt now running

function heuristic1(tw, fl, s1) {
  const a = P.sliceTwist[s1 * N_TWIST + tw];
  const b = P.sliceFlip[s1 * N_FLIP + fl];
  return a > b ? a : b;
}
function heuristic2(cp, ud, se) {
  const a = P.cornerSlice[cp * N_SPERM + se];
  const b = P.udSlice[ud * N_SPERM + se];
  return a > b ? a : b;
}

// Phase 2 depth-first search to exactly maxDepth moves, from the
// subgroup coordinates given. Records the solution in attemptMoves.
function phase2(depth, maxDepth, cp, ud, se, lastFace) {
  if (attemptMoves !== null) return true;
  if (++nodes > nodeLimit) { aborted = true; return false; }
  if (depth === maxDepth) {
    if (cp === 0 && ud === 0 && se === 0) {
      attemptMoves = p1Path.slice(0, p1Len).concat(p2Path.slice(0, maxDepth));
      return true;
    }
    return false;
  }
  if (heuristic2(cp, ud, se) > maxDepth - depth) return false;
  for (let mi = 0; mi < 10; mi++) {
    const face = P2_FACE[mi];
    if (face === lastFace) continue;
    p2Path[depth] = P2_MOVES[mi];
    if (phase2(depth + 1, maxDepth,
      M.cp[cp * 10 + mi], M.ud[ud * 10 + mi], M.se[se * 10 + mi], face)) return true;
    if (aborted || attemptMoves !== null) return false;
  }
  return false;
}

// Phase 2 by iterative deepening: the shortest completion of this
// phase-1 leaf, up to phase2Limit moves.
function tryPhase2(cp, ud, se, lastFace) {
  const h = heuristic2(cp, ud, se);
  for (let d = h; d <= phase2Limit; d++) {
    if (phase2(0, d, cp, ud, se, lastFace)) return true;
    if (aborted) return false;
  }
  return false;
}

let p1Len = 0;
let currentCube = null;
const leafTmp = [0, 0, 0];

// Phase 1 depth-first search to exactly maxDepth moves. At a leaf inside
// the subgroup, phase 2 is tried; a failed phase 2 means the search
// carries on to the next phase-1 leaf, up to leafCap leaves.
function phase1(depth, maxDepth, tw, fl, s1, lastFace) {
  if (attemptMoves !== null || stopLeaves) return false;
  if (++nodes > nodeLimit) { aborted = true; return false; }
  if (depth === maxDepth) {
    if (tw === 0 && fl === 0 && s1 === 0) {
      leavesTried++;
      if (leavesTried >= leafCap) stopLeaves = true;
      // The leaf's phase-2 coordinates come from replaying the
      // phase-1 path on the cube; the path is at most 12 moves.
      phase1LeafCoords(currentCube, leafTmp);
      return tryPhase2(leafTmp[0], leafTmp[1], leafTmp[2], lastFace);
    }
    return false;
  }
  if (heuristic1(tw, fl, s1) > maxDepth - depth) return false;
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (face === lastFace) continue;
    p1Path[depth] = m;
    if (phase1(depth + 1, maxDepth,
      M.tw[tw * 18 + m], M.fl[fl * 18 + m], M.sl[s1 * 18 + m], face)) return true;
    if (aborted || attemptMoves !== null || stopLeaves) return false;
  }
  return false;
}

// Solve one cube. Pass 1 finds any solution of at most 24 moves — a
// solution in hand beats a shorter one never found. Pass 2 then chases
// shorter totals, one move at a time, while the cube's node budget
// lasts. Returns the move list, or null when nothing was found.
function solveCube(cube, budgetLeft) {
  const tw0 = twistOf(cube.co);
  const fl0 = flipOf(cube.eo);
  const s10 = sliceOf(cube.ep);
  const h1 = heuristic1(tw0, fl0, s10);

  nodes = 0;
  nodeLimit = Math.min(NODE_BUDGET_PER_CUBE, budgetLeft);
  aborted = false;
  bestMoves = null;
  currentCube = cube;

  // Pass 1: any solution of at most 24 moves. The leaf cap is high on
  // purpose: consecutive phase-1 leaves share long prefixes, so their
  // phase-2 distances are correlated, and a low cap can stop the search
  // in a patch of leaves that all need long completions. The node
  // budget, not the cap, is what bounds this pass.
  for (let d1 = h1; d1 <= 12 && bestMoves === null && !aborted; d1++) {
    p1Len = d1;
    leavesTried = 0;
    leafCap = 2000;
    stopLeaves = false;
    phase2Limit = 24 - d1;
    attemptMoves = null;
    phase1(0, d1, tw0, fl0, s10, -1);
    if (attemptMoves !== null) bestMoves = attemptMoves;
  }
  // Pass 2: shorter, while budget remains.
  while (bestMoves !== null && bestMoves.length > 19 && !aborted) {
    const target = bestMoves.length - 1;
    const before = bestMoves.length;
    for (let d1 = h1; d1 <= 12 && bestMoves.length === before && !aborted; d1++) {
      p1Len = d1;
      leavesTried = 0;
      leafCap = 2000;
      stopLeaves = false;
      phase2Limit = target - d1;
      if (phase2Limit < 0) continue;
      attemptMoves = null;
      phase1(0, d1, tw0, fl0, s10, -1);
      if (attemptMoves !== null) bestMoves = attemptMoves;
    }
    if (bestMoves.length === before) break; // target unreachable
  }
  return bestMoves;
}

// The phase-1 leaf's phase-2 coordinates: replay the phase-1 path on a
// copy of the cube and read its coordinates off. Called from phase1 at
// each subgroup leaf; p1Path holds the path, p1Len its length.
function phase1LeafCoords(cube, out) {
  const c = {
    cp: cube.cp.slice(), co: cube.co.slice(),
    ep: cube.ep.slice(), eo: cube.eo.slice(),
  };
  for (let i = 0; i < p1Len; i++) applyMove(c, p1Path[i]);
  out[0] = cpermOf(c.cp);
  out[1] = udpermOf(c.ep);
  out[2] = spermOf(c.ep);
  return out;
}

// ------------------------------------------------------- main
//
// Reads /input/<id>/cube.txt for every instance id, solves each cube,
// and writes /output/<id>/solution.txt. The total node budget is shared
// across the set, in instance order, so a run's answers depend only on
// its input.

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  M = buildMoveTables();
  P = buildPruningTables(M);
  let budgetLeft = NODE_BUDGET_TOTAL;
  for (const id of readdirSync(I).sort()) {
    const text = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
    const cube = cubeFromFacelets(text);
    let moves = [];
    if (cube !== null) {
      const found = solveCube(cube, budgetLeft);
      budgetLeft -= nodes;
      if (found !== null) moves = found;
      process.stderr.write(`${id}: ${moves.length} moves, ${nodes} nodes\n`);
    } else {
      process.stderr.write(`${id}: no cube\n`);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
  }
}

main();
