/**
 * FieldLens Signature 3D Visual Specimen Engine
 * Zero-dependency WebGL + GLSL particle & contour sculpture.
 * Morphs smoothly between 4 original mathematical specimens:
 *   0 — Avian Feather (curved rachis + asymmetric arched barbs)
 *   1 — Botanical Leaf (cambered lamina + midrib + dichotomous lateral veins)
 *   2 — Wing Silhouette (swept articulated flight-feather camber)
 *   3 — Visual Fragments (layered optical specimen planes)
 *
 * Includes pointer rotation/parallax, scroll-driven morphing, projected hover
 * hotspots, prefers-reduced-motion static mode, and a 2D Canvas fallback.
 */
(function () {
  "use strict";

  const reducedMotion =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function smoothstep(t) {
    const c = clamp(t, 0, 1);
    return c * c * (3 - 2 * c);
  }

  // Deterministic PRNG so specimen geometry stays crisp and reproducible
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function generateFeather(count, rand) {
    const pos = new Float32Array(count * 3);
    const tone = new Float32Array(count); // 0 = mineral-silver, 1 = lime iridescent tip
    const lines = [];
    // Central rachis spine
    const rachisPts = [];
    for (let s = 0; s <= 40; s++) {
      const u = s / 40;
      const y = (u - 0.5) * 2.55;
      const x = Math.sin(u * Math.PI * 0.92 - 0.35) * 0.24 - 0.05;
      const z = Math.sin(u * Math.PI) * 0.16 - 0.04;
      rachisPts.push([x, y, z]);
      if (s > 0) {
        lines.push(...rachisPts[s - 1], x, y, z);
      }
    }
    // Delicate barb filaments
    for (let b = 0; b < 32; b++) {
      const u = 0.12 + (b / 31) * 0.84;
      const idx = Math.min(39, Math.floor(u * 40));
      const rx = rachisPts[idx][0];
      const ry = rachisPts[idx][1];
      const rz = rachisPts[idx][2];
      const envelope = Math.sin(Math.pow(u, 0.72) * Math.PI);
      for (const side of [-1, 1]) {
        const asym = side > 0 ? 1.16 : 0.76;
        const len = envelope * 0.72 * asym;
        if (len < 0.06) continue;
        const steps = 6;
        let px = rx, py = ry, pz = rz;
        for (let k = 1; k <= steps; k++) {
          const v = k / steps;
          const nx = rx + side * v * len;
          const ny = ry + v * 0.22 * (0.65 + u * 0.65) - Math.pow(v, 2) * 0.08;
          const nz = rz + Math.sin(v * Math.PI) * 0.11 * side + (u - 0.5) * 0.08;
          if (k % 2 === 1) lines.push(px, py, pz, nx, ny, nz);
          px = nx; py = ny; pz = nz;
        }
      }
    }

    for (let i = 0; i < count; i++) {
      const r = rand();
      let x, y, z, t;
      if (r < 0.11) {
        // Dense rachis core
        const u = rand();
        y = (u - 0.5) * 2.6;
        x = Math.sin(u * Math.PI * 0.92 - 0.35) * 0.24 - 0.05 + (rand() - 0.5) * 0.025;
        z = Math.sin(u * Math.PI) * 0.16 - 0.04 + (rand() - 0.5) * 0.025;
        t = 0.22 + u * 0.28;
      } else if (r < 0.90) {
        // Asymmetric arched barbs with subtle natural gaps
        const u = 0.08 + Math.pow(rand(), 0.92) * 0.89;
        const barbQuant = Math.round(u * 46) / 46;
        const side = rand() < 0.56 ? 1 : -1;
        const asym = side > 0 ? 1.18 : 0.76;
        const env = Math.sin(Math.pow(barbQuant, 0.70) * Math.PI);
        const v = Math.pow(rand(), 0.85);
        const gapShift = Math.sin(barbQuant * 52.0) > 0.72 ? 0.055 : 0.0;
        const rx = Math.sin(barbQuant * Math.PI * 0.92 - 0.35) * 0.24 - 0.05;
        const ry = (barbQuant - 0.5) * 2.55;
        const rz = Math.sin(barbQuant * Math.PI) * 0.16 - 0.04;
        x = rx + side * v * env * 0.78 * asym;
        y = ry + v * 0.26 * (0.62 + barbQuant * 0.7) - v * v * 0.09 + gapShift * side;
        z = rz + Math.sin(v * Math.PI) * 0.13 * side + (rand() - 0.5) * 0.035;
        // Mineral lime catches the outer iridescent edge & upper vane
        t = clamp(v * 0.62 + barbQuant * 0.42 - 0.18 + (side > 0 ? 0.12 : 0.0), 0, 1);
      } else {
        // Floating microscopic dust/pollen around specimen
        const a = rand() * Math.PI * 2;
        const rad = 0.55 + rand() * 0.95;
        x = Math.cos(a) * rad * 0.95;
        y = (rand() - 0.5) * 2.8;
        z = Math.sin(a) * rad * 0.7;
        t = rand() > 0.65 ? 0.92 : 0.14;
      }
      pos[i * 3] = x;
      pos[i * 3 + 1] = y;
      pos[i * 3 + 2] = z;
      tone[i] = t;
    }
    return { pos, tone, lines: new Float32Array(lines) };
  }

  function generateLeaf(count, rand) {
    const pos = new Float32Array(count * 3);
    const tone = new Float32Array(count);
    const lines = [];
    // Midrib
    let px = 0, py = -1.28, pz = -0.05;
    for (let s = 1; s <= 32; s++) {
      const u = s / 32;
      const nx = Math.sin(u * Math.PI) * 0.10;
      const ny = (u - 0.5) * 2.48;
      const nz = Math.sin(u * Math.PI * 0.9) * 0.20 - 0.08;
      lines.push(px, py, pz, nx, ny, nz);
      px = nx; py = ny; pz = nz;
    }
    // Dichotomous lateral veins
    for (let v = 0; v < 14; v++) {
      const u = 0.14 + (v / 13) * 0.74;
      const env = Math.sin(Math.pow(u, 0.78) * Math.PI) * 0.88;
      const mx = Math.sin(u * Math.PI) * 0.10;
      const my = (u - 0.5) * 2.48;
      const mz = Math.sin(u * Math.PI * 0.9) * 0.20 - 0.08;
      for (const side of [-1, 1]) {
        const tx = mx + side * env * 0.92;
        const ty = my + 0.26 * env;
        const tz = mz - env * env * 0.26;
        lines.push(mx, my, mz, (mx + tx) * 0.52, (my + ty) * 0.48 + 0.04, (mz + tz) * 0.5 + 0.06);
        lines.push((mx + tx) * 0.52, (my + ty) * 0.48 + 0.04, (mz + tz) * 0.5 + 0.06, tx, ty, tz);
      }
    }

    for (let i = 0; i < count; i++) {
      const r = rand();
      let x, y, z, t;
      if (r < 0.12) {
        // Petiole & midrib
        const u = rand();
        y = (u - 0.5) * 2.6 - 0.06;
        x = Math.sin(Math.max(0, u) * Math.PI) * 0.10 + (rand() - 0.5) * 0.022;
        z = Math.sin(Math.max(0, u) * Math.PI * 0.9) * 0.20 - 0.08 + (rand() - 0.5) * 0.022;
        t = 0.78;
      } else if (r < 0.90) {
        const u = 0.05 + rand() * 0.92;
        const side = rand() < 0.5 ? 1 : -1;
        const serrate = 1.0 + 0.045 * Math.sin(u * 68.0);
        const env = Math.sin(Math.pow(u, 0.76) * Math.PI) * 0.88 * serrate;
        const w = Math.pow(rand(), 0.72);
        const mx = Math.sin(u * Math.PI) * 0.10;
        const my = (u - 0.5) * 2.48;
        const mz = Math.sin(u * Math.PI * 0.9) * 0.20 - 0.08;
        const isMargin = w > 0.90;
        // Attract points lightly toward vein paths
        const veinWave = Math.abs(Math.sin((u * 13.0 - w * 2.1) * Math.PI));
        x = mx + side * w * env;
        y = my + w * 0.22 * env + (rand() - 0.5) * 0.02;
        z = mz - w * w * 0.26 + Math.sin(w * Math.PI) * 0.10 + (veinWave < 0.14 ? 0.03 : 0.0);
        t = isMargin ? 0.95 : veinWave < 0.16 ? 0.72 : clamp(0.18 + u * 0.32 + w * 0.2, 0, 1);
      } else {
        const a = rand() * Math.PI * 2;
        const rad = 0.7 + rand() * 0.85;
        x = Math.cos(a) * rad;
        y = (rand() - 0.5) * 2.6;
        z = Math.sin(a) * rad * 0.6;
        t = 0.18;
      }
      pos[i * 3] = x;
      pos[i * 3 + 1] = y;
      pos[i * 3 + 2] = z;
      tone[i] = t;
    }
    return { pos, tone, lines: new Float32Array(lines) };
  }

  function generateWing(count, rand) {
    const pos = new Float32Array(count * 3);
    const tone = new Float32Array(count);
    const lines = [];
    // Articulated wing spar + 16 swept flight feathers
    for (let f = 0; f < 16; f++) {
      const k = f / 15;
      const sx = -1.15 + k * 2.25;
      const sy = 0.68 - Math.pow(k, 1.35) * 0.92 + Math.sin(k * Math.PI) * 0.36;
      const sz = -0.18 + Math.sin(k * Math.PI) * 0.32;
      const len = 0.65 + (1 - Math.abs(k - 0.42)) * 1.12;
      const angle = -1.35 - k * 0.62;
      const ex = sx + Math.cos(angle) * len * 0.85;
      const ey = sy + Math.sin(angle) * len * 0.92;
      const ez = sz - 0.24 - k * 0.22;
      lines.push(sx, sy, sz, ex, ey, ez);
    }

    for (let i = 0; i < count; i++) {
      const r = rand();
      let x, y, z, t;
      if (r < 0.90) {
        const fIdx = Math.floor(rand() * 20);
        const k = fIdx / 19;
        const v = Math.pow(rand(), 0.78);
        const sx = -1.2 + k * 2.4;
        const sy = 0.72 - Math.pow(k, 1.28) * 0.88 + Math.sin(k * Math.PI) * 0.38;
        const sz = -0.16 + Math.sin(k * Math.PI) * 0.32;
        const len = 0.58 + (1 - Math.abs(k - 0.48)) * 1.18;
        const angle = -1.38 - k * 0.58;
        const spread = (rand() - 0.5) * 0.14 * (0.3 + v * 0.7);
        x = sx + Math.cos(angle) * v * len * 0.88 + spread;
        y = sy + Math.sin(angle) * v * len * 0.92 + (rand() - 0.5) * 0.04;
        z = sz - v * 0.28 + Math.sin(k * Math.PI * 1.5) * 0.09 + (rand() - 0.5) * 0.03;
        t = clamp(0.18 + v * 0.68 + (k > 0.72 ? 0.18 : 0), 0, 1);
      } else {
        const a = rand() * Math.PI * 2;
        x = (rand() - 0.5) * 3.0;
        y = (rand() - 0.5) * 2.2;
        z = Math.sin(a) * 0.9;
        t = 0.15;
      }
      pos[i * 3] = x;
      pos[i * 3 + 1] = y;
      pos[i * 3 + 2] = z;
      tone[i] = t;
    }
    return { pos, tone, lines: new Float32Array(lines) };
  }

  function generateFragments(count, rand) {
    const pos = new Float32Array(count * 3);
    const tone = new Float32Array(count);
    const lines = [];
    // 5 optical embedding depth planes (thin tilted rectangular frames)
    const planeZ = [-0.95, -0.45, 0.0, 0.48, 0.94];
    for (let p = 0; p < planeZ.length; p++) {
      const z = planeZ[p];
      const s = 0.58 + (p === 2 ? 0.24 : p % 2 === 0 ? 0.1 : -0.05);
      const oy = (p - 2) * 0.12;
      const ox = (p - 2) * 0.16;
      const c = [
        [ox - s, oy - s * 0.7, z],
        [ox + s, oy - s * 0.7, z],
        [ox + s, oy + s * 0.7, z],
        [ox - s, oy + s * 0.7, z],
      ];
      for (let e = 0; e < 4; e++) {
        lines.push(...c[e], ...c[(e + 1) % 4]);
      }
    }
    // Cross-plane projection rays
    for (let r = 0; r < 14; r++) {
      const rx = (rand() - 0.5) * 1.1;
      const ry = (rand() - 0.5) * 0.8;
      lines.push(rx - 0.35, ry - 0.2, -0.95, rx + 0.35, ry + 0.2, 0.94);
    }

    for (let i = 0; i < count; i++) {
      const pIdx = i % planeZ.length;
      const z = planeZ[pIdx] + (rand() - 0.5) * 0.08;
      const s = 0.58 + (pIdx === 2 ? 0.24 : pIdx % 2 === 0 ? 0.1 : -0.05);
      const ox = (pIdx - 2) * 0.16;
      const oy = (pIdx - 2) * 0.12;
      const cluster = rand() < 0.72;
      let x, y;
      if (cluster) {
        const cx = (Math.floor(rand() * 4) - 1.5) * 0.28;
        const cy = (Math.floor(rand() * 3) - 1.0) * 0.28;
        x = ox + cx + (rand() - 0.5) * 0.22;
        y = oy + cy + (rand() - 0.5) * 0.18;
      } else {
        x = ox + (rand() - 0.5) * s * 2.0;
        y = oy + (rand() - 0.5) * s * 1.4;
      }
      pos[i * 3] = x;
      pos[i * 3 + 1] = y;
      pos[i * 3 + 2] = z;
      tone[i] = pIdx === 2 ? 0.95 : clamp(0.15 + pIdx * 0.18, 0, 1);
    }
    return { pos, tone, lines: new Float32Array(lines) };
  }

  const HOTSPOTS = [
    [
      { p: [0.06, 0.72, 0.12], label: "Iridescent vane", meta: "Fine barbule structure" },
      { p: [-0.08, -0.18, 0.12], label: "Central rachis", meta: "Primary axis geometry" },
      { p: [0.56, 0.14, 0.04], label: "Edge diffraction", meta: "High-frequency contour" },
    ],
    [
      { p: [0.06, 0.65, 0.14], label: "Leaf apex", meta: "Species silhouette cue" },
      { p: [-0.46, 0.08, 0.06], label: "Lateral venation", meta: "Texture & health signal" },
      { p: [0.42, -0.35, -0.05], label: "Serrated margin", meta: "Boundary descriptor" },
    ],
    [
      { p: [-0.72, 0.58, 0.0], label: "Leading edge", meta: "Aerodynamic camber" },
      { p: [0.22, 0.26, 0.22], label: "Covert layer", meta: "Layered depth plane" },
      { p: [0.95, -0.58, -0.22], label: "Primary tips", meta: "Spread vector" },
    ],
    [
      { p: [-0.45, -0.25, -0.65], label: "Pixel lattice", meta: "Input patch stage" },
      { p: [0.0, 0.0, 0.02], label: "Embedding manifold", meta: "Shared VLM space" },
      { p: [0.46, 0.22, 0.78], label: "Semantic readout", meta: "Specialist + Open-World" },
    ],
  ];

  function mat4Perspective(fov, aspect, near, far) {
    const f = 1.0 / Math.tan(fov / 2);
    const nf = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  }

  function mat4Multiply(a, b) {
    const out = new Float32Array(16);
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        out[j * 4 + i] =
          a[i] * b[j * 4] +
          a[i + 4] * b[j * 4 + 1] +
          a[i + 8] * b[j * 4 + 2] +
          a[i + 12] * b[j * 4 + 3];
      }
    }
    return out;
  }

  function mat4RotateXYTranslate(rx, ry, tx, ty, tz) {
    const cx = Math.cos(rx), sx = Math.sin(rx);
    const cy = Math.cos(ry), sy = Math.sin(ry);
    // R = Rx * Ry, translated by (tx, ty, tz)
    return new Float32Array([
      cy, sx * sy, -cx * sy, 0,
      0, cx, sx, 0,
      sy, -sx * cy, cx * cy, 0,
      tx, ty, tz, 1,
    ]);
  }

  function projectPoint(p, mvp, width, height) {
    const x = mvp[0] * p[0] + mvp[4] * p[1] + mvp[8] * p[2] + mvp[12];
    const y = mvp[1] * p[0] + mvp[5] * p[1] + mvp[9] * p[2] + mvp[13];
    const w = mvp[3] * p[0] + mvp[7] * p[1] + mvp[11] * p[2] + mvp[15];
    if (w <= 0.001) return null;
    return {
      x: (x / w * 0.5 + 0.5) * width,
      y: (-y / w * 0.5 + 0.5) * height,
      w,
    };
  }

  function compileShader(gl, type, source) {
    const s = gl.createShader(type);
    gl.shaderSource(s, source);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      console.warn("Shader error:", gl.getShaderInfoLog(s));
      return null;
    }
    return s;
  }

  function createProgram(gl, vsSrc, fsSrc) {
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
    if (!vs || !fs) return null;
    const p = gl.createProgram();
    gl.attachShader(p, vs);
    gl.attachShader(p, fs);
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      console.warn("Program link error:", gl.getProgramInfoLog(p));
      return null;
    }
    return p;
  }

  const PARTICLE_VS = `
    attribute vec3 aPos;
    attribute float aTone;
    attribute float aSeed;
    uniform mat4 uMvp;
    uniform float uTime;
    uniform float uDpr;
    uniform float uScrollFade;
    varying float vTone;
    varying float vDepth;
    void main() {
      float drift = 0.016 * sin(uTime * 0.72 + aSeed * 18.0);
      vec3 p = aPos + vec3(
        drift * cos(aSeed * 9.0),
        0.018 * cos(uTime * 0.61 + aSeed * 14.0),
        drift * sin(aSeed * 11.0)
      );
      vec4 clip = uMvp * vec4(p, 1.0);
      gl_Position = clip;
      float dist = max(clip.w, 1.0);
      float baseSz = mix(2.3, 4.6, aTone) * uDpr;
      gl_PointSize = clamp(baseSz * (3.6 / dist), 1.2, 11.0 * uDpr);
      vTone = aTone;
      vDepth = clamp(1.0 - (dist - 2.2) / 4.2, 0.22, 1.0) * uScrollFade;
    }
  `;

  const PARTICLE_FS = `
    precision mediump float;
    varying float vTone;
    varying float vDepth;
    void main() {
      vec2 uv = gl_PointCoord - vec2(0.5);
      float d = length(uv);
      if (d > 0.5) discard;
      float soft = smoothstep(0.5, 0.06, d);
      float core = smoothstep(0.24, 0.0, d);
      vec3 silver = vec3(0.84, 0.85, 0.82);
      vec3 spectral = vec3(0.45, 0.66, 0.96);
      vec3 lime = vec3(0.843, 0.953, 0.416);
      vec3 col = mix(silver, spectral, smoothstep(0.25, 0.68, vTone) * 0.35);
      col = mix(col, lime, smoothstep(0.62, 0.98, vTone));
      col += core * 0.18;
      float alpha = soft * vDepth * mix(0.42, 0.86, vTone);
      gl_FragColor = vec4(col, alpha);
    }
  `;

  const LINE_VS = `
    attribute vec3 aLinePos;
    uniform mat4 uMvp;
    void main() {
      gl_Position = uMvp * vec4(aLinePos, 1.0);
    }
  `;

  const LINE_FS = `
    precision mediump float;
    uniform vec4 uColor;
    void main() {
      gl_FragColor = uColor;
    }
  `;

  function initFallback2D(canvas, state, hotspotsEl) {
    const ctx = canvas.getContext("2d");
    if (!ctx) return { destroy: () => {} };
    const count = 900;
    const rand = mulberry32(4201);
    const shapes = [
      generateFeather(count, rand),
      generateLeaf(count, rand),
      generateWing(count, rand),
      generateFragments(count, rand),
    ];
    let cur = new Float32Array(shapes[0].pos);
    let raf = 0;

    function draw() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const target = shapes[state.mode].pos;
      const sTone = shapes[state.mode].tone;
      for (let i = 0; i < cur.length; i++) {
        cur[i] = lerp(cur[i], target[i], reducedMotion ? 1 : 0.08);
      }
      const rotY = state.pointerX * 0.5 + (reducedMotion ? 0.35 : state.t * 0.14);
      const rotX = state.pointerY * 0.25 - 0.12;
      const aspect = w / Math.max(1, h);
      const proj = mat4Perspective(0.68, aspect, 0.1, 20);
      const tx = w > 900 ? 0.68 : 0.0;
      const view = mat4RotateXYTranslate(rotX, rotY, tx, -0.04, -3.55);
      const mvp = mat4Multiply(proj, view);

      for (let i = 0; i < count; i++) {
        const pt = projectPoint([cur[i * 3], cur[i * 3 + 1], cur[i * 3 + 2]], mvp, w, h);
        if (!pt) continue;
        const t = sTone[i];
        ctx.fillStyle = t > 0.68 ? "rgba(215,243,106,0.72)" : "rgba(244,242,236,0.42)";
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, t > 0.7 ? 1.8 : 1.15, 0, Math.PI * 2);
        ctx.fill();
      }
      if (hotspotsEl) hotspotsEl.innerHTML = "";
    }

    function loop() {
      if (!state.paused) {
        state.t += 0.016;
        draw();
      }
      if (!reducedMotion) raf = requestAnimationFrame(loop);
    }
    draw();
    if (!reducedMotion) raf = requestAnimationFrame(loop);
    return {
      renderOnce: draw,
      destroy: () => cancelAnimationFrame(raf),
    };
  }

  window.initFieldLensSpecimen = function initFieldLensSpecimen(canvas, hotspotsEl, onModeChange) {
    const isNarrow = window.innerWidth < 760;
    const PARTICLE_COUNT = isNarrow ? 3400 : 6400;
    const rand = mulberry32(202612);
    const shapes = [
      generateFeather(PARTICLE_COUNT, rand),
      generateLeaf(PARTICLE_COUNT, rand),
      generateWing(PARTICLE_COUNT, rand),
      generateFragments(PARTICLE_COUNT, rand),
    ];
    const seeds = new Float32Array(PARTICLE_COUNT);
    for (let i = 0; i < PARTICLE_COUNT; i++) seeds[i] = rand();

    const state = {
      mode: 0,
      targetMode: 0,
      scrollProgress: 0,
      pointerX: 0,
      pointerY: 0,
      mouseClientX: -999,
      mouseClientY: -999,
      t: 0,
      paused: false,
    };

    const gl =
      canvas.getContext("webgl", { antialias: true, alpha: true, powerPreference: "high-performance" }) ||
      canvas.getContext("experimental-webgl", { antialias: true, alpha: true });

    let fallback = null;
    if (!gl) {
      fallback = initFallback2D(canvas, state, hotspotsEl);
    }

    let pProg = null, lProg = null;
    let curPos = new Float32Array(shapes[0].pos);
    let curTone = new Float32Array(shapes[0].tone);
    let posBuf = null, toneBuf = null, seedBuf = null, lineBuf = null;
    let aPos = -1, aTone = -1, aSeed = -1, aLinePos = -1;
    let uMvp = null, uTime = null, uDpr = null, uScrollFade = null, uLineMvp = null, uLineColor = null;

    if (gl) {
      pProg = createProgram(gl, PARTICLE_VS, PARTICLE_FS);
      lProg = createProgram(gl, LINE_VS, LINE_FS);
      if (!pProg || !lProg) {
        fallback = initFallback2D(canvas, state, hotspotsEl);
      } else {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.disable(gl.DEPTH_TEST);

        posBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
        gl.bufferData(gl.ARRAY_BUFFER, curPos, gl.DYNAMIC_DRAW);

        toneBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, toneBuf);
        gl.bufferData(gl.ARRAY_BUFFER, curTone, gl.DYNAMIC_DRAW);

        seedBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, seedBuf);
        gl.bufferData(gl.ARRAY_BUFFER, seeds, gl.STATIC_DRAW);

        lineBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
        gl.bufferData(gl.ARRAY_BUFFER, shapes[0].lines, gl.DYNAMIC_DRAW);

        aPos = gl.getAttribLocation(pProg, "aPos");
        aTone = gl.getAttribLocation(pProg, "aTone");
        aSeed = gl.getAttribLocation(pProg, "aSeed");
        uMvp = gl.getUniformLocation(pProg, "uMvp");
        uTime = gl.getUniformLocation(pProg, "uTime");
        uDpr = gl.getUniformLocation(pProg, "uDpr");
        uScrollFade = gl.getUniformLocation(pProg, "uScrollFade");

        aLinePos = gl.getAttribLocation(lProg, "aLinePos");
        uLineMvp = gl.getUniformLocation(lProg, "uMvp");
        uLineColor = gl.getUniformLocation(lProg, "uColor");
      }
    }

    let smoothRotX = -0.10;
    let smoothRotY = 0.28;
    let activeLineMode = 0;
    let rafId = 0;
    let morphFactor = 1.0;

    function updateHotspots(mvp, width, height) {
      if (!hotspotsEl) return;
      const show = state.scrollProgress < 0.24 && width >= 680;
      if (!show) {
        hotspotsEl.innerHTML = "";
        return;
      }
      const list = HOTSPOTS[state.targetMode] || [];
      let html = "";
      for (const h of list) {
        const pt = projectPoint(h.p, mvp, width, height);
        if (!pt) continue;
        const dx = pt.x - state.mouseClientX;
        const dy = pt.y - state.mouseClientY;
        const near = Math.hypot(dx, dy) < 130;
        html += `<div class="specimen-dot${near ? " is-near" : ""}" style="transform:translate(${pt.x.toFixed(1)}px,${pt.y.toFixed(1)}px)">`
          + `<span class="dot-ring"></span>`
          + `<span class="dot-label"><strong>${h.label}</strong><em>${h.meta}</em></span>`
          + `</div>`;
      }
      hotspotsEl.innerHTML = html;
    }

    function renderFrame() {
      if (fallback) {
        if (fallback.renderOnce) fallback.renderOnce();
        return;
      }
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, canvas.clientWidth);
      const h = Math.max(1, canvas.clientHeight);
      const rw = Math.round(w * dpr);
      const rh = Math.round(h * dpr);
      if (canvas.width !== rw || canvas.height !== rh) {
        canvas.width = rw;
        canvas.height = rh;
      }
      gl.viewport(0, 0, rw, rh);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      const targetShape = shapes[state.targetMode];
      const morphSpeed = reducedMotion ? 1.0 : 0.068;
      if (morphFactor < 0.999) {
        let maxDiff = 0;
        for (let i = 0; i < curPos.length; i++) {
          const diff = targetShape.pos[i] - curPos[i];
          curPos[i] += diff * morphSpeed;
          if (Math.abs(diff) > maxDiff) maxDiff = Math.abs(diff);
        }
        for (let i = 0; i < curTone.length; i++) {
          curTone[i] += (targetShape.tone[i] - curTone[i]) * morphSpeed;
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, curPos);
        gl.bindBuffer(gl.ARRAY_BUFFER, toneBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, curTone);
        if (maxDiff < 0.0025) morphFactor = 1.0;
      }

      if (activeLineMode !== state.targetMode) {
        activeLineMode = state.targetMode;
        gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
        gl.bufferData(gl.ARRAY_BUFFER, targetShape.lines, gl.DYNAMIC_DRAW);
      }

      const sp = smoothstep(state.scrollProgress);
      const idleY = reducedMotion ? 0.25 : Math.sin(state.t * 0.26) * 0.24 + state.t * 0.045;
      const targetRotY = idleY + state.pointerX * 0.42 + sp * 0.55;
      const targetRotX = -0.10 + state.pointerY * 0.22 + sp * 0.18;
      smoothRotX = lerp(smoothRotX, targetRotX, reducedMotion ? 1 : 0.06);
      smoothRotY = lerp(smoothRotY, targetRotY, reducedMotion ? 1 : 0.06);

      const desktop = w >= 920;
      const tx = desktop ? lerp(0.76, 0.28, sp) : 0.0;
      const ty = desktop ? lerp(0.02, -0.08, sp) : lerp(-0.18, -0.05, sp);
      const tz = desktop ? lerp(-3.65, -4.45, sp) : lerp(-4.5, -5.0, sp);

      const proj = mat4Perspective(0.66, w / h, 0.1, 30);
      const view = mat4RotateXYTranslate(smoothRotX, smoothRotY, tx, ty, tz);
      const mvp = mat4Multiply(proj, view);
      const scrollFade = lerp(1.0, 0.28, clamp((state.scrollProgress - 0.16) / 0.72, 0, 1));

      // 1. Fine structural contour filaments
      gl.useProgram(lProg);
      gl.uniformMatrix4fv(uLineMvp, false, mvp);
      const lineAlpha = (morphFactor < 0.9 ? 0.08 : 0.20) * scrollFade;
      gl.uniform4f(uLineColor, 0.843, 0.953, 0.416, lineAlpha);
      gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
      gl.enableVertexAttribArray(aLinePos);
      gl.vertexAttribPointer(aLinePos, 3, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.LINES, 0, targetShape.lines.length / 3);

      // 2. Soft volumetric bokeh particles
      gl.useProgram(pProg);
      gl.uniformMatrix4fv(uMvp, false, mvp);
      gl.uniform1f(uTime, state.t);
      gl.uniform1f(uDpr, dpr);
      gl.uniform1f(uScrollFade, scrollFade);

      gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
      gl.enableVertexAttribArray(aPos);
      gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, toneBuf);
      gl.enableVertexAttribArray(aTone);
      gl.vertexAttribPointer(aTone, 1, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, seedBuf);
      gl.enableVertexAttribArray(aSeed);
      gl.vertexAttribPointer(aSeed, 1, gl.FLOAT, false, 0, 0);

      gl.drawArrays(gl.POINTS, 0, PARTICLE_COUNT);

      updateHotspots(mvp, w, h);
    }

    function tick() {
      if (!state.paused) {
        state.t += 0.016;
        renderFrame();
      }
      if (!reducedMotion) rafId = requestAnimationFrame(tick);
    }

    function setMode(idx, fromScroll) {
      const clamped = clamp(Math.round(idx), 0, shapes.length - 1);
      if (clamped !== state.targetMode) {
        state.targetMode = clamped;
        state.mode = clamped;
        morphFactor = 0.0;
        if (onModeChange && !fromScroll) onModeChange(clamped);
        if (reducedMotion) renderFrame();
      }
    }

    function setScroll(p) {
      state.scrollProgress = clamp(p, 0, 1);
      if (reducedMotion) renderFrame();
    }

    function onPointerMove(e) {
      const w = Math.max(1, window.innerWidth);
      const h = Math.max(1, window.innerHeight);
      state.pointerX = (e.clientX / w - 0.5) * 2.0;
      state.pointerY = (e.clientY / h - 0.5) * 2.0;
      state.mouseClientX = e.clientX;
      state.mouseClientY = e.clientY;
    }

    function onVisibility() {
      state.paused = document.hidden;
    }

    window.addEventListener("pointermove", onPointerMove, { passive: true });
    document.addEventListener("visibilitychange", onVisibility);

    renderFrame();
    if (!reducedMotion) rafId = requestAnimationFrame(tick);

    return {
      setMode,
      setScroll,
      destroy() {
        cancelAnimationFrame(rafId);
        window.removeEventListener("pointermove", onPointerMove);
        document.removeEventListener("visibilitychange", onVisibility);
        if (fallback && fallback.destroy) fallback.destroy();
      },
    };
  };
})();
