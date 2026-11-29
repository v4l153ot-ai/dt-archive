// Visual Atlas — WebGL image-atlas engine (three.js)
//
// Renders every image as a textured, camera-facing quad. All thumbnails are
// packed into a few 2048² sprite sheets, so ~20K images draw in ~20 calls.
//  • 2D: orthographic camera, pan/zoom. 3D: perspective camera, orbit.
//  • Layout changes animate (from → to) on the GPU via uMix.
//  • Filtering shrinks non-matching images away and refits the camera.
//  • Level of detail: tiles are 64px; when an image covers enough screen
//    pixels a sharper 200px thumb (or 800px preview) sprite is overlaid.

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export interface AtlasManifest {
  cell: number;
  sheet_size: number;
  sheets: string[];
  items: Record<string, [number, number, number, number, number]>; // sheet,x,y,w,h
}

/** 2d: orthographic pan/zoom · 3d: perspective orbit ·
 *  layers: perspective camera that never rotates (pan/dolly only) so images stay flat to the viewer */
export type Mode = "2d" | "3d" | "layers";

interface SheetBatch {
  mesh: THREE.Mesh;
  geo: THREE.InstancedBufferGeometry;
  mat: THREE.ShaderMaterial;
  globals: Int32Array; // local -> global index
  from: Float32Array;
  to: Float32Array;
  vis: Float32Array;
}

const VERT = /* glsl */ `
uniform float uMix, uScale, uHover, uSel;
uniform vec3 uSelPos;
uniform float uSelOn, uSelHalf;
varying float vDepth;
varying float vZ;
attribute vec3 aFrom, aTo;
attribute vec4 aUv;
attribute vec2 aAspect;
attribute float aVis, aIdx;
varying vec2 vUv, vLocal;
varying float vFlag;
void main() {
  vec3 c = mix(aFrom, aTo, uMix);
  vZ = c.z;
  float s = uScale * aVis;
  float flag = 0.0;
  if (abs(aIdx - uSel) < 0.5) { s *= 1.35; flag = 2.0; }
  else if (abs(aIdx - uHover) < 0.5) { s *= 1.6; flag = 1.0; }
  // selection view: drop anything sitting in front of the selected image and overlapping it on screen
  if (uSelOn > 0.5 && flag < 1.5) {
    vec3 sv = (viewMatrix * vec4(uSelPos, 1.0)).xyz;
    vec3 cv = (viewMatrix * vec4(c, 1.0)).xyz;
    if (cv.z > sv.z - 0.004 && sv.z < 0.0) {
      float k = cv.z < -1e-4 ? sv.z / cv.z : 1e4;            // project onto the selected image's depth
      vec2 off = abs(cv.xy * k - sv.xy);
      float h = uSelHalf + uScale * 0.5 * k;
      if (off.x < h && off.y < h) s = 0.0;
    }
  }
  vec3 right = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]);
  vec3 up    = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);
  vec3 p = c + (right * position.x * aAspect.x + up * position.y * aAspect.y) * s;
  vUv = aUv.xy + uv * aUv.zw;
  vLocal = uv;
  vFlag = flag;
  vec4 mv = viewMatrix * vec4(p, 1.0);
  vDepth = -mv.z;
  gl_Position = projectionMatrix * mv;
  if (aVis < 0.01) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}`;

const FRAG = /* glsl */ `
uniform sampler2D uMap;
uniform float uFogNear, uFogFar;
uniform float uLayerFront, uLayerSpan;
uniform vec3 uFogColor;
varying float vZ;
varying vec2 vUv, vLocal;
varying float vFlag;
varying float vDepth;
void main() {
  vec4 col = texture2D(uMap, vUv);
  if (vFlag > 0.5) {
    float e = min(min(vLocal.x, 1.0 - vLocal.x), min(vLocal.y, 1.0 - vLocal.y));
    if (e < 0.035) col = vFlag > 1.5 ? vec4(1.0, 0.67, 0.0, 1.0) : vec4(1.0);
  }
  if (uFogFar > 0.0) col.rgb = mix(col.rgb, uFogColor, smoothstep(uFogNear, uFogFar, vDepth));
  if (uLayerSpan > 0.0) col.rgb *= 1.0 - 0.5 * clamp((uLayerFront - vZ) / uLayerSpan, 0.0, 1.0);
  gl_FragColor = col;
}`;

function disposeTree(o: THREE.Object3D) {
  o.traverse((c) => {
    const m = c as THREE.Mesh;
    m.geometry?.dispose?.();
    const mats = (Array.isArray(m.material) ? m.material : m.material ? [m.material] : []) as THREE.Material[];
    for (const mat of mats) {
      (mat as THREE.SpriteMaterial).map?.dispose();
      mat.dispose();
    }
  });
}

const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

export class AtlasEngine {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private ortho: THREE.OrthographicCamera;
  private persp: THREE.PerspectiveCamera;
  private camera: THREE.Camera;
  private controls!: OrbitControls;
  private batches: SheetBatch[] = [];
  private uniforms = {
    uMix: { value: 1 },
    uScale: { value: 0.02 },
    uHover: { value: -1 },
    uSel: { value: -1 },
    uSelPos: { value: new THREE.Vector3() },
    uSelOn: { value: 0 },
    uSelHalf: { value: 0 },
    uFogNear: { value: 0 },
    uFogFar: { value: 0 },
    uFogColor: { value: new THREE.Color(0x0b0b0c) },
    uLayerFront: { value: 0 },
    uLayerSpan: { value: 0 },
  };
  private n: number;
  private aspect: Float32Array; // per global: w,h (longest side = 1)
  private cur: Float32Array<ArrayBufferLike> = new Float32Array(0); // target positions (global)
  private targetVis: Float32Array;
  private visAnimating = false;
  private mixAnim: { t0: number; dur: number } | null = null;
  private camAnim: {
    t0: number; dur: number;
    fromT: THREE.Vector3; toT: THREE.Vector3;
    fromZ: number; toZ: number;
    fromP: THREE.Vector3; toP: THREE.Vector3;
  } | null = null;
  private scaleTarget = 0.02;
  private autoFit = true;
  private scaleOverride: number | null = null;
  private maxDist = 12;
  private keyboardPan = true;
  private focusOnSelect = false;
  private onBackground: (() => void) | null = null;
  private focusInset = 0; // px hidden on the right by an overlay panel (detail view)
  private overlay: THREE.Object3D | null = null;
  private userScale = 1;
  private mode: Mode = "2d";
  private raf = 0;
  private ro: ResizeObserver;
  private downXY: [number, number] | null = null;
  private hoverIdx = -1;
  private selIdx = -1;
  private lastLod = 0;
  private camMoved = true;
  // detail sprites
  private pool: THREE.Sprite[] = [];
  private texCache = new Map<string, THREE.Texture | "loading">();
  private texOrder: string[] = [];
  private loader = new THREE.TextureLoader();

  private container: HTMLElement;
  private manifest: AtlasManifest;
  private ids: string[];
  private base: string;
  private thumbUrl: (id: string) => string;
  private previewUrl: (id: string) => string;
  private onSelect: (id: string) => void;
  private onHover: (id: string | null) => void;

  constructor(opts: {
    container: HTMLElement;
    manifest: AtlasManifest;
    ids: string[];
    base: string;
    thumbUrl: (id: string) => string;
    previewUrl: (id: string) => string;
    onSelect: (id: string) => void;
    onHover: (id: string | null) => void;
    keyboardPan?: boolean;
    /** fly to an image when it is selected, back to the wide view when cleared */
    focusOnSelect?: boolean;
    /** click on empty space */
    onBackground?: () => void;
  }) {
    this.focusOnSelect = opts.focusOnSelect ?? false;
    this.onBackground = opts.onBackground ?? null;
    this.keyboardPan = opts.keyboardPan ?? true;
    this.container = opts.container;
    this.manifest = opts.manifest;
    this.ids = opts.ids;
    this.base = opts.base;
    this.thumbUrl = opts.thumbUrl;
    this.previewUrl = opts.previewUrl;
    this.onSelect = opts.onSelect;
    this.onHover = opts.onHover;
    const container = opts.container;
    const ids = opts.ids;
    this.n = ids.length;
    this.loader.setCrossOrigin("anonymous");
    const w = container.clientWidth || 800;
    const h = container.clientHeight || 600;

    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(w, h);
    this.renderer.setClearColor(0x0b0b0c);
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace; // raw passthrough
    container.appendChild(this.renderer.domElement);
    this.renderer.domElement.style.display = "block";
    this.renderer.domElement.style.touchAction = "none";

    const a = w / h;
    this.ortho = new THREE.OrthographicCamera(-a, a, 1, -1, -100, 100);
    this.ortho.position.set(0, 0, 10);
    this.persp = new THREE.PerspectiveCamera(50, a, 0.005, 4000);
    this.persp.position.set(0, 0, 3.2);
    this.camera = this.ortho;

    this.aspect = new Float32Array(this.n * 2);
    this.targetVis = new Float32Array(this.n).fill(1);
    this.buildBatches();
    this.buildPool();
    this.setupControls();
    this.bindEvents();

    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(container);
    this.loop();
  }

  // ─── construction ──────────────────────────────────────────
  private buildBatches() {
    const S = this.manifest.sheet_size;
    const bySheet: number[][] = this.manifest.sheets.map(() => []);
    this.ids.forEach((id, i) => {
      const it = this.manifest.items[id];
      if (it) bySheet[it[0]].push(i);
      const ww = it ? it[3] : 1, hh = it ? it[4] : 1;
      const m = Math.max(ww, hh);
      this.aspect[i * 2] = ww / m;
      this.aspect[i * 2 + 1] = hh / m;
    });
    const plane = new THREE.PlaneGeometry(1, 1);

    bySheet.forEach((list, s) => {
      if (!list.length) return;
      const k = list.length;
      const geo = new THREE.InstancedBufferGeometry();
      geo.index = plane.index;
      geo.setAttribute("position", plane.getAttribute("position"));
      geo.setAttribute("uv", plane.getAttribute("uv"));
      const from = new Float32Array(k * 3), to = new Float32Array(k * 3);
      const uvs = new Float32Array(k * 4), asp = new Float32Array(k * 2);
      const vis = new Float32Array(k).fill(1), idx = new Float32Array(k);
      const globals = new Int32Array(k);
      list.forEach((g, j) => {
        const [, x, y, ww, hh] = this.manifest.items[this.ids[g]];
        uvs[j * 4] = (x + 0.5) / S;
        uvs[j * 4 + 1] = 1 - (y + hh - 0.5) / S;
        uvs[j * 4 + 2] = (ww - 1) / S;
        uvs[j * 4 + 3] = (hh - 1) / S;
        asp[j * 2] = this.aspect[g * 2];
        asp[j * 2 + 1] = this.aspect[g * 2 + 1];
        idx[j] = g;
        globals[j] = g;
      });
      geo.setAttribute("aFrom", new THREE.InstancedBufferAttribute(from, 3));
      geo.setAttribute("aTo", new THREE.InstancedBufferAttribute(to, 3));
      geo.setAttribute("aUv", new THREE.InstancedBufferAttribute(uvs, 4));
      geo.setAttribute("aAspect", new THREE.InstancedBufferAttribute(asp, 2));
      geo.setAttribute("aVis", new THREE.InstancedBufferAttribute(vis, 1));
      geo.setAttribute("aIdx", new THREE.InstancedBufferAttribute(idx, 1));
      geo.instanceCount = k;

      const tex = this.loader.load(`${this.base}/atlas/${this.manifest.sheets[s]}`, () => this.requestFrame());
      tex.generateMipmaps = true;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.anisotropy = this.renderer.capabilities.getMaxAnisotropy();

      const mat = new THREE.ShaderMaterial({
        uniforms: { ...this.uniforms, uMap: { value: tex } },
        vertexShader: VERT,
        fragmentShader: FRAG,
        depthTest: false,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.frustumCulled = false;
      this.scene.add(mesh);
      this.batches.push({ mesh, geo, mat, globals, from, to, vis });
    });
  }

  private buildPool() {
    for (let i = 0; i < 160; i++) {
      const sp = new THREE.Sprite(new THREE.SpriteMaterial({ depthTest: false, depthWrite: false }));
      sp.visible = false;
      sp.renderOrder = 10;
      this.scene.add(sp);
      this.pool.push(sp);
    }
  }

  private setupControls() {
    if (this.controls) this.controls.dispose();
    const c = new OrbitControls(this.camera, this.renderer.domElement);
    c.enableDamping = true;
    c.dampingFactor = 0.12;
    c.zoomToCursor = true;
    c.screenSpacePanning = true;
    if (this.mode === "2d") {
      c.enableRotate = false;
      c.mouseButtons = { LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
      c.touches = { ONE: THREE.TOUCH.PAN, TWO: THREE.TOUCH.DOLLY_PAN };
      c.minZoom = 0.3;
      c.maxZoom = 400;
    } else if (this.mode === "layers") {
      // fly through a shallow stack: pan in every direction + dolly in/out, never tumble
      c.enableRotate = false;
      c.mouseButtons = { LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
      c.touches = { ONE: THREE.TOUCH.PAN, TWO: THREE.TOUCH.DOLLY_PAN };
      c.minDistance = 0.04;
      c.maxDistance = 80;
      c.zoomSpeed = 1.4;
      c.keyPanSpeed = 14;
    } else {
      c.minDistance = 0.02;
      c.maxDistance = this.maxDist;
      c.rotateSpeed = 0.6;
    }
    c.addEventListener("change", () => { this.camMoved = true; });
    if (this.keyboardPan) c.listenToKeyEvents(window);
    this.controls = c;
  }

  private bindEvents() {
    const el = this.renderer.domElement;
    el.addEventListener("pointerdown", this.onDown);
    el.addEventListener("pointerup", this.onUp);
    el.addEventListener("pointermove", this.onMove);
    el.addEventListener("pointerleave", this.onLeave);
  }

  // ─── public API ─────────────────────────────────────────────
  setMode(mode: Mode) {
    if (mode === this.mode) return;
    this.mode = mode;
    this.camera = mode === "2d" ? this.ortho : this.persp;
    const is3d = mode !== "2d";
    for (const b of this.batches) {
      b.mat.depthTest = is3d;
      b.mat.depthWrite = is3d;
    }
    for (const sp of this.pool) {
      (sp.material as THREE.SpriteMaterial).depthTest = is3d;
      sp.renderOrder = is3d ? 0 : 10;
    }
    this.setupControls();
    this.resize();
    this.updateScaleTarget();
  }

  /** Positions: xyz per global index (same order as ids). Animates from current. */
  setPositions(pos: Float32Array, animate = true) {
    const mix = this.uniforms.uMix.value;
    for (const b of this.batches) {
      for (let j = 0; j < b.globals.length; j++) {
        const g = b.globals[j];
        for (let k = 0; k < 3; k++) {
          const curv = b.from[j * 3 + k] + (b.to[j * 3 + k] - b.from[j * 3 + k]) * mix;
          b.from[j * 3 + k] = animate ? curv : pos[g * 3 + k];
          b.to[j * 3 + k] = pos[g * 3 + k];
        }
      }
      (b.geo.getAttribute("aFrom") as THREE.BufferAttribute).needsUpdate = true;
      (b.geo.getAttribute("aTo") as THREE.BufferAttribute).needsUpdate = true;
    }
    this.cur = pos;
    this.uniforms.uMix.value = animate ? 0 : 1;
    this.mixAnim = animate ? { t0: performance.now(), dur: 1100 } : null;
    if (this.focusOnSelect && this.selIdx >= 0) this.focusIdx(this.selIdx, animate ? 1100 : 0);
    else if (this.autoFit) this.fit(animate ? 1100 : 0);
  }

  setVisible(visible: Set<string> | null) {
    for (let i = 0; i < this.n; i++) {
      this.targetVis[i] = !visible || visible.has(this.ids[i]) ? 1 : 0;
    }
    this.visAnimating = true;
    this.updateScaleTarget();
    if (this.focusOnSelect && this.selIdx >= 0 && this.targetVis[this.selIdx] > 0.5) this.focusIdx(this.selIdx, 800);
    else if (this.autoFit) this.fit(800);
  }

  setSelected(id: string | null) {
    const prev = this.selIdx;
    this.selIdx = id ? this.ids.indexOf(id) : -1;
    this.uniforms.uSel.value = this.selIdx;
    this.syncSel();
    this.camMoved = true;
    if (!this.focusOnSelect) return;
    if (this.selIdx >= 0) this.focusIdx(this.selIdx, 900);
    else if (prev >= 0) this.fit(900);          // closed → back to the wide view
  }

  /** Keep the occlusion uniforms in step with the selected image (position / size can change). */
  private syncSel() {
    const i = this.selIdx;
    const on = i >= 0 && this.cur.length > i * 3 + 2 && this.mode !== "2d";
    this.uniforms.uSelOn.value = on ? 1 : 0;
    if (!on) return;
    this.uniforms.uSelPos.value.set(this.cur[i * 3], this.cur[i * 3 + 1], this.cur[i * 3 + 2]);
    this.uniforms.uSelHalf.value = this.uniforms.uScale.value * 1.35 * 0.5 * 1.12;   // half the (longest) side + margin
  }

  private occV = new THREE.Vector3();
  private occS = new THREE.Vector3();
  /** Same test as the shader: is image i in front of the selected image and overlapping it? */
  private occludes(i: number): boolean {
    if (this.uniforms.uSelOn.value < 0.5 || i === this.selIdx) return false;
    const vm = this.camera.matrixWorldInverse;
    const sv = this.occS.copy(this.uniforms.uSelPos.value).applyMatrix4(vm);
    const cv = this.occV.set(this.cur[i * 3], this.cur[i * 3 + 1], this.cur[i * 3 + 2]).applyMatrix4(vm);
    if (!(cv.z > sv.z - 0.004 && sv.z < 0)) return false;
    const k = cv.z < -1e-4 ? sv.z / cv.z : 1e4;
    const h = this.uniforms.uSelHalf.value + this.uniforms.uScale.value * 0.5 * k;
    return Math.abs(cv.x * k - sv.x) < h && Math.abs(cv.y * k - sv.y) < h;
  }

  /** Width (px) of an overlay covering the right of the canvas; focused images centre in the rest. */
  setFocusInset(px: number) { this.focusInset = px; }

  /** Centre an image and zoom until it fills ~half the visible height. */
  private focusIdx(i: number, dur = 900) {
    if (!this.cur.length) return;
    const el = this.renderer.domElement;
    const W = el.clientWidth || 1, H = el.clientHeight || 1;
    const inset = this.focusInset < W * 0.7 ? this.focusInset : 0;     // phones: panel covers all → plain centre
    const p = new THREE.Vector3(this.cur[i * 3], this.cur[i * 3 + 1], this.cur[i * 3 + 2]);
    const s = this.scaleTarget * 1.35;                                  // selected images draw 1.35× larger
    const fill = Math.min(0.5, ((W - inset) / W) * 0.55);
    const fromT = this.controls.target.clone(), fromP = this.camera.position.clone();
    dur = Math.max(1, dur);
    if (this.mode === "2d") {
      const toZ = Math.max(0.3, Math.min(400, (2 * fill) / s));
      const pxPerWorld = (H * toZ) / 2;
      const toT = p.clone().setZ(0).add(new THREE.Vector3(inset / 2 / pxPerWorld, 0, 0));
      const toP = new THREE.Vector3(toT.x, toT.y, 10);
      this.camAnim = { t0: performance.now(), dur, fromT, toT, fromZ: this.ortho.zoom, toZ, fromP, toP };
      return;
    }
    const half = Math.tan(THREE.MathUtils.degToRad(this.persp.fov / 2));
    const dist = Math.max(0.05, s / (2 * fill * half));
    const dir = this.mode === "layers" ? new THREE.Vector3(0, 0, 1)
      : fromP.clone().sub(fromT).normalize();
    if (!isFinite(dir.x) || dir.lengthSq() < 0.5) dir.set(0, 0, 1);
    // shift target right (in camera space) so the image sits centred in the area left of the panel
    const right = new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 0).normalize();
    const worldPerPx = (2 * dist * half) / H;
    const toT = p.clone().add(right.multiplyScalar((inset / 2) * worldPerPx));
    const toP = toT.clone().add(dir.multiplyScalar(dist));
    this.camAnim = { t0: performance.now(), dur, fromT, toT, fromZ: this.ortho.zoom, toZ: this.ortho.zoom, fromP, toP };
  }

  /** Depth fade toward the background (helps dense 3D scenes). null disables. */
  setFog(near: number | null, far = 0) {
    this.uniforms.uFogNear.value = near ?? 0;
    this.uniforms.uFogFar.value = near === null ? 0 : far;
    this.scene.fog = near === null ? null : new THREE.Fog(0x0b0b0c, near, far);
    this.camMoved = true;
  }
  /** Disable automatic camera refit on layout/filter changes (caller drives the camera). */
  setAutoFit(on: boolean) { this.autoFit = on; }
  /** Fixed world-space image size (bypasses density-based sizing). */
  setScaleOverride(s: number | null) { this.scaleOverride = s; this.updateScaleTarget(); }
  /** Layers mode: spacing between depth layers; back layers are shaded darker relative to the camera. */
  setLayerDepth(d: number) {
    this.uniforms.uLayerFront.value = d;      // layers sit at z = -d, 0, +d
    this.uniforms.uLayerSpan.value = d * 2;
    this.camMoved = true;
  }
  setMaxDistance(d: number) { this.maxDist = d; this.controls.maxDistance = d; }
  /** Extra scene content (labels, axes). Previous overlay is disposed. */
  setOverlay(obj: THREE.Object3D | null) {
    if (this.overlay) { this.scene.remove(this.overlay); disposeTree(this.overlay); }
    this.overlay = obj;
    if (obj) this.scene.add(obj);
    this.camMoved = true;
  }
  getTarget(): THREE.Vector3 { return this.controls.target.clone(); }
  getCameraOffset(): THREE.Vector3 { return this.camera.position.clone().sub(this.controls.target); }
  flyTo(target: THREE.Vector3, position: THREE.Vector3, dur = 900) {
    if (dur <= 0) {
      this.controls.target.copy(target);
      this.camera.position.copy(position);
      this.controls.update();
      this.camAnim = null;
      this.camMoved = true;
      return;
    }
    this.camAnim = {
      t0: performance.now(), dur,
      fromT: this.controls.target.clone(), toT: target.clone(),
      fromZ: this.ortho.zoom, toZ: this.ortho.zoom,
      fromP: this.camera.position.clone(), toP: position.clone(),
    };
  }
  isFlying() { return this.camAnim !== null; }

  setImageScale(k: number) {
    this.userScale = k;
    this.updateScaleTarget();
  }

  fit(dur = 700) {
    if (!this.cur.length) return;
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity, cnt = 0;
    for (let i = 0; i < this.n; i++) {
      if (this.targetVis[i] < 0.5) continue;
      const x = this.cur[i * 3], y = this.cur[i * 3 + 1], z = this.cur[i * 3 + 2];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
      cnt++;
    }
    if (!cnt) return;
    const pad = this.uniforms.uScale.value * 2 + 0.02;
    const center = new THREE.Vector3((minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2);
    const el = this.renderer.domElement;
    const asp = el.clientWidth / Math.max(1, el.clientHeight);
    const fromT = this.controls.target.clone();
    const fromP = this.camera.position.clone();
    let toZ = this.ortho.zoom, toP: THREE.Vector3;
    if (this.mode === "2d") {
      const w = maxX - minX + pad, h = maxY - minY + pad;
      toZ = Math.min(2 / (h * 1.08), (2 * asp) / (w * 1.08));
      toZ = Math.max(0.3, Math.min(400, toZ));
      toP = new THREE.Vector3(center.x, center.y, 10);
    } else if (this.mode === "layers") {
      // straight-on view of the whole sheet, centred on the front layer plane
      const half = Math.tan(THREE.MathUtils.degToRad(this.persp.fov / 2));
      const w = maxX - minX + pad, h = maxY - minY + pad;
      const dist = Math.max(h / 2 / half, w / 2 / (half * asp)) * 1.04 + (maxZ - minZ) / 2;
      center.z = maxZ;
      toP = new THREE.Vector3(center.x, center.y, maxZ + dist);
    } else {
      const r = Math.max(0.03, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) / 2 + pad);
      const dist = r / Math.sin(THREE.MathUtils.degToRad(this.persp.fov / 2)) * 0.95;
      const dir = fromP.clone().sub(fromT).normalize();
      if (!isFinite(dir.x) || dir.lengthSq() < 0.5) dir.set(0, 0, 1);
      toP = center.clone().add(dir.multiplyScalar(dist));
    }
    if (dur <= 0) {
      this.controls.target.copy(center);
      this.camera.position.copy(toP);
      if (this.mode === "2d") { this.ortho.zoom = toZ; this.ortho.updateProjectionMatrix(); }
      this.controls.update();
      this.camAnim = null;
      return;
    }
    this.camAnim = { t0: performance.now(), dur, fromT, toT: center, fromZ: this.ortho.zoom, toZ, fromP, toP };
  }

  dispose() {
    cancelAnimationFrame(this.raf);
    this.ro.disconnect();
    this.controls.dispose();
    const el = this.renderer.domElement;
    el.removeEventListener("pointerdown", this.onDown);
    el.removeEventListener("pointerup", this.onUp);
    el.removeEventListener("pointermove", this.onMove);
    el.removeEventListener("pointerleave", this.onLeave);
    for (const b of this.batches) {
      b.geo.dispose();
      (b.mat.uniforms.uMap.value as THREE.Texture).dispose();
      b.mat.dispose();
    }
    this.texCache.forEach((t) => { if (t !== "loading") t.dispose(); });
    this.pool.forEach((sp) => sp.material.dispose());
    if (this.overlay) disposeTree(this.overlay);
    this.renderer.dispose();
    el.remove();
  }

  // ─── internals ──────────────────────────────────────────────
  private visibleCount() {
    let c = 0;
    for (let i = 0; i < this.n; i++) if (this.targetVis[i] > 0.5) c++;
    return c;
  }

  private updateScaleTarget() {
    if (this.scaleOverride !== null) { this.scaleTarget = this.scaleOverride * this.userScale; return; }
    const vis = Math.max(1, this.visibleCount());
    const boost = Math.min(4, Math.max(1, Math.pow(this.n / vis, 0.3)));
    const base = this.mode === "2d" ? 0.024 : 0.03;
    this.scaleTarget = base * this.userScale * boost;
  }

  private requestFrame() { this.camMoved = true; }

  private resize() {
    const w = this.container.clientWidth, h = this.container.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    const a = w / h;
    this.ortho.left = -a; this.ortho.right = a; this.ortho.top = 1; this.ortho.bottom = -1;
    this.ortho.updateProjectionMatrix();
    this.persp.aspect = a;
    this.persp.updateProjectionMatrix();
    this.camMoved = true;
  }

  /** pixels per world unit at a given world position */
  private pxPerWorld(p: THREE.Vector3): number {
    const h = this.renderer.domElement.clientHeight;
    if (this.mode === "2d") return (h * this.ortho.zoom) / 2;
    const d = p.clone().applyMatrix4(this.persp.matrixWorldInverse).z;
    if (d >= 0) return 0;
    return h / (2 * Math.tan(THREE.MathUtils.degToRad(this.persp.fov / 2)) * -d);
  }

  private tmp = new THREE.Vector3();
  private pick(clientX: number, clientY: number): number {
    if (!this.cur.length || this.uniforms.uMix.value < 1) return -1;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const mx = clientX - rect.left, my = clientY - rect.top;
    const W = rect.width, H = rect.height;
    const s = this.uniforms.uScale.value;
    let best = -1, bestKey = Infinity;
    for (let i = 0; i < this.n; i++) {
      if (this.targetVis[i] < 0.5 || this.occludes(i)) continue;
      this.tmp.set(this.cur[i * 3], this.cur[i * 3 + 1], this.cur[i * 3 + 2]);
      const ppw = this.pxPerWorld(this.tmp);
      if (!ppw) continue;
      this.tmp.project(this.camera);
      const sx = (this.tmp.x + 1) * 0.5 * W, sy = (1 - this.tmp.y) * 0.5 * H;
      const hw = Math.max(4, this.aspect[i * 2] * s * ppw * 0.5);
      const hh = Math.max(4, this.aspect[i * 2 + 1] * s * ppw * 0.5);
      if (Math.abs(sx - mx) > hw || Math.abs(sy - my) > hh) continue;
      // 2D: topmost = last drawn ≈ highest index; 3D: nearest to camera
      const key = this.mode !== "2d" ? this.tmp.z : -i;
      if (key < bestKey) { bestKey = key; best = i; }
    }
    return best;
  }

  private onDown = (e: PointerEvent) => { this.downXY = [e.clientX, e.clientY]; };
  private onUp = (e: PointerEvent) => {
    if (!this.downXY) return;
    const moved = Math.hypot(e.clientX - this.downXY[0], e.clientY - this.downXY[1]);
    this.downXY = null;
    if (moved > 5) return;
    const i = this.pick(e.clientX, e.clientY);
    if (i >= 0) this.onSelect(this.ids[i]);
    else if (this.onBackground && this.uniforms.uMix.value >= 1) this.onBackground();
  };
  private hoverPending = false;
  private onMove = (e: PointerEvent) => {
    if (e.buttons || this.hoverPending) return;
    this.hoverPending = true;
    requestAnimationFrame(() => {
      this.hoverPending = false;
      const i = this.pick(e.clientX, e.clientY);
      if (i !== this.hoverIdx) {
        this.hoverIdx = i;
        this.uniforms.uHover.value = i;
        this.renderer.domElement.style.cursor = i >= 0 ? "pointer" : "grab";
        this.onHover(i >= 0 ? this.ids[i] : null);
        this.camMoved = true;
      }
    });
  };
  private onLeave = () => {
    this.hoverIdx = -1;
    this.uniforms.uHover.value = -1;
    this.onHover(null);
  };

  private getTex(id: string, url: string): THREE.Texture | null {
    const c = this.texCache.get(url);
    if (c && c !== "loading") return c;
    if (!c) {
      this.texCache.set(url, "loading");
      this.loader.load(url, (t) => {
        t.colorSpace = THREE.NoColorSpace;
        t.minFilter = THREE.LinearFilter;
        t.generateMipmaps = false;
        this.texCache.set(url, t);
        this.texOrder.push(url);
        // LRU eviction
        while (this.texOrder.length > 450) {
          const old = this.texOrder.shift()!;
          const ot = this.texCache.get(old);
          if (ot && ot !== "loading") ot.dispose();
          this.texCache.delete(old);
        }
        this.camMoved = true;
      }, undefined, () => this.texCache.delete(url));
    }
    void id;
    return null;
  }

  /** Overlay sharp sprites for images that are large on screen. */
  private updateLod() {
    for (const sp of this.pool) sp.visible = false;
    if (this.uniforms.uMix.value < 1 || this.visAnimating || !this.cur.length) return;
    const s = this.uniforms.uScale.value;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const W = rect.width, H = rect.height;
    const cand: { i: number; px: number }[] = [];
    for (let i = 0; i < this.n; i++) {
      if (this.targetVis[i] < 0.5) continue;
      this.tmp.set(this.cur[i * 3], this.cur[i * 3 + 1], this.cur[i * 3 + 2]);
      const ppw = this.pxPerWorld(this.tmp);
      const px = s * ppw;
      if (px < 70 || this.occludes(i)) continue;
      this.tmp.project(this.camera);
      if (this.tmp.z > 1 || this.tmp.z < -1) continue;
      const sx = (this.tmp.x + 1) * 0.5 * W, sy = (1 - this.tmp.y) * 0.5 * H;
      if (sx < -px || sx > W + px || sy < -px || sy > H + px) continue;
      cand.push({ i, px });
    }
    // always include hovered / selected
    for (const special of [this.selIdx, this.hoverIdx]) {
      if (special >= 0 && this.targetVis[special] > 0.5 && !cand.some((c) => c.i === special)) {
        cand.push({ i: special, px: 1e6 });
      }
    }
    cand.sort((a, b) => b.px - a.px);
    let used = 0, previews = 0;
    const camDir = new THREE.Vector3();
    for (const c of cand) {
      if (used >= this.pool.length) break;
      const id = this.ids[c.i];
      const special = c.i === this.hoverIdx || c.i === this.selIdx;
      let tex: THREE.Texture | null = null;
      if ((c.px > 260 || (special && c.px > 140)) && previews < 24) {
        tex = this.getTex(id, this.previewUrl(id));
        previews++;
      }
      if (!tex) tex = this.getTex(id, this.thumbUrl(id));
      if (!tex) continue;
      const sp = this.pool[used++];
      const mat = sp.material as THREE.SpriteMaterial;
      if (mat.map !== tex) { mat.map = tex; mat.needsUpdate = true; }
      let k = s;
      if (c.i === this.selIdx) k *= 1.35;
      else if (c.i === this.hoverIdx) k *= 1.6;
      // inset slightly so the highlight border from the base tile stays visible
      const inset = special ? 0.93 : 1;
      sp.scale.set(this.aspect[c.i * 2] * k * inset, this.aspect[c.i * 2 + 1] * k * inset, 1);
      sp.position.set(this.cur[c.i * 3], this.cur[c.i * 3 + 1], this.cur[c.i * 3 + 2]);
      if (this.mode !== "2d") {
        camDir.copy(this.camera.position).sub(sp.position).normalize().multiplyScalar(0.0015);
        sp.position.add(camDir);
      }
      sp.renderOrder = this.mode === "2d" ? (special ? 20 : 10) : 0;
      const span = this.uniforms.uLayerSpan.value;
      const dim = span > 0 ? 1 - 0.5 * Math.min(1, Math.max(0, (this.uniforms.uLayerFront.value - sp.position.z) / span)) : 1;
      mat.color.setScalar(special ? 1 : dim);
      sp.visible = true;
    }
  }

  private loop = () => {
    this.raf = requestAnimationFrame(this.loop);
    const now = performance.now();

    if (this.mixAnim) {
      const t = Math.min(1, (now - this.mixAnim.t0) / this.mixAnim.dur);
      this.uniforms.uMix.value = ease(t);
      if (t >= 1) this.mixAnim = null;
      this.camMoved = true;
    }

    if (this.visAnimating) {
      let changing = false;
      for (const b of this.batches) {
        let dirty = false;
        for (let j = 0; j < b.globals.length; j++) {
          const tgt = this.targetVis[b.globals[j]];
          const v = b.vis[j];
          if (v !== tgt) {
            const nv = Math.abs(tgt - v) < 0.01 ? tgt : v + (tgt - v) * 0.18;
            b.vis[j] = nv;
            dirty = true;
            if (nv !== tgt) changing = true;
          }
        }
        if (dirty) (b.geo.getAttribute("aVis") as THREE.BufferAttribute).needsUpdate = true;
      }
      this.visAnimating = changing;
      this.camMoved = true;
    }

    const sc = this.uniforms.uScale.value;
    if (Math.abs(sc - this.scaleTarget) > 1e-5) {
      this.uniforms.uScale.value = sc + (this.scaleTarget - sc) * 0.15;
      this.camMoved = true;
    }

    if (this.camAnim) {
      const a = this.camAnim;
      const t = Math.min(1, (now - a.t0) / a.dur);
      const e = ease(t);
      this.controls.target.lerpVectors(a.fromT, a.toT, e);
      this.camera.position.lerpVectors(a.fromP, a.toP, e);
      if (this.mode === "2d") {
        this.ortho.zoom = a.fromZ + (a.toZ - a.fromZ) * e;
        this.ortho.updateProjectionMatrix();
      }
      if (t >= 1) this.camAnim = null;
      this.camMoved = true;
    }

    this.controls.update();
    this.syncSel();                      // selected image may move (layout morph) or resize
    this.camera.updateMatrixWorld();

    if (this.camMoved && now - this.lastLod > 120) {
      this.lastLod = now;
      this.camMoved = false;
      this.updateLod();
    }
    this.renderer.render(this.scene, this.camera);
  };
}
