import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import {
  Box,
  Crosshair,
  Orbit,
  RotateCcw,
  Sparkles,
  Sun,
  Wand2,
  Zap,
} from 'lucide-react';
import { MESH_CATALOG } from '../data/catalog';

export type StudioSceneId = 'physics' | 'reactor' | 'zen' | 'museum' | 'inspector';

interface Props {
  initialScene?: StudioSceneId;
  inspectMeshId?: string | null;
  inspectMaterialSlug?: string | null;
  onTriggerSfx?: (slug: string) => void;
}

const FLOOR_SWATCHES = [
  { slug: 'titanium_hex', label: 'Titanium Hex' },
  { slug: 'marble_black', label: 'Nero Marble' },
  { slug: 'marble_white', label: 'Carrara Marble' },
  { slug: 'checker_tile', label: 'Checker Tile' },
  { slug: 'moss_velvet', label: 'Zen Moss' },
  { slug: 'diamond_plate', label: 'Diamond Plate' },
  { slug: 'concrete_wet', label: 'Wet Concrete' },
  { slug: 'wood_planks', label: 'Oak Planks' },
  { slug: 'jade_polished', label: 'Polished Jade' },
  { slug: 'quantum_lattice', label: 'Quantum Grid' },
  { slug: 'frozen_pond', label: 'Glacier Ice' },
  { slug: 'herringbone_brick', label: 'Brick Paver' },
];

const WALL_SWATCHES = [
  { slug: 'scifi_hull', label: 'Sci-Fi Hull' },
  { slug: 'limestone_ashlar', label: 'Limestone' },
  { slug: 'marble_white', label: 'Carrara' },
  { slug: 'basalt_rough', label: 'Dark Basalt' },
  { slug: 'concrete_ribbed', label: 'Ribbed Concrete' },
  { slug: 'brick', label: 'Red Brick' },
  { slug: 'cherry_wood', label: 'Cherry Wood' },
  { slug: 'neon_violet', label: 'Neon Violet' },
];

interface ScenePreset {
  id: StudioSceneId;
  label: string;
  floorMat: string;
  wallMat: string;
  sunElev: number;
  sunAzim: number;
  exposure: number;
  accentColor: number;
  accentPos: [number, number, number];
  secondaryColor: number;
  secondaryPos: [number, number, number];
  camPos: [number, number, number];
  camTarget: [number, number, number];
  fogHex: number;
  fogDensity: number;
  models: Array<{
    id: string;
    pos: [number, number, number];
    rotY: number;
    height: number;
  }>;
  hasWater?: boolean;
  hasPetals?: boolean;
  hasCrates?: boolean;
  hasPortal?: boolean;
}

const SCENE_PRESETS: Record<StudioSceneId, ScenePreset> = {
  physics: {
    id: 'physics',
    label: 'Physics Proving Grounds',
    floorMat: 'titanium_hex',
    wallMat: 'scifi_hull',
    sunElev: 46,
    sunAzim: 38,
    exposure: 1.08,
    accentColor: 0x10f5b8,
    accentPos: [-3.4, 1.4, -2.8],
    secondaryColor: 0x9b5cff,
    secondaryPos: [3.8, 2.2, -3.5],
    camPos: [0.4, 3.3, 8.6],
    camTarget: [0.0, 1.2, -0.4],
    fogHex: 0x09101d,
    fogDensity: 0.022,
    hasCrates: true,
    hasPortal: true,
    models: [
      { id: 'mech_walker', pos: [4.2, 0, -3.4], rotY: -0.65, height: 2.9 },
      { id: 'shuttle_craft', pos: [-4.4, 0, -2.2], rotY: 0.55, height: 1.95 },
      { id: 'npc_astronaut', pos: [-2.8, 0, 2.2], rotY: 0.65, height: 1.82 },
      { id: 'creature_hound', pos: [-1.5, 0, 2.6], rotY: 0.35, height: 0.92 },
      { id: 'explosive_barrel', pos: [2.2, 0, 0.8], rotY: 0.0, height: 1.05 },
    ],
  },
  reactor: {
    id: 'reactor',
    label: 'Helios Fusion Reactor',
    floorMat: 'diamond_plate',
    wallMat: 'scifi_hull',
    sunElev: 12,
    sunAzim: 25,
    exposure: 1.15,
    accentColor: 0x22d3ee,
    accentPos: [0.0, 2.4, 0.0],
    secondaryColor: 0xf97316,
    secondaryPos: [-4.2, 2.0, -3.2],
    camPos: [0.0, 2.8, 8.2],
    camTarget: [0.0, 1.5, -0.5],
    fogHex: 0x050b14,
    fogDensity: 0.032,
    hasPortal: true,
    models: [
      { id: 'energy_reactor', pos: [0.0, 0, -0.4], rotY: 0.0, height: 3.1 },
      { id: 'defense_turret', pos: [-3.4, 0, 1.8], rotY: 0.5, height: 1.45 },
      { id: 'defense_turret', pos: [3.4, 0, 1.8], rotY: -0.5, height: 1.45 },
      { id: 'cryo_pod', pos: [-4.2, 0, -3.2], rotY: 0.7, height: 2.35 },
      { id: 'holo_terminal', pos: [3.6, 0, -2.6], rotY: -0.8, height: 1.75 },
      { id: 'npc_engineer', pos: [-2.0, 0, 2.5], rotY: 0.4, height: 1.82 },
    ],
  },
  zen: {
    id: 'zen',
    label: 'Sakura Zen Sanctuary',
    floorMat: 'moss_velvet',
    wallMat: 'limestone_ashlar',
    sunElev: 26,
    sunAzim: 52,
    exposure: 1.04,
    accentColor: 0xffa64d,
    accentPos: [-2.8, 1.8, 1.2],
    secondaryColor: 0xffb3c6,
    secondaryPos: [3.2, 2.8, -2.0],
    camPos: [0.6, 3.0, 8.4],
    camTarget: [0.0, 1.3, -0.6],
    fogHex: 0x1a141c,
    fogDensity: 0.018,
    hasWater: true,
    hasPetals: true,
    models: [
      { id: 'marble_fountain_grand', pos: [0.0, 0, -0.6], rotY: 0.0, height: 2.3 },
      { id: 'pagoda_lantern', pos: [-2.8, 0, 1.2], rotY: 0.4, height: 1.85 },
      { id: 'pagoda_lantern', pos: [3.2, 0, 1.0], rotY: -0.4, height: 1.85 },
      { id: 'bamboo_grove', pos: [-4.5, 0, -3.5], rotY: 0.2, height: 3.4 },
      { id: 'willow_tree', pos: [4.4, 0, -3.2], rotY: -0.5, height: 3.3 },
      { id: 'npc_monk', pos: [-1.8, 0, 2.0], rotY: 0.55, height: 1.78 },
      { id: 'bonsai_tree', pos: [2.2, 0, 2.4], rotY: -0.3, height: 1.0 },
    ],
  },
  museum: {
    id: 'museum',
    label: 'Pantheon Marble Gallery',
    floorMat: 'checker_tile',
    wallMat: 'marble_white',
    sunElev: 22,
    sunAzim: 64,
    exposure: 1.02,
    accentColor: 0xffd28a,
    accentPos: [3.0, 3.2, 2.5],
    secondaryColor: 0x60a5fa,
    secondaryPos: [-3.5, 2.6, -2.5],
    camPos: [0.0, 2.9, 8.5],
    camTarget: [0.0, 1.4, -0.8],
    fogHex: 0x10141c,
    fogDensity: 0.016,
    models: [
      { id: 'column_pillar', pos: [-3.8, 0, -3.0], rotY: 0.0, height: 4.0 },
      { id: 'column_pillar', pos: [3.8, 0, -3.0], rotY: 0.0, height: 4.0 },
      { id: 'column_pillar', pos: [-3.8, 0, 2.2], rotY: 0.0, height: 4.0 },
      { id: 'column_pillar', pos: [3.8, 0, 2.2], rotY: 0.0, height: 4.0 },
      { id: 'stone_statue', pos: [0.0, 0, -1.8], rotY: 0.0, height: 2.35 },
      { id: 'grand_piano', pos: [-2.1, 0, 0.2], rotY: 0.6, height: 1.45 },
      { id: 'obelisk_core', pos: [2.3, 0, -0.4], rotY: 0.0, height: 2.1 },
      { id: 'npc_android_guide', pos: [1.6, 0, 2.4], rotY: -0.5, height: 1.82 },
    ],
  },
  inspector: {
    id: 'inspector',
    label: '200-Model Studio',
    floorMat: 'marble_black',
    wallMat: 'basalt_rough',
    sunElev: 34,
    sunAzim: 42,
    exposure: 1.12,
    accentColor: 0x38bdf8,
    accentPos: [2.8, 2.4, 2.2],
    secondaryColor: 0xf59e0b,
    secondaryPos: [-2.8, 2.2, -2.2],
    camPos: [0.0, 2.1, 4.9],
    camTarget: [0.0, 1.05, 0.0],
    fogHex: 0x060911,
    fogDensity: 0.026,
    models: [],
  },
};

interface DynamicBody {
  mesh: THREE.Object3D;
  vel: THREE.Vector3;
  angVel: THREE.Vector3;
  halfExt: number;
  isBarrel?: boolean;
  exploded?: boolean;
}

interface PlasmaBolt {
  mesh: THREE.Mesh;
  light: THREE.PointLight;
  vel: THREE.Vector3;
  life: number;
}

interface SparkShard {
  mesh: THREE.Mesh;
  vel: THREE.Vector3;
  angVel: THREE.Vector3;
  life: number;
}

const SKY_VERT = `
varying vec3 vWorldDir;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldDir = normalize(position);
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const SKY_FRAG = `
uniform vec3 uSunDir;
uniform vec3 uZenith;
uniform vec3 uHorizon;
uniform vec3 uSunColor;
uniform float uTime;
varying vec3 vWorldDir;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float noise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

void main() {
  vec3 d = normalize(vWorldDir);
  float elev = max(d.y, 0.0);
  vec3 sky = mix(uHorizon, uZenith, pow(elev, 0.55));
  sky += uHorizon * exp(-elev * 7.0) * 0.25;

  float mu = max(dot(d, normalize(uSunDir)), 0.0);
  sky += uSunColor * (pow(mu, 6.0) * 0.20 + pow(mu, 64.0) * 0.65 + smoothstep(0.9985, 0.9996, mu) * 5.0);

  if (d.y > 0.03) {
    vec2 cuv = d.xz / (d.y + 0.22) * 1.4 + vec2(uTime * 0.008, 0.0);
    float cl = noise2(cuv) * 0.56 + noise2(cuv * 2.3 + vec2(3.1, 1.7)) * 0.28 + noise2(cuv * 5.2) * 0.16;
    float dens = smoothstep(0.54, 0.85, cl) * smoothstep(0.03, 0.26, d.y) * 0.48;
    vec3 clLit = mix(uHorizon * 0.85 + vec3(0.08), uSunColor * 1.15 + uHorizon * 0.45, 0.4 + 0.6 * pow(mu, 2.0));
    sky = mix(sky, clLit, dens);
  }
  gl_FragColor = vec4(sky, 1.0);
}
`;

const PORTAL_VERT = `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const PORTAL_FRAG = `
uniform float uTime;
varying vec2 vUv;
void main() {
  vec2 p = vUv * 2.0 - 1.0;
  float r = length(p);
  float a = atan(p.y, p.x);
  float swirl = sin(a * 4.0 - uTime * 3.2 + r * 9.0) * 0.5 + 0.5;
  float ring = smoothstep(0.98, 0.72, r) * smoothstep(0.10, 0.62, r);
  float core = exp(-r * 3.2);
  vec3 col = mix(vec3(0.12, 0.82, 1.0), vec3(0.68, 0.25, 1.0), swirl) * (0.85 + 0.65 * ring)
           + vec3(0.85, 0.96, 1.0) * core * 1.5;
  float alpha = smoothstep(1.0, 0.78, r) * 0.88;
  gl_FragColor = vec4(col, alpha);
}
`;

export const RealtimeStudio3D: React.FC<Props> = ({
  initialScene = 'physics',
  inspectMeshId = null,
  inspectMaterialSlug = null,
  onTriggerSfx,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [sceneId, setSceneId] = useState<StudioSceneId>(
    inspectMeshId ? 'inspector' : initialScene
  );
  const [inspectorMesh, setInspectorMesh] = useState<string>(inspectMeshId || 'mech_walker');
  const [floorMatSlug, setFloorMatSlug] = useState<string>(SCENE_PRESETS[initialScene].floorMat);
  const [wallMatSlug, setWallMatSlug] = useState<string>(SCENE_PRESETS[initialScene].wallMat);
  const [sunElev, setSunElev] = useState<number>(SCENE_PRESETS[initialScene].sunElev);
  const [gravityMode, setGravityMode] = useState<'earth' | 'lunar' | 'zero'>('earth');
  const [fps, setFps] = useState<number>(60);
  const [crateCount, setCrateCount] = useState<number>(0);
  const [statusMsg, setStatusMsg] = useState<string>(
    'Drag to orbit · Scroll to zoom · WASD walk · Shift+Click fires 3D plasma'
  );
  const [webglError, setWebglError] = useState<string | null>(null);

  // Sync external inspect props when user clicks an asset in the catalog below!
  useEffect(() => {
    if (inspectMeshId) {
      setInspectorMesh(inspectMeshId);
      setSceneId('inspector');
      setFloorMatSlug('marble_black');
      setWallMatSlug('basalt_rough');
      setSunElev(34);
      setStatusMsg(`Inspecting real binary .glb: /starter/meshes/${inspectMeshId}.glb`);
    }
  }, [inspectMeshId]);

  useEffect(() => {
    if (inspectMaterialSlug) {
      setFloorMatSlug(inspectMaterialSlug);
      setStatusMsg(`Live PBR applied: ${inspectMaterialSlug} (Albedo + Normal + ORM)`);
    }
  }, [inspectMaterialSlug]);

  // Mutable imperative handles to Three.js engine state
  const apiRef = useRef<{
    applyFloorMat: (slug: string) => void;
    applyWallMat: (slug: string) => void;
    applySun: (elevDeg: number) => void;
    setGravity: (g: number) => void;
    firePlasma: (ndc?: THREE.Vector2) => void;
    dropCrate: () => void;
    resetScene: () => void;
    loadScene: (id: StudioSceneId, meshOverride?: string) => void;
  } | null>(null);

  const onTriggerSfxRef = useRef(onTriggerSfx);
  onTriggerSfxRef.current = onTriggerSfx;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        powerPreference: 'high-performance',
      });
    } catch {
      setWebglError('WebGL2 unavailable in this browser context.');
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(el.clientWidth || 960, el.clientHeight || 540);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    el.innerHTML = '';
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x09101d, 0.022);

    // Real PMREM Studio Environment Map for photorealistic metallic & glossy reflections!
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTex = pmrem.fromScene(new RoomEnvironment(), 0.035).texture;
    scene.environment = envTex;

    const camera = new THREE.PerspectiveCamera(
      52,
      (el.clientWidth || 960) / Math.max(el.clientHeight || 540, 1),
      0.1,
      140
    );
    camera.position.set(0.4, 3.3, 8.6);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.maxPolarAngle = Math.PI * 0.485;
    controls.minDistance = 2.0;
    controls.maxDistance = 19.0;
    controls.target.set(0, 1.2, -0.4);

    // Physical Rayleigh + Clouds Sky Dome
    const skyUniforms = {
      uSunDir: { value: new THREE.Vector3(0.5, 0.7, 0.5).normalize() },
      uZenith: { value: new THREE.Color(0x0a1c42) },
      uHorizon: { value: new THREE.Color(0x4b78a8) },
      uSunColor: { value: new THREE.Color(0xfff4e0) },
      uTime: { value: 0 },
    };
    const skyDome = new THREE.Mesh(
      new THREE.SphereGeometry(65, 32, 20),
      new THREE.ShaderMaterial({
        vertexShader: SKY_VERT,
        fragmentShader: SKY_FRAG,
        uniforms: skyUniforms,
        side: THREE.BackSide,
        depthWrite: false,
      })
    );
    scene.add(skyDome);

    // Lighting Rig: Key Shadow-Casting Sun + Hemisphere Sky/Ground Fill + 2 Colored Dynamic Point Lights
    const sunLight = new THREE.DirectionalLight(0xfff3de, 3.0);
    sunLight.castShadow = true;
    sunLight.shadow.mapSize.set(2048, 2048);
    sunLight.shadow.camera.near = 1;
    sunLight.shadow.camera.far = 36;
    const dShadow = 11;
    sunLight.shadow.camera.left = -dShadow;
    sunLight.shadow.camera.right = dShadow;
    sunLight.shadow.camera.top = dShadow;
    sunLight.shadow.camera.bottom = -dShadow;
    sunLight.shadow.bias = -0.0004;
    sunLight.shadow.normalBias = 0.025;
    scene.add(sunLight);

    const hemiLight = new THREE.HemisphereLight(0x88b4e8, 0x1a1d26, 0.55);
    scene.add(hemiLight);

    const accentLight = new THREE.PointLight(0x10f5b8, 14, 16, 1.6);
    accentLight.castShadow = true;
    accentLight.shadow.mapSize.set(512, 512);
    accentLight.shadow.bias = -0.001;
    scene.add(accentLight);

    const secondaryLight = new THREE.PointLight(0x9b5cff, 12, 16, 1.6);
    scene.add(secondaryLight);

    // Texture & PBR Material Loader (loads REAL baked Manifold Albedo + Normal + ORM PNGs!)
    const texLoader = new THREE.TextureLoader();
    const maxAniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    const pbrMatCache = new Map<string, THREE.MeshStandardMaterial>();

    const getPbrMaterial = (slug: string, repeatX: number, repeatY: number): THREE.MeshStandardMaterial => {
      const key = `${slug}:${repeatX}x${repeatY}`;
      const hit = pbrMatCache.get(key);
      if (hit) return hit;

      const prep = (url: string, isColor: boolean) => {
        const t = texLoader.load(url);
        t.wrapS = THREE.RepeatWrapping;
        t.wrapT = THREE.RepeatWrapping;
        t.repeat.set(repeatX, repeatY);
        t.anisotropy = maxAniso;
        if (isColor) t.colorSpace = THREE.SRGBColorSpace;
        return t;
      };

      const albedo = prep(`/starter/textures/${slug}_albedo.png`, true);
      const normal = prep(`/starter/textures/${slug}_normal.png`, false);
      const orm = prep(`/starter/textures/${slug}_orm.png`, false);

      const mat = new THREE.MeshStandardMaterial({
        map: albedo,
        normalMap: normal,
        normalScale: new THREE.Vector2(1.25, 1.25),
        aoMap: orm,
        aoMapIntensity: 0.75,
        roughnessMap: orm,
        metalnessMap: orm,
        roughness: 1.0,
        metalness: 1.0,
        envMapIntensity: 1.35,
      });
      pbrMatCache.set(key, mat);
      return mat;
    };

    // Architectural Arena Shell (Floor + Back/Side Walls + Beveled Baseboard + Overhead Rim Frame)
    const arenaGroup = new THREE.Group();
    scene.add(arenaGroup);

    const floorGeo = new THREE.PlaneGeometry(16, 16);
    floorGeo.setAttribute('uv2', floorGeo.attributes.uv);
    const floorMesh = new THREE.Mesh(floorGeo, getPbrMaterial('titanium_hex', 7, 7));
    floorMesh.rotation.x = -Math.PI / 2;
    floorMesh.receiveShadow = true;
    arenaGroup.add(floorMesh);

    const wallGeoBack = new THREE.BoxGeometry(16, 5.2, 0.35);
    wallGeoBack.setAttribute('uv2', wallGeoBack.attributes.uv);
    const wallBack = new THREE.Mesh(wallGeoBack, getPbrMaterial('scifi_hull', 6, 2));
    wallBack.position.set(0, 2.6, -6.2);
    wallBack.receiveShadow = true;
    wallBack.castShadow = true;
    arenaGroup.add(wallBack);

    const wallGeoSide = new THREE.BoxGeometry(0.35, 5.2, 13.5);
    wallGeoSide.setAttribute('uv2', wallGeoSide.attributes.uv);
    const wallLeft = new THREE.Mesh(wallGeoSide, getPbrMaterial('scifi_hull', 5, 2));
    wallLeft.position.set(-7.8, 2.6, 0.4);
    wallLeft.receiveShadow = true;
    wallLeft.castShadow = true;
    arenaGroup.add(wallLeft);

    const wallRight = new THREE.Mesh(wallGeoSide, getPbrMaterial('scifi_hull', 5, 2));
    wallRight.position.set(7.8, 2.6, 0.4);
    wallRight.receiveShadow = true;
    wallRight.castShadow = true;
    arenaGroup.add(wallRight);

    // Subtle dark architectural baseboard trim grounding all 3 walls
    const trimMat = new THREE.MeshStandardMaterial({
      color: 0x151923,
      roughness: 0.32,
      metalness: 0.82,
      envMapIntensity: 1.4,
    });
    const trimBack = new THREE.Mesh(new THREE.BoxGeometry(16, 0.22, 0.46), trimMat);
    trimBack.position.set(0, 0.11, -6.16);
    arenaGroup.add(trimBack);

    // Dynamic Scene Group (rebuilt cleanly per scene preset!)
    const sceneContent = new THREE.Group();
    scene.add(sceneContent);

    const gltfLoader = new GLTFLoader();
    const glbCache = new Map<string, { scene: THREE.Group; animations: THREE.AnimationClip[] }>();
    let activeMixers: THREE.AnimationMixer[] = [];
    let dynamicBodies: DynamicBody[] = [];
    let bolts: PlasmaBolt[] = [];
    let sparks: SparkShard[] = [];
    let pendulumGroup: { orb: THREE.Mesh; rope: THREE.Mesh; angle: number; angVel: number; pivot: THREE.Vector3; len: number } | null = null;
    let portalMat: THREE.ShaderMaterial | null = null;
    let waterMesh: THREE.Mesh | null = null;
    let petalsMesh: THREE.Points | null = null;
    let inspectorPedestalGroup: THREE.Group | null = null;
    let gravityVal = -14.5;
    let loadSeq = 0;

    const loadGlbInto = (
      id: string,
      parent: THREE.Object3D,
      pos: [number, number, number],
      rotY: number,
      targetHeight: number,
      seq: number,
      onReady?: (obj: THREE.Object3D) => void
    ) => {
      const mount = (baseScene: THREE.Group, animations: THREE.AnimationClip[]) => {
        if (seq !== loadSeq) return;
        const clone = baseScene.clone(true);
        // Upgrade mesh materials for realistic HDR IBL reflections & shadows!
        clone.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            const m = child as THREE.Mesh;
            m.castShadow = true;
            m.receiveShadow = true;
            const mats = Array.isArray(m.material) ? m.material : [m.material];
            mats.forEach((mat) => {
              if (mat && 'envMapIntensity' in mat) {
                (mat as THREE.MeshStandardMaterial).envMapIntensity = 1.5;
              }
            });
          }
        });
        const box = new THREE.Box3().setFromObject(clone);
        const sz = new THREE.Vector3();
        const center = new THREE.Vector3();
        box.getSize(sz);
        box.getCenter(center);
        const h = Math.max(sz.y, 0.05);
        const s = targetHeight / h;
        clone.scale.setScalar(s);
        clone.position.set(
          pos[0] - center.x * s,
          pos[1] - box.min.y * s,
          pos[2] - center.z * s
        );
        clone.rotation.y = rotY;
        parent.add(clone);
        if (animations.length > 0) {
          const mixer = new THREE.AnimationMixer(clone);
          animations.forEach((clip) => mixer.clipAction(clip).play());
          activeMixers.push(mixer);
        }
        onReady?.(clone);
      };

      const cached = glbCache.get(id);
      if (cached) {
        mount(cached.scene, cached.animations);
        return;
      }
      gltfLoader.load(
        `/starter/meshes/${id}.glb`,
        (gltf) => {
          glbCache.set(id, { scene: gltf.scene, animations: gltf.animations });
          mount(gltf.scene, gltf.animations);
        },
        undefined,
        () => {}
      );
    };

    const spawnDynamicCrate = (pos: [number, number, number], size = 0.78) => {
      const mat = getPbrMaterial('wood_planks', 1, 1);
      const crate = new THREE.Group();
      const core = new THREE.Mesh(new THREE.BoxGeometry(size, size, size), mat);
      core.castShadow = true;
      core.receiveShadow = true;
      crate.add(core);
      // Metallic corner frame rails for realistic industrial silhouette
      const edgeMat = new THREE.MeshStandardMaterial({
        color: 0x334155,
        roughness: 0.34,
        metalness: 0.85,
        envMapIntensity: 1.4,
      });
      const band = new THREE.Mesh(new THREE.BoxGeometry(size * 1.03, size * 0.14, size * 1.03), edgeMat);
      band.position.y = size * 0.36;
      band.castShadow = true;
      crate.add(band);
      const band2 = band.clone();
      band2.position.y = -size * 0.36;
      crate.add(band2);

      crate.position.set(pos[0], pos[1], pos[2]);
      sceneContent.add(crate);
      dynamicBodies.push({
        mesh: crate,
        vel: new THREE.Vector3((Math.random() - 0.5) * 0.35, 0, (Math.random() - 0.5) * 0.35),
        angVel: new THREE.Vector3((Math.random() - 0.5) * 0.8, (Math.random() - 0.5) * 0.8, (Math.random() - 0.5) * 0.8),
        halfExt: size * 0.5,
      });
      setCrateCount(dynamicBodies.length);
    };

    const spawnExplosion = (origin: THREE.Vector3, colorHex: number, count: number) => {
      const shardGeo = new THREE.OctahedronGeometry(0.11, 0);
      for (let i = 0; i < count; i++) {
        const m = new THREE.Mesh(
          shardGeo,
          new THREE.MeshStandardMaterial({
            color: colorHex,
            emissive: colorHex,
            emissiveIntensity: 2.2,
            roughness: 0.25,
            metalness: 0.6,
          })
        );
        m.position.copy(origin);
        sceneContent.add(m);
        const theta = Math.random() * Math.PI * 2;
        const speed = 2.5 + Math.random() * 6.5;
        sparks.push({
          mesh: m,
          vel: new THREE.Vector3(Math.cos(theta) * speed, 2.5 + Math.random() * 5.0, Math.sin(theta) * speed),
          angVel: new THREE.Vector3(Math.random() * 8, Math.random() * 8, Math.random() * 8),
          life: 1.2 + Math.random() * 0.8,
        });
      }
    };

    const applySunLighting = (elevDeg: number, azimDeg = 42) => {
      const e = THREE.MathUtils.degToRad(Math.max(4, Math.min(82, elevDeg)));
      const a = THREE.MathUtils.degToRad(azimDeg);
      const sx = Math.cos(e) * Math.sin(a);
      const sy = Math.sin(e);
      const sz = Math.cos(e) * Math.cos(a);
      sunLight.position.set(sx * 18, sy * 18, sz * 18);
      skyUniforms.uSunDir.value.set(sx, sy, sz).normalize();

      // Physically transition sun warmth, sky colors, and hemisphere bounce from Night -> Dawn -> Noon!
      const t = THREE.MathUtils.clamp((elevDeg - 6) / 60, 0, 1);
      const nightT = THREE.MathUtils.clamp((14 - elevDeg) / 10, 0, 1);
      const sunWarm = new THREE.Color(0xff9248).lerp(new THREE.Color(0xfff5e6), THREE.MathUtils.clamp(t * 1.4, 0, 1));
      sunLight.color.copy(sunWarm);
      sunLight.intensity = THREE.MathUtils.lerp(0.65, 3.2, t) * (1 - nightT * 0.65);

      const zenDay = new THREE.Color(0x0b2254);
      const zenSunset = new THREE.Color(0x161938);
      const zenNight = new THREE.Color(0x030611);
      const horDay = new THREE.Color(0x6495c4);
      const horSunset = new THREE.Color(0xd96b43);
      const horNight = new THREE.Color(0x111a33);

      const zen = zenSunset.clone().lerp(zenDay, t).lerp(zenNight, nightT);
      const hor = horSunset.clone().lerp(horDay, t).lerp(horNight, nightT);
      skyUniforms.uZenith.value.copy(zen);
      skyUniforms.uHorizon.value.copy(hor);
      skyUniforms.uSunColor.value.copy(sunWarm);

      hemiLight.color.copy(hor).lerp(new THREE.Color(0xffffff), 0.25);
      hemiLight.intensity = THREE.MathUtils.lerp(0.28, 0.72, t);
    };

    const loadScenePreset = (id: StudioSceneId, meshOverride?: string) => {
      loadSeq += 1;
      const mySeq = loadSeq;
      const p = SCENE_PRESETS[id];

      // Clear previous scene content
      while (sceneContent.children.length > 0) {
        sceneContent.remove(sceneContent.children[0]);
      }
      activeMixers = [];
      dynamicBodies = [];
      bolts = [];
      sparks = [];
      pendulumGroup = null;
      portalMat = null;
      waterMesh = null;
      petalsMesh = null;
      inspectorPedestalGroup = null;

      floorMesh.material = getPbrMaterial(p.floorMat, 7, 7);
      const wMat = getPbrMaterial(p.wallMat, 6, 2);
      wallBack.material = wMat;
      wallLeft.material = wMat;
      wallRight.material = wMat;

      scene.fog = new THREE.FogExp2(p.fogHex, p.fogDensity);
      renderer.toneMappingExposure = p.exposure;
      accentLight.color.setHex(p.accentColor);
      accentLight.position.set(...p.accentPos);
      secondaryLight.color.setHex(p.secondaryColor);
      secondaryLight.position.set(...p.secondaryPos);
      applySunLighting(p.sunElev, p.sunAzim);

      camera.position.set(...p.camPos);
      controls.target.set(...p.camTarget);
      controls.update();

      // Load real `.glb` models!
      p.models.forEach((m) => {
        loadGlbInto(m.id, sceneContent, m.pos, m.rotY, m.height, mySeq, (obj) => {
          if (m.id === 'explosive_barrel') {
            dynamicBodies.push({
              mesh: obj,
              vel: new THREE.Vector3(),
              angVel: new THREE.Vector3(),
              halfExt: 0.45,
              isBarrel: true,
            });
            setCrateCount(dynamicBodies.length);
          }
        });
      });

      // Physics Lab interactive features: stacked 3D crate tower, jump pad, tethered pendulum orb & Möbius portal!
      if (p.hasCrates) {
        // 6-crate 3D pyramid tower ready to blast with plasma!
        spawnDynamicCrate([-0.55, 0.40, -0.5], 0.78);
        spawnDynamicCrate([0.28, 0.40, -0.5], 0.78);
        spawnDynamicCrate([1.11, 0.40, -0.5], 0.78);
        spawnDynamicCrate([-0.14, 1.19, -0.5], 0.76);
        spawnDynamicCrate([0.69, 1.19, -0.5], 0.76);
        spawnDynamicCrate([0.28, 1.96, -0.5], 0.74);

        // Glowing Emerald Jump Pad
        const padMat = new THREE.MeshStandardMaterial({
          color: 0x10b981,
          emissive: 0x10f5b8,
          emissiveIntensity: 1.6,
          roughness: 0.25,
          metalness: 0.5,
        });
        const pad = new THREE.Mesh(new THREE.CylinderGeometry(1.15, 1.28, 0.14, 24), padMat);
        pad.position.set(-3.4, 0.07, -2.8);
        pad.receiveShadow = true;
        sceneContent.add(pad);

        // Tethered Pendulum Orb (`DistanceRope` constraint visual!)
        const pivot = new THREE.Vector3(0.4, 4.7, -2.6);
        const anchor = new THREE.Mesh(
          new THREE.CylinderGeometry(0.18, 0.22, 0.12, 12),
          trimMat
        );
        anchor.position.copy(pivot);
        sceneContent.add(anchor);

        const rope = new THREE.Mesh(
          new THREE.CylinderGeometry(0.024, 0.024, 2.3, 8),
          new THREE.MeshStandardMaterial({ color: 0x94a3b8, metalness: 0.9, roughness: 0.25 })
        );
        sceneContent.add(rope);

        const orb = new THREE.Mesh(
          new THREE.SphereGeometry(0.36, 24, 18),
          new THREE.MeshStandardMaterial({
            color: 0x38bdf8,
            emissive: 0x0ea5e9,
            emissiveIntensity: 0.95,
            roughness: 0.12,
            metalness: 0.85,
            envMapIntensity: 1.8,
          })
        );
        orb.castShadow = true;
        sceneContent.add(orb);
        pendulumGroup = { orb, rope, angle: 0.42, angVel: 0.0, pivot, len: 2.35 };
      } else {
        setCrateCount(0);
      }

      // Shimmering Non-Euclidean Möbius Portal Arch!
      if (p.hasPortal) {
        const frame = new THREE.Mesh(
          new THREE.TorusGeometry(1.65, 0.14, 16, 48),
          new THREE.MeshStandardMaterial({
            color: 0x1e293b,
            roughness: 0.22,
            metalness: 0.92,
            emissive: 0x38bdf8,
            emissiveIntensity: 0.35,
          })
        );
        frame.position.set(3.8, 1.85, -5.85);
        frame.castShadow = true;
        sceneContent.add(frame);

        portalMat = new THREE.ShaderMaterial({
          vertexShader: PORTAL_VERT,
          fragmentShader: PORTAL_FRAG,
          uniforms: { uTime: { value: 0 } },
          transparent: true,
          side: THREE.DoubleSide,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        });
        const disc = new THREE.Mesh(new THREE.CircleGeometry(1.54, 40), portalMat);
        disc.position.set(3.8, 1.85, -5.85);
        sceneContent.add(disc);
      }

      // Reflective Koi Pond Water Surface + Floating Cherry Blossom Petals
      if (p.hasWater) {
        const wGeo = new THREE.CircleGeometry(3.2, 48);
        const wMat2 = new THREE.MeshStandardMaterial({
          color: 0x146c78,
          roughness: 0.06,
          metalness: 0.25,
          envMapIntensity: 2.2,
          transparent: true,
          opacity: 0.82,
        });
        waterMesh = new THREE.Mesh(wGeo, wMat2);
        waterMesh.rotation.x = -Math.PI / 2;
        waterMesh.position.set(0.0, 0.03, -0.6);
        waterMesh.receiveShadow = true;
        sceneContent.add(waterMesh);
      }
      if (p.hasPetals) {
        const count = 140;
        const arr = new Float32Array(count * 3);
        for (let i = 0; i < count; i++) {
          arr[i * 3] = (Math.random() - 0.5) * 12;
          arr[i * 3 + 1] = 0.3 + Math.random() * 4.2;
          arr[i * 3 + 2] = (Math.random() - 0.5) * 10;
        }
        const pGeo = new THREE.BufferGeometry();
        pGeo.setAttribute('position', new THREE.BufferAttribute(arr, 3));
        petalsMesh = new THREE.Points(
          pGeo,
          new THREE.PointsMaterial({
            color: 0xffb7d5,
            size: 0.11,
            transparent: true,
            opacity: 0.88,
          })
        );
        sceneContent.add(petalsMesh);
      }

      // 200-Model Illuminated Studio Turntable Pedestal!
      if (id === 'inspector') {
        const pedGroup = new THREE.Group();
        const ped = new THREE.Mesh(
          new THREE.CylinderGeometry(1.35, 1.52, 0.22, 48),
          new THREE.MeshStandardMaterial({
            color: 0x141821,
            roughness: 0.14,
            metalness: 0.88,
            envMapIntensity: 1.7,
          })
        );
        ped.position.y = 0.11;
        ped.receiveShadow = true;
        ped.castShadow = true;
        pedGroup.add(ped);

        const glowRing = new THREE.Mesh(
          new THREE.TorusGeometry(1.38, 0.022, 12, 64),
          new THREE.MeshStandardMaterial({
            color: 0x38bdf8,
            emissive: 0x38bdf8,
            emissiveIntensity: 2.4,
          })
        );
        glowRing.rotation.x = Math.PI / 2;
        glowRing.position.y = 0.22;
        pedGroup.add(glowRing);

        sceneContent.add(pedGroup);
        inspectorPedestalGroup = pedGroup;
        const targetId = meshOverride || inspectorMesh;
        loadGlbInto(targetId, pedGroup, [0, 0.22, 0], 0.3, 2.05, mySeq);
      }
    };

    const firePlasmaBolt = (ndc?: THREE.Vector2) => {
      const raycaster = new THREE.Raycaster();
      const targetNdc = ndc ?? new THREE.Vector2(0, -0.04);
      raycaster.setFromCamera(targetNdc, camera);
      const dir = raycaster.ray.direction.clone().normalize();
      const origin = camera.position.clone().addScaledVector(dir, 0.9);

      const boltMesh = new THREE.Mesh(
        new THREE.SphereGeometry(0.14, 14, 12),
        new THREE.MeshStandardMaterial({
          color: 0x7dd3fc,
          emissive: 0x38bdf8,
          emissiveIntensity: 4.5,
          roughness: 0.1,
        })
      );
      boltMesh.position.copy(origin);
      sceneContent.add(boltMesh);

      const boltLight = new THREE.PointLight(0x38bdf8, 12, 8, 1.6);
      boltLight.position.copy(origin);
      sceneContent.add(boltLight);

      bolts.push({
        mesh: boltMesh,
        light: boltLight,
        vel: dir.multiplyScalar(19.0),
        life: 2.2,
      });
      onTriggerSfxRef.current?.('laser_turret_pulse');
      setStatusMsg('Fired live 3D plasma bolt · Ray-cast impulse & dynamic point light');
    };

    // Keyboard WASD Walk / Fly inside the 3D scene!
    const keys = new Set<string>();
    const onKeyDown = (e: KeyboardEvent) => {
      if (document.activeElement?.tagName === 'INPUT' || document.activeElement?.tagName === 'SELECT') return;
      keys.add(e.key.toLowerCase());
    };
    const onKeyUp = (e: KeyboardEvent) => keys.delete(e.key.toLowerCase());
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);

    // Shift + Click fires plasma straight into the 3D world at cursor!
    const onPointerDown = (e: PointerEvent) => {
      if (!e.shiftKey) return;
      const rect = renderer.domElement.getBoundingClientRect();
      const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const ny = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      firePlasmaBolt(new THREE.Vector2(nx, ny));
    };
    renderer.domElement.addEventListener('pointerdown', onPointerDown);

    // Expose clean imperative API to React buttons/sliders
    apiRef.current = {
      applyFloorMat: (slug) => {
        floorMesh.material = getPbrMaterial(slug, 7, 7);
      },
      applyWallMat: (slug) => {
        const m = getPbrMaterial(slug, 6, 2);
        wallBack.material = m;
        wallLeft.material = m;
        wallRight.material = m;
      },
      applySun: (elev) => applySunLighting(elev, SCENE_PRESETS[sceneId]?.sunAzim ?? 42),
      setGravity: (g) => {
        gravityVal = g;
        if (Math.abs(g) < 0.1) {
          dynamicBodies.forEach((b) => {
            b.vel.y += 1.4 + Math.random() * 0.9;
            b.angVel.set((Math.random() - 0.5) * 1.6, (Math.random() - 0.5) * 1.6, (Math.random() - 0.5) * 1.6);
          });
        }
      },
      firePlasma: (ndc) => firePlasmaBolt(ndc),
      dropCrate: () => {
        spawnDynamicCrate([(Math.random() - 0.5) * 2.4, 4.4, (Math.random() - 0.5) * 2.2], 0.76);
        onTriggerSfxRef.current?.('jump_pad_boing');
        setStatusMsg('Spawned dynamic 3D PBR cargo crate with live gravity & floor restitution');
      },
      resetScene: () => loadScenePreset(sceneId),
      loadScene: (id, meshOverride) => loadScenePreset(id, meshOverride),
    };

    loadScenePreset(inspectMeshId ? 'inspector' : initialScene, inspectMeshId || undefined);

    const resizeObs = new ResizeObserver(() => {
      if (!el) return;
      const w = Math.max(el.clientWidth, 300);
      const h = Math.max(el.clientHeight, 200);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObs.observe(el);

    // 60 FPS Simulation & Render Loop
    let raf = 0;
    let lastTime = performance.now();
    let fpsFrames = 0;
    let fpsClock = performance.now();

    const animate = (now: number) => {
      raf = requestAnimationFrame(animate);
      const dt = Math.min((now - lastTime) / 1000, 0.05);
      lastTime = now;
      const elapsed = now * 0.001;

      skyUniforms.uTime.value = elapsed;
      if (portalMat) portalMat.uniforms.uTime.value = elapsed;

      // Subtle camera WASD movement synced with OrbitControls target
      const moveSpeed = 5.0 * dt;
      const fwd = new THREE.Vector3();
      camera.getWorldDirection(fwd);
      fwd.y = 0;
      fwd.normalize();
      const right = new THREE.Vector3().crossVectors(fwd, camera.up).normalize();
      const delta = new THREE.Vector3();
      if (keys.has('w') || keys.has('arrowup')) delta.addScaledVector(fwd, moveSpeed);
      if (keys.has('s') || keys.has('arrowdown')) delta.addScaledVector(fwd, -moveSpeed);
      if (keys.has('d') || keys.has('arrowright')) delta.addScaledVector(right, moveSpeed);
      if (keys.has('a') || keys.has('arrowleft')) delta.addScaledVector(right, -moveSpeed);
      if (delta.lengthSq() > 0) {
        camera.position.add(delta);
        controls.target.add(delta);
      }

      controls.update();

      // Step glTF animations
      activeMixers.forEach((mx) => mx.update(dt));

      // Gentle turntable rotation in 200-Model Inspector
      if (inspectorPedestalGroup) {
        inspectorPedestalGroup.rotation.y += dt * 0.35;
      }

      // Step Pendulum (`DistanceRope` harmonic physics)
      if (pendulumGroup) {
        const gEff = Math.abs(gravityVal) > 0.1 ? Math.abs(gravityVal) : 1.5;
        const alpha = -(gEff / pendulumGroup.len) * Math.sin(pendulumGroup.angle);
        pendulumGroup.angVel = (pendulumGroup.angVel + alpha * dt) * 0.996;
        pendulumGroup.angle += pendulumGroup.angVel * dt;
        const ox = pendulumGroup.pivot.x + Math.sin(pendulumGroup.angle) * pendulumGroup.len;
        const oy = pendulumGroup.pivot.y - Math.cos(pendulumGroup.angle) * pendulumGroup.len;
        const oz = pendulumGroup.pivot.z;
        pendulumGroup.orb.position.set(ox, oy, oz);
        const mid = pendulumGroup.pivot.clone().add(pendulumGroup.orb.position).multiplyScalar(0.5);
        pendulumGroup.rope.position.copy(mid);
        pendulumGroup.rope.rotation.z = pendulumGroup.angle;
      }

      // Step Water Ripple Shimmer & Sakura Petals
      if (waterMesh) {
        waterMesh.position.y = 0.03 + Math.sin(elapsed * 2.2) * 0.008;
      }
      if (petalsMesh) {
        const posAttr = petalsMesh.geometry.attributes.position as THREE.BufferAttribute;
        for (let i = 0; i < posAttr.count; i++) {
          let y = posAttr.getY(i) - dt * 0.42;
          let x = posAttr.getX(i) + Math.sin(elapsed + i) * dt * 0.25;
          if (y < 0.05) {
            y = 4.5;
            x = (Math.random() - 0.5) * 12;
          }
          posAttr.setXY(i, x, y);
        }
        posAttr.needsUpdate = true;
      }

      // Step 3D Rigid-Body Dynamic Crates + Barrel + Stacking Collisions!
      for (let i = 0; i < dynamicBodies.length; i++) {
        const b = dynamicBodies[i];
        if (b.exploded) continue;
        b.vel.y += gravityVal * dt;
        b.mesh.position.addScaledVector(b.vel, dt);
        b.mesh.rotation.x += b.angVel.x * dt;
        b.mesh.rotation.y += b.angVel.y * dt;
        b.mesh.rotation.z += b.angVel.z * dt;

        // Floor contact + friction + emerald jump pad launch!
        const minY = b.isBarrel ? 0.0 : b.halfExt;
        if (b.mesh.position.y < minY) {
          b.mesh.position.y = minY;
          if (Math.abs(b.vel.y) > 0.65) {
            b.vel.y = -b.vel.y * 0.34;
          } else {
            b.vel.y = 0;
          }
          b.vel.x *= 0.86;
          b.vel.z *= 0.86;
          b.angVel.multiplyScalar(0.84);
          // Kinetic Jump Pad boost at (-3.4, -2.8)!
          const dxPad = b.mesh.position.x + 3.4;
          const dzPad = b.mesh.position.z + 2.8;
          if (dxPad * dxPad + dzPad * dzPad < 1.35 * 1.35) {
            b.vel.y = 9.5;
            b.vel.x += 1.8;
            onTriggerSfxRef.current?.('jump_pad_boing');
          }
        }
        // Arena wall bounces
        if (b.mesh.position.x < -7.2) { b.mesh.position.x = -7.2; b.vel.x = Math.abs(b.vel.x) * 0.55; }
        if (b.mesh.position.x > 7.2) { b.mesh.position.x = 7.2; b.vel.x = -Math.abs(b.vel.x) * 0.55; }
        if (b.mesh.position.z < -5.6) { b.mesh.position.z = -5.6; b.vel.z = Math.abs(b.vel.z) * 0.55; }
        if (b.mesh.position.z > 6.6) { b.mesh.position.z = 6.6; b.vel.z = -Math.abs(b.vel.z) * 0.55; }
        if (b.mesh.position.y > 5.2) { b.mesh.position.y = 5.2; b.vel.y = -Math.abs(b.vel.y) * 0.4; }
      }

      // Pairwise 3D AABB/Sphere crate stacking & separation solver (3 iterations)
      for (let iter = 0; iter < 3; iter++) {
        for (let i = 0; i < dynamicBodies.length; i++) {
          const a = dynamicBodies[i];
          if (a.exploded) continue;
          for (let j = i + 1; j < dynamicBodies.length; j++) {
            const b = dynamicBodies[j];
            if (b.exploded) continue;
            const dx = b.mesh.position.x - a.mesh.position.x;
            const dy = b.mesh.position.y - a.mesh.position.y;
            const dz = b.mesh.position.z - a.mesh.position.z;
            const minD = a.halfExt + b.halfExt;
            if (Math.abs(dx) < minD && Math.abs(dy) < minD && Math.abs(dz) < minD) {
              const ox = minD - Math.abs(dx);
              const oy = minD - Math.abs(dy);
              const oz = minD - Math.abs(dz);
              if (oy <= ox && oy <= oz) {
                const sgn = dy >= 0 ? 1 : -1;
                if (sgn > 0) {
                  b.mesh.position.y += oy;
                  if (b.vel.y < a.vel.y) b.vel.y = a.vel.y;
                  b.vel.x *= 0.92;
                  b.vel.z *= 0.92;
                  b.angVel.multiplyScalar(0.88);
                } else {
                  a.mesh.position.y += oy;
                  if (a.vel.y < b.vel.y) a.vel.y = b.vel.y;
                }
              } else if (ox <= oz) {
                const sgn = dx >= 0 ? 1 : -1;
                a.mesh.position.x -= sgn * ox * 0.5;
                b.mesh.position.x += sgn * ox * 0.5;
                const avg = (a.vel.x + b.vel.x) * 0.5;
                a.vel.x = avg - sgn * 0.12;
                b.vel.x = avg + sgn * 0.12;
              } else {
                const sgn = dz >= 0 ? 1 : -1;
                a.mesh.position.z -= sgn * oz * 0.5;
                b.mesh.position.z += sgn * oz * 0.5;
                const avg = (a.vel.z + b.vel.z) * 0.5;
                a.vel.z = avg - sgn * 0.12;
                b.vel.z = avg + sgn * 0.12;
              }
            }
          }
        }
      }

      // Step Live 3D Plasma Bolts & Physics Impulse Impacts!
      for (let i = bolts.length - 1; i >= 0; i--) {
        const bl = bolts[i];
        bl.life -= dt;
        bl.mesh.position.addScaledVector(bl.vel, dt);
        bl.light.position.copy(bl.mesh.position);

        let hit = bl.life <= 0 || bl.mesh.position.y <= 0.08 || bl.mesh.position.z < -5.9 || Math.abs(bl.mesh.position.x) > 7.5;
        if (!hit && pendulumGroup && bl.mesh.position.distanceTo(pendulumGroup.orb.position) < 0.72) {
          pendulumGroup.angVel += (bl.vel.x >= 0 ? 1 : -1) * 3.2;
          spawnExplosion(bl.mesh.position, 0x38bdf8, 12);
          onTriggerSfxRef.current?.('rope_snap_twang');
          hit = true;
        }
        if (!hit) {
          for (const b of dynamicBodies) {
            if (b.exploded) continue;
            const center = b.mesh.position.clone();
            if (b.isBarrel) center.y += 0.5;
            if (bl.mesh.position.distanceTo(center) < b.halfExt + 0.36) {
              hit = true;
              if (b.isBarrel) {
                b.exploded = true;
                b.mesh.visible = false;
                spawnExplosion(center, 0xff6b2b, 28);
                onTriggerSfxRef.current?.('explosion_thud');
                setStatusMsg('Explosive Barrel Detonated! Radial 3D shockwave launched nearby crates!');
                // Radial shockwave impulse to all dynamic bodies!
                dynamicBodies.forEach((other) => {
                  if (other.exploded) return;
                  const diff = other.mesh.position.clone().sub(center);
                  const d = Math.max(diff.length(), 0.4);
                  if (d < 7.5) {
                    const strength = (1 - d / 7.5) * 14.0;
                    other.vel.addScaledVector(diff.normalize(), strength);
                    other.vel.y += strength * 0.65;
                    other.angVel.set((Math.random() - 0.5) * 7, (Math.random() - 0.5) * 7, (Math.random() - 0.5) * 7);
                  }
                });
              } else {
                b.vel.addScaledVector(bl.vel.clone().normalize(), 8.5);
                b.vel.y += 3.2;
                b.angVel.set((Math.random() - 0.5) * 6, (Math.random() - 0.5) * 6, (Math.random() - 0.5) * 6);
                spawnExplosion(bl.mesh.position, 0x38bdf8, 14);
                onTriggerSfxRef.current?.('crate_wood_smash');
              }
              break;
            }
          }
        }
        if (hit) {
          if (bl.life > 0 && bl.mesh.position.y <= 0.12) {
            spawnExplosion(bl.mesh.position, 0x38bdf8, 8);
          }
          sceneContent.remove(bl.mesh);
          sceneContent.remove(bl.light);
          bolts.splice(i, 1);
        }
      }

      // Step Explosive & Plasma Debris Shards
      for (let i = sparks.length - 1; i >= 0; i--) {
        const sp = sparks[i];
        sp.life -= dt;
        sp.vel.y += gravityVal * 0.7 * dt;
        sp.mesh.position.addScaledVector(sp.vel, dt);
        sp.mesh.rotation.x += sp.angVel.x * dt;
        sp.mesh.rotation.y += sp.angVel.y * dt;
        if (sp.mesh.position.y < 0.08) {
          sp.mesh.position.y = 0.08;
          sp.vel.y = Math.abs(sp.vel.y) * 0.45;
          sp.vel.x *= 0.8;
          sp.vel.z *= 0.8;
        }
        const s = Math.max(0.01, Math.min(1, sp.life));
        sp.mesh.scale.setScalar(s);
        if (sp.life <= 0) {
          sceneContent.remove(sp.mesh);
          sparks.splice(i, 1);
        }
      }

      renderer.render(scene, camera);

      fpsFrames += 1;
      if (now - fpsClock >= 500) {
        setFps(Math.round((fpsFrames * 1000) / (now - fpsClock)));
        fpsFrames = 0;
        fpsClock = now;
      }
    };
    raf = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(raf);
      resizeObs.disconnect();
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      controls.dispose();
      envTex.dispose();
      pmrem.dispose();
      pbrMatCache.forEach((m) => m.dispose());
      renderer.dispose();
    };
  }, []);

  const handleSelectScene = (id: StudioSceneId) => {
    setSceneId(id);
    const p = SCENE_PRESETS[id];
    setFloorMatSlug(p.floorMat);
    setWallMatSlug(p.wallMat);
    setSunElev(p.sunElev);
    apiRef.current?.loadScene(id, id === 'inspector' ? inspectorMesh : undefined);
    onTriggerSfx?.('ui_click_confirm');
    setStatusMsg(
      id === 'inspector'
        ? `3D Turntable Inspector · /starter/meshes/${inspectorMesh}.glb`
        : `Loaded live 3D PBR world: ${p.label} (real .glb models + Albedo/Normal/ORM maps)`
    );
  };

  const handleInspectorMeshChange = (meshId: string) => {
    setInspectorMesh(meshId);
    setSceneId('inspector');
    apiRef.current?.loadScene('inspector', meshId);
    onTriggerSfx?.('ui_click_confirm');
    setStatusMsg(`Loaded real binary .glb: /starter/meshes/${meshId}.glb`);
  };

  const cycleGravity = () => {
    const next = gravityMode === 'earth' ? 'lunar' : gravityMode === 'lunar' ? 'zero' : 'earth';
    setGravityMode(next);
    apiRef.current?.setGravity(next === 'earth' ? -14.5 : next === 'lunar' ? -3.6 : 0.0);
    onTriggerSfx?.('gravity_field_hum');
    setStatusMsg(
      next === 'zero'
        ? 'Gravity Field: 0.0G Zero-G Chamber Active!'
        : next === 'lunar'
          ? 'Gravity Field: 0.25G Lunar Gravity Dome Active!'
          : 'Gravity Field: 1.0G Standard Earth Gravity'
    );
  };

  return (
    <div className="space-y-4">
      {/* Top 3D Scene Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {(Object.keys(SCENE_PRESETS) as StudioSceneId[]).map((id) => {
            const p = SCENE_PRESETS[id];
            const active = sceneId === id;
            return (
              <button
                key={id}
                onClick={() => handleSelectScene(id)}
                className={`px-3.5 py-1.5 rounded-full text-xs font-medium transition cursor-pointer ${
                  active
                    ? 'bg-white text-slate-950 font-semibold shadow-sm'
                    : 'text-slate-400 hover:text-white bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.07]'
                }`}
              >
                {p.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2 text-[11px] font-mono text-slate-400">
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-emerald-400/10 border border-emerald-400/25 text-emerald-300">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
            LIVE WEBGL2 PBR · {fps} FPS
          </span>
        </div>
      </div>

      {/* Main Real-Time 16:9 WebGL2 PBR 3D Viewport */}
      <div className="surface-card rounded-3xl overflow-hidden">
        <div className="relative aspect-video bg-[#04070e] select-none overflow-hidden">
          {webglError ? (
            <div className="w-full h-full flex items-center justify-center text-sm text-slate-400 p-8 text-center">
              {webglError}
            </div>
          ) : (
            <div ref={containerRef} className="w-full h-full cursor-grab active:cursor-grabbing" />
          )}

          {/* Minimal Corner HUD Overlay (Real Telemetry, Zero Clutter) */}
          <div className="pointer-events-none absolute top-3.5 left-3.5 flex flex-wrap items-center gap-2">
            <span className="px-3 py-1 rounded-full bg-black/65 backdrop-blur-md border border-white/10 text-[10px] font-mono text-slate-200 flex items-center gap-1.5">
              <Orbit className="w-3 h-3 text-sky-400" />
              Drag Orbit · Scroll Zoom · WASD Walk · Shift+Click Fire
            </span>
          </div>

          {sceneId === 'inspector' && (
            <div className="absolute top-3.5 right-3.5 z-10">
              <select
                value={inspectorMesh}
                onChange={(e) => handleInspectorMeshChange(e.target.value)}
                className="px-3 py-1.5 rounded-full bg-black/80 backdrop-blur-md border border-sky-400/40 text-xs font-mono text-white cursor-pointer focus:outline-none"
              >
                {MESH_CATALOG.map((m) => (
                  <option key={m.id} value={m.id} className="bg-[#09101d]">
                    {m.id}.glb ({m.category})
                  </option>
                ))}
              </select>
            </div>
          )}

          {/* Subtle Center Aim Reticle */}
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center opacity-35">
            <Crosshair className="w-4 h-4 text-sky-300" />
          </div>
        </div>

        {/* Live Interactive Physics & Lighting Control Deck */}
        <div className="p-4 sm:px-6 bg-[#050810] border-t border-white/[0.06] space-y-4">
          {/* Row 1: Real 3D Physics Actions + Live Sun Elevation Slider */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <button
                onClick={() => apiRef.current?.firePlasma()}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-sky-400 hover:bg-sky-300 text-slate-950 text-xs font-semibold transition cursor-pointer"
              >
                <Zap className="w-3.5 h-3.5 fill-current" />
                Fire 3D Plasma
              </button>
              <button
                onClick={() => apiRef.current?.dropCrate()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-xs text-slate-200 transition cursor-pointer"
              >
                <Box className="w-3.5 h-3.5 text-amber-300" />
                + Drop Crate ({crateCount})
              </button>
              <button
                onClick={cycleGravity}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-xs font-mono text-slate-200 transition cursor-pointer"
              >
                <Sparkles className="w-3.5 h-3.5 text-violet-300" />
                {gravityMode === 'earth'
                  ? '1.0G Earth'
                  : gravityMode === 'lunar'
                    ? '0.25G Lunar'
                    : '0.0G Zero-G'}
              </button>
              <button
                onClick={() => apiRef.current?.resetScene()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-white/[0.04] hover:bg-white/[0.10] border border-white/[0.08] text-xs text-slate-300 transition cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" />
                Reset
              </button>
            </div>

            {/* Real-Time Sun Angle / Time of Day Slider */}
            <div className="flex items-center gap-3 text-xs font-mono text-slate-400">
              <Sun className="w-3.5 h-3.5 text-amber-300 shrink-0" />
              <span>Sun {sunElev}°</span>
              <input
                type="range"
                min={6}
                max={78}
                value={sunElev}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setSunElev(v);
                  apiRef.current?.applySun(v);
                }}
                className="w-28 sm:w-36 minimal-slider"
              />
            </div>
          </div>

          {/* Row 2: Live Real PBR Material Swappers (Loads Actual Albedo + Normal + ORM Maps!) */}
          <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-white/[0.05] text-[11px] font-mono">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-slate-500 flex items-center gap-1 mr-1">
                <Wand2 className="w-3 h-3 text-sky-400" />
                FLOOR PBR:
              </span>
              {FLOOR_SWATCHES.slice(0, 7).map((s) => (
                <button
                  key={s.slug}
                  onClick={() => {
                    setFloorMatSlug(s.slug);
                    apiRef.current?.applyFloorMat(s.slug);
                    onTriggerSfx?.('ui_click_confirm');
                  }}
                  className={`px-2.5 py-1 rounded-full transition cursor-pointer ${
                    floorMatSlug === s.slug
                      ? 'bg-sky-400/20 text-sky-200 border border-sky-400/40'
                      : 'text-slate-400 hover:text-white bg-white/[0.03] border border-white/[0.06]'
                  }`}
                >
                  {s.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2 text-slate-400">
              <span>WALL PBR:</span>
              <select
                value={wallMatSlug}
                onChange={(e) => {
                  setWallMatSlug(e.target.value);
                  apiRef.current?.applyWallMat(e.target.value);
                }}
                className="px-2.5 py-1 rounded-full bg-[#0b1120] border border-white/10 text-slate-200 cursor-pointer focus:outline-none"
              >
                {WALL_SWATCHES.map((w) => (
                  <option key={w.slug} value={w.slug}>
                    {w.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="text-[11px] font-mono text-slate-500 truncate">
            {statusMsg}
          </div>
        </div>
      </div>
    </div>
  );
};
