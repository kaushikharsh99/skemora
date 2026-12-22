import * as THREE from 'three'

/**
 * Shared procedural Chamfered Optical-Wafer ShaderMaterial.
 * Used across every transformed chapter view (Ch 01 Code Fold, Ch 04 RMSNorm,
 * Ch 05 Attention QKV & 5x5 Score Wafer, Ch 07 Output Head Plinth & Monoliths)
 * so the entire homepage shares ONE physical instrument aesthetic matching Qwen3-0.6B.
 */
export function createChamferedWaferMaterial(opts: {
  bodyColor: number
  rimColor: number
  gridColor: number
  gridDensity?: [number, number]
  opacity?: number
  side?: THREE.Side
  depthWrite?: boolean
  gridStrength?: number
}) {
  return new THREE.ShaderMaterial({
    transparent: true,
    side: opts.side ?? THREE.DoubleSide,
    depthWrite: opts.depthWrite ?? true,
    uniforms: {
      uBodyColor: { value: new THREE.Color(opts.bodyColor) },
      uRimColor: { value: new THREE.Color(opts.rimColor) },
      uGridColor: { value: new THREE.Color(opts.gridColor) },
      uGridDensity: { value: new THREE.Vector2(...(opts.gridDensity ?? [12, 6])) },
      uGridStrength: { value: opts.gridStrength ?? 0.34 },
      uOpacity: { value: opts.opacity ?? 0.94 },
      uHighlight: { value: 0.0 },
      uScanWave: { value: -1.0 },
      uTickLines: { value: 0.0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vNormalW;
      varying vec3 vViewDir;
      void main() {
        vUv = uv;
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vNormalW = normalize(mat3(modelMatrix) * normal);
        vViewDir = normalize(cameraPosition - worldPos.xyz);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uBodyColor;
      uniform vec3 uRimColor;
      uniform vec3 uGridColor;
      uniform vec2 uGridDensity;
      uniform float uGridStrength;
      uniform float uOpacity;
      uniform float uHighlight;
      uniform float uScanWave;
      uniform float uTickLines;
      varying vec2 vUv;
      varying vec3 vNormalW;
      varying vec3 vViewDir;

      // Analytical crisp etched grid (compatible across GLSL ES 1.00 / WebGL1 / WebGL2 / SwiftShader)
      float etchedGrid(vec2 uv, vec2 cells) {
        vec2 g = fract(uv * cells);
        vec2 dist = min(g, 1.0 - g);
        float lw = 0.042;
        float lx = 1.0 - smoothstep(0.0, lw, dist.x);
        float ly = 1.0 - smoothstep(0.0, lw, dist.y);
        return clamp(max(lx, ly), 0.0, 1.0);
      }

      void main() {
        float ndotv = clamp(abs(dot(vNormalW, vViewDir)), 0.0, 1.0);
        float fresnel = pow(1.0 - ndotv, 2.3);

        // Edge bevel hairline frame
        vec2 edge = min(vUv, 1.0 - vUv);
        float border = 1.0 - smoothstep(0.012, 0.036, min(edge.x, edge.y));

        // Etched internal atlas subdivisions
        float grid = etchedGrid(vUv, uGridDensity) * uGridStrength;

        // Horizontal subtle percentage graduation ticks (for Output Head probability monoliths)
        float tickG = abs(fract(vUv.y * 5.0) - 0.5);
        float ticks = (1.0 - smoothstep(0.0, 0.025, 0.5 - tickG)) * uTickLines * (0.35 + 0.65 * border);

        // Optional clean architectural scan highlight (zero flakes!)
        float scan = uScanWave >= 0.0 ? exp(-pow((vUv.y - uScanWave) * 16.0, 2.0)) * 0.58 : 0.0;

        // Top-lit subtle architectural shading across chamfered faces
        float lightFace = 0.84 + 0.16 * clamp(vNormalW.y * 0.7 + vNormalW.z * 0.5, 0.0, 1.0);

        vec3 col = uBodyColor * lightFace;
        col = mix(col, uGridColor, clamp(grid + ticks * 0.5, 0.0, 0.85));
        col = mix(col, uRimColor, clamp(border * 0.76 + fresnel * 0.44 + uHighlight * 0.46 + scan, 0.0, 1.0));
        col += uRimColor * (uHighlight * 0.24 + scan * 0.30);

        gl_FragColor = vec4(col, clamp(uOpacity, 0.0, 1.0));
      }
    `,
  })
}

export interface MorphPose {
  position: THREE.Vector3
  rotation: THREE.Euler
  scale: THREE.Vector3
  opacity?: number
}

export function applyMorphPose(
  obj: THREE.Object3D,
  assembled: MorphPose,
  expanded: MorphPose,
  t: number,
) {
  const ct = THREE.MathUtils.clamp(t, 0, 1)
  const s = ct * ct * (3 - 2 * ct)
  obj.position.lerpVectors(assembled.position, expanded.position, s)
  obj.scale.lerpVectors(assembled.scale, expanded.scale, s)
  obj.rotation.set(
    THREE.MathUtils.lerp(assembled.rotation.x, expanded.rotation.x, s),
    THREE.MathUtils.lerp(assembled.rotation.y, expanded.rotation.y, s),
    THREE.MathUtils.lerp(assembled.rotation.z, expanded.rotation.z, s),
  )
}
