import * as THREE from 'three'
import { OBSERVATORY_STAGE_PALETTE, TENSOR_ROLES, type TensorSemanticRole } from '../../styles/tokens'

/**
 * Plane 0: Calibrated Studio Dome shader with tungsten key pool,
 * warm upper-right rim bloom, and procedural hash dithering (±0.5/255)
 * to eliminate 8-bit gradient banding.
 */
export function createStudioDomeMaterial(isDark: boolean): THREE.ShaderMaterial {
  const pal = isDark ? OBSERVATORY_STAGE_PALETTE.dark : OBSERVATORY_STAGE_PALETTE.light
  return new THREE.ShaderMaterial({
    depthWrite: false,
    depthTest: false,
    uniforms: {
      uCenterColor: { value: new THREE.Color(pal.domeCenter) },
      uEdgeColor: { value: new THREE.Color(pal.domeEdge) },
      uRimColor: { value: new THREE.Color(isDark ? '#F2A93B' : '#E7C99E') },
      uIsDark: { value: isDark ? 1.0 : 0.0 },
      uTime: { value: 0.0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = vec4(position.xy, 0.9999, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uCenterColor;
      uniform vec3 uEdgeColor;
      uniform vec3 uRimColor;
      uniform float uIsDark;
      uniform float uTime;
      varying vec2 vUv;

      // Fast blue-noise-like hash dithering (±0.5/255) to eliminate gradient banding
      float hash12(vec2 p) {
        vec3 p3 = fract(vec3(p.xyx) * 0.1031);
        p3 += dot(p3, p3.yzx + 33.33);
        return fract((p3.x + p3.y) * p3.z);
      }

      void main() {
        vec2 poolCenter = vec2(0.66, 0.52);
        float d = length((vUv - poolCenter) * vec2(1.18, 0.96));
        float radial = smoothstep(0.0, 0.92, d);
        vec3 col = mix(uCenterColor, uEdgeColor, radial);

        // Warm upper-right tungsten rim wash
        vec2 rimPos = vec2(0.84, 0.88);
        float rd = length((vUv - rimPos) * vec2(1.05, 1.18));
        float rimWash = exp(-rd * rd * 4.2) * (uIsDark > 0.5 ? 0.11 : 0.14);
        col += uRimColor * rimWash;

        // Faint cool fill wash in lower-left for optical separation
        float fillWash = exp(-dot(vUv - vec2(0.18, 0.24), vUv - vec2(0.18, 0.24)) * 3.5);
        col += vec3(0.16, 0.24, 0.38) * fillWash * (uIsDark > 0.5 ? 0.06 : 0.015);

        // Anti-banding dither ±0.5/255
        float dither = (hash12(gl_FragCoord.xy) - 0.5) / 255.0;
        col += dither;

        gl_FragColor = vec4(col, 1.0);
      }
    `,
  })
}

export interface WaferMaterialOptions {
  role: TensorSemanticRole
  isDark: boolean
  cols?: number
  rows?: number
  headDivisions?: number
  opacity?: number
  boost?: number
  notched?: boolean
  dotDensity?: number
  depthWrite?: boolean
}

/**
 * Plane 3: Precision-machined smoked mineral-glass (dark) / frosted ceramic (light)
 * optical wafer shader with:
 *   - fwidth() derivative-antialiased internal matrix grid (razor sharp at any zoom)
 *   - delicate brushed-amber attention-head divisions
 *   - view-dependent Fresnel rim lighting tinted by semantic tensor role
 *   - optional notched log-compression scale break for 151,936-row vocab slabs
 *   - optional animated pulsing activation dots
 */
export function createWaferMaterial(opts: WaferMaterialOptions): THREE.ShaderMaterial {
  const roleSpec = TENSOR_ROLES[opts.role]
  const baseHex = opts.isDark ? roleSpec.color.dark : roleSpec.color.light
  const deepHex = opts.isDark ? roleSpec.deep.dark : roleSpec.deep.light
  const pal = opts.isDark ? OBSERVATORY_STAGE_PALETTE.dark : OBSERVATORY_STAGE_PALETTE.light

  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: opts.depthWrite ?? true,
    uniforms: {
      uRoleColor: { value: new THREE.Color(baseHex) },
      uDeepColor: { value: new THREE.Color(deepHex) },
      uRimAmber: { value: new THREE.Color(pal.rimLight) },
      uSurfaceTone: { value: new THREE.Color(opts.isDark ? '#161A23' : '#F4F1EB') },
      uIsDark: { value: opts.isDark ? 1.0 : 0.0 },
      uCols: { value: opts.cols ?? 16.0 },
      uRows: { value: opts.rows ?? 8.0 },
      uHeadDivs: { value: opts.headDivisions ?? 0.0 },
      uOpacity: { value: opts.opacity ?? 0.92 },
      uBoost: { value: opts.boost ?? 0.5 },
      uNotched: { value: opts.notched ? 1.0 : 0.0 },
      uDotDensity: { value: opts.dotDensity ?? 0.0 },
      uTime: { value: 0.0 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vNormalW;
      varying vec3 vPosW;
      varying vec2 vUv;
      void main() {
        vUv = uv;
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vPosW = worldPos.xyz;
        vNormalW = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uRoleColor;
      uniform vec3 uDeepColor;
      uniform vec3 uRimAmber;
      uniform vec3 uSurfaceTone;
      uniform float uIsDark;
      uniform float uCols;
      uniform float uRows;
      uniform float uHeadDivs;
      uniform float uOpacity;
      uniform float uBoost;
      uniform float uNotched;
      uniform float uDotDensity;
      uniform float uTime;

      varying vec3 vNormalW;
      varying vec3 vPosW;
      varying vec2 vUv;

      float gridLine(float coord, float lineWidthPx) {
        float w = max(fwidth(coord), 0.0001);
        float d = min(fract(coord), 1.0 - fract(coord));
        return 1.0 - smoothstep(0.0, w * lineWidthPx, d);
      }

      void main() {
        if (uOpacity < 0.008) discard;
        vec3 N = normalize(vNormalW);
        vec3 V = normalize(cameraPosition - vPosW);

        // Two-lamp optical bench lighting (warm tungsten key + cool fill)
        vec3 Lkey = normalize(vec3(0.55, 0.78, 0.62));
        vec3 Lfill = normalize(vec3(-0.7, 0.25, 0.45));
        float key = max(dot(N, Lkey), 0.0);
        float fill = max(dot(N, Lfill), 0.0);
        vec3 H = normalize(Lkey + V);
        float spec = pow(max(dot(N, H), 0.0), 42.0) * (uIsDark > 0.5 ? 0.34 : 0.18);

        // Smoked mineral glass (dark) vs vivid frosted sapphire ceramic (light)
        float tintMix = mix(0.28, 0.78, uBoost);
        vec3 lightTarget = mix(uRoleColor, uDeepColor, 0.24);
        vec3 body = uIsDark > 0.5
          ? mix(uSurfaceTone, uDeepColor, tintMix * 0.88)
          : mix(uSurfaceTone, lightTarget, mix(0.32, 0.66, uBoost));
        vec3 lit = body * (uIsDark > 0.5 ? (0.58 + 0.56 * key + 0.18 * fill) : (0.72 + 0.38 * key + 0.14 * fill))
          + vec3(1.0, 0.94, 0.84) * spec;

        // fwidth() antialiased internal matrix subdivisions
        float gx = gridLine(vUv.x * uCols, 1.15);
        float gy = gridLine(vUv.y * uRows, 1.15);
        float cellGrid = max(gx, gy) * mix(0.22, 0.56, uBoost);
        lit = mix(lit, uIsDark > 0.5 ? uRoleColor : uDeepColor, cellGrid * (uIsDark > 0.5 ? 0.82 : 0.56));

        // Brushed amber head division grooves (e.g. 16 Q heads on W_Q)
        if (uHeadDivs > 1.0) {
          float hLine = gridLine(vUv.x * uHeadDivs, 1.75);
          lit = mix(lit, uRimAmber, hLine * mix(0.25, 0.72, uBoost));
        }

        // Subtle pulsing cell activation dots (illustrative texture)
        if (uDotDensity > 0.0) {
          vec2 cell = vec2(vUv.x * uCols, vUv.y * uRows);
          vec2 cid = floor(cell);
          vec2 cf = fract(cell) - 0.5;
          float dotDist = length(cf);
          float h = fract(sin(dot(cid, vec2(127.1, 311.7))) * 43758.5453);
          float pulse = 0.5 + 0.5 * sin(uTime * 1.9 + h * 18.0);
          float dotMask = (1.0 - smoothstep(0.11, 0.19, dotDist)) * smoothstep(0.45, 0.95, h) * uDotDensity * pulse;
          lit += mix(uRoleColor, uRimAmber, 0.35) * dotMask * (uIsDark > 0.5 ? 0.55 : 0.35);
        }

        // Notched log-compression scale break for 151,936-row vocab slabs
        if (uNotched > 0.5) {
          float band = abs(vUv.y - 0.5);
          float notch = smoothstep(0.055, 0.035, band);
          float stripe = step(0.5, fract((vUv.x * 16.0 + vUv.y * 3.0)));
          lit = mix(lit, uRimAmber, notch * stripe * 0.48);
        }

        // Crisp Fresnel rim glow (signature anodized glass optical edge)
        float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.8);
        vec3 rimCol = mix(uRoleColor, uRimAmber, uBoost > 0.75 ? 0.25 : 0.0);
        lit += rimCol * fresnel * mix(0.28, 0.92, uBoost) * (uIsDark > 0.5 ? 1.05 : 0.58);

        float edgeDist = min(min(vUv.x, 1.0 - vUv.x), min(vUv.y, 1.0 - vUv.y));
        float edgeBevel = 1.0 - smoothstep(0.0, 0.032, edgeDist);
        lit = mix(lit, rimCol, edgeBevel * mix(0.20, 0.55, uBoost));

        gl_FragColor = vec4(lit, clamp(uOpacity, 0.0, 1.0));
      }
    `,
  })
}

/**
 * Razor-thin tungsten / cyan laser slice sheet sweeping across the SafeTensors monolith.
 */
export function createLaserSliceMaterial(colorHex: string): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uColor: { value: new THREE.Color(colorHex) },
      uOpacity: { value: 0.0 },
      uTime: { value: 0.0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      uniform float uOpacity;
      uniform float uTime;
      varying vec2 vUv;
      void main() {
        vec2 c = vUv - 0.5;
        float dist = max(abs(c.x), abs(c.y));
        float rim = smoothstep(0.42, 0.495, dist) * (1.0 - smoothstep(0.495, 0.505, dist));
        float scan = exp(-pow((vUv.y - fract(uTime * 0.42)) * 9.0, 2.0)) * 0.45;
        float body = 0.14 + rim * 0.9 + scan;
        gl_FragColor = vec4(uColor, clamp(body * uOpacity, 0.0, 1.0));
      }
    `,
  })
}
