export const WALL_VERT = /* glsl */ `
out vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`

/**
 * One matrix, from far away (average strength of 8x8 cells) to single cells with
 * their real values. The switch depends only on how many pixels a cell covers.
 */
export const WALL_FRAG = /* glsl */ `
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;
uniform sampler2D uOver, uFine, uChars, uGlyphs;
uniform vec2 uCells, uTarget, uTile;
uniform float uHasFine, uOpacity, uDim, uFlip, uSolo, uExact, uRowFocus, uFire, uGlyphCount, uPaper;
uniform vec3 uBg, uLow, uHigh, uNegative, uWave, uCard, uInk, uMuted;

float glyph(ivec2 tc, int slot, vec2 g, vec2 dx, vec2 dy) {
  if (g.x < 0.0 || g.x > 1.0 || g.y < 0.0 || g.y > 1.0) return 0.0;
  float idx = floor(texelFetch(uChars, ivec2(tc.x * 16 + slot, tc.y), 0).r * 255.0 + 0.5);
  if (idx > uGlyphCount - 0.5) return 0.0;
  return textureGrad(uGlyphs, vec2((idx + g.x) / uGlyphCount, g.y), dx, dy).r;
}

float line(ivec2 tc, vec2 f, int first, int count, vec4 box, vec2 ddx, vec2 ddy) {
  vec2 size = vec2(box.z / float(count), box.w);
  vec2 p = (f - box.xy) / size;
  int slot = int(floor(p.x));
  if (slot < 0 || slot >= count) return 0.0;
  vec2 s = 1.0 / vec2(size.x * uGlyphCount, size.y);
  return glyph(tc, first + slot, vec2(fract(p.x), p.y), ddx * s, ddy * s);
}

void main() {
  vec2 at = vec2(vUv.x, 1.0 - vUv.y);
  vec2 cell = at * uCells;
  vec2 ddx = dFdx(cell), ddy = dFdy(cell);
  float px = 1.0 / max(1e-6, max(length(ddx), length(ddy)));
  vec2 id = floor(cell), f = cell - id;

  float coarse = texture(uOver, at).r;
  vec3 col = mix(uLow, uHigh, clamp(pow(coarse, 0.8) * 1.15, 0.0, 1.0));

  float near = smoothstep(0.8, 3.0, px) * uHasFine;
  if (near > 0.0) {
    float s = textureLod(uFine, (id + 0.5) / uCells, 0.0).r * 2.0 - 1.0;
    vec3 fine = s > 0.0 ? mix(uLow, uHigh, pow(s, 0.7)) : mix(uLow, uNegative, pow(-s, 0.7));
    col = mix(col, fine, near);
  }
  vec2 e = min(f, 1.0 - f);
  float gap = 1.0 - smoothstep(0.025, 0.025 + 1.5 / px, min(e.x, e.y));
  col = mix(col, uBg, gap * smoothstep(4.0, 12.0, px));

  bool isTarget = all(equal(id, uTarget));
  ivec2 tc = ivec2(id - uTile);
  if (uFlip > 0.0 && all(greaterThanEqual(tc, ivec2(0))) && all(lessThan(tc, ivec2(64)))) {
    float turn = clamp(uFlip * 2.2 - length(id - uTarget) / 14.0, 0.0, 1.0);
    float c = cos(3.14159265 * turn);
    vec2 g = vec2((f.x - 0.5) / max(abs(c), 0.02) + 0.5, f.y);
    vec3 back = uBg;
    if (g.x < 0.03 || g.x > 0.97 || g.y < 0.03 || g.y > 0.97) col = turn > 0.0 ? back : col;
    else if (turn > 0.5) {
      col = mix(uCard, col, 0.34);
      float show = smoothstep(18.0, 44.0, px);
      float value = line(tc, g, 0, 6, vec4(0.10, 0.34, 0.80, 0.267), ddx, ddy);
      float place = line(tc, g, 6, 10, vec4(0.20, 0.72, 0.60, 0.12), ddx, ddy);
      float keep = isTarget ? 1.0 - uExact : 1.0;
      col = mix(col, uInk, value * show * keep);
      col = mix(col, uMuted, place * show * 0.8);
    }
    col = mix(uBg, col, mix(1.0, 0.55 + 0.45 * abs(c), step(0.001, turn) * step(turn, 0.999)));
  }
  if (!isTarget) col = mix(col, uBg, 0.97 * uSolo);
  if (id.y != uTarget.y) col = mix(col, uBg, 0.86 * uRowFocus);

  float front = uFire * (uCells.y + 500.0) - 160.0;
  float behind = front - cell.y;
  float wave = uFire > 0.0 && uFire < 1.0 ? (behind > 0.0 ? exp(-behind / 170.0) : exp(behind / 26.0)) : 0.0;
  // Light adds up on black. On paper it has to tint instead, or it would vanish into white.
  float lit = wave * (0.35 + 0.8 * coarse);
  col = mix(col + uWave * lit, mix(col, uWave, min(1.0, lit * 1.4)), uPaper);
  outColor = vec4(mix(uBg, col, uDim), uOpacity);
}`

export const SLAB_VERT = /* glsl */ `
out vec3 vN, vP;
uniform vec3 uSize;
void main() {
  vN = normalize(mat3(modelMatrix) * normal);
  vP = position / uSize + 0.5;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`

export const SLAB_FRAG = /* glsl */ `
precision highp float;
in vec3 vN, vP;
out vec4 outColor;
uniform vec3 uColor, uFlash, uBg;
uniform vec2 uLines;
uniform float uLight, uGlow, uOpacity, uPaper;
float rule(float v, float n) {
  float x = v * n, w = fwidth(x) * 1.2;
  float d = abs(fract(x + 0.5) - 0.5);
  return (1.0 - smoothstep(0.0, max(w, 0.02), d)) * (1.0 - smoothstep(0.25, 0.6, w));
}
void main() {
  vec3 n = normalize(vN);
  float shade = 0.50 + 0.34 * max(0.0, n.z) + 0.30 * max(0.0, n.y) + 0.10 * max(0.0, -n.x);
  vec3 col = uColor * shade;
  float r = max(rule(vP.x, uLines.x), abs(n.y) > 0.5 ? rule(vP.z, 4.0) : rule(vP.y, uLines.y));
  col = mix(col, col * 1.55 + 0.05, r * 0.45);
  // Pale slabs look washed out on paper, so resting ones keep more of their colour there.
  col = mix(uBg, col, mix(uLight, smoothstep(0.0, 0.85, uLight), uPaper));
  col = mix(col + uFlash * uGlow, mix(col, uFlash, min(1.0, uGlow * 1.6)), uPaper);
  outColor = vec4(col, uOpacity);
}`
