import { describe, expect, it } from 'vitest'
import { encodeHfPath, encodeHfRevision, isSafeHfRepoId } from '../formats/common/hfUrl'
import { isSafeRangeResponse } from '../formats/common/binaryReader'
import { SVG } from '../engine/render/svg'
import { sanitizeHexAccent, scopeId, stylesheet } from '../engine/render/tokens'

describe('security hardening (#160)', () => {
  it('encodes HF revisions safely and rejects dot/traversal repo and path segments', () => {
    expect(encodeHfRevision('main')).toBe('main')
    expect(encodeHfRevision('refs/pr/42')).toBe('refs/pr/42')
    expect(encodeHfRevision('feat?x=1#frag%20')).toBe('feat%3Fx%3D1%23frag%2520')
    expect(() => encodeHfRevision('../main')).toThrow()
    expect(() => encodeHfRevision('refs/./main')).toThrow()

    expect(encodeHfPath('unet/diffusion_pytorch_model.safetensors')).toBe('unet/diffusion_pytorch_model.safetensors')
    expect(encodeHfPath('sub dir/a?b.safetensors')).toBe('sub%20dir/a%3Fb.safetensors')
    expect(() => encodeHfPath('../secret')).toThrow()

    expect(isSafeHfRepoId('Qwen/Qwen3-0.6B')).toBe(true)
    expect(isSafeHfRepoId('../evil')).toBe(false)
    expect(isSafeHfRepoId('./evil')).toBe(false)
    expect(isSafeHfRepoId('org/..')).toBe(false)
    expect(isSafeHfRepoId('org/.')).toBe(false)
    expect(isSafeHfRepoId('org/repo/extra')).toBe(false)
  })

  it('fails closed on unbounded HTTP 200 responses after CDN redirects', () => {
    // Non-streaming mock Response simulating a browser redirect to a Hugging Face CDN host without Content-Length
    const fakeRedirectedRes = {
      status: 200,
      url: 'https://cas-bridge.xethub.hf.co/xet-bridge-us/abc/model.safetensors',
      headers: new Headers(),
      body: null,
    } as unknown as Response

    expect(isSafeRangeResponse(fakeRedirectedRes, 1024 * 1024)).toBe(false)
    expect(isSafeRangeResponse(fakeRedirectedRes, 1024 * 1024, { allowUnboundedBody: true })).toBe(true)

    const ok206 = {
      status: 206,
      url: 'https://cdn-lfs.hf.co/repos/model.safetensors',
      headers: new Headers({ 'Content-Range': 'bytes 0-7/100000000' }),
      body: null,
    } as unknown as Response
    expect(isSafeRangeResponse(ok206, 1024)).toBe(true)

    const bounded200 = {
      status: 200,
      url: 'https://cas-bridge.xethub.hf.co/small.safetensors',
      headers: new Headers({ 'Content-Length': '512' }),
      body: null,
    } as unknown as Response
    expect(isSafeRangeResponse(bounded200, 1024)).toBe(true)
  })

  it('validates accent hex colors, restricts scopeId, and escapes SVG attributes and style tags', () => {
    expect(sanitizeHexAccent('#2B6CB0')).toBe('#2b6cb0')
    expect(sanitizeHexAccent('rgb(1,2,3)')).toBe('#14161a')
    expect(sanitizeHexAccent('#fff; } body { display:none')).toBe('#14161a')
    expect(scopeId('rgb(1,2,3)')).toBe('skemora-14161a')
    expect(scopeId('x" onclick="alert(1)')).toBe('skemora-14161a')

    const css = stylesheet('red; } body { background: url(javascript:alert(1)) } .x { color: red')
    expect(css).not.toContain('url(javascript')
    expect(css).not.toContain('body {')
    expect(css).toContain('#skemora-14161a')

    const g = new SVG()
    g.rect(0, 0, 10, 10, 4, 'box" onload="alert(1)')
    g.text(5, 5, 'hi', 12, 't" x="99', 'middle" y="1', '700" evil="x')
    g.path('M 0 0" onclick="alert(1)', 'flow" id="p')
    const doc = g.document(100, 100, '.a{fill:red}</style><script>alert(1)</script>', 'bad" id="x')
    expect(doc).not.toContain('" onload="alert(1)')
    expect(doc).not.toContain('" onclick="alert(1)')
    expect(doc).not.toContain('<script>')
    expect(doc).toContain('id="badidx"')
    expect(doc).toContain('&quot; onload=&quot;')
  })
})
