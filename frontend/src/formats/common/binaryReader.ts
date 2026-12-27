/**
 * Shared bounded binary reader, HTTP Range guard, and unified header-size cap
 * across all local (`File.slice`) and remote (`Range`) checkpoint loaders.
 */

export const MAX_HEADER_BYTES = 100 * 1024 * 1024 // 100 MB unified header cap
export const MAX_UNRANGED_PROBE_BYTES = 1 * 1024 * 1024 // 1 MB cap if server ignores Range on initial probe

export class BufferUnderflowError extends Error {
  readonly needed: number
  readonly remaining: number
  constructor(needed: number, remaining: number) {
    super(`Unexpected EOF: needed ${needed} bytes, ${remaining} bytes remaining`)
    this.name = 'BufferUnderflowError'
    this.needed = needed
    this.remaining = remaining
  }
}

export class BinaryReader {
  private readonly view: DataView
  private readonly bytes: Uint8Array
  private readonly decoder = new TextDecoder('utf-8', { fatal: false })
  pos = 0

  constructor(input: Uint8Array | ArrayBuffer, byteOffset = 0, byteLength?: number) {
    if (input instanceof Uint8Array) {
      this.bytes = byteLength !== undefined
        ? input.subarray(byteOffset, byteOffset + byteLength)
        : byteOffset > 0
          ? input.subarray(byteOffset)
          : input
      this.view = new DataView(this.bytes.buffer, this.bytes.byteOffset, this.bytes.byteLength)
    } else {
      this.bytes = byteLength !== undefined
        ? new Uint8Array(input, byteOffset, byteLength)
        : new Uint8Array(input, byteOffset)
      this.view = new DataView(this.bytes.buffer, this.bytes.byteOffset, this.bytes.byteLength)
    }
  }

  get length(): number {
    return this.bytes.byteLength
  }

  get remaining(): number {
    return this.bytes.byteLength - this.pos
  }

  private ensure(n: number): void {
    if (!Number.isSafeInteger(n) || n < 0 || this.pos + n > this.bytes.byteLength) {
      throw new BufferUnderflowError(n, this.remaining)
    }
  }

  seek(offset: number): void {
    if (!Number.isSafeInteger(offset) || offset < 0 || offset > this.bytes.byteLength) {
      throw new BufferUnderflowError(offset, this.remaining)
    }
    this.pos = offset
  }

  skip(n: number): void {
    this.ensure(n)
    this.pos += n
  }

  take(n: number): Uint8Array {
    this.ensure(n)
    const slice = this.bytes.subarray(this.pos, this.pos + n)
    this.pos += n
    return slice
  }

  u8(): number {
    this.ensure(1)
    return this.view.getUint8(this.pos++)
  }

  i8(): number {
    this.ensure(1)
    return this.view.getInt8(this.pos++)
  }

  u16(littleEndian = true): number {
    this.ensure(2)
    const v = this.view.getUint16(this.pos, littleEndian)
    this.pos += 2
    return v
  }

  i16(littleEndian = true): number {
    this.ensure(2)
    const v = this.view.getInt16(this.pos, littleEndian)
    this.pos += 2
    return v
  }

  u32(littleEndian = true): number {
    this.ensure(4)
    const v = this.view.getUint32(this.pos, littleEndian)
    this.pos += 4
    return v
  }

  i32(littleEndian = true): number {
    this.ensure(4)
    const v = this.view.getInt32(this.pos, littleEndian)
    this.pos += 4
    return v
  }

  f32(littleEndian = true): number {
    this.ensure(4)
    const v = this.view.getFloat32(this.pos, littleEndian)
    this.pos += 4
    return v
  }

  f64(littleEndian = true): number {
    this.ensure(8)
    const v = this.view.getFloat64(this.pos, littleEndian)
    this.pos += 8
    return v
  }

  u64Big(littleEndian = true): bigint {
    this.ensure(8)
    const v = this.view.getBigUint64(this.pos, littleEndian)
    this.pos += 8
    return v
  }

  i64Big(littleEndian = true): bigint {
    this.ensure(8)
    const v = this.view.getBigInt64(this.pos, littleEndian)
    this.pos += 8
    return v
  }

  u64(littleEndian = true): number {
    const v = this.u64Big(littleEndian)
    if (v > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new Error(`64-bit unsigned integer exceeds safe JS integer range: ${v.toString()}`)
    }
    return Number(v)
  }

  i64(littleEndian = true): number {
    const v = this.i64Big(littleEndian)
    if (v > BigInt(Number.MAX_SAFE_INTEGER) || v < BigInt(Number.MIN_SAFE_INTEGER)) {
      throw new Error(`64-bit signed integer exceeds safe JS integer range: ${v.toString()}`)
    }
    return Number(v)
  }

  bool(): boolean {
    return this.u8() !== 0
  }

  ascii(n: number): string {
    const slice = this.take(n)
    let s = ''
    for (let i = 0; i < slice.byteLength; i++) s += String.fromCharCode(slice[i])
    return s
  }

  utf8(n: number): string {
    return this.decoder.decode(this.take(n))
  }
}

export async function readBlobBytes(blob: Blob): Promise<Uint8Array> {
  if (typeof blob.arrayBuffer === 'function') {
    return new Uint8Array(await blob.arrayBuffer())
  }
  const buf = await new Promise<ArrayBuffer>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result as ArrayBuffer)
    reader.onerror = () => reject(reader.error ?? new Error('Failed to read local file bytes'))
    reader.readAsArrayBuffer(blob)
  })
  return new Uint8Array(buf)
}

export async function readFileSlice(file: Blob, start: number, end: number): Promise<Uint8Array> {
  const clampedStart = Math.max(0, Math.min(start, file.size))
  const clampedEnd = Math.max(clampedStart, Math.min(end, file.size))
  return readBlobBytes(file.slice(clampedStart, clampedEnd))
}

export function isSafeRangeResponse(
  res: Response,
  maxUnrangedBytes = MAX_HEADER_BYTES,
  options?: { allowUnboundedBody?: boolean }
): boolean {
  if (res.status === 206) return true
  if (res.status !== 200) return false
  const contentRange = res.headers?.get?.('Content-Range') || res.headers?.get?.('content-range')
  if (contentRange) return true
  const rawLen = res.headers?.get?.('Content-Length') || res.headers?.get?.('content-length')
  if (rawLen === null || rawLen === undefined || rawLen === '') {
    // Callers with a ReadableStream read only up to the bounded header and cancel the rest.
    // Non-streaming bodies would buffer the entire response, so fail closed regardless of redirect host.
    if (typeof res.body?.getReader === 'function') return true
    return Boolean(options?.allowUnboundedBody)
  }
  const num = Number(rawLen)
  return Number.isFinite(num) && num >= 0 && num <= maxUnrangedBytes
}

export async function cancelResponseBody(res: Response, controller?: AbortController): Promise<void> {
  try {
    await res.body?.cancel?.()
  } catch {
    // ignore stream cancel errors
  }
  controller?.abort()
}

export function linkAbortSignal(outer?: AbortSignal): { controller: AbortController; cleanup: () => void } {
  const controller = new AbortController()
  if (!outer) return { controller, cleanup: () => {} }
  if (outer.aborted) {
    controller.abort(outer.reason)
    return { controller, cleanup: () => {} }
  }
  const onAbort = () => controller.abort(outer.reason)
  outer.addEventListener('abort', onAbort, { once: true })
  return {
    controller,
    cleanup: () => outer.removeEventListener('abort', onAbort),
  }
}

export async function fetchBoundedRange(
  url: string,
  start: number,
  endInclusive: number,
  options?: { fetchFn?: typeof fetch; signal?: AbortSignal; maxBytes?: number }
): Promise<Uint8Array> {
  const maxBytes = options?.maxBytes ?? MAX_HEADER_BYTES
  const requested = endInclusive - start + 1
  if (requested <= 0 || requested > maxBytes) {
    throw new Error(`Refusing unbounded HTTP Range request of ${requested} bytes (cap ${maxBytes} B)`)
  }
  const fetchFn = options?.fetchFn ?? fetch
  const linked = linkAbortSignal(options?.signal)
  try {
    const res = await fetchFn(url, {
      headers: { Range: `bytes=${start}-${endInclusive}` },
      signal: linked.controller.signal,
    })
    if (!res.ok && res.status !== 206) {
      await cancelResponseBody(res, linked.controller)
      throw new Error(`HTTP ${res.status} reading range ${start}-${endInclusive} from ${url}`)
    }
    if (!isSafeRangeResponse(res, maxBytes)) {
      await cancelResponseBody(res, linked.controller)
      throw new Error(`Unsafe unranged HTTP 200 stream refused for ${url}`)
    }
    const reader = res.body?.getReader?.()
    if (!reader) {
      const full = new Uint8Array(await res.arrayBuffer())
      if (res.status === 200 && full.byteLength > requested) {
        return full.subarray(start, Math.min(full.byteLength, endInclusive + 1))
      }
      return full.subarray(0, requested)
    }
    const chunks: Uint8Array[] = []
    let total = 0
    const contentRange = res.headers?.get?.('content-range') ?? ''
    const startsAtZero = res.status === 200 || /^bytes\s+0-/i.test(contentRange)
    const needTotal = startsAtZero ? endInclusive + 1 : requested
    try {
      while (total < needTotal) {
        const { done, value } = await reader.read()
        if (done || !value) break
        chunks.push(value)
        total += value.byteLength
        if (total > maxBytes + 1024) {
          throw new Error(`HTTP response exceeded bounded header cap (${maxBytes} B)`)
        }
      }
    } finally {
      reader.cancel().catch(() => { /* ignore */ })
    }
    const out = new Uint8Array(total)
    let offset = 0
    for (const c of chunks) {
      out.set(c, offset)
      offset += c.byteLength
    }
    return startsAtZero && out.byteLength > start
      ? out.subarray(start, Math.min(out.byteLength, endInclusive + 1))
      : out.subarray(0, requested)
  } finally {
    linked.cleanup()
  }
}

export function isGgufMagic(bytes: Uint8Array): boolean {
  return bytes.byteLength >= 4 && bytes[0] === 0x47 && bytes[1] === 0x47 && bytes[2] === 0x55 && bytes[3] === 0x46
}

export function isZipMagic(bytes: Uint8Array): boolean {
  return bytes.byteLength >= 4 && bytes[0] === 0x50 && bytes[1] === 0x4b && (bytes[2] === 0x03 || bytes[2] === 0x05) && (bytes[3] === 0x04 || bytes[3] === 0x06)
}

export function isTfliteMagic(bytes: Uint8Array): boolean {
  return bytes.byteLength >= 8 && bytes[4] === 0x54 && bytes[5] === 0x46 && bytes[6] === 0x4c && bytes[7] === 0x33
}
