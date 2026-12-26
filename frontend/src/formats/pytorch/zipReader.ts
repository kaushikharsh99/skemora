/**
 * Bounded ZIP / ZIP64 central-directory parser using `Blob.slice()` only.
 * Reads only the EOCD tail, Central Directory table, and explicitly requested small metadata
 * entries (such as `archive/data.pkl`, `constants.pkl`, `version`, and `code/*.py`), so
 * multi-GB PyTorch tensor storage blobs are never loaded into browser memory.
 */
import { BinaryReader, MAX_HEADER_BYTES, readFileSlice } from '../common/binaryReader'

export interface ZipCentralEntry {
  name: string
  compressionMethod: number
  compressedSize: number
  uncompressedSize: number
  localHeaderOffset: number
}

const EOCD_SIG = 0x06054b50
const ZIP64_EOCD_LOCATOR_SIG = 0x07064b50
const ZIP64_EOCD_SIG = 0x06064b50
const CD_ENTRY_SIG = 0x02014b50
const LOCAL_HEADER_SIG = 0x04034b50
const UTF8 = new TextDecoder('utf-8', { fatal: false })

function readZip64ExtraField(
  extra: Uint8Array,
  sizes: { compressedSize: number; uncompressedSize: number; localHeaderOffset: number }
): { compressedSize: number; uncompressedSize: number; localHeaderOffset: number } {
  const r = new BinaryReader(extra)
  let { compressedSize, uncompressedSize, localHeaderOffset } = sizes
  while (r.remaining >= 4) {
    const headerId = r.u16(true)
    const dataSize = r.u16(true)
    if (r.remaining < dataSize) break
    const end = r.pos + dataSize
    if (headerId === 0x0001) {
      if (uncompressedSize === 0xffffffff && r.pos + 8 <= end) {
        uncompressedSize = r.u64(true)
      }
      if (compressedSize === 0xffffffff && r.pos + 8 <= end) {
        compressedSize = r.u64(true)
      }
      if (localHeaderOffset === 0xffffffff && r.pos + 8 <= end) {
        localHeaderOffset = r.u64(true)
      }
    }
    r.seek(end)
  }
  return { compressedSize, uncompressedSize, localHeaderOffset }
}

export async function listZipEntries(file: Blob): Promise<ZipCentralEntry[]> {
  if (file.size < 22) {
    throw new Error('File is too small to be a valid ZIP archive.')
  }
  const tailSize = Math.min(file.size, 65536 + 22)
  const tailStart = file.size - tailSize
  const tail = await readFileSlice(file, tailStart, file.size)
  const dv = new DataView(tail.buffer, tail.byteOffset, tail.byteLength)

  let eocdOffsetInTail = -1
  for (let i = tail.byteLength - 22; i >= 0; i--) {
    if (dv.getUint32(i, true) === EOCD_SIG) {
      eocdOffsetInTail = i
      break
    }
  }
  if (eocdOffsetInTail < 0) {
    throw new Error('Could not find ZIP End of Central Directory record.')
  }

  let cdSize = dv.getUint32(eocdOffsetInTail + 12, true)
  let cdOffset = dv.getUint32(eocdOffsetInTail + 16, true)

  // Check for ZIP64 locator immediately preceding EOCD
  if ((cdSize === 0xffffffff || cdOffset === 0xffffffff) && eocdOffsetInTail >= 20) {
    const locOff = eocdOffsetInTail - 20
    if (dv.getUint32(locOff, true) === ZIP64_EOCD_LOCATOR_SIG) {
      const zip64EocdOffBig = dv.getBigUint64(locOff + 8, true)
      if (zip64EocdOffBig <= BigInt(Number.MAX_SAFE_INTEGER)) {
        const zip64EocdOff = Number(zip64EocdOffBig)
        const rec = await readFileSlice(file, zip64EocdOff, zip64EocdOff + 56)
        if (rec.byteLength >= 56) {
          const r64 = new BinaryReader(rec)
          if (r64.u32(true) === ZIP64_EOCD_SIG) {
            r64.seek(40)
            cdSize = r64.u64(true)
            cdOffset = r64.u64(true)
          }
        }
      }
    }
  }

  if (cdSize > MAX_HEADER_BYTES) {
    throw new Error(`ZIP central directory exceeds ${Math.round(MAX_HEADER_BYTES / (1024 * 1024))} MB safety cap.`)
  }
  if (cdOffset + cdSize > file.size) {
    throw new Error('ZIP central directory exceeds archive size (truncated file).')
  }

  const cdBytes = await readFileSlice(file, cdOffset, cdOffset + cdSize)
  const r = new BinaryReader(cdBytes)
  const entries: ZipCentralEntry[] = []

  while (r.remaining >= 46) {
    const sig = r.u32(true)
    if (sig !== CD_ENTRY_SIG) break
    r.skip(6) // version made, version needed, flags
    const compressionMethod = r.u16(true)
    r.skip(8) // mod time, mod date, crc32
    let compressedSize = r.u32(true)
    let uncompressedSize = r.u32(true)
    const nameLen = r.u16(true)
    const extraLen = r.u16(true)
    const commentLen = r.u16(true)
    r.skip(8) // disk start, internal attrs, external attrs
    let localHeaderOffset = r.u32(true)

    const name = UTF8.decode(r.take(nameLen))
    const extra = r.take(extraLen)
    r.skip(commentLen)

    if (compressedSize === 0xffffffff || uncompressedSize === 0xffffffff || localHeaderOffset === 0xffffffff) {
      const fixed = readZip64ExtraField(extra, { compressedSize, uncompressedSize, localHeaderOffset })
      compressedSize = fixed.compressedSize
      uncompressedSize = fixed.uncompressedSize
      localHeaderOffset = fixed.localHeaderOffset
    }

    entries.push({
      name,
      compressionMethod,
      compressedSize,
      uncompressedSize,
      localHeaderOffset,
    })
  }

  return entries
}

export async function readZipEntryBytes(
  file: Blob,
  entry: ZipCentralEntry,
  maxBytes = MAX_HEADER_BYTES
): Promise<Uint8Array> {
  if (entry.compressedSize > maxBytes || entry.uncompressedSize > maxBytes) {
    throw new Error(`ZIP entry '${entry.name}' exceeds bounded inspection limit (${maxBytes} B).`)
  }
  const lh = await readFileSlice(file, entry.localHeaderOffset, entry.localHeaderOffset + 30)
  if (lh.byteLength < 30) throw new Error(`Truncated local ZIP header for '${entry.name}'.`)
  const lr = new BinaryReader(lh)
  if (lr.u32(true) !== LOCAL_HEADER_SIG) {
    throw new Error(`Invalid local ZIP header signature for '${entry.name}'.`)
  }
  lr.seek(26)
  const nameLen = lr.u16(true)
  const extraLen = lr.u16(true)
  const dataStart = entry.localHeaderOffset + 30 + nameLen + extraLen
  const payload = await readFileSlice(file, dataStart, dataStart + entry.compressedSize)

  if (entry.compressionMethod === 0) {
    return payload
  }
  if (entry.compressionMethod === 8) {
    if (typeof DecompressionStream === 'undefined') {
      throw new Error(`DEFLATE decompression is unavailable in this runtime for '${entry.name}'.`)
    }
    const copy = new Uint8Array(payload.byteLength)
    copy.set(payload)
    const ds = new DecompressionStream('deflate-raw')
    const stream = new Blob([copy]).stream().pipeThrough(ds)
    const reader = stream.getReader()
    const chunks: Uint8Array[] = []
    let total = 0
    for (;;) {
      const { done, value } = await reader.read()
      if (done || !value) break
      total += value.byteLength
      if (total > maxBytes) {
        reader.cancel().catch(() => { /* ignore */ })
        throw new Error(`Decompressed ZIP entry '${entry.name}' exceeded ${maxBytes} B limit (zip bomb guard).`)
      }
      chunks.push(value)
    }
    const out = new Uint8Array(total)
    let off = 0
    for (const c of chunks) {
      out.set(c, off)
      off += c.byteLength
    }
    return out
  }
  throw new Error(`Unsupported ZIP compression method ${entry.compressionMethod} for '${entry.name}'.`)
}
