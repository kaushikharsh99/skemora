/**
 * Strict non-executing allowlist Python pickle opcode VM for PyTorch `.pt`/`.pth`/`.bin` metadata.
 *
 * Security contract:
 *   - ZERO `eval`, ZERO `Function`, ZERO dynamic code execution.
 *   - Explicit allowlist of pure metadata constructors (`OrderedDict`, `dict`, `list`, `tuple`,
 *     `torch.*Storage`, `torch._utils._rebuild_tensor_v2`, `torch._utils._rebuild_parameter`).
 *   - Any `GLOBAL`, `STACK_GLOBAL`, `INST`, or `OBJ` outside the allowlist throws `UnsafePickleError`
 *     immediately before any reduction happens.
 *   - Strict opcode step, stack depth, and memo limits guard against pickle bombs.
 */

export class UnsafePickleError extends Error {
  readonly symbol: string
  constructor(symbol: string, reason = 'Disallowed pickle global/opcode') {
    super(`${reason}: '${symbol}'`)
    this.name = 'UnsafePickleError'
    this.symbol = symbol
  }
}

export interface PickleGlobalRef {
  __kind: 'global'
  module: string
  name: string
  symbol: string
}

export interface PickleStorageRef {
  __kind: 'storage'
  storageType: string
  dtype: string
  key: string
  device: string | null
  numel: number | null
}

export interface PickleTensorDesc {
  __kind: 'tensor'
  dtype: string
  storageKey: string | null
  storageOffset: number
  shape: number[]
  stride: number[]
}

const MAX_STEPS = 2_000_000
const MAX_STACK = 65_536
const MAX_MEMO = 250_000
const MARK_SENTINEL = Symbol('pickle_mark')

const STORAGE_DTYPE_MAP: Readonly<Record<string, string>> = {
  HalfStorage: 'F16',
  BFloat16Storage: 'BF16',
  FloatStorage: 'F32',
  DoubleStorage: 'F64',
  ByteStorage: 'U8',
  CharStorage: 'I8',
  ShortStorage: 'I16',
  IntStorage: 'I32',
  LongStorage: 'I64',
  BoolStorage: 'BOOL',
  ComplexFloatStorage: 'COMPLEX64',
  ComplexDoubleStorage: 'COMPLEX128',
  Float8_e4m3fnStorage: 'F8_E4M3FN',
  Float8_e5m2Storage: 'F8_E5M2',
  UntypedStorage: 'U8',
  _TypedStorage: 'U8',
}

const ALLOWED_GLOBALS: ReadonlySet<string> = new Set([
  'collections.OrderedDict',
  '_collections.OrderedDict',
  'builtins.dict',
  '__builtin__.dict',
  'builtins.list',
  '__builtin__.list',
  'builtins.tuple',
  '__builtin__.tuple',
  'builtins.set',
  '__builtin__.set',
  'builtins.frozenset',
  '__builtin__.frozenset',
  'builtins.slice',
  '__builtin__.slice',
  'builtins.complex',
  '__builtin__.complex',
  'torch.Size',
  'torch._utils._rebuild_tensor',
  'torch._utils._rebuild_tensor_v2',
  'torch._utils._rebuild_parameter',
  'torch._utils._rebuild_qtensor',
  'torch.storage._load_from_bytes',
  ...Object.keys(STORAGE_DTYPE_MAP).map(k => `torch.${k}`),
  'torch.storage._TypedStorage',
  'torch.storage.UntypedStorage',
])

const UTF8 = new TextDecoder('utf-8', { fatal: false })

function readBigIntLE(bytes: Uint8Array): bigint {
  let out = 0n
  for (let i = bytes.byteLength - 1; i >= 0; i--) {
    out = (out << 8n) | BigInt(bytes[i])
  }
  if (bytes.byteLength > 0 && (bytes[bytes.byteLength - 1] & 0x80) !== 0) {
    out -= 1n << BigInt(bytes.byteLength * 8)
  }
  return out
}

function toSafeNumber(v: unknown, fallback = 0): number {
  if (typeof v === 'number' && Number.isFinite(v)) return v
  if (typeof v === 'bigint') return Number(v)
  return fallback
}

function assertAllowedGlobal(module: string, name: string): PickleGlobalRef {
  const symbol = `${module}.${name}`
  if (!ALLOWED_GLOBALS.has(symbol)) {
    throw new UnsafePickleError(symbol)
  }
  return { __kind: 'global', module, name, symbol }
}

function isStorageRef(v: unknown): v is PickleStorageRef {
  return Boolean(v && typeof v === 'object' && (v as PickleStorageRef).__kind === 'storage')
}

function isTensorDesc(v: unknown): v is PickleTensorDesc {
  return Boolean(v && typeof v === 'object' && (v as PickleTensorDesc).__kind === 'tensor')
}

function isGlobalRef(v: unknown): v is PickleGlobalRef {
  return Boolean(v && typeof v === 'object' && (v as PickleGlobalRef).__kind === 'global')
}

function applySafeReduce(fn: unknown, args: unknown[]): unknown {
  if (!isGlobalRef(fn)) {
    throw new UnsafePickleError(String(fn), 'Disallowed non-global callable in pickle REDUCE')
  }
  switch (fn.symbol) {
    case 'collections.OrderedDict':
    case '_collections.OrderedDict': {
      const obj = new Map<unknown, unknown>()
      const init = args[0]
      if (Array.isArray(init)) {
        for (const pair of init) {
          if (Array.isArray(pair) && pair.length >= 2) obj.set(pair[0], pair[1])
        }
      }
      return obj
    }
    case 'builtins.dict':
    case '__builtin__.dict':
      return new Map<unknown, unknown>()
    case 'builtins.list':
    case '__builtin__.list':
      return Array.isArray(args[0]) ? [...args[0]] : []
    case 'builtins.tuple':
    case '__builtin__.tuple':
    case 'torch.Size':
      return Array.isArray(args[0]) ? [...args[0]] : []
    case 'builtins.set':
    case '__builtin__.set':
    case 'builtins.frozenset':
    case '__builtin__.frozenset':
      return Array.isArray(args[0]) ? [...args[0]] : []
    case 'torch._utils._rebuild_tensor_v2':
    case 'torch._utils._rebuild_tensor': {
      const [storage, storageOffset, size, stride] = args
      const st = isStorageRef(storage) ? storage : null
      const shape = Array.isArray(size) ? size.map(d => toSafeNumber(d, 0)) : []
      const strideArr = Array.isArray(stride) ? stride.map(d => toSafeNumber(d, 0)) : []
      const desc: PickleTensorDesc = {
        __kind: 'tensor',
        dtype: st?.dtype ?? 'unknown',
        storageKey: st?.key ?? null,
        storageOffset: toSafeNumber(storageOffset, 0),
        shape,
        stride: strideArr,
      }
      return desc
    }
    case 'torch._utils._rebuild_parameter': {
      const inner = args[0]
      return isTensorDesc(inner) ? inner : null
    }
    case 'torch._utils._rebuild_qtensor': {
      const [storage, storageOffset, size] = args
      const st = isStorageRef(storage) ? storage : null
      const shape = Array.isArray(size) ? size.map(d => toSafeNumber(d, 0)) : []
      return {
        __kind: 'tensor',
        dtype: st?.dtype ?? 'I8',
        storageKey: st?.key ?? null,
        storageOffset: toSafeNumber(storageOffset, 0),
        shape,
        stride: [],
      } satisfies PickleTensorDesc
    }
    case 'torch.storage._load_from_bytes':
      return null
    default: {
      if (fn.module === 'torch' && fn.name in STORAGE_DTYPE_MAP) {
        return {
          __kind: 'storage',
          storageType: fn.name,
          dtype: STORAGE_DTYPE_MAP[fn.name],
          key: '',
          device: null,
          numel: null,
        } satisfies PickleStorageRef
      }
      if (fn.symbol === 'torch.storage._TypedStorage' || fn.symbol === 'torch.storage.UntypedStorage') {
        return {
          __kind: 'storage',
          storageType: fn.name,
          dtype: 'U8',
          key: '',
          device: null,
          numel: null,
        } satisfies PickleStorageRef
      }
      throw new UnsafePickleError(fn.symbol, 'Allowlisted global cannot be reduced as metadata')
    }
  }
}

function resolvePersistentLoad(pid: unknown): PickleStorageRef | unknown {
  // PyTorch ZIP persistent ID tuple: ('storage', StorageClass, key, device, numel)
  if (Array.isArray(pid) && pid[0] === 'storage' && pid.length >= 4) {
    const cls = pid[1]
    const storageName = isGlobalRef(cls) ? cls.name : String(cls ?? 'FloatStorage')
    const dtype = STORAGE_DTYPE_MAP[storageName] ?? 'unknown'
    return {
      __kind: 'storage',
      storageType: storageName,
      dtype,
      key: String(pid[2] ?? ''),
      device: pid[3] != null ? String(pid[3]) : null,
      numel: pid[4] != null ? toSafeNumber(pid[4], 0) : null,
    } satisfies PickleStorageRef
  }
  return null
}

function setContainerItem(target: unknown, key: unknown, value: unknown): void {
  if (target instanceof Map) {
    target.set(key, value)
  } else if (target && typeof target === 'object' && !Array.isArray(target)) {
    const k = String(key)
    if (k === '__proto__' || k === 'constructor' || k === 'prototype') return
    ;(target as Record<string, unknown>)[k] = value
  }
}

export interface SafePickleResult {
  root: unknown
  tensors: Array<{ name: string; desc: PickleTensorDesc }>
  warnings: string[]
}

function collectTensors(node: unknown, prefix: string, out: Array<{ name: string; desc: PickleTensorDesc }>, seen: Set<unknown>): void {
  if (!node || typeof node !== 'object') return
  if (isTensorDesc(node)) {
    if (prefix) out.push({ name: prefix, desc: node })
    return
  }
  if (seen.has(node)) return
  seen.add(node)
  if (node instanceof Map) {
    for (const [k, v] of node.entries()) {
      const key = typeof k === 'string' ? k : String(k)
      if (isTensorDesc(v)) {
        out.push({ name: prefix ? `${prefix}.${key}` : key, desc: v })
      } else if (v instanceof Map || (v && typeof v === 'object' && !Array.isArray(v))) {
        collectTensors(v, prefix ? `${prefix}.${key}` : key, out, seen)
      }
    }
  }
}

/**
 * Safely interpret a PyTorch pickle stream using an explicit allowlist VM.
 * Never executes arbitrary Python callables or JS eval.
 */
export function parseSafePickle(bytes: Uint8Array): SafePickleResult {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  let pos = 0
  let steps = 0
  const stack: unknown[] = []
  const memo = new Map<number, unknown>()
  const warnings: string[] = []

  const need = (n: number) => {
    if (pos + n > bytes.byteLength) throw new Error('Truncated pickle stream')
  }
  const readLine = (): string => {
    const start = pos
    while (pos < bytes.byteLength && bytes[pos] !== 0x0a) pos++
    if (pos >= bytes.byteLength) throw new Error('Unterminated pickle line')
    const line = UTF8.decode(bytes.subarray(start, pos))
    pos++
    return line
  }
  const push = (v: unknown) => {
    if (stack.length >= MAX_STACK) throw new Error('Pickle stack limit exceeded')
    stack.push(v)
  }
  const pop = (): unknown => {
    if (stack.length === 0) throw new Error('Pickle stack underflow')
    return stack.pop()
  }
  const popMark = (): unknown[] => {
    const idx = stack.lastIndexOf(MARK_SENTINEL)
    if (idx < 0) throw new Error('Missing pickle MARK')
    const slice = stack.slice(idx + 1)
    stack.length = idx
    return slice
  }
  const setMemo = (id: number, value: unknown) => {
    if (memo.size >= MAX_MEMO && !memo.has(id)) throw new Error('Pickle memo limit exceeded')
    memo.set(id, value)
  }

  let finished = false
  let root: unknown = null

  while (pos < bytes.byteLength && !finished) {
    if (++steps > MAX_STEPS) throw new Error('Pickle opcode step limit exceeded')
    const op = bytes[pos++]
    switch (op) {
      case 0x80: // PROTO
        need(1)
        pos += 1
        break
      case 0x95: // FRAME (proto 4+)
        need(8)
        pos += 8
        break
      case 0x2e: // STOP
        root = stack.length > 0 ? stack.pop() : null
        finished = true
        break
      case 0x28: // MARK
        push(MARK_SENTINEL)
        break
      case 0x30: // POP
        pop()
        break
      case 0x31: // POP_MARK
        popMark()
        break
      case 0x32: { // DUP
        const top = stack[stack.length - 1]
        push(top)
        break
      }
      case 0x4e: // NONE
        push(null)
        break
      case 0x88: // NEWTRUE
        push(true)
        break
      case 0x89: // NEWFALSE
        push(false)
        break
      case 0x4b: // BININT1
        need(1)
        push(bytes[pos++])
        break
      case 0x4d: { // BININT2
        need(2)
        push(view.getUint16(pos, true))
        pos += 2
        break
      }
      case 0x4a: { // BININT
        need(4)
        push(view.getInt32(pos, true))
        pos += 4
        break
      }
      case 0x49: { // INT (text)
        const s = readLine()
        if (s === '01') push(true)
        else if (s === '00') push(false)
        else push(Number.parseInt(s, 10))
        break
      }
      case 0x8a: { // LONG1
        need(1)
        const n = bytes[pos++]
        need(n)
        const bi = readBigIntLE(bytes.subarray(pos, pos + n))
        pos += n
        push(bi >= BigInt(Number.MIN_SAFE_INTEGER) && bi <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(bi) : bi)
        break
      }
      case 0x8b: { // LONG4
        need(4)
        const n = view.getUint32(pos, true)
        pos += 4
        need(n)
        const bi = readBigIntLE(bytes.subarray(pos, pos + n))
        pos += n
        push(bi >= BigInt(Number.MIN_SAFE_INTEGER) && bi <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(bi) : bi)
        break
      }
      case 0x47: { // BINFLOAT
        need(8)
        push(view.getFloat64(pos, false))
        pos += 8
        break
      }
      case 0x46: { // FLOAT (text)
        push(Number.parseFloat(readLine()))
        break
      }
      case 0x58: { // BINUNICODE
        need(4)
        const n = view.getUint32(pos, true)
        pos += 4
        need(n)
        push(UTF8.decode(bytes.subarray(pos, pos + n)))
        pos += n
        break
      }
      case 0x8c: { // SHORT_BINUNICODE
        need(1)
        const n = bytes[pos++]
        need(n)
        push(UTF8.decode(bytes.subarray(pos, pos + n)))
        pos += n
        break
      }
      case 0x8d: { // BINUNICODE8
        need(8)
        const nBig = view.getBigUint64(pos, true)
        pos += 8
        if (nBig > BigInt(bytes.byteLength - pos)) throw new Error('BINUNICODE8 exceeds buffer')
        const n = Number(nBig)
        push(UTF8.decode(bytes.subarray(pos, pos + n)))
        pos += n
        break
      }
      case 0x55: { // SHORT_BINSTRING
        need(1)
        const n = bytes[pos++]
        need(n)
        push(UTF8.decode(bytes.subarray(pos, pos + n)))
        pos += n
        break
      }
      case 0x54: { // BINSTRING
        need(4)
        const n = view.getUint32(pos, true)
        pos += 4
        need(n)
        push(UTF8.decode(bytes.subarray(pos, pos + n)))
        pos += n
        break
      }
      case 0x43: { // SHORT_BINBYTES
        need(1)
        const n = bytes[pos++]
        need(n)
        push(bytes.subarray(pos, pos + n))
        pos += n
        break
      }
      case 0x42: { // BINBYTES
        need(4)
        const n = view.getUint32(pos, true)
        pos += 4
        need(n)
        push(bytes.subarray(pos, pos + n))
        pos += n
        break
      }
      case 0x8e: { // BINBYTES8
        need(8)
        const nBig = view.getBigUint64(pos, true)
        pos += 8
        if (nBig > BigInt(bytes.byteLength - pos)) throw new Error('BINBYTES8 exceeds buffer')
        const n = Number(nBig)
        push(bytes.subarray(pos, pos + n))
        pos += n
        break
      }
      case 0x7d: // EMPTY_DICT
        push(new Map<unknown, unknown>())
        break
      case 0x64: { // DICT
        const items = popMark()
        const m = new Map<unknown, unknown>()
        for (let i = 0; i + 1 < items.length; i += 2) m.set(items[i], items[i + 1])
        push(m)
        break
      }
      case 0x5d: // EMPTY_LIST
        push([])
        break
      case 0x6c: // LIST
        push(popMark())
        break
      case 0x29: // EMPTY_TUPLE
        push([])
        break
      case 0x74: // TUPLE
        push(popMark())
        break
      case 0x85: // TUPLE1
        push([pop()])
        break
      case 0x86: { // TUPLE2
        const b = pop()
        const a = pop()
        push([a, b])
        break
      }
      case 0x87: { // TUPLE3
        const c = pop()
        const b = pop()
        const a = pop()
        push([a, b, c])
        break
      }
      case 0x8f: // EMPTY_SET
        push([])
        break
      case 0x61: { // APPEND
        const v = pop()
        const list = stack[stack.length - 1]
        if (Array.isArray(list)) list.push(v)
        break
      }
      case 0x65: { // APPENDS
        const items = popMark()
        const list = stack[stack.length - 1]
        if (Array.isArray(list)) list.push(...items)
        break
      }
      case 0x73: { // SETITEM
        const v = pop()
        const k = pop()
        setContainerItem(stack[stack.length - 1], k, v)
        break
      }
      case 0x75: { // SETITEMS
        const items = popMark()
        const target = stack[stack.length - 1]
        for (let i = 0; i + 1 < items.length; i += 2) {
          setContainerItem(target, items[i], items[i + 1])
        }
        break
      }
      case 0x94: // MEMOIZE
        setMemo(memo.size, stack[stack.length - 1])
        break
      case 0x71: // BINPUT
        need(1)
        setMemo(bytes[pos++], stack[stack.length - 1])
        break
      case 0x72: { // LONG_BINPUT
        need(4)
        setMemo(view.getUint32(pos, true), stack[stack.length - 1])
        pos += 4
        break
      }
      case 0x68: // BINGET
        need(1)
        push(memo.get(bytes[pos++]))
        break
      case 0x6a: { // LONG_BINGET
        need(4)
        push(memo.get(view.getUint32(pos, true)))
        pos += 4
        break
      }
      case 0x63: { // GLOBAL (proto 0-3)
        const mod = readLine()
        const name = readLine()
        push(assertAllowedGlobal(mod, name))
        break
      }
      case 0x93: { // STACK_GLOBAL (proto 4+)
        const name = pop()
        const mod = pop()
        if (typeof mod !== 'string' || typeof name !== 'string') {
          throw new UnsafePickleError(`${String(mod)}.${String(name)}`, 'Invalid STACK_GLOBAL operand')
        }
        push(assertAllowedGlobal(mod, name))
        break
      }
      case 0x52: { // REDUCE
        const args = pop()
        const fn = pop()
        push(applySafeReduce(fn, Array.isArray(args) ? args : [args]))
        break
      }
      case 0x81: { // NEWOBJ
        const args = pop()
        const cls = pop()
        push(applySafeReduce(cls, Array.isArray(args) ? args : [args]))
        break
      }
      case 0x92: { // NEWOBJ_EX
        pop() // kwargs
        const args = pop()
        const cls = pop()
        push(applySafeReduce(cls, Array.isArray(args) ? args : [args]))
        break
      }
      case 0x69: { // INST
        const mod = readLine()
        const name = readLine()
        const args = popMark()
        push(applySafeReduce(assertAllowedGlobal(mod, name), args))
        break
      }
      case 0x6f: { // OBJ
        const items = popMark()
        const cls = items.shift()
        push(applySafeReduce(cls, items))
        break
      }
      case 0x62: { // BUILD
        pop() // ignore arbitrary object __setstate__ execution safely
        break
      }
      case 0x51: { // BINPERSID
        const pid = pop()
        push(resolvePersistentLoad(pid))
        break
      }
      case 0x50: { // PERSID
        const pid = readLine()
        push(resolvePersistentLoad(pid))
        break
      }
      default:
        throw new UnsafePickleError(`0x${op.toString(16)}`, 'Unsupported or disallowed pickle opcode')
    }
  }

  const tensors: Array<{ name: string; desc: PickleTensorDesc }> = []
  collectTensors(root, '', tensors, new Set())
  if (!finished) {
    warnings.push('Pickle stream ended without STOP opcode')
  }
  return { root, tensors, warnings }
}
