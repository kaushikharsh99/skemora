/**
 * Safe Hugging Face URL segment validation and encoding helpers.
 */

const REPO_SEGMENT_RE = /^[A-Za-z0-9_.-]+$/

/**
 * Returns true only for safe `org/repo` Hugging Face identifiers without `.` or `..` segments.
 */
export function isSafeHfRepoId(repoId: string): boolean {
  if (typeof repoId !== 'string') return false
  const parts = repoId.split('/')
  if (parts.length !== 2) return false
  const [owner, repo] = parts
  if (!owner || !repo) return false
  if (owner === '.' || owner === '..' || repo === '.' || repo === '..') return false
  return REPO_SEGMENT_RE.test(owner) && REPO_SEGMENT_RE.test(repo)
}

/**
 * Encode a Hugging Face revision (supporting slash branches such as `refs/pr/1`)
 * while rejecting empty, `.`, and `..` path traversal segments.
 */
export function encodeHfRevision(revision: string): string {
  const raw = String(revision || 'main')
  const parts = raw.split('/')
  if (parts.some(p => !p || p === '.' || p === '..')) {
    throw new Error(`Invalid Hugging Face revision: '${raw}'`)
  }
  return parts.map(p => encodeURIComponent(p)).join('/')
}

/**
 * Encode a Hugging Face repository-relative file path segment-by-segment
 * while rejecting empty, `.`, and `..` traversal segments.
 */
export function encodeHfPath(relPath: string): string {
  const parts = String(relPath).split('/')
  if (parts.length === 0 || parts.some(p => !p || p === '.' || p === '..')) {
    throw new Error(`Invalid Hugging Face path: '${relPath}'`)
  }
  return parts.map(p => encodeURIComponent(p)).join('/')
}
