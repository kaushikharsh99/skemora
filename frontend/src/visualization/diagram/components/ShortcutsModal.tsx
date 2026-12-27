interface ShortcutsModalProps {
  dialogRef: React.RefObject<HTMLDialogElement>
  closeRef: React.RefObject<HTMLButtonElement>
  onClose: () => void
  onRestoreFocus: () => void
}

export function ShortcutsModal({ dialogRef, closeRef, onClose, onRestoreFocus }: ShortcutsModalProps) {
  return (
    <dialog
      ref={dialogRef}
      className="keyboard-shortcuts"
      aria-labelledby="keyboard-shortcuts-heading"
      onClose={onRestoreFocus}
      onCancel={event => {
        event.preventDefault()
        onClose()
      }}
    >
      <div className="keyboard-shortcuts-header">
        <h2 id="keyboard-shortcuts-heading">Keyboard shortcuts</h2>
        <button
          ref={closeRef}
          type="button"
          className="toolbar-btn"
          onClick={onClose}
        >
          Close
        </button>
      </div>
      <dl>
        <dt><kbd>?</kbd></dt><dd>Show shortcuts while focused in the workspace</dd>
        <dt><kbd>Enter</kbd> or <kbd>Space</kbd></dt><dd>Inspect a focused node in 2D</dd>
        <dt><kbd>R</kbd></dt><dd>Reset the camera when the 3D canvas is focused</dd>
        <dt><kbd>Space</kbd></dt><dd>Play or pause the Full Tour when not on a control</dd>
        <dt><kbd>←</kbd> / <kbd>→</kbd></dt><dd>Go to the previous or next Full Tour step</dd>
        <dt><kbd>Esc</kbd></dt><dd>Close a dialog or dismiss Compare suggestions</dd>
      </dl>
    </dialog>
  )
}
