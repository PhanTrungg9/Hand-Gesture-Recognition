import {
  Check,
  Clipboard,
  Delete,
  Eraser,
  PenLine,
} from 'lucide-react'
import { cn, sentenceText } from '../lib/utils'

type TranscriptPanelProps = {
  tokens: string[]
  autoAdd: boolean
  copied: boolean
  onCopy: () => void
  onBackspace: () => void
  onClear: () => void
}

export function TranscriptPanel({
  tokens,
  autoAdd,
  copied,
  onCopy,
  onBackspace,
  onClear,
}: TranscriptPanelProps) {
  const text = sentenceText(tokens)

  return (
    <section className="panel rounded-lg p-4 sm:p-5">
      <div className="flex items-center justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-muted">
            Câu của bạn
          </p>
          <h2 className="mt-1 text-base font-medium text-foreground">
            Bản dịch ký hiệu
          </h2>
        </div>
        <span className="rounded-full border border-border bg-background px-2.5 py-1 text-xs tabular-nums text-muted">
          {tokens.length} ký tự
        </span>
      </div>

      <div className="mt-3 min-h-24 rounded-md border border-border bg-background p-3">
        {tokens.length ? (
          <p className="whitespace-pre-wrap break-words text-xl font-medium leading-relaxed tracking-wide text-foreground">
            {text}
          </p>
        ) : (
          <div className="flex h-16 items-center gap-3 text-muted">
            <PenLine className="size-4 shrink-0" aria-hidden="true" />
            <p className="text-sm">
              Ký hiệu bạn thêm sẽ xuất hiện ở đây.
            </p>
          </div>
        )}
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={onCopy}
          disabled={!tokens.length}
          className={cn(
            'inline-flex h-8 items-center gap-1.5 rounded-md border px-2.5 text-xs font-medium transition-colors duration-150 motion-reduce:transition-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-surface active:translate-y-px disabled:cursor-not-allowed disabled:opacity-60 motion-reduce:transform-none',
            copied
              ? 'border-success/40 text-success'
              : 'border-border bg-interactive text-foreground hover:bg-surface-elevated',
          )}
        >
          {copied ? (
            <Check className="size-3.5" aria-hidden="true" />
          ) : (
            <Clipboard className="size-3.5" aria-hidden="true" />
          )}
          {copied ? 'Đã copy' : 'Copy câu'}
        </button>
        <button
          type="button"
          onClick={onBackspace}
          disabled={!tokens.length}
          className="inline-flex h-8 items-center gap-1.5 rounded-md border border-border bg-interactive px-2.5 text-xs font-medium text-foreground transition-colors duration-150 motion-reduce:transition-none hover:bg-surface-elevated focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-surface active:translate-y-px disabled:cursor-not-allowed disabled:opacity-60 motion-reduce:transform-none"
        >
          <Delete className="size-3.5" aria-hidden="true" />
          Xóa 1 ký tự
        </button>
        <button
          type="button"
          onClick={onClear}
          disabled={!tokens.length}
          className="inline-flex h-8 items-center gap-1.5 rounded-md border border-danger/30 px-2.5 text-xs font-medium text-danger transition-colors duration-150 motion-reduce:transition-none hover:bg-danger/10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-surface active:translate-y-px disabled:cursor-not-allowed disabled:opacity-60 motion-reduce:transform-none"
        >
          <Eraser className="size-3.5" aria-hidden="true" />
          Xóa hết
        </button>
      </div>

      <div className="mt-3 flex items-start gap-2 border-t border-border pt-3 text-xs leading-5 text-muted">
        <span
          className={cn(
            'mt-1.5 size-1.5 shrink-0 rounded-full',
            autoAdd ? 'bg-success' : 'bg-muted',
          )}
          aria-hidden="true"
        />
        <p>
          {autoAdd
            ? 'Tự động thêm đang bật: giữ ký hiệu ổn định khoảng 1 giây để thêm vào câu.'
            : 'Tự động thêm đang tắt: bấm “Thêm vào câu” sau khi ký hiệu ổn định.'}{' '}
          Dấu mũ/móc sẽ được ghép vào nguyên âm trước đó khi phù hợp.
        </p>
      </div>
    </section>
  )
}
