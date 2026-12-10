import { useRef, useState, type KeyboardEvent, type ReactNode } from 'react';

export const GITHUB_URL = 'https://github.com/BenGoldfeder17/manifold-engine';
/** Links into the repository's own documents, which are the source for every claim on the site. */
export const README_URL = `${GITHUB_URL}#readme`;
export const LIMITS_URL = `${GITHUB_URL}#known-limitations`;
export const AGENTS_URL = `${GITHUB_URL}/blob/main/AGENTS.md`;
export const AUDIO_DOC_URL = `${GITHUB_URL}/blob/main/docs/AUDIO.md`;

/** The one section pattern: a heading and a lead paragraph at the left, then the content full width. */
export function Section({
  id,
  title,
  lead,
  children,
}: {
  id: string;
  title: string;
  lead?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section id={id} aria-labelledby={`${id}-title`} className="border-t border-line">
      <div className="mx-auto max-w-6xl px-5 py-16 sm:px-6 lg:py-24">
        <div className="max-w-[62ch]">
          <h2 id={`${id}-title`} className="text-h2 font-semibold text-fg lg:text-h2-lg">
            {title}
          </h2>
          {lead && <p className="mt-4 text-body text-muted">{lead}</p>}
        </div>
        <div className="mt-10 lg:mt-12">{children}</div>
      </div>
    </section>
  );
}

/** A small heading inside a section. */
export function H3({ children, id }: { children: ReactNode; id?: string }) {
  return (
    <h3 id={id} className="text-lead font-semibold text-fg">
      {children}
    </h3>
  );
}

/** Inline code / file names. */
export function C({ children }: { children: ReactNode }) {
  return <code className="whitespace-nowrap font-mono text-[0.9em] text-fg">{children}</code>;
}

export function ButtonLink({
  href,
  children,
  variant = 'secondary',
  external,
}: {
  href: string;
  children: ReactNode;
  variant?: 'primary' | 'secondary';
  external?: boolean;
}) {
  const base =
    'inline-flex min-h-11 items-center justify-center gap-2 rounded-ui px-5 text-small font-medium transition-colors';
  const look =
    variant === 'primary'
      ? 'bg-accent text-bg hover:bg-fg'
      : 'border border-line text-fg hover:border-muted';
  return (
    <a
      href={href}
      className={`${base} ${look}`}
      {...(external ? { target: '_blank', rel: 'noreferrer' } : {})}
    >
      {children}
    </a>
  );
}

export function TextLink({ href, children }: { href: string; children: ReactNode }) {
  const external = /^https?:/.test(href);
  return (
    <a
      href={href}
      className="text-accent underline decoration-accent/40 underline-offset-4 hover:decoration-accent"
      {...(external ? { target: '_blank', rel: 'noreferrer' } : {})}
    >
      {children}
    </a>
  );
}

/** The one control pattern for the demos: a row of tabs, 44 px tall, arrow keys move between them. */
export function Tabs<T extends string>({
  label,
  items,
  value,
  onChange,
}: {
  label: string;
  items: ReadonlyArray<{ id: T; label: string }>;
  value: T;
  onChange: (id: T) => void;
}) {
  const refs = useRef<Array<HTMLButtonElement | null>>([]);
  const onKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    let next = -1;
    if (e.key === 'ArrowRight') next = (i + 1) % items.length;
    if (e.key === 'ArrowLeft') next = (i - 1 + items.length) % items.length;
    if (e.key === 'Home') next = 0;
    if (e.key === 'End') next = items.length - 1;
    if (next < 0) return;
    e.preventDefault();
    onChange(items[next].id);
    refs.current[next]?.focus();
  };
  return (
    <div className="overflow-x-auto border-b border-line">
      <div role="tablist" aria-label={label} className="flex min-w-max gap-6">
        {items.map((it, i) => {
          const active = it.id === value;
          return (
            <button
              key={it.id}
              ref={(el) => {
                refs.current[i] = el;
              }}
              role="tab"
              type="button"
              aria-selected={active}
              tabIndex={active ? 0 : -1}
              onClick={() => onChange(it.id)}
              onKeyDown={(e) => onKey(e, i)}
              className={`-mb-px min-h-11 cursor-pointer border-b-2 text-small transition-colors ${
                active ? 'border-accent text-fg' : 'border-transparent text-muted hover:text-fg'
              }`}
            >
              {it.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

/** A code block with an optional title bar and a copy button. */
export function CodeBlock({
  code,
  title,
  copy = true,
  copyText,
  className = '',
}: {
  code: string;
  title?: string;
  copy?: boolean;
  /** What the copy button copies, when it is not the whole block (e.g. only the command, not its output). */
  copyText?: string;
  className?: string;
}) {
  const [copied, setCopied] = useState(false);
  return (
    <div className={`overflow-hidden rounded-ui border border-line bg-surface ${className}`}>
      {(title || copy) && (
        <div className="flex min-h-11 items-center justify-between gap-4 border-b border-line pl-4 pr-1">
          <span className="truncate text-caption text-muted">{title}</span>
          {copy && (
            <button
              type="button"
              onClick={() => {
                void navigator.clipboard?.writeText(copyText ?? code);
                setCopied(true);
                setTimeout(() => setCopied(false), 1500);
              }}
              className="min-h-11 shrink-0 cursor-pointer px-3 text-caption text-muted hover:text-fg"
            >
              <span aria-live="polite">{copied ? 'Copied' : 'Copy'}</span>
            </button>
          )}
        </div>
      )}
      <pre className="overflow-x-auto p-4 font-mono text-caption leading-relaxed text-fg">
        <code>{code}</code>
      </pre>
    </div>
  );
}
