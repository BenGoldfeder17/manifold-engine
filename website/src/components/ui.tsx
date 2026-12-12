import { useState, type ReactNode } from 'react';

export const GITHUB_URL = 'https://github.com/BenGoldfeder17/manifold-engine';
/** Links into the repository's own documents, which are the source for every claim on the site. */
export const README_URL = `${GITHUB_URL}#readme`;
export const LIMITS_URL = `${GITHUB_URL}#known-limitations`;
export const AGENTS_URL = `${GITHUB_URL}/blob/main/AGENTS.md`;
export const AUDIO_DOC_URL = `${GITHUB_URL}/blob/main/docs/AUDIO.md`;

/** The pages that live at real paths; "home" is the one-page site at /. */
export type PageName = 'home' | 'about' | 'terms' | 'privacy' | 'license';

/**
 * Text with literal square brackets (CLI output such as "[OK]" and "[Vulkan]", TOML tables, arrays), with each bracket
 * in a span of its own. The text reads and copies as written; it only keeps the kit's placeholder guard (system.js,
 * which outlines any "[...]" inside one text node in red as a forgotten template slot) off real output.
 */
export function unbracket(s: string): ReactNode[] {
  return s.split(/([[\]])/).map((part, i) => (part === '[' || part === ']' ? <span key={i} className="brk">{part}</span> : part));
}
/** The same for HTML strings written into a fragment. */
export const unbracketHtml = (s: string) => s.replace(/[[\]]/g, (c) => `<span class="brk">${c}</span>`);

/** Inline code and file names in running text. */
export function C({ children }: { children: ReactNode }) {
  return <code className="mono">{children}</code>;
}

/** The kit's window dots, as the UI fragments draw them. */
export function Dots() {
  return (
    <span className="ui-dots" aria-hidden="true">
      <i></i>
      <i></i>
      <i></i>
    </span>
  );
}

/**
 * A terminal or file window drawn with the kit's UI tokens (`.ui`): a title bar and the text as written.
 * `copyText` adds a copy button for a command a visitor runs; `label` names the window for screen readers.
 */
export function CodeWindow({
  title,
  meta,
  code,
  copyText,
  copyLabel = 'Copy commands',
  extra,
  className = '',
  label,
}: {
  title: string;
  meta?: string;
  code: string;
  copyText?: string;
  copyLabel?: string;
  /** a second block under the first (README examples), shown from 640px */
  extra?: string;
  className?: string;
  label?: string;
}) {
  const [copied, setCopied] = useState(false);
  return (
    <figure className={`ui ui-panel code-win ${className}`} aria-label={label}>
      <div className="code-win__bar">
        <Dots />
        <span className="code-win__title">{title}</span>
        {meta && <span className="code-win__meta">{meta}</span>}
        <span className="code-win__sp"></span>
        {copyText && (
          <button
            type="button"
            className="code-win__copy"
            onClick={() => {
              void navigator.clipboard?.writeText(copyText);
              setCopied(true);
              setTimeout(() => setCopied(false), 1600);
            }}
          >
            <span aria-live="polite">{copied ? 'Copied' : copyLabel}</span>
          </button>
        )}
      </div>
      <pre className="code-win__pre">
        <code>{unbracket(code)}</code>
      </pre>
      {extra && (
        <pre className="code-win__pre code-win__extra">
          <code>{unbracket(extra)}</code>
        </pre>
      )}
    </figure>
  );
}
