import { useState } from 'react';
import { GITHUB_URL } from './ui';

const NAV = [
  { href: '#levels', label: 'Levels' },
  { href: '#engine', label: 'Engine' },
  { href: '#portals', label: 'Portals' },
  { href: '#audio', label: 'Audio' },
  { href: '#assets', label: 'Assets' },
  { href: '#start', label: 'Get started' },
];

/** Links to pages of their own, listed after the section links. */
const PAGE_LINKS = [{ href: '/about', label: 'About' }];

const LEGAL = [
  { href: '/about', label: 'About' },
  { href: '/terms', label: 'Terms' },
  { href: '/privacy', label: 'Privacy' },
  { href: '/license', label: 'License' },
];

function Wordmark({ href }: { href: string }) {
  return (
    <a href={href} className="flex min-h-11 items-center gap-3 text-small font-semibold text-fg">
      <img src="/favicon.svg" alt="" width={24} height={24} className="h-6 w-6" />
      Manifold Engine
    </a>
  );
}

function GitHubButton() {
  return (
    <a
      href={GITHUB_URL}
      target="_blank"
      rel="noreferrer"
      className="inline-flex min-h-11 items-center rounded-ui bg-accent px-4 text-small font-medium text-bg transition-colors hover:bg-fg"
    >
      GitHub
    </a>
  );
}

/** Sticky header: wordmark, section links (home page only) and one primary action. */
export function Header({ sections = true }: { sections?: boolean }) {
  const [open, setOpen] = useState(false);
  const base = sections ? '' : '/';
  const links = [...NAV.map((n) => ({ href: base + n.href, label: n.label })), ...PAGE_LINKS];
  const here = typeof location === 'undefined' ? '' : location.pathname.replace(/\/+$/, '');
  return (
    <header className="sticky top-0 z-50 border-b border-line bg-bg">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-3 focus:z-10 focus:rounded-ui focus:bg-surface focus:px-4 focus:py-2"
      >
        Skip to content
      </a>
      <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-6 px-5 sm:px-6">
        <Wordmark href={sections ? '#top' : '/'} />
        <nav aria-label="Sections" className="hidden lg:block">
          <ul className="flex items-center gap-7">
            {links.map((n) => (
              <li key={n.href}>
                <a
                  href={n.href}
                  aria-current={n.href === here ? 'page' : undefined}
                  className="text-small text-muted transition-colors hover:text-fg aria-[current=page]:text-fg"
                >
                  {n.label}
                </a>
              </li>
            ))}
          </ul>
        </nav>
        <div className="flex items-center gap-2">
          <button
            type="button"
            aria-expanded={open}
            aria-controls="mobile-nav"
            onClick={() => setOpen((v) => !v)}
            className="min-h-11 cursor-pointer rounded-ui px-3 text-small text-muted hover:text-fg lg:hidden"
          >
            {open ? 'Close' : 'Menu'}
          </button>
          <GitHubButton />
        </div>
      </div>
      {open && (
        <nav id="mobile-nav" aria-label="Sections" className="border-t border-line lg:hidden">
          <ul className="mx-auto max-w-6xl px-5 py-2 sm:px-6">
            {links.map((n) => (
              <li key={n.href}>
                <a
                  href={n.href}
                  aria-current={n.href === here ? 'page' : undefined}
                  onClick={() => setOpen(false)}
                  className="flex min-h-11 items-center text-body text-fg"
                >
                  {n.label}
                </a>
              </li>
            ))}
          </ul>
        </nav>
      )}
    </header>
  );
}

/** The site's footer, shared by the home page and the legal pages. */
export function Footer() {
  return (
    <footer className="border-t border-line">
      <div className="mx-auto flex max-w-6xl flex-col gap-6 px-5 py-10 text-small text-muted sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <p>Manifold Engine. Open source under MIT or Apache-2.0.</p>
        <nav aria-label="Legal and source">
          <ul className="flex flex-wrap gap-x-6">
            {LEGAL.map((l) => (
              <li key={l.href}>
                <a href={l.href} className="flex min-h-11 items-center hover:text-fg">
                  {l.label}
                </a>
              </li>
            ))}
            <li>
              <a href={GITHUB_URL} target="_blank" rel="noreferrer" className="flex min-h-11 items-center hover:text-fg">
                Source on GitHub
              </a>
            </li>
          </ul>
        </nav>
      </div>
    </footer>
  );
}
