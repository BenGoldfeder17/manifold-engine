import { useEffect, type ReactNode } from 'react';
import { ArrowUpRight } from 'lucide-react';

/** Facts every legal page states. Plain-English drafts; a copy lives in Desktop\Legal pages\manifoldengine.dev.md. */
export const LEGAL_UPDATED = 'December 9, 2026';
export const LEGAL_OPERATOR = 'Ben Goldfeder, Highland Park, Illinois';
export const LEGAL_CONTACT = 'privacy@manifoldengine.dev';
export const GITHUB_URL = 'https://github.com/BenGoldfeder17/manifold-engine';

export function ContactLink() {
  return (
    <a href={`mailto:${LEGAL_CONTACT}`} className="text-sky-300 hover:text-white underline underline-offset-4 decoration-sky-400/40">
      {LEGAL_CONTACT}
    </a>
  );
}

/** An inline link in the legal text. */
export function A({ href, children }: { href: string; children: ReactNode }) {
  const external = /^https?:/.test(href);
  return (
    <a
      href={href}
      {...(external ? { target: '_blank', rel: 'noreferrer' } : {})}
      className="text-sky-300 hover:text-white underline underline-offset-4 decoration-sky-400/40"
    >
      {children}
    </a>
  );
}

export function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="space-y-3">
      <h2 className="text-xl sm:text-2xl font-display font-semibold text-white leading-tight">{title}</h2>
      <div className="space-y-3 text-[15px] text-slate-400 leading-relaxed">{children}</div>
    </section>
  );
}

export function Short({ items }: { items: ReactNode[] }) {
  return (
    <div className="rounded-2xl bg-white/[0.03] border border-white/[0.07] backdrop-blur-xl p-6 sm:p-7">
      <div className="text-xs font-mono text-sky-400 uppercase tracking-[0.2em] mb-4">The short version</div>
      <ul className="space-y-2.5 text-[15px] text-slate-300 leading-relaxed">
        {items.map((item, i) => (
          <li key={i} className="flex gap-3">
            <span className="mt-[0.6em] w-1.5 h-1.5 shrink-0 rounded-full bg-sky-400" aria-hidden="true" />
            <span>{item}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

const LEGAL_LINKS = [
  { href: '/terms', label: 'Terms' },
  { href: '/privacy', label: 'Privacy' },
  { href: '/license', label: 'License' },
];

/** The site's footer links, shared by the home page and the legal pages. */
export function LegalLinks() {
  return (
    <nav aria-label="Legal" className="flex items-center gap-4">
      {LEGAL_LINKS.map((l) => (
        <a key={l.href} href={l.href} className="hover:text-white transition">
          {l.label}
        </a>
      ))}
    </nav>
  );
}

/** Layout for /terms, /privacy and /license: the site's header, a narrow reading column, the site's footer. */
export function LegalPage({ eyebrow, title, intro, docTitle, children }: { eyebrow: string; title: string; intro: ReactNode; docTitle: string; children: ReactNode }) {
  useEffect(() => {
    document.title = `${docTitle} · Manifold Engine`;
  }, [docTitle]);

  return (
    <div className="min-h-screen bg-[#030509] text-slate-100 selection:bg-sky-400/30 selection:text-white">
      <header className="fixed top-0 inset-x-0 z-50 bg-[#030509]/80 backdrop-blur-xl border-b border-white/[0.07]">
        <div className="max-w-6xl mx-auto px-6 h-16 flex items-center justify-between">
          <a href="/" className="flex items-center gap-2.5">
            <img src="/favicon.svg" alt="" className="w-7 h-7" />
            <span className="font-display font-bold text-sm tracking-tight text-white">MANIFOLD</span>
          </a>
          <a
            href={GITHUB_URL}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-full bg-white text-slate-950 hover:bg-slate-200 text-xs font-semibold transition"
          >
            GitHub
            <ArrowUpRight className="w-3.5 h-3.5" />
          </a>
        </div>
      </header>

      <main className="relative overflow-hidden">
        <div className="absolute inset-x-0 top-0 h-[420px] bg-[radial-gradient(ellipse_at_top,rgba(56,189,248,0.10)_0%,rgba(3,5,9,0)_70%)] pointer-events-none" />
        <article className="relative max-w-3xl mx-auto px-6 pt-32 pb-24 space-y-10">
          <div className="space-y-5">
            <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-white/[0.06] backdrop-blur-md border border-white/10 text-[11px] font-mono text-slate-200 uppercase">
              <span className="w-1.5 h-1.5 rounded-full bg-sky-400" />
              {eyebrow}
            </div>
            <h1 className="text-4xl sm:text-6xl font-display font-bold text-white leading-[1.02] tracking-[-0.04em]">{title}</h1>
            <p className="text-base text-slate-400 leading-relaxed">
              <span className="font-mono text-xs text-slate-500 uppercase tracking-[0.15em]">Last updated {LEGAL_UPDATED}</span>
              <br />
              {intro}
            </p>
          </div>
          {children}
        </article>
      </main>

      <footer className="border-t border-white/[0.06]">
        <div className="max-w-6xl mx-auto px-6 py-10 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-slate-500">
          <div className="flex items-center gap-2.5">
            <img src="/favicon.svg" alt="" className="w-5 h-5 opacity-80" />
            <span>manifoldengine.dev · MIT / Apache-2.0</span>
          </div>
          <LegalLinks />
          <a href={GITHUB_URL} target="_blank" rel="noreferrer" className="hover:text-white transition font-mono">
            github.com/BenGoldfeder17/manifold-engine
          </a>
        </div>
      </footer>
    </div>
  );
}
