import { useEffect, type ReactNode } from 'react';
import { Footer, Header } from '../components/SiteChrome';

/** Facts every legal page states. Plain-English drafts; a copy lives in Desktop\Legal pages\manifoldengine.dev.md. */
export const LEGAL_UPDATED = 'December 9, 2026';
export const LEGAL_OPERATOR = 'Ben Goldfeder, Highland Park, Illinois';
export const LEGAL_CONTACT = 'privacy@manifoldengine.dev';
export { GITHUB_URL } from '../components/ui';

const linkCls = 'text-accent underline decoration-accent/40 underline-offset-4 hover:decoration-accent';

export function ContactLink() {
  return (
    <a href={`mailto:${LEGAL_CONTACT}`} className={linkCls}>
      {LEGAL_CONTACT}
    </a>
  );
}

/** An inline link in the legal text. */
export function A({ href, children }: { href: string; children: ReactNode }) {
  const external = /^https?:/.test(href);
  return (
    <a href={href} {...(external ? { target: '_blank', rel: 'noreferrer' } : {})} className={linkCls}>
      {children}
    </a>
  );
}

export function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="space-y-3">
      <h2 className="text-lead font-semibold text-fg">{title}</h2>
      <div className="space-y-3 text-body text-muted">{children}</div>
    </section>
  );
}

export function Short({ items }: { items: ReactNode[] }) {
  return (
    <div className="rounded-ui border border-line bg-surface p-6">
      <h2 className="text-small font-semibold text-fg">The short version</h2>
      <ul className="mt-3 list-disc space-y-2 pl-5 text-body text-muted marker:text-muted">
        {items.map((item, i) => (
          <li key={i}>{item}</li>
        ))}
      </ul>
    </div>
  );
}

/** Layout for /terms, /privacy and /license: the site's header, a narrow reading column, the site's footer. */
export function LegalPage({ eyebrow, title, intro, docTitle, children }: { eyebrow: string; title: string; intro: ReactNode; docTitle: string; children: ReactNode }) {
  useEffect(() => {
    document.title = `${docTitle} · Manifold Engine`;
  }, [docTitle]);

  return (
    <div className="min-h-screen">
      <Header sections={false} />
      <main id="main">
        <article aria-label={eyebrow} className="mx-auto max-w-[68ch] space-y-10 px-5 pb-24 pt-12 sm:px-6 lg:pt-20">
          <header className="space-y-4">
            <h1 className="text-h1 font-semibold text-fg">{title}</h1>
            <p className="text-small text-muted">Last updated {LEGAL_UPDATED}</p>
            <p className="text-body text-muted">{intro}</p>
          </header>
          {children}
        </article>
      </main>
      <Footer />
    </div>
  );
}
