import { useEffect, type ReactNode } from 'react';
import { Header, SubFooter } from '../components/SiteChrome';
import type { PageName } from '../components/ui';

/** Facts every legal page states. Plain-English drafts; a copy lives in Desktop\Legal pages\manifoldengine.dev.md. */
export const LEGAL_UPDATED = 'December 13, 2026';
export const LEGAL_OPERATOR = 'Ben Goldfeder, Highland Park, Illinois';
export const LEGAL_CONTACT = 'privacy@manifoldengine.dev';
export { GITHUB_URL } from '../components/ui';

export function ContactLink() {
  return (
    <a href={`mailto:${LEGAL_CONTACT}`} className="legal__a">
      {LEGAL_CONTACT}
    </a>
  );
}

/** An inline link in the legal text. */
export function A({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a href={href} className="legal__a">
      {children}
    </a>
  );
}

export function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="legal__section">
      <h2>{title}</h2>
      <div className="legal__body">{children}</div>
    </section>
  );
}

export function Short({ items }: { items: ReactNode[] }) {
  return (
    <div className="card legal__short m-nolift">
      <h2>The short version</h2>
      <ul>
        {items.map((item, i) => (
          <li key={i}>{item}</li>
        ))}
      </ul>
    </div>
  );
}

const PAGE_OF: Record<string, PageName> = { 'Terms of Use': 'terms', 'Privacy Policy': 'privacy', License: 'license' };

/** Layout for /terms, /privacy and /license: the site's header, a narrow reading column, the site's footer. */
export function LegalPage({ eyebrow, title, intro, docTitle, children }: { eyebrow: string; title: string; intro: ReactNode; docTitle: string; children: ReactNode }) {
  useEffect(() => {
    document.title = `${docTitle} · Manifold Engine`;
  }, [docTitle]);
  const page = PAGE_OF[docTitle] ?? 'terms';

  return (
    <>
      <Header page={page} />
      <main id="top" className="page">
        <div className="wrap page__wrap">
          <article aria-label={eyebrow} className="legal">
            <header className="legal__head">
              <h1>{title}</h1>
              <p className="legal__date">Last updated {LEGAL_UPDATED}</p>
              <p className="t-lead">{intro}</p>
            </header>
            {children}
          </article>
        </div>
      </main>
      <SubFooter page={page} />
    </>
  );
}
