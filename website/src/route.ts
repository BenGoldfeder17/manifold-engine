import type { PageName } from './components/ui';

/** The pages that live at real paths. The asset store serves each from its prerendered file (or index.html
 *  through the SPA fallback), and main.tsx asks this which page to render; every other path is the home page. */
export function pageFor(pathname: string): PageName {
  const p = pathname.replace(/\/+$/, '').replace(/\.html$/, '');
  if (p === '/about') return 'about';
  if (p === '/terms') return 'terms';
  if (p === '/privacy') return 'privacy';
  if (p === '/license') return 'license';
  return 'home';
}
