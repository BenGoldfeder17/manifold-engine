/** The pages that live at real paths. The asset store's SPA fallback serves index.html for each, and main.tsx asks
 *  this which page to render; every other path renders the home page. */
export type PageName = 'about' | 'terms' | 'privacy' | 'license';

export function pageFor(pathname: string): PageName | null {
  const p = pathname.replace(/\/+$/, '');
  if (p === '/about') return 'about';
  if (p === '/terms') return 'terms';
  if (p === '/privacy') return 'privacy';
  if (p === '/license') return 'license';
  return null;
}
