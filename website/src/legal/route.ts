/** The legal pages live at real paths; the asset store's SPA fallback serves index.html for each, and main.tsx asks
 *  this which page to render. */
export type LegalPageName = 'terms' | 'privacy' | 'license';

export function legalPageFor(pathname: string): LegalPageName | null {
  const p = pathname.replace(/\/+$/, '');
  if (p === '/terms') return 'terms';
  if (p === '/privacy') return 'privacy';
  if (p === '/license') return 'license';
  return null;
}
