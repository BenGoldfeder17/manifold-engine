import { renderToString } from 'react-dom/server';
import { Root } from './boot';
import { HEADS, PAGES } from './pages';
import type { PageName } from './components/ui';

/** Renders one page's <body> content for prerender.mjs: the same tree main.tsx hydrates. */
export function render(name: PageName): string {
  return renderToString(<Root page={name} />);
}

export { HEADS };
export const NAMES = Object.keys(PAGES) as PageName[];
