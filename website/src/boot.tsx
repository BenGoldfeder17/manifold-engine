import { StrictMode, useEffect, type ReactNode } from 'react';
import { PAGES } from './pages';
import type { PageName } from './components/ui';

/* The taste-skill kit's scripts, loaded from /assets as plain files in the starter's order: system.js (nav sheet,
   tabs, fragments, grounds, moments), motion.js (hover, press, the hero's entrance), layout.js (the hero window's
   steps). They load from an effect, which runs only once React has committed
   the hydrated page, so nothing they add is taken for a hydration mismatch. */
const KIT = ['/assets/system.js', '/assets/motion/motion.js', '/assets/layout/layout.js'];
let kitLoading: Promise<void> | null = null;
function loadKit() {
  kitLoading ??= (async () => {
    for (const src of KIT) await import(/* @vite-ignore */ src);
  })();
  return kitLoading;
}

/** Renders nothing of its own; loads the kit after the first commit (never on the server). */
function Boot({ children }: { children: ReactNode }) {
  useEffect(() => {
    void loadKit();
  }, []);
  return children;
}

/** The same tree on the server (prerender.mjs) and in the browser, so hydration and useId match. */
export function Root({ page }: { page: PageName }) {
  const Page = PAGES[page];
  return (
    <StrictMode>
      <Boot>
        <Page />
      </Boot>
    </StrictMode>
  );
}
