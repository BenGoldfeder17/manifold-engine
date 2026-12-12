import { createRoot, hydrateRoot } from 'react-dom/client';
import { pageFor } from './route';
import { Root } from './boot';

/* The page is prerendered into <body> (prerender.mjs), so it reads whole before any script runs; React hydrates it
   in place and then loads the kit (boot.tsx). The dev server serves the bare shell, which is rendered instead. */
const app = <Root page={pageFor(location.pathname)} />;

if (document.body.firstElementChild) hydrateRoot(document.body, app, { onRecoverableError: (e) => console.warn('hydration:', e) });
else createRoot(document.body).render(app);
