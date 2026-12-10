import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import './index.css';
import App from './App';
import { legalPageFor } from './legal/route';
import { Terms } from './legal/Terms';
import { Privacy } from './legal/Privacy';
import { License } from './legal/License';

// /terms, /privacy and /license are served index.html by the SPA fallback; render the matching page.
const legal = legalPageFor(location.pathname);
const Page = legal === 'terms' ? Terms : legal === 'privacy' ? Privacy : legal === 'license' ? License : App;

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Page />
  </StrictMode>
);
