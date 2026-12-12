import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import './index.css';
import App from './App';
import { pageFor } from './route';
import { About } from './about/About';
import { Terms } from './legal/Terms';
import { Privacy } from './legal/Privacy';
import { License } from './legal/License';

// /about, /terms, /privacy and /license are served index.html by the SPA fallback; render the matching page.
const PAGES = { about: About, terms: Terms, privacy: Privacy, license: License };
const name = pageFor(location.pathname);
const Page = name ? PAGES[name] : App;

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Page />
  </StrictMode>
);
