import type { ComponentType } from 'react';
import App from './App';
import { About } from './about/About';
import { Terms } from './legal/Terms';
import { Privacy } from './legal/Privacy';
import { License } from './legal/License';
import type { PageName } from './components/ui';

/** Every page the site serves. /about, /terms, /privacy and /license are prerendered to their own files and
 *  otherwise served index.html by the SPA fallback; route.ts picks the page from the path either way. */
export const PAGES: Record<PageName, ComponentType> = { home: App, about: About, terms: Terms, privacy: Privacy, license: License };

/** Title, description and canonical path per page, written into each prerendered file. */
export const HEADS: Record<PageName, { title: string; description: string; path: string }> = {
  home: {
    title: 'Manifold Engine: a ray-traced game engine for LLMs and developers',
    description:
      'Source-available Rust 3D engine with stylised and physical PBR GPU ray tracing, refractive glass, glTF skinning, and non-Euclidean portals. Games are written in code and TOML and checked from the command line.',
    path: '/',
  },
  about: {
    title: 'About · Manifold Engine',
    description:
      'Who makes Manifold Engine: Ben Goldfeder, founder and lead developer, and co-founders Phil Goldfeder and James DiLellio.',
    path: '/about',
  },
  terms: { title: 'Terms of Use · Manifold Engine', description: 'The terms of use for manifoldengine.dev.', path: '/terms' },
  privacy: { title: 'Privacy Policy · Manifold Engine', description: 'What happens to information when you visit manifoldengine.dev.', path: '/privacy' },
  license: {
    title: 'License · Manifold Engine',
    description: 'Manifold Engine is free for personal and non-commercial projects. Commercial use requires a separate license from Ben Goldfeder.',
    path: '/license',
  },
};
