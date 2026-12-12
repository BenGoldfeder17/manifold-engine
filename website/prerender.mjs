// Writes each page's HTML into the built site, so it reads whole before (and without) any script, and the
// browser hydrates it in place (src/main.tsx). Runs after `vite build`: it takes dist/index.html as the shell,
// renders every page with src/entry-server.tsx through Vite's SSR loader, and writes
//   dist/index.html (home), dist/about.html, dist/terms.html, dist/privacy.html, dist/license.html
// The asset store serves /about from about.html; any other path still falls back to index.html.
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { createServer } from 'vite';

const root = dirname(fileURLToPath(import.meta.url));
const dist = join(root, 'dist');
const SITE = 'https://manifoldengine.dev';
// the taste-skill deal, at the top of <body> as the skill asks (React's hydration skips comments)
const DEAL = `<!-- type: software
     deal: hero centred, nav nav-centre, close close-word, footer footer-dark, rhythm surface-pairs (#engine, #audio),
     buttons arrow, mark arc, palette cool-grey-cobalt, type outfit (the first pairing, funnel, failed hero-lines), radius sharp, ground sky,
     grounds bg-mist (#checks) and bg-band (#portals), effect silk-folds (the hero's frame)
     moments: pinned-chapters (#build: one level written, playtested and rendered), counter-rolls (#content: the starter counts) -->`;

const vite = await createServer({ root, logLevel: 'error', server: { middlewareMode: true, hmr: false }, appType: 'custom' });
try {
  const { render, HEADS, NAMES } = await vite.ssrLoadModule('/src/entry-server.tsx');
  const shell = readFileSync(join(dist, 'index.html'), 'utf8');
  if (!/<body>\s*<\/body>/.test(shell)) throw new Error('prerender: dist/index.html has no empty <body> to fill');
  const attr = (s) => s.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');
  for (const name of NAMES) {
    const head = HEADS[name];
    const url = SITE + head.path;
    let html = shell
      .replace(/<title>[^<]*<\/title>/, `<title>${attr(head.title)}</title>`)
      .replace(/(<meta name="description" content=")[^"]*(")/, `$1${attr(head.description)}$2`)
      .replace(/(<meta property="og:title" content=")[^"]*(")/, `$1${attr(head.title)}$2`)
      .replace(/(<meta property="og:url" content=")[^"]*(")/, `$1${url}$2`)
      .replace(/(<link rel="canonical" href=")[^"]*(")/, `$1${url}$2`);
    if (name !== 'home') html = html.replace(/(<meta property="og:description" content=")[^"]*(")/, `$1${attr(head.description)}$2`);
    html = html.replace(/<body>\s*<\/body>/, () => `<body>${DEAL}${render(name)}</body>`);
    const file = name === 'home' ? 'index.html' : `${name}.html`;
    writeFileSync(join(dist, file), html);
    console.log(`prerender: dist/${file} (${(html.length / 1024).toFixed(1)} kB)`);
  }
} finally {
  await vite.close();
}
