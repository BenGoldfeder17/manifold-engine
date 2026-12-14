import { GITHUB_URL, type PageName } from './ui';

/* The header (dealt: nav-centre) and the footer (dealt: close-word over footer-dark). Both are static markup:
   system.js wires the phone sheet, the menu and Escape, motion.js the hover layer, so nothing here re-renders. */

const MAIN_ACTION = 'Get the source';

const Chev = () => (
  <svg className="chev" viewBox="0 0 12 12" aria-hidden="true">
    <path d="M3 4.5l3 3 3-3" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

const Arrow = () => (
  <svg className="m-arrow" viewBox="0 0 12 12" aria-hidden="true">
    <path className="m-arrow__stem" d="M1 6h8" />
    <path className="m-arrow__head" d="M4.5 2.5 8 6l-3.5 3.5" />
  </svg>
);

/** The main action, word for word wherever it appears (the nav, the hero and the close). */
export function MainAction({ xl = false }: { xl?: boolean }) {
  return (
    <a className={`btn btn--primary${xl ? ' btn--xl' : ''}`} href={GITHUB_URL}>
      {MAIN_ACTION}
      <Arrow />
    </a>
  );
}

function Logo({ href }: { href: string }) {
  return (
    <a className="nav__logo" href={href}>
      <span className="mark" data-mark="arc" aria-hidden="true"></span>Manifold Engine
    </a>
  );
}

export function Header({ page }: { page: PageName }) {
  const home = page === 'home';
  const at = (id: string) => (home ? `#${id}` : `/#${id}`);
  return (
    <header className="nav nav--centre">
      <div className="wrap nav__bar">
        <a className="skip-link" href="#top">
          Skip to content
        </a>
        <Logo href={home ? '#top' : '/'} />
        <nav className="nav__links" aria-label="Main">
          <div className="nav__item">
            <a className="nav__link" href={at('engine')}>
              Engine <Chev />
            </a>
            <div className="nav__menu">
              <div className="wrap grid">
                <div className="menu-col span-3">
                  <p className="t-label">Build</p>
                  <a href={at('checks')}>
                    Checks<span>Tests that need no window</span>
                  </a>
                  <a href={at('start')}>
                    Quick start<span>Clone, bake and play</span>
                  </a>
                  <a href={at('build')}>
                    Level loop<span>Blueprint, playtest, render</span>
                  </a>
                </div>
                <div className="menu-col span-3">
                  <p className="t-label">Inside</p>
                  <a href={at('engine')}>
                    Subsystems<span>Rendering, co-op, physics</span>
                  </a>
                  <a href={at('audio')}>
                    Audio<span>Scores written in TOML</span>
                  </a>
                  <a href={at('forge')}>
                    Forge<span>New assets in one command</span>
                  </a>
                  <a href={at('questions')}>
                    Limits<span>What is not finished</span>
                  </a>
                </div>
              </div>
            </div>
          </div>
          <div className="nav__item">
            <a className="nav__link" href={at('levels')}>
              Levels
            </a>
          </div>
          <div className="nav__item">
            <a className="nav__link" href={at('portals')}>
              Portals
            </a>
          </div>
          <div className="nav__item">
            <a className="nav__link" href={at('content')}>
              Assets
            </a>
          </div>
          <div className="nav__item">
            <a className="nav__link" href="/about" aria-current={page === 'about' ? 'page' : undefined}>
              About
            </a>
          </div>
        </nav>
        <div className="nav__actions">
          <MainAction />
        </div>
        <button className="nav__toggle" type="button" aria-expanded="false" aria-label="Menu">
          <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
            <path d="M2 5h14M2 13h14" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
          </svg>
        </button>
      </div>
    </header>
  );
}

/** Row 2 of the footer: the company line, the link columns and the legal row. */
function FooterLinks({ page }: { page: PageName }) {
  const home = page === 'home';
  const at = (id: string) => (home ? `#${id}` : `/#${id}`);
  return (
    <div className="closing__links">
      <div className="grid">
        <div className="span-4 stack-4">
          <Logo href={home ? '#top' : '/'} />
          <p className="footer__lede">A ray-traced Rust engine for Euclidean and non-Euclidean worlds.</p>
        </div>
        <div className="span-2 footer__col">
          <h3>Engine</h3>
          <ul>
            <li><a href={at('checks')}>Checks</a></li>
            <li><a href={at('levels')}>Levels</a></li>
            <li><a href={at('portals')}>Portals</a></li>
            <li><a href={at('start')}>Quick start</a></li>
          </ul>
        </div>
        <div className="span-2 footer__col">
          <h3>Assets</h3>
          <ul>
            <li><a href={at('content')}>Starter content</a></li>
            <li><a href={at('audio')}>Audio</a></li>
            <li><a href={at('forge')}>Forge</a></li>
            <li><a href={at('questions')}>Limits</a></li>
          </ul>
        </div>
        <div className="span-2 footer__col">
          <h3>Company</h3>
          <ul>
            <li><a href="/about">About</a></li>
            <li><a href={`${GITHUB_URL}/issues`}>GitHub issues</a></li>
          </ul>
        </div>
        <div className="span-2 footer__col">
          <h3>Legal</h3>
          <ul>
            <li><a href="/terms">Terms</a></li>
            <li><a href="/privacy">Privacy</a></li>
            <li><a href="/license">License</a></li>
          </ul>
        </div>
      </div>
      <div className="footer__legal">
        <span>© 2026 Ben Goldfeder · Non-Commercial License</span>
        <div className="socials"></div>
      </div>
    </div>
  );
}

/** The home page's last screen: the close (close-word) over the footer (footer-dark). */
export function Closing() {
  return (
    <footer className="footer closing footer--dark ground-inverse" id="contact" aria-labelledby="close-h">
      <div className="wrap">
        <div className="closing__cta close--word">
          <div className="section-head--split">
            <div>
              <h2 id="close-h">Clone the engine and play all 10 levels</h2>
              <p className="t-lead">Free for personal and non-commercial projects; commercial licenses available directly from Ben Goldfeder. You need a Rust toolchain and a GPU.</p>
            </div>
            <MainAction />
          </div>
          <p className="close__word" aria-hidden="true">
            Manifold Engine
          </p>
        </div>
        <FooterLinks page="home" />
      </div>
    </footer>
  );
}

/** The footer of the About and legal pages: the same links and legal row, without the close. */
export function SubFooter({ page }: { page: PageName }) {
  return (
    <footer className="footer footer--dark ground-inverse sub-footer">
      <div className="wrap">
        <FooterLinks page={page} />
      </div>
    </footer>
  );
}
