import { useEffect, type ReactNode } from 'react';
import { Footer, Header } from '../components/SiteChrome';
import { ButtonLink, GITHUB_URL, TextLink } from '../components/ui';

type Member = {
  name: string;
  role: string;
  initials: string;
  bio: ReactNode[];
  links?: ReadonlyArray<{ href: string; label: string }>;
};

/** The company's members, in the order the site lists them. */
const TEAM: ReadonlyArray<Member> = [
  {
    name: 'Ben Goldfeder',
    role: 'Founder / Lead Developer',
    initials: 'BG',
    bio: [
      'Ben founded Manifold Engine and leads its development: the GPU ray tracer, the portal system that lets a world fold back on itself, the Audio Center and the command-line tools that build, play-test and render a game without opening an editor.',
      'He builds the engine the way he wants it used, from Rust code and TOML files, with every change checked by tests and headless renders. Outside Manifold he builds local AI software on his own hardware, including Emerald, an inference engine for running large language models on Windows on Arm.',
    ],
    links: [
      { href: 'https://bengoldfeder.com', label: 'bengoldfeder.com' },
      { href: 'https://github.com/BenGoldfeder17', label: 'GitHub' },
    ],
  },
  {
    name: 'Phil Goldfeder',
    role: 'Co-Founder / Math Whiz',
    initials: 'PG',
    bio: [
      'Phil co-founded Manifold Engine and is its resident mathematician. He spent fifteen years as a professor of applied mathematics at Northwestern University.',
      'The engine’s hardest problems are mathematical ones: rays that enter a portal and leave somewhere else in the world, rooms that are larger inside than out, and corridors that loop back on themselves while the camera, physics and sound all stay consistent. Phil brings an applied mathematician’s rigor to that geometry and helps steer where the company goes next.',
    ],
    links: [{ href: 'https://www.linkedin.com/in/philip-goldfeder-352958/', label: 'LinkedIn' }],
  },
];

function Avatar({ initials }: { initials: string }) {
  return (
    <div
      aria-hidden="true"
      className="flex h-16 w-16 shrink-0 items-center justify-center rounded-full border border-line bg-bg text-lead font-semibold text-accent"
    >
      {initials}
    </div>
  );
}

function MemberCard({ m }: { m: Member }) {
  return (
    <article aria-labelledby={`member-${m.initials}`} className="flex flex-col gap-6 rounded-ui border border-line bg-surface p-6 sm:p-8">
      <header className="flex items-center gap-4">
        <Avatar initials={m.initials} />
        <div>
          <h2 id={`member-${m.initials}`} className="text-lead font-semibold text-fg">
            {m.name}
          </h2>
          <p className="text-small text-accent">{m.role}</p>
        </div>
      </header>
      <div className="space-y-4 text-body text-muted">
        {m.bio.map((p, i) => (
          <p key={i}>{p}</p>
        ))}
      </div>
      {m.links && (
        <ul className="mt-auto flex flex-wrap gap-x-6 gap-y-2 text-small">
          {m.links.map((l) => (
            <li key={l.href}>
              <TextLink href={l.href}>{l.label}</TextLink>
            </li>
          ))}
        </ul>
      )}
    </article>
  );
}

/** /about: who makes Manifold Engine. */
export function About() {
  useEffect(() => {
    document.title = 'About · Manifold Engine';
  }, []);

  return (
    <div className="min-h-screen">
      <Header sections={false} />
      <main id="main">
        <div className="mx-auto max-w-6xl px-5 pb-24 pt-12 sm:px-6 lg:pt-20">
          <header className="max-w-[62ch] space-y-4">
            <h1 className="text-h1 font-semibold text-fg lg:text-h1-lg">About</h1>
            <p className="text-body text-muted">
              Manifold Engine is an open-source, ray-traced 3D game engine in Rust for Euclidean and non-Euclidean worlds. It
              is made by a small team that cares about two things: worlds that can bend in ways ordinary engines cannot, and
              an engine that people and LLM agents can drive entirely from code and check from the command line.
            </p>
          </header>

          <section aria-label="Team" className="mt-12 grid gap-6 lg:mt-16 lg:grid-cols-2">
            {TEAM.map((m) => (
              <MemberCard key={m.name} m={m} />
            ))}
          </section>

          <div className="mt-12 flex flex-wrap gap-3 lg:mt-16">
            <ButtonLink href="/" variant="primary">
              See the engine
            </ButtonLink>
            <ButtonLink href={GITHUB_URL} external>
              Source on GitHub
            </ButtonLink>
          </div>
        </div>
      </main>
      <Footer />
    </div>
  );
}
