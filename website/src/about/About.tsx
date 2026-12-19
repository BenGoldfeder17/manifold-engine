import { useEffect, type ReactNode } from 'react';
import { Header, SubFooter } from '../components/SiteChrome';
import { GITHUB_URL } from '../components/ui';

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
  {
    name: 'James DiLellio',
    role: 'Co-Founder / Math Whiz',
    initials: 'JD',
    bio: [
      'James co-founded Manifold Engine. He is a Professor of Decision Sciences at Pepperdine University’s Graziadio Business School, holds a PhD in applied mathematics from Northwestern University, and was a Fulbright Scholar. He has also held management roles at Raytheon and Boeing.',
      'At Manifold he brings that math to the engine’s numerical side: the statistics behind its ray-traced images and the simulation that keeps physics stable in worlds that fold back on themselves.',
    ],
    links: [{ href: 'https://bschool.pepperdine.edu/academics/faculty/james-dillelio/', label: 'Pepperdine faculty page' }],
  },
];

function MemberCard({ m }: { m: Member }) {
  return (
    <article aria-labelledby={`member-${m.initials}`} className="card team__card span-4 m-nolift">
      <div className="person team__person">
        <span className="avatar team__avatar" aria-hidden="true">
          {m.initials}
        </span>
        <span>
          <h2 id={`member-${m.initials}`} className="person__name team__name">
            {m.name}
          </h2>
          <span className="person__role team__role">{m.role}</span>
        </span>
      </div>
      <div className="team__bio">
        {m.bio.map((p, i) => (
          <p key={i}>{p}</p>
        ))}
      </div>
      {m.links && (
        <ul className="team__links">
          {m.links.map((l) => (
            <li key={l.href}>
              <a className="link" href={l.href}>
                {l.label}
              </a>
            </li>
          ))}
        </ul>
      )}
    </article>
  );
}

/** /about: who makes Manifold Engine. The team's words are kept exactly as written; only the styling is the site's. */
export function About() {
  useEffect(() => {
    document.title = 'About · Manifold Engine';
  }, []);

  return (
    <>
      <Header page="about" />
      <main id="top" className="page">
        <div className="wrap page__wrap">
          <div className="page__head">
            <h1>About</h1>
            <p className="t-lead">
              Manifold Engine is a source-available, ray-traced 3D game engine in Rust for Euclidean and non-Euclidean worlds. It
              is made by a small team that cares about two things: worlds that can bend in ways ordinary engines cannot, and
              an engine that people and LLM agents can drive entirely from code and check from the command line.
            </p>
          </div>

          <div aria-label="Team" role="group" className="grid team">
            {TEAM.map((m) => (
              <MemberCard key={m.name} m={m} />
            ))}
          </div>

          <div className="btn-row page__actions">
            <a className="btn btn--primary" href="/">
              See the engine
            </a>
            <a className="btn btn--secondary" href={GITHUB_URL}>
              Source on GitHub
            </a>
          </div>
        </div>
      </main>
      <SubFooter page="about" />
    </>
  );
}
