import { useState } from 'react';
import { LEVELS, levelBlueprint, levelImage } from '../data/catalog';
import { TextLink } from './ui';

/** The 10 starter levels as this release renders them: one large frame and a row of thumbnails. */
export function LevelViewer() {
  const [activeId, setActiveId] = useState('nexus_citadel_hub');
  const level = LEVELS.find((l) => l.id === activeId) ?? LEVELS[0];

  return (
    <div>
      <figure>
        <div className="overflow-hidden rounded-ui border border-line bg-surface">
          <img
            src={levelImage(level.id)}
            alt={`${level.title}, a starter level, rendered by the engine with its in-game HUD`}
            width={1280}
            height={720}
            className="block aspect-video w-full object-cover"
          />
        </div>
        <figcaption className="mt-4 flex flex-col gap-1 sm:flex-row sm:items-baseline sm:justify-between sm:gap-6">
          <span className="text-body font-medium text-fg">{level.title}</span>
          <span className="text-small text-muted">
            {level.mode} · {level.cells} cells ·{' '}
            <TextLink href={levelBlueprint(level.id)}>blueprint TOML</TextLink>
          </span>
        </figcaption>
      </figure>

      <div
        role="group"
        aria-label="Choose a starter level"
        className="mt-8 flex gap-3 overflow-x-auto pb-2 sm:grid sm:grid-cols-5 sm:overflow-visible sm:pb-0"
      >
        {LEVELS.map((l) => {
          const active = l.id === level.id;
          return (
            <button
              key={l.id}
              type="button"
              aria-pressed={active}
              aria-label={l.title}
              onClick={() => setActiveId(l.id)}
              className={`w-36 shrink-0 cursor-pointer overflow-hidden rounded-ui border transition-colors sm:w-auto ${
                active ? 'border-accent' : 'border-line hover:border-muted'
              }`}
            >
              <img
                src={levelImage(l.id, true)}
                alt=""
                width={480}
                height={270}
                loading="lazy"
                className={`block aspect-video w-full object-cover transition-opacity ${active ? '' : 'opacity-70 hover:opacity-100'}`}
              />
            </button>
          );
        })}
      </div>
    </div>
  );
}
