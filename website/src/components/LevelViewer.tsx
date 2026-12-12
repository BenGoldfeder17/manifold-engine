import { useState, type ReactNode } from 'react';
import { LEVELS, levelBlueprint, levelImage, levelSrcSet, thumbSrcSet } from '../data/catalog';

/** The 10 starter levels as this release renders them (split-text-left): the section's words and the open level's
 *  name, geometry, cell count and blueprint on the left; its frame and the picker on the right. Class names never
 *  change on a click (the kit's motion layer adds its own), only the picture, the words and aria-pressed. */
export function LevelViewer({ head }: { head: ReactNode }) {
  const [activeId, setActiveId] = useState('nexus_citadel_hub');
  const level = LEVELS.find((l) => l.id === activeId) ?? LEVELS[0];

  return (
    <div className="grid grid--top lv">
      <div className="span-5 lv__text">
        {head}
        <div className="lv__open" aria-live="polite">
          <p className="t-card lv__title">{level.title}</p>
          <p className="lv__meta">
            {level.mode} geometry, {level.cells} cells
          </p>
        </div>
        <a className="link" href={levelBlueprint(level.id)}>
          Read the blueprint
        </a>
      </div>
      <div className="span-6 start-7 lv__visual">
        <div className="frame frame--photo lv__frame">
          <img
            className="frame__img"
            src={levelImage(level.id)}
            srcSet={levelSrcSet(level.id)}
            sizes="(max-width: 1023px) 100vw, 920px"
            alt={`${level.title}, a starter level, rendered by the engine with its in-game HUD`}
            width={1280}
            height={720}
            loading="lazy"
          />
        </div>
        <div className="lv__thumbs" role="group" aria-label="Choose a starter level">
          {LEVELS.map((l) => (
            <button
              key={l.id}
              type="button"
              className="lv__thumb"
              aria-pressed={l.id === level.id}
              aria-label={l.title}
              onClick={() => setActiveId(l.id)}
            >
              <img src={levelImage(l.id, true)} srcSet={thumbSrcSet(l.id)} sizes="(max-width: 639px) 80px, 160px" alt="" width={480} height={270} loading="lazy" />
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
