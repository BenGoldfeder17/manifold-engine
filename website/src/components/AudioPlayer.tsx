import { useEffect, useRef, useState } from 'react';
import { MUSIC_TRACKS } from '../data/catalog';

const trackName = (id: string) => {
  const s = id.replace(/^track_/, '').replace(/_/g, ' ');
  return s[0].toUpperCase() + s.slice(1);
};

/** Plays the engine's 16 stock music tracks in a loop, one at a time, in the browser (Web Audio). */
export function AudioPlayer() {
  const ctxRef = useRef<AudioContext | null>(null);
  const masterRef = useRef<GainNode | null>(null);
  const cacheRef = useRef<Map<string, AudioBuffer>>(new Map());
  const playingRef = useRef<{ id: string; src: AudioBufferSourceNode; gain: GainNode } | null>(null);
  const [playing, setPlaying] = useState<string | null>(null);
  const [loading, setLoading] = useState<string | null>(null);
  const [volume, setVolume] = useState(0.7);

  const ensureCtx = () => {
    if (!ctxRef.current) {
      const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AC();
      const master = ctx.createGain();
      master.gain.value = volume;
      master.connect(ctx.destination);
      ctxRef.current = ctx;
      masterRef.current = master;
    }
    if (ctxRef.current.state === 'suspended') void ctxRef.current.resume();
    return ctxRef.current;
  };

  useEffect(() => {
    if (ctxRef.current && masterRef.current) masterRef.current.gain.setTargetAtTime(volume, ctxRef.current.currentTime, 0.03);
  }, [volume]);

  useEffect(() => () => void ctxRef.current?.close(), []);

  const stop = (fade = 0.15) => {
    const cur = playingRef.current;
    const ctx = ctxRef.current;
    if (!cur || !ctx) return;
    cur.gain.gain.setTargetAtTime(0, ctx.currentTime, fade);
    setTimeout(() => {
      try { cur.src.stop(); } catch { /* already stopped */ }
    }, fade * 4000);
    playingRef.current = null;
    setPlaying(null);
  };

  const toggle = async (id: string) => {
    if (playingRef.current?.id === id) return stop();
    const ctx = ensureCtx();
    let buf = cacheRef.current.get(id);
    if (!buf) {
      setLoading(id);
      try {
        const resp = await fetch(`/starter/music/${id}.wav`);
        if (!resp.ok) throw new Error(String(resp.status));
        buf = await ctx.decodeAudioData(await resp.arrayBuffer());
        cacheRef.current.set(id, buf);
      } catch {
        setLoading(null);
        return;
      }
      setLoading(null);
    }
    stop(0.2);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.0001, ctx.currentTime);
    g.gain.linearRampToValueAtTime(1, ctx.currentTime + 0.3);
    src.connect(g);
    g.connect(masterRef.current!);
    src.start();
    playingRef.current = { id, src, gain: g };
    setPlaying(id);
  };

  /* Class names stay the same on every render (the kit's motion layer adds its own); the state shows through
     aria-pressed and the words. */
  return (
    <div className="ui ui-panel player">
      <div className="player__bar">
        <span className="player__title">Stock music from assets/music/, 16 tracks</span>
        <label className="player__vol">
          Volume
          <input type="range" min={0} max={1} step={0.05} value={volume} onChange={(e) => setVolume(Number(e.target.value))} />
        </label>
      </div>
      <ul className="player__list">
        {MUSIC_TRACKS.map((id) => {
          const on = playing === id;
          return (
            <li key={id}>
              <button type="button" className="player__track" aria-pressed={on} onClick={() => void toggle(id)}>
                <span className="player__glyph" aria-hidden="true">
                  {on ? '■' : '▶'}
                </span>
                <span className="player__name">{trackName(id)}</span>
                <span className="player__state">{loading === id ? 'Loading' : on ? 'Playing' : ''}</span>
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
