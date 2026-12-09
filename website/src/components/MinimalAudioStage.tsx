import React, { useEffect, useRef, useState } from 'react';
import { Disc3, Play, Square, Volume2, VolumeX } from 'lucide-react';
import { AUDIO_CATALOG, type AudioEntryInfo } from '../data/catalog';

interface Props {
  masterVolume: number;
  onMasterVolumeChange: (v: number) => void;
  externalSfxTrigger: { slug: string; seq: number } | null;
}

const FEATURED_SFX = [
  { id: 'laser_turret_pulse', label: 'Plasma Bolt' },
  { id: 'explosion_thud', label: 'Shockwave' },
  { id: 'portal_transition', label: 'Portal Warp' },
  { id: 'mirror_chirality_flip', label: 'Möbius Flip' },
  { id: 'door_hydraulic_open', label: 'Bulkhead' },
  { id: 'sentinel_alert_horn', label: 'Alert Horn' },
];

export const MinimalAudioStage: React.FC<Props> = ({
  masterVolume,
  onMasterVolumeChange,
  externalSfxTrigger,
}) => {
  const ctxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const masterGainRef = useRef<GainNode | null>(null);
  const cacheRef = useRef<Map<string, AudioBuffer>>(new Map());
  const musicRef = useRef<{ id: string; src: AudioBufferSourceNode; gain: GainNode } | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [muted, setMuted] = useState(false);
  const [activeMusic, setActiveMusic] = useState<string | null>(null);

  const ensureCtx = () => {
    if (ctxRef.current) {
      if (ctxRef.current.state === 'suspended') void ctxRef.current.resume();
      return ctxRef.current;
    }
    const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AC();
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 128;
    analyser.smoothingTimeConstant = 0.82;
    const master = ctx.createGain();
    master.gain.value = muted ? 0 : masterVolume;
    master.connect(analyser);
    analyser.connect(ctx.destination);
    ctxRef.current = ctx;
    analyserRef.current = analyser;
    masterGainRef.current = master;
    return ctx;
  };

  useEffect(() => {
    if (!ctxRef.current || !masterGainRef.current) return;
    masterGainRef.current.gain.setTargetAtTime(
      muted ? 0 : masterVolume,
      ctxRef.current.currentTime,
      0.03
    );
  }, [masterVolume, muted]);

  const loadBuf = async (entry: AudioEntryInfo) => {
    const hit = cacheRef.current.get(entry.id);
    if (hit) return hit;
    try {
      const ctx = ensureCtx();
      const resp = await fetch(entry.url);
      if (!resp.ok) return null;
      const buf = await ctx.decodeAudioData(await resp.arrayBuffer());
      cacheRef.current.set(entry.id, buf);
      return buf;
    } catch {
      return null;
    }
  };

  const toggleTrack = async (entry: AudioEntryInfo) => {
    const ctx = ensureCtx();
    if (musicRef.current?.id === entry.id) {
      musicRef.current.gain.gain.setTargetAtTime(0, ctx.currentTime, 0.16);
      const old = musicRef.current.src;
      setTimeout(() => { try { old.stop(); } catch { /* ignore */ } }, 500);
      musicRef.current = null;
      setActiveMusic(null);
      return;
    }
    const buf = await loadBuf(entry);
    if (!buf || !masterGainRef.current) return;
    if (musicRef.current) {
      const prev = musicRef.current;
      prev.gain.gain.setTargetAtTime(0, ctx.currentTime, 0.22);
      setTimeout(() => { try { prev.src.stop(); } catch { /* ignore */ } }, 750);
    }
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.001, ctx.currentTime);
    g.gain.linearRampToValueAtTime(0.75, ctx.currentTime + 0.5);
    src.connect(g);
    g.connect(masterGainRef.current);
    src.start();
    musicRef.current = { id: entry.id, src, gain: g };
    setActiveMusic(entry.id);
  };

  const playSfx = async (slug: string) => {
    const entry = AUDIO_CATALOG.find((a) => a.id === slug);
    if (!entry) return;
    const ctx = ensureCtx();
    const buf = await loadBuf(entry);
    if (!buf || !masterGainRef.current) return;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(masterGainRef.current);
    src.start();
  };

  useEffect(() => {
    if (!externalSfxTrigger) return;
    void playSfx(externalSfxTrigger.slug);
  }, [externalSfxTrigger]);

  // Smooth glowing frequency bar visualization
  useEffect(() => {
    let raf = 0;
    const bins = new Uint8Array(64);
    let t = 0;

    const draw = () => {
      const c = canvasRef.current;
      const g = c?.getContext('2d');
      if (c && g) {
        const W = c.width;
        const H = c.height;
        g.clearRect(0, 0, W, H);
        if (analyserRef.current) analyserRef.current.getByteFrequencyData(bins);
        t += 0.03;

        const count = 44;
        const gap = 4;
        const bw = (W - gap * (count + 1)) / count;
        for (let i = 0; i < count; i++) {
          const live = Boolean(analyserRef.current && activeMusic);
          const v = live
            ? bins[i] / 255
            : 0.06 + 0.04 * Math.sin(t + i * 0.35);
          const bh = Math.max(3, v * (H - 8));
          const x = gap + i * (bw + gap);
          const y = (H - bh) * 0.5;
          g.fillStyle = live ? 'rgba(56, 189, 248, 0.85)' : 'rgba(255, 255, 255, 0.16)';
          g.beginPath();
          g.roundRect(x, y, bw, bh, 999);
          g.fill();
        }
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [activeMusic]);

  const tracks = AUDIO_CATALOG.filter((a) => a.bus === 'Music').slice(0, 6);

  return (
    <div className="surface-card rounded-3xl overflow-hidden">
      {/* Live Visualizer Header */}
      <div className="p-6 pb-5 border-b border-white/[0.06] space-y-4">
        <div className="flex items-center justify-between gap-4">
          <div className="text-xs font-mono text-slate-400">
            {activeMusic ? (
              <span className="text-sky-300">PLAYING · {activeMusic}.wav</span>
            ) : (
              '5-BUS WEB AUDIO MIXER · REAL ENGINE .WAV'
            )}
          </div>
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMuted((m) => !m)}
              className="text-slate-400 hover:text-white cursor-pointer"
              title="Toggle Mute"
            >
              {muted ? <VolumeX className="w-4 h-4 text-rose-400" /> : <Volume2 className="w-4 h-4" />}
            </button>
            <input
              type="range"
              min={0}
              max={1.2}
              step={0.05}
              value={masterVolume}
              onChange={(e) => onMasterVolumeChange(Number(e.target.value))}
              className="w-24 minimal-slider"
            />
          </div>
        </div>
        <canvas ref={canvasRef} width={520} height={64} className="w-full h-16 block" />
      </div>

      {/* Clean Minimal Soundtrack List */}
      <div className="divide-y divide-white/[0.05]">
        {tracks.map((tr) => {
          const playing = activeMusic === tr.id;
          const cleanName = tr.id
            .replace(/^track_/, '')
            .split('_')
            .map((w) => w[0].toUpperCase() + w.slice(1))
            .join(' ');
          return (
            <button
              key={tr.id}
              onClick={() => void toggleTrack(tr)}
              className={`w-full px-6 py-3.5 flex items-center justify-between gap-4 text-left transition cursor-pointer ${
                playing ? 'bg-sky-400/[0.08]' : 'hover:bg-white/[0.03]'
              }`}
            >
              <div className="min-w-0">
                <div className={`text-sm font-medium ${playing ? 'text-white' : 'text-slate-200'}`}>
                  {cleanName}
                </div>
                <div className="text-xs text-slate-500 truncate">{tr.category}</div>
              </div>
              <div className="shrink-0 flex items-center gap-2 text-slate-400">
                {playing ? (
                  <>
                    <Disc3 className="w-4 h-4 text-sky-300 animate-spin" />
                    <Square className="w-3 h-3 text-slate-300 fill-current" />
                  </>
                ) : (
                  <Play className="w-3.5 h-3.5" />
                )}
              </div>
            </button>
          );
        })}
      </div>

      {/* Minimal SFX Trigger Row */}
      <div className="px-6 py-4 bg-[#05080f] border-t border-white/[0.06] flex flex-wrap items-center gap-2">
        <span className="text-[11px] font-mono text-slate-500 mr-1">SFX</span>
        {FEATURED_SFX.map((s) => (
          <button
            key={s.id}
            onClick={() => void playSfx(s.id)}
            className="px-3 py-1 rounded-full bg-white/[0.04] hover:bg-white/[0.12] border border-white/[0.06] text-xs text-slate-300 hover:text-white transition cursor-pointer"
          >
            {s.label}
          </button>
        ))}
      </div>
    </div>
  );
};
