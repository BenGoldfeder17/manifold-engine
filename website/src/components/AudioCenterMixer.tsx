import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  AudioWaveform,
  Disc3,
  Music2,
  Play,
  Square,
  Volume2,
  VolumeX,
  Waves,
} from 'lucide-react';
import { AUDIO_CATALOG, type AudioEntryInfo } from '../data/catalog';

interface Props {
  busVolumes: [number, number, number, number, number];
  onSetBusVolume: (index: number, vol: number) => void;
  externalSfxTrigger: { slug: string; seq: number } | null;
}

const BUS_META = [
  { name: 'Master', color: '#38bdf8' },
  { name: 'Music', color: '#a855f7' },
  { name: 'Ambience', color: '#34d399' },
  { name: 'SFX', color: '#f59e0b' },
  { name: 'UI', color: '#22d3ee' },
];

export const AudioCenterMixer: React.FC<Props> = ({
  busVolumes,
  onSetBusVolume,
  externalSfxTrigger,
}) => {
  const ctxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const busGainsRef = useRef<GainNode[]>([]);
  const bufferCacheRef = useRef<Map<string, AudioBuffer>>(new Map());
  const musicSrcRef = useRef<{ id: string; src: AudioBufferSourceNode; gain: GainNode } | null>(null);
  const ambSrcRef = useRef<{ id: string; src: AudioBufferSourceNode; gain: GainNode } | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [muted, setMuted] = useState<[boolean, boolean, boolean, boolean, boolean]>([
    false,
    false,
    false,
    false,
    false,
  ]);
  const [activeMusic, setActiveMusic] = useState<string | null>(null);
  const [activeAmbience, setActiveAmbience] = useState<string | null>(null);
  const [threatLevel, setThreatLevel] = useState(0.12);
  const [duckingFlash, setDuckingFlash] = useState(false);
  const [lastPlayed, setLastPlayed] = useState<string>('Click any track or SFX to audition live Web Audio');

  const ensureAudioGraph = () => {
    if (ctxRef.current) {
      if (ctxRef.current.state === 'suspended') {
        void ctxRef.current.resume();
      }
      return ctxRef.current;
    }
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AudioCtx();
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 128;
    analyser.smoothingTimeConstant = 0.78;

    const master = ctx.createGain();
    master.gain.value = muted[0] ? 0 : busVolumes[0];
    master.connect(analyser);
    analyser.connect(ctx.destination);

    const subBuses = [1, 2, 3, 4].map((idx) => {
      const g = ctx.createGain();
      g.gain.value = muted[idx] ? 0 : busVolumes[idx];
      g.connect(master);
      return g;
    });

    ctxRef.current = ctx;
    analyserRef.current = analyser;
    busGainsRef.current = [master, ...subBuses];
    return ctx;
  };

  // Sync volume sliders & mutes into live Web Audio GainNodes
  useEffect(() => {
    const ctx = ctxRef.current;
    if (!ctx || busGainsRef.current.length < 5) return;
    busGainsRef.current.forEach((node, i) => {
      const target = muted[i] ? 0 : busVolumes[i];
      node.gain.setTargetAtTime(target, ctx.currentTime, 0.03);
    });
  }, [busVolumes, muted]);

  const loadBuffer = async (entry: AudioEntryInfo): Promise<AudioBuffer | null> => {
    const cached = bufferCacheRef.current.get(entry.id);
    if (cached) return cached;
    try {
      const ctx = ensureAudioGraph();
      const resp = await fetch(entry.url);
      if (!resp.ok) return null;
      const arr = await resp.arrayBuffer();
      const decoded = await ctx.decodeAudioData(arr);
      bufferCacheRef.current.set(entry.id, decoded);
      return decoded;
    } catch {
      return null;
    }
  };

  const playMusicTrack = async (entry: AudioEntryInfo) => {
    const ctx = ensureAudioGraph();
    if (musicSrcRef.current?.id === entry.id) {
      musicSrcRef.current.gain.gain.setTargetAtTime(0, ctx.currentTime, 0.18);
      const old = musicSrcRef.current.src;
      setTimeout(() => {
        try { old.stop(); } catch { /* ignore */ }
      }, 600);
      musicSrcRef.current = null;
      setActiveMusic(null);
      setLastPlayed(`Stopped music deck (${entry.id})`);
      return;
    }

    const buf = await loadBuffer(entry);
    if (!buf) return;

    // Equal-power crossfade out previous deck
    if (musicSrcRef.current) {
      const prev = musicSrcRef.current;
      prev.gain.gain.setTargetAtTime(0, ctx.currentTime, 0.25);
      setTimeout(() => {
        try { prev.src.stop(); } catch { /* ignore */ }
      }, 900);
    }

    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    const deckGain = ctx.createGain();
    deckGain.gain.setValueAtTime(0.001, ctx.currentTime);
    deckGain.gain.linearRampToValueAtTime(0.85, ctx.currentTime + 0.65);

    src.connect(deckGain);
    deckGain.connect(busGainsRef.current[1]);
    src.start();

    musicSrcRef.current = { id: entry.id, src, gain: deckGain };
    setActiveMusic(entry.id);
    setLastPlayed(`Crossfaded Music Deck -> ${entry.id}.wav`);
  };

  const toggleAmbience = async (entry: AudioEntryInfo) => {
    const ctx = ensureAudioGraph();
    if (ambSrcRef.current?.id === entry.id) {
      ambSrcRef.current.gain.gain.setTargetAtTime(0, ctx.currentTime, 0.15);
      const old = ambSrcRef.current.src;
      setTimeout(() => {
        try { old.stop(); } catch { /* ignore */ }
      }, 500);
      ambSrcRef.current = null;
      setActiveAmbience(null);
      setLastPlayed(`Stopped Ambience Bed (${entry.id})`);
      return;
    }

    const buf = await loadBuffer(entry);
    if (!buf) return;

    if (ambSrcRef.current) {
      const prev = ambSrcRef.current;
      prev.gain.gain.setTargetAtTime(0, ctx.currentTime, 0.2);
      setTimeout(() => {
        try { prev.src.stop(); } catch { /* ignore */ }
      }, 700);
    }

    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.001, ctx.currentTime);
    g.gain.linearRampToValueAtTime(0.7, ctx.currentTime + 0.4);
    src.connect(g);
    g.connect(busGainsRef.current[2]);
    src.start();

    ambSrcRef.current = { id: entry.id, src, gain: g };
    setActiveAmbience(entry.id);
    setLastPlayed(`Active Ambience Loop -> ${entry.id}.wav`);
  };

  const triggerOneShot = async (entry: AudioEntryInfo) => {
    const ctx = ensureAudioGraph();
    const buf = await loadBuffer(entry);
    if (!buf) return;

    const src = ctx.createBufferSource();
    src.buffer = buf;
    const busIdx = entry.bus === 'Ui' ? 4 : 3;
    src.connect(busGainsRef.current[busIdx]);
    src.start();

    // Sidechain music ducking on alert/stinger (mirrors manifold-audio::AudioCenter!)
    if (entry.bus === 'Ui' || entry.id === 'sentinel_alert_horn' || entry.id === 'explosion_thud') {
      setDuckingFlash(true);
      const mGain = busGainsRef.current[1];
      if (mGain && !muted[1]) {
        mGain.gain.setTargetAtTime(busVolumes[1] * 0.45, ctx.currentTime, 0.03);
        setTimeout(() => {
          if (ctxRef.current) {
            mGain.gain.setTargetAtTime(muted[1] ? 0 : busVolumes[1], ctxRef.current.currentTime, 0.18);
          }
          setDuckingFlash(false);
        }, 420);
      } else {
        setTimeout(() => setDuckingFlash(false), 380);
      }
    }
    setLastPlayed(`Triggered ${entry.bus} -> ${entry.id}.wav (${entry.durationSecs.toFixed(2)}s)`);
  };

  // Allow other Studio GUI components to fire real SFX cleanly
  useEffect(() => {
    if (!externalSfxTrigger) return;
    const found = AUDIO_CATALOG.find((e) => e.id === externalSfxTrigger.slug);
    if (found && (found.bus === 'Sfx' || found.bus === 'Ui')) {
      void triggerOneShot(found);
    }
  }, [externalSfxTrigger]);

  // Adaptive AI Threat Crossfade (matches Rust AudioCenter::update_threat_mix!)
  useEffect(() => {
    if (threatLevel > 0.48 && activeMusic && activeMusic !== 'track_chase_tension_percussion') {
      const chase = AUDIO_CATALOG.find((e) => e.id === 'track_chase_tension_percussion');
      if (chase) void playMusicTrack(chase);
    }
  }, [threatLevel]);

  // Live FFT Spectrum Visualizer Loop
  useEffect(() => {
    let raf = 0;
    const data = new Uint8Array(64);
    let phase = 0;

    const draw = () => {
      const canvas = canvasRef.current;
      if (canvas) {
        const c = canvas.getContext('2d');
        if (c) {
          const W = canvas.width;
          const H = canvas.height;
          c.fillStyle = '#040811';
          c.fillRect(0, 0, W, H);

          const hasLive = Boolean(analyserRef.current && (activeMusic || activeAmbience));
          if (analyserRef.current) {
            analyserRef.current.getByteFrequencyData(data);
          }
          phase += 0.04;

          const bars = 40;
          const gap = 3;
          const bw = (W - gap * (bars + 1)) / bars;

          for (let i = 0; i < bars; i++) {
            const raw = hasLive
              ? data[i] / 255
              : (0.08 + 0.05 * Math.sin(phase + i * 0.35)) * (muted[0] ? 0 : 1);
            const h = Math.max(4, raw * (H - 14));
            const x = gap + i * (bw + gap);
            const y = H - h - 4;
            const grad = c.createLinearGradient(0, y, 0, H);
            grad.addColorStop(0, duckingFlash ? '#fb923c' : '#22d3ee');
            grad.addColorStop(1, '#6366f1');
            c.fillStyle = grad;
            c.fillRect(x, y, bw, h);
          }
        }
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [activeMusic, activeAmbience, duckingFlash, muted]);

  const stopAll = () => {
    const ctx = ctxRef.current;
    if (musicSrcRef.current && ctx) {
      try { musicSrcRef.current.src.stop(); } catch { /* ignore */ }
      musicSrcRef.current = null;
      setActiveMusic(null);
    }
    if (ambSrcRef.current && ctx) {
      try { ambSrcRef.current.src.stop(); } catch { /* ignore */ }
      ambSrcRef.current = null;
      setActiveAmbience(null);
    }
    setLastPlayed('All Audio Center decks silenced');
  };

  const musicEntries = AUDIO_CATALOG.filter((a) => a.bus === 'Music');
  const ambienceEntries = AUDIO_CATALOG.filter((a) => a.bus === 'Ambience');
  const sfxEntries = AUDIO_CATALOG.filter((a) => a.bus === 'Sfx' || a.bus === 'Ui');

  return (
    <div className="glass-panel rounded-2xl p-5 border border-emerald-500/20">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
        <div>
          <div className="flex items-center gap-2 text-xs font-mono text-emerald-300 uppercase tracking-wider mb-1">
            <AudioWaveform className="w-4 h-4" />
            Live Audio Center · 5-Bus Web Audio Mixer (Real Engine .WAV Assets)
          </div>
          <h3 className="text-xl font-display font-bold text-white">
            Audition All 8 Stereo Music Tracks, 4 Ambience Beds & Spatial SFX Live
          </h3>
        </div>
        <button
          onClick={stopAll}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-rose-950/70 border border-slate-700 hover:border-rose-500/50 text-xs font-mono text-slate-300 hover:text-rose-200 cursor-pointer transition"
        >
          <Square className="w-3.5 h-3.5 fill-current" />
          Stop All Decks
        </button>
      </div>

      {/* Top Mixer Console: Live Spectrum + 5-Bus Submix Faders + AI Threat Crossfade */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 mb-5">
        <div className="lg:col-span-5 rounded-xl bg-[#050913] border border-slate-800 p-3.5 flex flex-col justify-between space-y-3">
          <div className="flex items-center justify-between text-[11px] font-mono">
            <span className="text-cyan-300 font-semibold">MASTER FFT SPECTRUM</span>
            <span
              className={`px-2 py-0.5 rounded text-[10px] ${
                duckingFlash
                  ? 'bg-orange-500/25 text-orange-200 border border-orange-400/50'
                  : 'bg-slate-900 text-slate-400'
              }`}
            >
              {duckingFlash ? 'SIDECHAIN DUCKING ACTIVE' : 'DUAL-DECK EQUAL-POWER MIX'}
            </span>
          </div>
          <canvas
            ref={canvasRef}
            width={420}
            height={92}
            className="w-full h-24 rounded-lg border border-slate-800/80"
          />
          <div className="text-[11px] font-mono text-slate-300 truncate">{lastPlayed}</div>
        </div>

        <div className="lg:col-span-7 rounded-xl bg-[#050913] border border-slate-800 p-3.5 flex flex-col justify-between gap-3">
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5">
            {BUS_META.map((b, i) => (
              <div
                key={b.name}
                className="p-2.5 rounded-lg bg-slate-900/75 border border-slate-800 flex flex-col items-center gap-2"
              >
                <div className="flex items-center justify-between w-full text-[11px] font-mono">
                  <span className="text-slate-200 font-semibold">{b.name}</span>
                  <button
                    onClick={() =>
                      setMuted((prev) => {
                        const next = [...prev] as typeof prev;
                        next[i] = !next[i];
                        return next;
                      })
                    }
                    className="text-slate-400 hover:text-white cursor-pointer"
                    title={`Mute ${b.name}`}
                  >
                    {muted[i] ? <VolumeX className="w-3.5 h-3.5 text-rose-400" /> : <Volume2 className="w-3.5 h-3.5 text-cyan-400" />}
                  </button>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1.4}
                  step={0.05}
                  value={busVolumes[i]}
                  onChange={(e) => onSetBusVolume(i, Number(e.target.value))}
                  className="w-full accent-cyan-400 cursor-pointer"
                />
                <span className="text-[11px] font-mono" style={{ color: b.color }}>
                  {muted[i] ? 'MUTED' : `${Math.round(busVolumes[i] * 100)}%`}
                </span>
              </div>
            ))}
          </div>

          {/* Adaptive AI Threat Crossfade Control */}
          <div className="flex flex-wrap items-center gap-3 px-3 py-2 rounded-lg bg-slate-900/70 border border-slate-800 text-xs font-mono">
            <div className="flex items-center gap-1.5 text-amber-300">
              <AlertTriangle className="w-3.5 h-3.5" />
              <span>AI THREAT MIX</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.02}
              value={threatLevel}
              onChange={(e) => setThreatLevel(Number(e.target.value))}
              className="flex-1 min-w-32 accent-amber-400 cursor-pointer"
            />
            <span className={threatLevel > 0.48 ? 'text-rose-300 font-bold' : 'text-slate-400'}>
              {threatLevel.toFixed(2)} {threatLevel > 0.48 ? '(CHASE MUSIC > 0.48!)' : '(EXPLORATION)'}
            </span>
          </div>
        </div>
      </div>

      {/* Sound Banks */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* 8 Music Tracks */}
        <div className="lg:col-span-5 space-y-2">
          <div className="flex items-center gap-2 text-xs font-mono text-purple-300 uppercase">
            <Music2 className="w-3.5 h-3.5" />
            8 Stereo Music Tracks (Equal-Power Crossfade)
          </div>
          <div className="grid grid-cols-1 gap-1.5">
            {musicEntries.map((m) => {
              const playing = activeMusic === m.id;
              return (
                <button
                  key={m.id}
                  onClick={() => void playMusicTrack(m)}
                  className={`w-full text-left px-3 py-2 rounded-lg border transition flex items-center justify-between gap-2 cursor-pointer ${
                    playing
                      ? 'bg-purple-500/20 border-purple-400/60 text-white'
                      : 'bg-slate-950/65 border-slate-800/80 text-slate-300 hover:border-slate-700'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="text-xs font-mono font-semibold truncate">{m.id}</div>
                    <div className="text-[11px] text-slate-400 truncate">{m.description}</div>
                  </div>
                  <div className="shrink-0 flex items-center gap-1.5 text-[10px] font-mono">
                    <span className="px-1.5 py-0.5 rounded bg-slate-900 text-purple-200">{m.category}</span>
                    {playing ? (
                      <Disc3 className="w-4 h-4 text-purple-300 animate-spin" />
                    ) : (
                      <Play className="w-3.5 h-3.5 text-slate-400" />
                    )}
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* 4 Ambience Loops + 11 Spatial SFX / UI Stingers */}
        <div className="lg:col-span-7 space-y-4">
          <div className="space-y-2">
            <div className="flex items-center gap-2 text-xs font-mono text-emerald-300 uppercase">
              <Waves className="w-3.5 h-3.5" />
              4 Looping Ambient Beds (Layer with Music)
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {ambienceEntries.map((a) => {
                const playing = activeAmbience === a.id;
                return (
                  <button
                    key={a.id}
                    onClick={() => void toggleAmbience(a)}
                    className={`text-left px-3 py-2 rounded-lg border transition cursor-pointer ${
                      playing
                        ? 'bg-emerald-500/20 border-emerald-400/60 text-white'
                        : 'bg-slate-950/65 border-slate-800/80 text-slate-300 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between text-xs font-mono font-semibold">
                      <span className="truncate">{a.id}</span>
                      <span className="text-[10px] text-emerald-300">{playing ? 'LOOP ON' : 'LOOP'}</span>
                    </div>
                    <div className="text-[11px] text-slate-400 truncate mt-0.5">{a.description}</div>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="space-y-2">
            <div className="flex items-center gap-2 text-xs font-mono text-amber-300 uppercase">
              <Volume2 className="w-3.5 h-3.5" />
              Portal-Spatialized SFX & UI Stingers (One-Shot Pad)
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
              {sfxEntries.map((s) => (
                <button
                  key={s.id}
                  onClick={() => void triggerOneShot(s)}
                  className="text-left px-2.5 py-2 rounded-lg bg-slate-950/75 hover:bg-amber-500/15 border border-slate-800 hover:border-amber-400/50 transition cursor-pointer"
                >
                  <div className="flex items-center justify-between gap-1 text-[11px] font-mono text-slate-100">
                    <span className="truncate font-semibold">{s.id}</span>
                    <span className="text-[9px] px-1 rounded bg-slate-900 text-amber-300">{s.bus}</span>
                  </div>
                  <div className="text-[10px] text-slate-400 truncate mt-0.5">{s.category} · {s.durationSecs}s</div>
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
