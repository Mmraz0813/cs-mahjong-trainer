/**
 * Procedural Web Audio synthesizer for authentic Changsha Mahjong sound effects.
 * Zero external audio assets required; cleanly handles browser autoplay policies.
 */

class MahjongSoundEngine {
  constructor() {
    this.ctx = null;
    this.enabled = true;
  }

  _ensureCtx() {
    if (!this.enabled) return null;
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      this.ctx = new AC();
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  /** Crisp porcelain-on-felt tile clack (打牌声) */
  playTileClack(pitchShift = 1.0) {
    const ctx = this._ensureCtx();
    if (!ctx) return;
    const now = ctx.currentTime;

    // 1. Short filtered noise burst (ivory click)
    const bufferSize = Math.floor(ctx.sampleRate * 0.045);
    const buf = ctx.createBuffer(1, bufferSize, ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < bufferSize; i++) {
      data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (ctx.sampleRate * 0.008));
    }
    const noise = ctx.createBufferSource();
    noise.buffer = buf;

    const bp = ctx.createBiquadFilter();
    bp.type = "bandpass";
    bp.frequency.setValueAtTime(1750 * pitchShift, now);
    bp.Q.setValueAtTime(2.6, now);

    const nGain = ctx.createGain();
    nGain.gain.setValueAtTime(0.42, now);
    nGain.gain.exponentialRampToValueAtTime(0.001, now + 0.045);

    noise.connect(bp).connect(nGain).connect(ctx.destination);
    noise.start(now);

    // 2. Subtle woody thud (table felt impact)
    const osc = ctx.createOscillator();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(240 * pitchShift, now);
    osc.frequency.exponentialRampToValueAtTime(95, now + 0.05);

    const oGain = ctx.createGain();
    oGain.gain.setValueAtTime(0.22, now);
    oGain.gain.exponentialRampToValueAtTime(0.001, now + 0.055);

    osc.connect(oGain).connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.06);
  }

  /** Delicate hover tick when browsing hand tiles */
  playHoverTick() {
    const ctx = this._ensureCtx();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    osc.type = "sine";
    osc.frequency.setValueAtTime(920, now);
    osc.frequency.exponentialRampToValueAtTime(520, now + 0.02);
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.04, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.022);
    osc.connect(g).connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.025);
  }

  /** Dramatic chime + drum hit for 吃 / 碰 / 补张 / 开杠 */
  playCallout(kind = "meld") {
    const ctx = this._ensureCtx();
    if (!ctx) return;
    const now = ctx.currentTime;

    this.playTileClack(0.85);

    const baseFreq = kind === "kong" ? 392.0 : kind === "gold" ? 523.25 : 329.63;
    const ratios = kind === "kong" ? [1, 1.5, 2] : [1, 1.25];
    ratios.forEach((r, i) => {
      const osc = ctx.createOscillator();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(baseFreq * r, now + i * 0.045);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.16, now + i * 0.045);
      g.gain.exponentialRampToValueAtTime(0.001, now + i * 0.045 + 0.36);
      osc.connect(g).connect(ctx.destination);
      osc.start(now + i * 0.045);
      osc.stop(now + i * 0.045 + 0.38);
    });
  }

  /** Celebratory Chinese pentatonic arpeggio for 胡牌 / 起手胡 */
  playHuFanfare() {
    const ctx = this._ensureCtx();
    if (!ctx) return;
    const now = ctx.currentTime;
    // Pentatonic C5-D5-E5-G5-A5-C6
    const notes = [523.25, 587.33, 659.25, 783.99, 880.0, 1046.5];
    notes.forEach((freq, idx) => {
      const t = now + idx * 0.07;
      const osc = ctx.createOscillator();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(freq, t);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.18, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + 0.55);
      osc.connect(g).connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.58);
    });
  }

  /** Alert double-knock for Red Light blunder interception */
  playBlunderAlert() {
    const ctx = this._ensureCtx();
    if (!ctx) return;
    const now = ctx.currentTime;
    [0, 0.12].forEach((offset) => {
      const osc = ctx.createOscillator();
      osc.type = "sawtooth";
      osc.frequency.setValueAtTime(280, now + offset);
      osc.frequency.exponentialRampToValueAtTime(190, now + offset + 0.09);
      const lp = ctx.createBiquadFilter();
      lp.type = "lowpass";
      lp.frequency.setValueAtTime(800, now + offset);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.11, now + offset);
      g.gain.exponentialRampToValueAtTime(0.001, now + offset + 0.1);
      osc.connect(lp).connect(g).connect(ctx.destination);
      osc.start(now + offset);
      osc.stop(now + offset + 0.11);
    });
  }
}

export const soundFX = new MahjongSoundEngine();
