/**
 * Refined Web Audio synthesizer for Changsha Mahjong.
 * - Authentic soft ivory-on-felt tile clack
 * - Understated, gentle tap for 吃 / 碰 (no loud bells or jarring chimes)
 * - Refined tones for 开杠 / 胡牌 & full iOS/iPad Safari touch unlock support
 */

class MahjongSoundEngine {
  constructor() {
    this.ctx = null;
    this.enabled = true;
  }

  unlock() {
    this._ensureCtx();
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

  /** Crisp ivory-on-felt tile clack (打牌声) */
  playTileClack(pitchShift = 1.0, volume = 0.34) {
    const ctx = this._ensureCtx();
    if (!ctx) return;
    const now = ctx.currentTime;

    const bufferSize = Math.floor(ctx.sampleRate * 0.042);
    const buf = ctx.createBuffer(1, bufferSize, ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < bufferSize; i++) {
      data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (ctx.sampleRate * 0.0075));
    }
    const noise = ctx.createBufferSource();
    noise.buffer = buf;

    const bp = ctx.createBiquadFilter();
    bp.type = "bandpass";
    bp.frequency.setValueAtTime(1650 * pitchShift, now);
    bp.Q.setValueAtTime(2.5, now);

    const nGain = ctx.createGain();
    nGain.gain.setValueAtTime(volume, now);
    nGain.gain.exponentialRampToValueAtTime(0.001, now + 0.042);

    noise.connect(bp).connect(nGain).connect(ctx.destination);
    noise.start(now);

    const osc = ctx.createOscillator();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(220 * pitchShift, now);
    osc.frequency.exponentialRampToValueAtTime(92, now + 0.048);

    const oGain = ctx.createGain();
    oGain.gain.setValueAtTime(volume * 0.55, now);
    oGain.gain.exponentialRampToValueAtTime(0.001, now + 0.05);

    osc.connect(oGain).connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.055);
  }

  /** Delicate light tick when selecting or hovering hand tiles */
  playSelectTick() {
    const ctx = this._ensureCtx();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    osc.type = "sine";
    osc.frequency.setValueAtTime(760, now);
    osc.frequency.exponentialRampToValueAtTime(480, now + 0.018);
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.032, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.02);
    osc.connect(g).connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.024);
  }

  /**
   * Understated callout sound:
   * - 吃 / 碰 ("meld"): just a soft double ivory-place sound (very subtle, no bell/chime!)
   * - 开杠 / 补张 / 起手胡 ("kong" / "gold"): refined soft wooden-jade resonance
   */
  playCallout(kind = "meld") {
    const ctx = this._ensureCtx();
    if (!ctx) return;

    if (kind === "meld") {
      // Very gentle, understated tile-settle tap only
      this.playTileClack(0.92, 0.2);
      return;
    }

    const now = ctx.currentTime;
    this.playTileClack(0.88, 0.26);

    const baseFreq = kind === "gold" ? 440.0 : 349.23;
    [1, 1.5].forEach((r, i) => {
      const osc = ctx.createOscillator();
      osc.type = "sine";
      osc.frequency.setValueAtTime(baseFreq * r, now + i * 0.05);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.065, now + i * 0.05);
      g.gain.exponentialRampToValueAtTime(0.001, now + i * 0.05 + 0.26);
      osc.connect(g).connect(ctx.destination);
      osc.start(now + i * 0.05);
      osc.stop(now + i * 0.05 + 0.28);
    });
  }

  /** Refined Chinese pentatonic arpeggio for 胡牌 */
  playHuFanfare() {
    const ctx = this._ensureCtx();
    if (!ctx) return;
    const now = ctx.currentTime;
    const notes = [523.25, 587.33, 659.25, 783.99, 1046.5];
    notes.forEach((freq, idx) => {
      const t = now + idx * 0.075;
      const osc = ctx.createOscillator();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(freq, t);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.11, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + 0.45);
      osc.connect(g).connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.48);
    });
  }

  /** Soft double-knock for Red Light blunder interception */
  playBlunderAlert() {
    const ctx = this._ensureCtx();
    if (!ctx) return;
    const now = ctx.currentTime;
    [0, 0.12].forEach((offset) => {
      const osc = ctx.createOscillator();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(260, now + offset);
      osc.frequency.exponentialRampToValueAtTime(180, now + offset + 0.08);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.08, now + offset);
      g.gain.exponentialRampToValueAtTime(0.001, now + offset + 0.09);
      osc.connect(g).connect(ctx.destination);
      osc.start(now + offset);
      osc.stop(now + offset + 0.1);
    });
  }
}

export const soundFX = new MahjongSoundEngine();
