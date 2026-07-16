// ============================================================================
// LLM-style compression demo, in plain JavaScript, no dependencies.
//
// The pipeline is:  context -> model.predict() -> probability distribution
//                   -> arithmetic coder -> bits   (and the exact mirror to decode)
//
// The ARITHMETIC CODER here is the real deal (integer range coding). The MODEL
// is a toy adaptive character model standing in for an LLM. To use a real LLM,
// you only replace `Model.predict()` — nothing about the coder changes.
// ============================================================================

// ---------------------------------------------------------------------------
// 1. THE MODEL
//
// Contract: given the context (everything decoded so far), return a probability
// for EVERY possible next symbol, as INTEGER frequencies that sum to a fixed
// total. Integers (not floats) are what keep encode/decode perfectly in sync —
// this is the determinism point from earlier. A real LLM's softmax gets
// quantized to integers in exactly the same way.
//
// This toy model is "order-k adaptive": it predicts the next byte from the
// last k bytes, learning counts as it goes. Both encoder and decoder build the
// SAME counts from the SAME past, so the model is never transmitted.
// ---------------------------------------------------------------------------
const SYMBOLS = 256;            // byte alphabet
const TOTAL_BITS = 16;          // frequencies live in [0, 2^16)
const TOTAL = 1 << TOTAL_BITS;

class Model {
  constructor(order = 3) {
    this.order = order;
    this.counts = new Map();    // context string -> Uint32Array(256) of counts
  }
  _key(ctx) {
    // last `order` bytes as the context key
    return ctx.slice(Math.max(0, ctx.length - this.order)).join(',');
  }
  // Return integer frequencies summing to TOTAL. This is the distribution the
  // coder consumes. Laplace smoothing (+1) guarantees no symbol is ever 0 —
  // critical, because a true symbol with probability 0 would cost infinite bits.
  predict(ctx) {
    const key = this._key(ctx);
    const c = this.counts.get(key);
    const freqs = new Uint32Array(SYMBOLS);
    if (!c) { freqs.fill(1); }                       // unseen context: uniform
    else { for (let i = 0; i < SYMBOLS; i++) freqs[i] = c[i] + 1; }
    // normalize to sum exactly TOTAL (integer, deterministic)
    let sum = 0; for (let i = 0; i < SYMBOLS; i++) sum += freqs[i];
    let acc = 0, running = 0;
    const out = new Uint32Array(SYMBOLS);
    for (let i = 0; i < SYMBOLS; i++) {
      running += freqs[i];
      const next = Math.floor(running * TOTAL / sum);
      out[i] = Math.max(1, next - acc);              // keep every symbol >= 1
      acc = next;
    }
    // fix rounding drift so the total is exactly TOTAL
    let total = 0; for (let i = 0; i < SYMBOLS; i++) total += out[i];
    out[SYMBOLS - 1] += TOTAL - total;
    return out;
  }
  // After a symbol is encoded/decoded, BOTH sides update identically.
  update(ctx, sym) {
    const key = this._key(ctx);
    let c = this.counts.get(key);
    if (!c) { c = new Uint32Array(SYMBOLS); this.counts.set(key, c); }
    c[sym]++;
  }
}

// ---------------------------------------------------------------------------
// 2. THE ARITHMETIC CODER (integer range coder)
//
// Encoding a symbol narrows the [low, high) interval to the sub-slice whose
// width is proportional to that symbol's probability. Rare symbol -> thin slice
// -> many bits. Likely symbol -> fat slice -> few bits. This is where
// -log2(P) bits actually get spent, fractionally.
// ---------------------------------------------------------------------------
const PREC = 32;
const TOP = 2 ** PREC;
const HALF = TOP / 2, QUARTER = TOP / 4, THREEQ = 3 * QUARTER;

class Encoder {
  constructor() { this.low = 0; this.high = TOP - 1; this.pending = 0; this.bits = []; }
  _emit(b) { this.bits.push(b); while (this.pending > 0) { this.bits.push(b ^ 1); this.pending--; } }
  encode(freqs, sym) {
    // cumulative frequency below `sym`, and the symbol's own frequency
    let cumLow = 0; for (let i = 0; i < sym; i++) cumLow += freqs[i];
    const f = freqs[sym];
    const range = this.high - this.low + 1;
    this.high = this.low + Math.floor(range * (cumLow + f) / TOTAL) - 1;
    this.low  = this.low + Math.floor(range * cumLow / TOTAL);
    // renormalize: shift out settled leading bits
    for (;;) {
      if (this.high < HALF) { this._emit(0); }
      else if (this.low >= HALF) { this._emit(1); this.low -= HALF; this.high -= HALF; }
      else if (this.low >= QUARTER && this.high < THREEQ) { this.pending++; this.low -= QUARTER; this.high -= QUARTER; }
      else break;
      this.low *= 2; this.high = this.high * 2 + 1;
    }
  }
  finish() { this.pending++; this._emit(this.low < QUARTER ? 0 : 1); return this.bits; }
}

class Decoder {
  constructor(bits) { this.bits = bits; this.pos = 0; this.low = 0; this.high = TOP - 1; this.code = 0;
    for (let i = 0; i < PREC; i++) this.code = this.code * 2 + this._bit(); }
  _bit() { return this.pos < this.bits.length ? this.bits[this.pos++] : 0; }
  // Given the SAME freqs the encoder used, recover which symbol was encoded.
  decode(freqs) {
    const range = this.high - this.low + 1;
    const target = Math.floor(((this.code - this.low + 1) * TOTAL - 1) / range);
    let cum = 0, sym = 0;
    while (cum + freqs[sym] <= target) { cum += freqs[sym]; sym++; }
    const f = freqs[sym];
    this.high = this.low + Math.floor(range * (cum + f) / TOTAL) - 1;
    this.low  = this.low + Math.floor(range * cum / TOTAL);
    for (;;) {
      if (this.high < HALF) {}
      else if (this.low >= HALF) { this.low -= HALF; this.high -= HALF; this.code -= HALF; }
      else if (this.low >= QUARTER && this.high < THREEQ) { this.low -= QUARTER; this.high -= QUARTER; this.code -= QUARTER; }
      else break;
      this.low *= 2; this.high = this.high * 2 + 1; this.code = this.code * 2 + this._bit();
    }
    return sym;
  }
}

// ---------------------------------------------------------------------------
// 3. DRIVER: compress and decompress, sharing the identical model recipe
// ---------------------------------------------------------------------------
function compress(bytes, order) {
  const model = new Model(order), enc = new Encoder(), ctx = [];
  let idealBits = 0;
  for (const sym of bytes) {
    const freqs = model.predict(ctx);
    idealBits += -Math.log2(freqs[sym] / TOTAL);   // the "surprise" for this symbol
    enc.encode(freqs, sym);
    model.update(ctx, sym);
    ctx.push(sym);
  }
  return { bits: enc.finish(), idealBits };
}

function decompress(bits, length, order) {
  const model = new Model(order), dec = new Decoder(bits), ctx = [], out = [];
  for (let i = 0; i < length; i++) {
    const freqs = model.predict(ctx);              // SAME context -> SAME distribution
    const sym = dec.decode(freqs);
    model.update(ctx, sym);
    ctx.push(sym); out.push(sym);
  }
  return Uint8Array.from(out);
}

// ---------------------------------------------------------------------------
// 4. RUN IT
// ---------------------------------------------------------------------------
const sample =
`the cat sat on the mat. the cat sat on the hat. the dog ran to the cat. ` +
`the cat and the dog sat on the mat together while the sun set over the hill. ` +
`she sells sea shells by the sea shore, and the shells she sells are sea shells for sure. ` +
`to be or not to be, that is the question, whether tis nobler in the mind to suffer.`;

const data = new TextEncoder().encode(sample.repeat(4));  // repeat -> model learns structure

for (const order of [0, 1, 2, 3]) {
  const { bits, idealBits } = compress(data, order);
  const back = decompress(bits, data.length, order);
  const ok = Buffer.compare(Buffer.from(back), Buffer.from(data)) === 0;
  const outBytes = Math.ceil(bits.length / 8);
  const ratio = (data.length / outBytes).toFixed(2);
  const bpc = (bits.length / data.length).toFixed(3);
  console.log(
    `order-${order}: ${data.length} B -> ${outBytes} B  ` +
    `(${ratio}x, ${bpc} bits/char)  ideal=${(idealBits/8).toFixed(0)} B  ` +
    `roundtrip ${ok ? 'OK ✓' : 'FAILED ✗'}`
  );
}

console.log(`\ngzip -9 for comparison:`);
