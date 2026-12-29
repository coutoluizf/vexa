// PiMeet: a small adapter that lets the Vexa bot (which speaks the OpenAI /audio/transcriptions shape) use
// ElevenLabs Scribe. It receives the bot's multipart request, forwards the audio to ElevenLabs speech-to-text and
// answers in OpenAI verbose_json (text, language, duration, segments with words). No dependencies: Node 18+.
//
// Env: ELEVENLABS_API_KEY (required), ELEVEN_MODEL (default scribe_v3), PORT (default 8090),
//      ADAPTER_TOKEN (optional: when set, the bot must send "Authorization: Bearer <token>").
import { createServer } from 'node:http';

const KEY = process.env.ELEVENLABS_API_KEY;
const MODEL = process.env.ELEVEN_MODEL || 'scribe_v3';
const PORT = Number(process.env.PORT || 8090);
const TOKEN = process.env.ADAPTER_TOKEN || '';
if (!KEY) { console.error('ELEVENLABS_API_KEY is missing'); process.exit(1); }

// ISO 639-1 (what the bot sends) to the ISO 639-3 code ElevenLabs prefers; unknown codes pass through.
const LANG3 = { pt: 'por', en: 'eng', es: 'spa', fr: 'fra', de: 'deu', it: 'ita' };

/** Split a multipart/form-data body into { name: { value, filename, type, data } }. */
function parseMultipart(body, boundary) {
  const out = {};
  const sep = Buffer.from(`--${boundary}`);
  let pos = body.indexOf(sep);
  while (pos !== -1) {
    const start = pos + sep.length;
    if (body.slice(start, start + 2).toString() === '--') break;   // closing boundary
    const next = body.indexOf(sep, start);
    if (next === -1) break;
    const part = body.slice(start + 2, next - 2);                  // drop leading CRLF and trailing CRLF
    const headEnd = part.indexOf('\r\n\r\n');
    const head = part.slice(0, headEnd).toString();
    const data = part.slice(headEnd + 4);
    const name = /name="([^"]+)"/.exec(head)?.[1];
    const filename = /filename="([^"]*)"/.exec(head)?.[1];
    const type = /Content-Type:\s*([^\r\n]+)/i.exec(head)?.[1];
    if (name) out[name] = { value: data.toString(), filename, type, data };
    pos = next;
  }
  return out;
}

/** ElevenLabs words → OpenAI-like segments, cut at sentence ends or long pauses. */
function toVerbose(el, language) {
  const words = (el.words || []).filter((w) => w.type === 'word');
  const segments = [];
  let cur = null;
  for (const w of words) {
    const gap = cur ? w.start - cur.end : 0;
    if (!cur || gap > 1.2) {
      if (cur) segments.push(cur);
      cur = { id: segments.length, start: w.start, end: w.end, text: '', words: [], lp: [] };
    }
    cur.text += (cur.text ? ' ' : '') + w.text;
    cur.end = w.end;
    cur.words.push({ word: w.text, start: w.start, end: w.end, probability: Math.exp(w.logprob ?? 0) });
    cur.lp.push(w.logprob ?? 0);
    if (/[.!?…]$/.test(w.text)) { segments.push(cur); cur = null; }
  }
  if (cur) segments.push(cur);
  return {
    text: el.text || '',
    language: language || el.language_code || 'unknown',
    language_probability: el.language_probability ?? 0,
    duration: el.audio_duration_secs || 0,
    segments: segments.map(({ lp, ...s }, i) => ({
      ...s, id: i, avg_logprob: lp.length ? lp.reduce((a, b) => a + b, 0) / lp.length : 0,
      no_speech_prob: 0, compression_ratio: 1, temperature: 0,
    })),
  };
}

createServer(async (req, res) => {
  const reply = (code, obj) => { res.writeHead(code, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(obj)); };
  if (req.method === 'GET') return reply(200, { ok: true, model: MODEL });
  if (req.method !== 'POST' || !/\/audio\/transcriptions$/.test(req.url || '')) return reply(404, { error: 'not found' });
  if (TOKEN && req.headers.authorization !== `Bearer ${TOKEN}`) return reply(401, { error: 'unauthorized' });
  const chunks = [];
  for await (const c of req) chunks.push(c);
  const boundary = /boundary=(.+)$/.exec(req.headers['content-type'] || '')?.[1];
  if (!boundary) return reply(400, { error: 'multipart expected' });
  const f = parseMultipart(Buffer.concat(chunks), boundary);
  if (!f.file) return reply(400, { error: 'file missing' });
  const language = f.language?.value?.trim();
  const form = new FormData();
  form.append('model_id', MODEL);
  if (language) form.append('language_code', LANG3[language] || language);
  form.append('file', new Blob([f.file.data], { type: f.file.type || 'audio/wav' }), f.file.filename || 'audio.wav');
  const t0 = Date.now();
  try {
    const r = await fetch('https://api.elevenlabs.io/v1/speech-to-text', { method: 'POST', headers: { 'xi-api-key': KEY }, body: form });
    const body = await r.text();
    if (!r.ok) {
      console.error(`[stt-eleven] ElevenLabs ${r.status} after ${Date.now() - t0} ms`);
      // Pass the status on, so the bot's retry logic (429, 5xx) works as with any provider.
      return reply(r.status, { error: { message: body.slice(0, 500) } });
    }
    const el = JSON.parse(body);
    console.log(`[stt-eleven] ${MODEL} ${el.audio_duration_secs ?? '?'} s of audio in ${Date.now() - t0} ms`);   // never the words
    return reply(200, toVerbose(el, language));
  } catch (e) {
    console.error(`[stt-eleven] request failed: ${e?.name || e}`);
    return reply(502, { error: { message: 'upstream request failed' } });
  }
}).listen(PORT, () => console.log(`[stt-eleven] listening on ${PORT}, model ${MODEL}`));
