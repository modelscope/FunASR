import { readFileSync } from 'node:fs';
import { TextDecoder } from 'node:util';

function time(ms) {
  const pad = (n, width) => String(n).padStart(width, '0');
  return pad(Math.floor(ms / 3600000), 2) + ':' +
    pad(Math.floor(ms / 60000) % 60, 2) + ':' +
    pad(Math.floor(ms / 1000) % 60, 2) + ',' + pad(ms % 1000, 3);
}

function convert(path, key) {
  const input = new TextDecoder('utf-8', { fatal: true }).decode(readFileSync(path));
  const rows = input.trimEnd().split(/\r?\n/);
  if (!input.trim() || rows.length !== 1) throw Error('Expected one JSONL record for one recording.');
  let row;
  try { row = JSON.parse(rows[0]); }
  catch { throw Error('Invalid JSON in the result record.'); }
  if (row?.key !== key) throw Error('Recording key does not match.');
  if (row.mode !== 'offline') throw Error('This example requires offline sentence timestamps.');
  if (!Array.isArray(row.stamp_sents) || row.stamp_sents.length === 0) {
    throw Error('No sentence timestamps; token timestamps cannot supply sentence boundaries.');
  }
  let previousStart = -1;
  return row.stamp_sents.map((cue, index) => {
    const { start, end, text_seg: text, punc = '' } = cue ?? {};
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) ||
        start < 0 || start < previousStart || end <= start) {
      throw Error('Invalid millisecond interval at cue ' + (index + 1));
    }
    if (typeof text !== 'string' || !text.trim() || typeof punc !== 'string' ||
        /[\r\n\0]/.test(text + punc)) throw Error('Invalid text at cue ' + (index + 1));
    previousStart = start;
    return (index + 1) + '\n' + time(start) + ' --> ' + time(end) + '\n' + text + punc + '\n';
  }).join('\n');
}

try {
  if (process.argv.length !== 4 || !process.argv[3]) throw Error('Usage: node sentence-srt.mjs RESULT.jsonl KEY');
  process.stdout.write(convert(process.argv[2], process.argv[3]));
} catch (e) {
  process.stderr.write(e.message + '\n');
  process.exitCode = 2;
}
