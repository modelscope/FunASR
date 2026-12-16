import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const cli = fileURLToPath(new URL('./sentence-srt.mjs', import.meta.url));
const row = {
  key: 'clip', mode: 'offline',
  stamp_sents: [
    { start: 10, end: 150, text_seg: '你好', punc: '。' },
    { start: 3600999, end: 3601001, text_seg: 'Hi' },
  ],
};

function run(t, data, key = 'clip') {
  const dir = mkdtempSync(join(tmpdir(), 'sentence-srt-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, 'one recording.jsonl');
  writeFileSync(path, data);
  const result = spawnSync(process.execPath, [cli, path, key], { encoding: 'utf8' });
  assert.ifError(result.error);
  return result;
}

test('formats offline sentence times in milliseconds, preserving punctuation', t => {
  const { status, stdout, stderr } = run(t, JSON.stringify(row) + '\r\n');
  assert.equal(status, 0);
  assert.equal(stderr, '');
  assert.equal(stdout, '1\n00:00:00,010 --> 00:00:00,150\n你好。\n\n2\n01:00:00,999 --> 01:00:01,001\nHi\n');
});

for (const [name, data, error] of [
  ['two recordings', JSON.stringify(row) + '\n' + JSON.stringify(row), /one JSONL record/],
  ['wrong key', JSON.stringify({ ...row, key: 'other' }), /key does not match/],
  ['two-pass', JSON.stringify({ ...row, mode: '2pass' }), /offline/],
  ['token timing only', JSON.stringify({ ...row, stamp_sents: [], timestamp: [[0, 10]] }), /No sentence timestamps/],
  ['bad final cue', JSON.stringify({ ...row, stamp_sents: [...row.stamp_sents, { start: 8, end: 7, text_seg: 'bad' }] }), /interval at cue 3/],
  ['embedded newline', JSON.stringify({ ...row, stamp_sents: [{ start: 0, end: 1, text_seg: 'a\n\nb' }] }), /Invalid text/],
  ['invalid UTF-8', Buffer.from([0xff]), /./],
]) {
  test(name, t => {
    const { status, stdout, stderr } = run(t, data);
    assert.equal(status, 2);
    assert.equal(stdout, '');
    assert.match(stderr, error);
  });
}
