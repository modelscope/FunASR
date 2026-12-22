(() => {
  const panel = document.querySelector('#score');
  const zh = document.documentElement.lang.startsWith('zh');
  const reference = panel.querySelector('#score-ref');
  const transcript = panel.querySelector('#score-hyp');
  const keyed = panel.querySelector('#score-ids');
  const result = panel.querySelector('output');

  function recordings(text, characters) {
    function tokens(value) {
      const lower = value.toLowerCase().trim();
      if (characters) return Array.from(lower.replace(/\s/g, ''));
      return lower ? lower.split(/\s+/) : [];
    }

    if (!keyed.checked) return new Map([['', tokens(text)]]);
    const entries = new Map();
    for (const line of text.split(/\r?\n/)) {
      const row = line.trim();
      if (!row) continue;
      const id = row.match(/^\S+/)[0];
      if (entries.has(id)) throw new Error((zh ? '重复 ID ' : 'Duplicate ID ') + id);
      entries.set(id, tokens(row.slice(id.length)));
    }
    return entries;
  }

  // Match compute_wer_by_line: prefer substitution, then insertion, then deletion.
  // Each cell holds the total edits, deletions and insertions on the chosen path.
  function align(ref, hyp) {
    let previous = Array.from({ length: ref.length + 1 }, (_, j) => [j, j, 0]);
    for (let i = 1; i <= hyp.length; i++) {
      const row = [[i, 0, i]];
      for (let j = 1; j <= ref.length; j++) {
        const diagonal = previous[j - 1], above = previous[j], left = row[j - 1];
        if (hyp[i - 1] === ref[j - 1]) {
          row.push(diagonal);
        } else if (diagonal[0] <= above[0] && diagonal[0] <= left[0]) {
          row.push([diagonal[0] + 1, diagonal[1], diagonal[2]]);
        } else if (above[0] <= left[0]) {
          row.push([above[0] + 1, above[1], above[2] + 1]);
        } else {
          row.push([left[0] + 1, left[1] + 1, left[2]]);
        }
      }
      previous = row;
    }
    return previous[ref.length];
  }

  function score() {
    const characters = panel.querySelector('[value="char"]').checked;
    const tooLarge = zh ? '输入过长，请分段或使用下方本地脚本。' : 'Input too long. Split the sample or use the local script below.';
    if (reference.value.length + transcript.value.length > 50000) throw new Error(tooLarge);
    const refs = recordings(reference.value, characters);
    const hyps = recordings(transcript.value, characters);
    let total = 0, cells = 0;
    for (const [id, ref] of refs) {
      if (!hyps.has(id)) throw new Error((zh ? '转写缺少 ID ' : 'Missing transcript ID ') + id);
      total += ref.length;
      cells += ref.length * hyps.get(id).length;
    }
    for (const id of hyps.keys()) {
      if (!refs.has(id)) throw new Error((zh ? '参考文本缺少 ID ' : 'Missing reference ID ') + id);
    }
    if (!total) throw new Error(zh ? '请填写非空参考文本。' : 'Enter a nonempty reference.');
    if (cells > 1000000) throw new Error(tooLarge);

    let errors = 0, deletions = 0, insertions = 0;
    for (const [id, ref] of refs) {
      const [e, d, i] = align(ref, hyps.get(id));
      errors += e;
      deletions += d;
      insertions += i;
    }
    const metric = characters ? 'CER' : 'WER';
    const percentage = (100 * errors / total).toFixed(2);
    return metric + ' ' + percentage + '% (' + errors + ' / ' + total + ')\nS ' +
      (errors - deletions - insertions) + ' · D ' + deletions + ' · I ' + insertions;
  }

  function calculate() {
    try {
      result.textContent = score();
      result.classList.remove('score-error');
    } catch (error) {
      result.textContent = error.message;
      result.classList.add('score-error');
    }
  }

  panel.addEventListener('input', () => { result.textContent = ''; });
  panel.querySelector('[data-calculate]').addEventListener('click', calculate);
  panel.querySelector('[data-clear]').addEventListener('click', () => {
    reference.value = transcript.value = result.textContent = '';
    reference.focus();
  });
  calculate();
})();
