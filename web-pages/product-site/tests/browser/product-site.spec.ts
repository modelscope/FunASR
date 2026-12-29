import { expect, test } from '@playwright/test';

const viewports = [
  { name: 'mobile', width: 390, height: 844 },
  { name: 'tablet', width: 768, height: 1024 },
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'wide', width: 1920, height: 1080 },
];

for (const prefix of ['', '/en']) {
  test(`Jev deployment from ${prefix}/deploy/ on a small screen`, async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 800 });
    await page.goto(`${prefix}/deploy/`);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320);
    await page.locator(`.deployment-card h2 a[href="${prefix}/deploy/qwen-audio-jev.html"]`).click();
    await expect(page.locator('.smoke-section')).toContainText('answers.instrument_family.choice');
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320);
    const blocks = page.locator('.command-block');
    await expect(blocks.first()).toBeVisible();
    for (const block of await blocks.all()) {
      const code = await block.locator('pre').boundingBox();
      const copy = await block.locator('.command-copy').boundingBox();
      expect(code!.x + code!.width).toBeLessThanOrEqual(copy!.x);
    }
  });

  for (const width of [320, 1440]) {
    test(`Jev tasks from ${prefix}/ at ${width}px`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      const row = page.locator('[data-jev-guides]');
      for (const slug of ['qwen-audio-jev', 'qwen-audio-jev-finetuning', 'turn-detection']) {
        await page.goto(`${prefix}/`);
        await expect(row.getByRole('heading', { name: 'Qwen-Audio-Jev' })).toBeVisible();
        const href = `${prefix}/docs/${slug}.html`;
        await row.locator(`a[href="${href}"]`).click();
        await expect(page).toHaveURL(new RegExp(`${href}$`));
        await expect(page.locator('.docs-article')).toContainText('Jev');
        if (slug === 'turn-detection') {
          const clips = page.locator('.turn-clips audio');
          await expect(clips).toHaveCount(2);
          const answer = page.locator('.docs-article details');
          await expect(answer.locator('p').first()).toBeHidden();
          await answer.locator('summary').click();
          await expect(answer.locator('strong').first()).toBeVisible();
          await expect(answer).toContainText('0.186');
          await expect(answer).toContainText('0.998');
          expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
        }
      }
      await page.goto(`${prefix}/`);
      const player = page.locator('.audio-proof audio');
      const hero = page.locator('.hero');
      const clip = await player.boundingBox();
      const banner = await hero.boundingBox();
      expect(clip!.y + clip!.height).toBeLessThanOrEqual(banner!.y + banner!.height);
      const repository = row.getByRole('link', { name: 'Qwen-Audio-Jev', exact: true });
      await expect(repository).toBeVisible();
      await expect(repository).toHaveAttribute('href', 'https://github.com/QwenAudio/Qwen-Audio-Jev');
      const listen = row.locator('a[href*="/turn-completion/"]');
      await repository.focus();
      await page.keyboard.press('Tab');
      await expect(listen).toBeFocused();
      await page.keyboard.press('Tab');
      await expect(row.locator(`a[href="${prefix}/docs/qwen-audio-jev.html"]`)).toBeFocused();
      await page.keyboard.press('Shift+Tab');
      await expect(listen).toBeFocused();
      await page.keyboard.press('Shift+Tab');
      await expect(repository).toBeFocused();
      await expect(row.getByRole('link', { name: /GitHub/ })).toHaveAttribute('href', /transcript-review\.md/);
      const limit = page.locator('[data-result-limitation]');
      await expect(limit).not.toHaveText('');
      expect(await limit.evaluate(el => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(1);
      expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(1);
    });
  }
}

for (const path of ['/', '/en/']) {
  test(`homepage copies the public sample commands at ${path}`, async ({ page, context }) => {
    await context.grantPermissions(['clipboard-read', 'clipboard-write']);
    await page.goto(path);
    const matrix = page.locator('.matrix-disclosure');
    const table = matrix.locator('.table-wrap');
    await expect(table).toBeHidden();
    await matrix.locator('summary').click();
    await expect(table.getByRole('link').first()).toBeVisible();
    await matrix.locator('summary').click();
    await expect(table).toBeHidden();

    await page.locator('.audio-proof a[href="#transcribe-sample"]').click();
    await expect(page).toHaveURL(/#transcribe-sample$/);
    for (const id of ['start-sensevoice', 'check-sensevoice']) {
      const command = await page.locator(`#${id}`).innerText();
      await page.locator(`[data-copy-target="#${id}"]`).click();
      await expect.poll(() => page.evaluate(() => navigator.clipboard.readText())).toBe(command.trim());
    }
  });
}

for (const viewport of viewports) {
  test(`home layout is stable at ${viewport.name}`, async ({ page }, testInfo) => {
    await page.setViewportSize(viewport);
    await page.goto('/');
    await expect(page.locator('.hero-image')).toBeVisible();
    await expect(page.locator('.hero-image')).toHaveJSProperty('complete', true);

    const layout = await page.evaluate(() => {
      const nextSection = document.querySelector('.hero + .section');
      const controls = [...document.querySelectorAll<HTMLAnchorElement | HTMLButtonElement>('a, button')]
        .filter((node) => {
          const style = getComputedStyle(node);
          const rect = node.getBoundingClientRect();
          return style.visibility !== 'hidden' && style.display !== 'none' && rect.width > 0 && rect.height > 0;
        })
        .map((node) => {
          const rect = node.getBoundingClientRect();
          return { left: rect.left, right: rect.right, top: rect.top, bottom: rect.bottom };
        });
      const intersections = [];
      for (let left = 0; left < controls.length; left += 1) {
        for (let right = left + 1; right < controls.length; right += 1) {
          const a = controls[left];
          const b = controls[right];
          const overlapX = Math.min(a.right, b.right) - Math.max(a.left, b.left);
          const overlapY = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
          if (overlapX > 2 && overlapY > 2) intersections.push([left, right]);
        }
      }
      return {
        overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        nextSectionTop: nextSection?.getBoundingClientRect().top ?? Number.POSITIVE_INFINITY,
        intersections,
      };
    });

    expect(layout.overflow).toBeLessThanOrEqual(1);
    expect(layout.nextSectionTop).toBeLessThan(viewport.height);
    expect(layout.intersections).toEqual([]);
    const hero = await page.locator('.hero').screenshot();
    expect(hero.byteLength).toBeGreaterThan(20_000);
    await page.screenshot({ path: testInfo.outputPath(`home-${viewport.name}.png`), fullPage: true });
  });
}

for (const viewport of [
  { name: 'mobile', width: 390, height: 844, expectedRows: 5 },
  { name: 'desktop', width: 1440, height: 900, expectedRows: 1 },
]) {
  test(`project selector is stable at ${viewport.name}`, async ({ page }) => {
    await page.setViewportSize(viewport);
    const consoleErrors: string[] = [];
    const networkErrors: string[] = [];
    page.on('console', (message) => {
      if (message.type() === 'error') consoleErrors.push(message.text());
    });
    page.on('requestfailed', (request) => networkErrors.push(request.url()));

    for (const route of ['/', '/en/']) {
      await page.goto(route);
      const projects = page.locator('#projects [data-project]');
      await expect(projects).toHaveCount(5);
      expect(
        await projects.evaluateAll((nodes) =>
          nodes.map((node) => node.getAttribute('data-project')),
        ),
      ).toEqual(['funasr', 'fun-asr', 'sensevoice', 'qwen-audio-jev', 'funclip']);

      const layout = await projects.evaluateAll((nodes) => ({
        overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        rows: new Set(nodes.map((node) => Math.round(node.getBoundingClientRect().top))).size,
        visible: nodes.every((node) => {
          const rect = node.getBoundingClientRect();
          return rect.width > 0 && rect.height > 0;
        }),
      }));
      expect(layout.overflow).toBeLessThanOrEqual(1);
      expect(layout.rows).toBe(viewport.expectedRows);
      expect(layout.visible).toBe(true);
    }

    expect(consoleErrors).toEqual([]);
    expect(networkErrors).toEqual([]);
  });
}

test('mobile navigation supports keyboard operation and visible focus', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');
  const menu = page.locator('[data-menu-toggle]');
  await menu.focus();
  const outline = await menu.evaluate((node) => getComputedStyle(node).outlineWidth);
  expect(Number.parseFloat(outline)).toBeGreaterThan(0);
  await page.keyboard.press('Enter');
  await expect(menu).toHaveAttribute('aria-expanded', 'true');
  await expect(page.locator('[data-primary-nav]')).toHaveAttribute('data-open', 'true');
});

test('selector, language peers, copy, and compatibility routes work', async ({ browser }) => {
  const context = await browser.newContext({ permissions: ['clipboard-read', 'clipboard-write'] });
  const page = await context.newPage();
  await page.goto('http://127.0.0.1:8770/');
  await page.locator('[data-selector-group="workload"] [data-value="edge"]').click();
  await page.locator('[data-selector-group="hardware"] [data-value="cpu"]').click();
  await page.locator('[data-selector-group="priority"] [data-value="portability"]').click();
  await expect(page.locator('[data-result-name]')).toContainText('llama.cpp');

  await page.goto('http://127.0.0.1:8770/deploy/llama-cpp.html');
  await expect(page.locator('a[href="/en/deploy/llama-cpp.html"]')).toBeVisible();
  const firstCopy = page.locator('[data-copy-target]').first();
  const target = await firstCopy.getAttribute('data-copy-target');
  await firstCopy.click();
  const expectedCommand = await page.locator(target!).innerText();
  const clipboard = await page.evaluate(() => navigator.clipboard.readText());
  expect(clipboard.trim()).toBe(expectedCommand.trim());

  await page.goto('http://127.0.0.1:8770/llama-cpp.html');
  await expect(page.locator('link[rel="canonical"]')).toHaveAttribute(
    'href',
    'https://www.funasr.com/deploy/llama-cpp.html',
  );
  await context.close();
});

for (const viewport of [
  { name: 'mobile', width: 390, height: 844 },
  { name: 'desktop', width: 1440, height: 900 },
]) {
  test(`llama.cpp v0.2.6 download matrix is stable at ${viewport.name}`, async ({ page }, testInfo) => {
    await page.setViewportSize(viewport);
    await page.goto('/deploy/llama-cpp.html');

    const section = page.locator('[data-section="downloads"]');
    await expect(section.locator('[data-download-asset]')).toHaveCount(10);
    await expect(section.locator('a[href*="runtime-llamacpp-v0.2.6"]')).toHaveCount(10);
    await expect(page.getByText('Blackwell', { exact: false }).first()).toBeVisible();
    await expect(page.getByText('Windows AMD Vulkan', { exact: false }).first()).toBeVisible();
    await expect(page.getByText('resolving buffer type', { exact: false }).first()).toBeVisible();
    await expect(page.getByText('model ready', { exact: false }).first()).toBeVisible();
    await expect(page.getByText('graph allocated', { exact: false }).first()).toBeVisible();
    await expect(page.getByText('compute starting', { exact: false }).first()).toBeVisible();

    await section.evaluate((node) => node.scrollIntoView({ block: 'start' }));

    const layout = await page.evaluate(() => {
      const tableWrap = document.querySelector<HTMLElement>('.download-table');
      const header = document.querySelector<HTMLElement>('.site-header');
      const heading = document.querySelector<HTMLElement>('[data-section="downloads"] .section-heading');
      return {
        overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        tableClientWidth: tableWrap?.clientWidth ?? 0,
        tableScrollWidth: tableWrap?.scrollWidth ?? 0,
        headerBottom: header?.getBoundingClientRect().bottom ?? 0,
        headingTop: heading?.getBoundingClientRect().top ?? 0,
      };
    });
    expect(layout.overflow).toBeLessThanOrEqual(1);
    expect(layout.tableClientWidth).toBeGreaterThan(0);
    expect(layout.tableScrollWidth).toBeGreaterThanOrEqual(layout.tableClientWidth);
    expect(layout.headingTop).toBeGreaterThanOrEqual(layout.headerBottom + 8);

    await page.screenshot({
      path: testInfo.outputPath(`llama-cpp-downloads-${viewport.name}.png`),
      fullPage: true,
    });
  });
}

for (const viewport of [
  { name: 'mobile', width: 390, height: 844 },
  { name: 'desktop', width: 1440, height: 900 },
]) {
  test(`MOSS AutoModel deployment is stable at ${viewport.name}`, async ({ page }, testInfo) => {
    await page.setViewportSize(viewport);
    await page.goto('/deploy/moss-transcribe-diarize.html');

    await expect(page.locator('h1')).toHaveText('MOSS 统一转写与说话人分离');
    await expect(page.getByText('FunASR AutoModel', { exact: false }).first()).toBeVisible();
    await expect(page.getByText('OpenMOSS', { exact: false }).first()).toBeVisible();
    await expect(page.getByText('sentence_info', { exact: false }).first()).toBeVisible();
    await expect(page.getByText('diarized_json', { exact: false }).first()).toBeVisible();
    await expect(page.locator('a[href="https://github.com/modelscope/FunASR/pull/3558"]')).toBeVisible();
    await expect(page.locator('a[href="https://github.com/vllm-project/vllm/pull/48543"]')).toBeVisible();
    await expect(page.locator('a[href*="vllm-project/recipes/blob/d3f3136"]')).toBeVisible();
    await expect(page.locator('a[href="/en/deploy/moss-transcribe-diarize.html"]')).toBeVisible();

    const layout = await page.evaluate(() => ({
      overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      commandWidths: [...document.querySelectorAll<HTMLElement>('.command-block')].map((node) => ({
        parent: node.parentElement?.getBoundingClientRect().width ?? 0,
        width: node.getBoundingClientRect().width,
      })),
    }));
    expect(layout.overflow).toBeLessThanOrEqual(1);
    expect(layout.commandWidths.every(({ parent, width }) => width <= parent + 1)).toBe(true);

    await page.screenshot({
      path: testInfo.outputPath(`moss-automodel-${viewport.name}.png`),
      fullPage: true,
    });
  });
}

for (const viewport of [
  { name: 'mobile', width: 390, height: 844 },
  { name: 'desktop', width: 1440, height: 900 },
]) {
  test(`SenseVoice TensorRT deployment is stable at ${viewport.name}`, async ({ page }, testInfo) => {
    await page.setViewportSize(viewport);
    await page.goto('/deploy/sensevoice-tensorrt.html');

    await expect(page.locator('h1')).toHaveText('SenseVoice TensorRT / Triton');
    await expect(page.locator('[data-section="commands"] .command-block')).toHaveCount(9);
    await expect(page.locator('[data-section="smoke-test"] .command-block')).toHaveCount(1);
    await expect(page.locator('a[href="https://github.com/modelscope/FunASR/pull/3463"]')).toBeVisible();
    await expect(page.locator('a[href="/en/deploy/sensevoice-tensorrt.html"]')).toBeVisible();

    const layout = await page.evaluate(() => ({
      overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      commandWidths: [...document.querySelectorAll<HTMLElement>('.command-block')].map((node) => ({
        parent: node.parentElement?.getBoundingClientRect().width ?? 0,
        width: node.getBoundingClientRect().width,
      })),
    }));
    expect(layout.overflow).toBeLessThanOrEqual(1);
    expect(layout.commandWidths.every(({ parent, width }) => width <= parent + 1)).toBe(true);

    await page.screenshot({
      path: testInfo.outputPath(`sensevoice-tensorrt-${viewport.name}.png`),
      fullPage: true,
    });
  });
}

for (const viewport of [
  { name: 'mobile', width: 390, height: 844 },
  { name: 'desktop', width: 1440, height: 900 },
]) {
  test(`audio.cpp deployment is stable at ${viewport.name}`, async ({ page }, testInfo) => {
    await page.setViewportSize(viewport);
    await page.goto('/deploy/audio-cpp.html');

    await expect(page.locator('h1')).toHaveText('audio.cpp 原生 Fun-ASR-Nano 与 SenseVoice');
    await expect(page.getByText('pinned SenseVoice GGUF package', { exact: false })).toBeVisible();
    await expect(page.locator('a[href="https://github.com/0xShug0/audio.cpp/pull/219"]')).toBeVisible();

    const layout = await page.evaluate(() => ({
      overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      evidenceWidths: [...document.querySelectorAll<HTMLElement>('.evidence-list li')].map((node) => ({
        client: node.clientWidth,
        scroll: node.scrollWidth,
      })),
      commandWidths: [...document.querySelectorAll<HTMLElement>('.command-block')].map((node) => ({
        parent: node.parentElement?.getBoundingClientRect().width ?? 0,
        width: node.getBoundingClientRect().width,
      })),
    }));
    expect(layout.overflow).toBeLessThanOrEqual(1);
    expect(layout.evidenceWidths.every(({ client, scroll }) => scroll <= client + 1)).toBe(true);
    expect(layout.commandWidths.every(({ parent, width }) => width <= parent + 1)).toBe(true);

    await page.screenshot({
      path: testInfo.outputPath(`audio-cpp-${viewport.name}.png`),
      fullPage: true,
    });
  });
}

for (const viewport of [
  { name: 'mobile', width: 390, height: 844 },
  { name: 'desktop', width: 1440, height: 900 },
]) {
  test(`MLX Audio ecosystem entry is stable at ${viewport.name}`, async ({ page }, testInfo) => {
    await page.setViewportSize(viewport);

    for (const route of ['/ecosystem.html', '/en/ecosystem.html']) {
      await page.goto(route);
      const card = page.locator('.card').filter({ hasText: 'MLX Audio' });

      await expect(card).toHaveCount(1);
      await expect(card.locator('.card-tag', { hasText: 'Fun-ASR-Nano' })).toBeVisible();
      await expect(card.locator('a[href="https://github.com/Blaizzy/mlx-audio/pull/885"]')).toBeVisible();
      await expect(card.locator('a[href="/go/fun-asr"]')).toBeVisible();

      const layout = await page.evaluate(() => ({
        overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      }));
      expect(layout.overflow).toBeLessThanOrEqual(1);
    }

    await page.screenshot({
      path: testInfo.outputPath(`mlx-audio-ecosystem-${viewport.name}.png`),
      fullPage: true,
    });
  });
}

for (const viewport of [
  { name: 'mobile', width: 390, height: 844 },
  { name: 'desktop', width: 1440, height: 900 },
]) {
  test(`OpenMAIC ecosystem entry is stable at ${viewport.name}`, async ({ page }, testInfo) => {
    await page.setViewportSize(viewport);

    for (const route of ['/ecosystem.html', '/en/ecosystem.html']) {
      await page.goto(route);
      const card = page.locator('.card').filter({ hasText: 'OpenMAIC' });

      await expect(card).toHaveCount(1);
      await expect(card.locator('.card-tag', { hasText: 'Local ASR' })).toBeVisible();
      await expect(card.locator('a[href="https://github.com/THU-MAIC/OpenMAIC/pull/1044"]')).toBeVisible();
      await expect(card.locator('a[href="https://github.com/modelscope/FunASR"]')).toBeVisible();

      const layout = await page.evaluate(() => ({
        overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      }));
      expect(layout.overflow).toBeLessThanOrEqual(1);
    }

    await page.screenshot({
      path: testInfo.outputPath(`openmaic-ecosystem-${viewport.name}.png`),
      fullPage: true,
    });
  });
}

for (const viewport of [
  { name: 'mobile', width: 390, height: 844 },
  { name: 'desktop', width: 1440, height: 900 },
]) {
  test(`GPT-SoVITS dependency contract is stable at ${viewport.name}`, async ({ page }, testInfo) => {
    await page.setViewportSize(viewport);

    for (const route of ['/ecosystem.html', '/en/ecosystem.html']) {
      await page.goto(route);
      const card = page.locator('.card').filter({ hasText: 'GPT-SoVITS' });

      await expect(card).toHaveCount(1);
      await expect(card).toContainText('Transformers >=4.51,<5');
      await expect(card.locator('.card-tag', { hasText: 'Qwen3' })).toBeVisible();
      await expect(card.locator('a[href="https://github.com/RVC-Boss/GPT-SoVITS/pull/2824"]')).toBeVisible();

      const layout = await page.evaluate(() => ({
        overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      }));
      expect(layout.overflow).toBeLessThanOrEqual(1);
    }

    await page.screenshot({
      path: testInfo.outputPath(`gpt-sovits-ecosystem-${viewport.name}.png`),
      fullPage: true,
    });
  });
}

for (const language of ['zh', 'en']) {
  test(`vLLM limitation preserves full revision and wraps on mobile (${language})`, async ({ page }, testInfo) => {
    const revision = 'a4362c943d48951f98ca2a62181cc028970270c5';
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(`${language === 'en' ? '/en' : ''}/deploy/vllm.html`);
    await page.evaluate(() => document.fonts.ready);

    const heading = page.locator('.limitation-callout h2');
    await expect(heading).toHaveText(language === 'en' ? 'Known limitations' : '已知限制');
    const summary = page.locator('.limitation-callout p.limitation-summary');
    await expect(summary).toContainText(revision);
    await summary.scrollIntoViewIfNeeded();
    const layout = await summary.evaluate((node, revision) => {
      const text = node.firstChild!;
      const start = text.textContent!.indexOf(revision);
      const range = document.createRange();
      range.setStart(text, start);
      range.setEnd(text, start + revision.length);
      const bounds = node.getBoundingClientRect();
      return {
        overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        summaryOverflow: node.scrollWidth - node.clientWidth,
        summaryLeft: bounds.left,
        summaryRight: bounds.right,
        fontSize: Number.parseFloat(getComputedStyle(node).fontSize),
        revisionRects: [...range.getClientRects()].map(rect => ({ left: rect.left, right: rect.right, top: rect.top })),
      };
    }, revision);
    await testInfo.attach('limitation-layout', { body: JSON.stringify(layout), contentType: 'application/json' });
    await page.screenshot({ path: testInfo.outputPath(`vllm-limitation-${language}-mobile.png`), fullPage: true });
    await page.locator('.limitation-callout').screenshot({ path: testInfo.outputPath(`vllm-limitation-${language}-callout.png`) });

    expect(layout.overflow).toBeLessThanOrEqual(1);
    expect(layout.summaryOverflow).toBeLessThanOrEqual(1);
    expect(layout.fontSize).toBeLessThanOrEqual(18);
    expect(new Set(layout.revisionRects.map(rect => Math.round(rect.top))).size).toBeGreaterThan(1);
    expect(layout.revisionRects.every(rect =>
      rect.left >= layout.summaryLeft - 1 && rect.right <= layout.summaryRight + 1,
    )).toBe(true);
  });
}

test('reduced motion disables smooth scrolling', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('/en/');
  const behavior = await page.locator('html').evaluate((node) => getComputedStyle(node).scrollBehavior);
  expect(behavior).toBe('auto');
});

for (const viewport of [
  { name: 'mobile', width: 390, height: 844 },
  { name: 'desktop', width: 1440, height: 900 },
]) {
  test(`FunClip v2.2.0 MOSS release discovery is stable at ${viewport.name}`, async ({ page }, testInfo) => {
    await page.setViewportSize(viewport);
    for (const release of [
      {
        language: 'zh',
        index: '/blog/',
        article: '/blog/funclip-v2-2-0-moss-speaker-clipping.html',
        previous: '/blog/funasr-v1-4-5-pypi-llama-cpp-release.html',
      },
      {
        language: 'en',
        index: '/en/blog/',
        article: '/en/blog/funclip-v2-2-0-moss-speaker-clipping.html',
        previous: '/en/blog/funasr-v1-4-5-pypi-llama-cpp-release.html',
      },
    ]) {
      await page.goto(release.index);
      await expect(
        page.locator(`[data-blog-lead] a[href="${release.article}"]`),
      ).toBeVisible();
      await expect(page.locator(`[data-blog-selected] a[href="${release.index}meeting-transcript-acceptance.html"]`)).toBeVisible();
      await page.locator(`[data-blog-more] a[href="${release.index}releases/"]`).click();
      const history = page.locator('[data-blog-view="releases"] [data-blog-story]');
      const historySlugs = [
        'funasr-v1-4-14-portable-source-release.html',
        'funasr-v1-4-5-pypi-llama-cpp-release.html',
        'funasr-v1-4-3-pypi-release.html',
        'funasr-v1-4-0-pypi-release.html',
      ];
      expect(await history.evaluateAll(cards => cards.map(card => card.getAttribute('href'))))
        .toEqual(expect.arrayContaining(historySlugs.map(slug => `${release.index}${slug}`)));
      await expect(page.locator('[data-blog-view="releases"] [data-blog-story]:not([data-blog-category="releases"])')).toHaveCount(0);
      await expect(
        page.locator(`[data-blog-view="releases"] a[href="${release.previous}"]`),
      ).toBeVisible();
      const indexLayout = await history.evaluateAll((cards) => ({
        overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        rows: new Set(cards.map((card) => Math.round(card.getBoundingClientRect().top))).size,
      }));
      expect(indexLayout.overflow).toBeLessThanOrEqual(1);
      expect(indexLayout.rows).toBe(await history.count());

      await page.goto(release.article);
      await expect(page.locator('h1')).toHaveText(release.language === 'zh'
        ? '把多人录音变成可剪辑的字幕' : 'Turn a conversation into editable subtitles');
      await expect(page.locator('article')).toContainText('FunClip v2.2.0');
      await expect(page.getByText('OpenMOSS-Team/MOSS-Transcribe-Diarize', { exact: false }).first()).toBeVisible();
      await expect(page.getByText('/v1/audio/transcriptions', { exact: false }).first()).toBeVisible();
      await expect(page.locator('img[src="/img/funclip-v2-1-0-interface.jpg"]')).toBeVisible();

      const articleLayout = await page.evaluate(() => {
        const navigation = document.querySelector<HTMLElement>('nav.nav');
        const heading = document.querySelector<HTMLElement>('h1');
        return {
          overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
          navigationBottom: navigation?.getBoundingClientRect().bottom ?? 0,
          headingTop: heading?.getBoundingClientRect().top ?? 0,
        };
      });
      expect(articleLayout.overflow).toBeLessThanOrEqual(1);
      expect(articleLayout.headingTop).toBeGreaterThanOrEqual(articleLayout.navigationBottom + 16);

      await page.screenshot({
        path: testInfo.outputPath(
          `funclip-v2.2.0-moss-${release.language}-${viewport.name}.png`,
        ),
        fullPage: true,
      });
    }
  });
}

test('llama.cpp blog heading clears fixed navigation on mobile', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/blog/funasr-llama-cpp-whisper-cpp-alternative.html');

  const layout = await page.evaluate(() => {
    const navigation = document.querySelector<HTMLElement>('.site-header');
    const heading = document.querySelector<HTMLElement>('h1');
    return {
      overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      navigationBottom: navigation?.getBoundingClientRect().bottom ?? 0,
      headingTop: heading?.getBoundingClientRect().top ?? 0,
    };
  });

  expect(layout.overflow).toBeLessThanOrEqual(1);
  expect(layout.headingTop).toBeGreaterThanOrEqual(layout.navigationBottom + 16);
  await page.screenshot({
    path: testInfo.outputPath('llama-cpp-blog-mobile.png'),
    fullPage: true,
  });
});

test('legacy comparison pages keep accurate claims and fit mobile', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 390, height: 844 });

  for (const route of ['/vs-whisper.html', '/en/vs-whisper.html']) {
    await page.goto(route);
    const audit = await page.evaluate(() => ({
      overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      text: document.body.innerText,
      trackedGitHub: document.querySelector('.site-header a[aria-label="GitHub"]')?.getAttribute('href'),
    }));

    expect(audit.overflow).toBeLessThanOrEqual(1);
    expect(audit.text).not.toMatch(/50\+\s*(?:supported\s+|支持\s*)?(?:languages?|语言|语种)/i);
    expect(audit.text).not.toMatch(/(?:13|15|17|170)[x×]|(?:13|15|17|170)\s*倍/);
    expect(audit.trackedGitHub).toBe('/go/github');
  }

  await page.screenshot({
    path: testInfo.outputPath('legacy-comparison-mobile.png'),
    fullPage: true,
  });
});

test('SenseVoice guides keep mobile navigation clear of the article', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 390, height: 844 });

  for (const route of [
    '/blog/sensevoice-deployment-guide.html',
    '/en/blog/sensevoice-deployment-guide.html',
  ]) {
    await page.goto(route);
    const layout = await page.evaluate(() => {
      const navigation = document.querySelector<HTMLElement>('nav.nav');
      const heading = document.querySelector<HTMLElement>('h1');
      return {
        overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        navigationBottom: navigation?.getBoundingClientRect().bottom ?? 0,
        headingTop: heading?.getBoundingClientRect().top ?? 0,
        trackedSenseVoice: document.querySelector('.cta a')?.getAttribute('href'),
      };
    });

    expect(layout.overflow).toBeLessThanOrEqual(1);
    expect(layout.headingTop).toBeGreaterThanOrEqual(layout.navigationBottom + 16);
    expect(layout.trackedSenseVoice).toBe('/go/sensevoice');
  }

  await page.screenshot({
    path: testInfo.outputPath('sensevoice-guide-mobile.png'),
    fullPage: true,
  });
});

test('FunASR v1.4.14 release hashes wrap on mobile', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 390, height: 844 });

  for (const route of [
    '/blog/funasr-v1-4-14-portable-source-release.html',
    '/en/blog/funasr-v1-4-14-portable-source-release.html',
  ]) {
    await page.goto(route);
    await expect(page.locator('h1')).toContainText('v1.4.14');
    const layout = await page.evaluate(() => ({
      overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      assetCount: document.body.innerText.includes('13'),
      blackwell: document.querySelector<HTMLAnchorElement>(
        'a[href*="v1.4.14/funasr-llamacpp-windows-x64-cuda-blackwell.zip"]',
      )?.href,
    }));

    expect(layout.overflow).toBeLessThanOrEqual(1);
    expect(layout.assetCount).toBe(true);
    expect(layout.blackwell).toContain('v1.4.14');
  }

  await page.screenshot({
    path: testInfo.outputPath('v1.4.14-release-mobile.png'),
    fullPage: true,
  });
});
