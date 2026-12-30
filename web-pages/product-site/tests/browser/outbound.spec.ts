import path from 'node:path';
import { expect, test, type Page } from '@playwright/test';

const site = 'https://www.funasr.com';
const script = path.resolve(__dirname, '../../assets/js/site.js');

async function setup(page: Page, origin = site) {
  const requests: string[] = [];
  const navigations: string[] = [];
  await page.context().route('**/*', async route => {
    const req = route.request();
    if (req.url() === origin + '/?source=private') {
      return route.fulfill({
        contentType: 'text/html',
        body: '<a href="https://github.com/QwenAudio/Qwen-Audio-Jev"><span>Open</span></a>',
      });
    }
    if (req.isNavigationRequest()) navigations.push(req.url());
    else if (req.url() !== origin + '/favicon.ico') requests.push(req.url());
    await route.fulfill({ status: 204 });
  });
  await page.goto(origin + '/?source=private');
  await page.addScriptTag({ path: script });
  return { requests, navigations };
}

test('direct links report only the repository and keep native navigation', async ({ page }) => {
  const { requests, navigations } = await setup(page);
  await page.context().addCookies([{ url: site, name: 'example', value: 'private' }]);
  const expected: string[] = [];
  for (const [repo, code] of [
    ['QwenAudio/Qwen-Audio-Jev', 'jev'], ['modelscope/FunASR', 'funasr'],
    ['QwenAudio/Fun-ASR', 'fun-asr'], ['QwenAudio/SenseVoice', 'sensevoice'],
    ['modelscope/FunClip', 'funclip'],
  ]) {
    const suffix = code === 'fun-asr' ? '/tree/main' : '/';
    const target = 'https://github.com/' + repo + suffix + '?tab=readme#example';
    await page.locator('a').evaluate((a, href) => a.setAttribute('href', href), target);
    const ping = page.waitForRequest(req => req.resourceType() === 'fetch', { timeout: 3000 });
    await page.locator('span').click({ button: code === 'funclip' ? 'middle' : 'left' });
    const req = await ping;
    expect(req.method()).toBe('GET');
    expect(req.postData()).toBeNull();
    const headers = await req.allHeaders();
    expect(headers.cookie).toBeUndefined();
    expect(headers.referer).toBeUndefined();
    expected.push(site + '/favicon.ico?out=' + code);
    await expect.poll(() => navigations).toContain(target.split('#')[0]);
    expect(requests).toEqual(expected);
  }
});

test('ignores redirected, unrelated, synthetic and cancelled clicks', async ({ page }) => {
  const { requests, navigations } = await setup(page);
  const a = page.locator('a');
  await a.evaluate(link => (link as HTMLAnchorElement).click());
  await a.dispatchEvent('auxclick', { button: 1 });
  await a.evaluate(link => link.addEventListener('click', event => event.preventDefault(), { once: true }));
  await a.click();
  for (const href of [
    '/go/github', 'https://github.com/QwenAudio/SenseVoice-fork',
    'https://github.com.example.org/modelscope/FunASR', 'http://github.com/modelscope/FunASR',
    'https://github.com:8443/modelscope/FunASR', 'https://github.com/other/FunASR',
  ]) {
    await a.evaluate((link, value) => link.setAttribute('href', value), href);
    await a.click();
  }
  await expect.poll(() => navigations).toContain('https://github.com/other/FunASR');
  expect(requests).toEqual([]);
});

for (const mode of ['doNotTrack', 'globalPrivacyControl', 'preview']) {
  test('skips outbound requests for ' + mode, async ({ page }) => {
    if (mode !== 'preview') {
      await page.addInitScript(key => Object.defineProperty(navigator, key, {
        value: key === 'doNotTrack' ? '1' : true,
      }), mode);
    }
    const { requests, navigations } = await setup(page, mode === 'preview' ? 'https://preview.funasr.com' : site);
    await page.locator('a').click();
    await expect.poll(() => navigations).toContain('https://github.com/QwenAudio/Qwen-Audio-Jev');
    expect(requests).toEqual([]);
  });
}

test('a failed report does not prevent navigation', async ({ page }) => {
  const { navigations } = await setup(page);
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.route(site + '/favicon.ico?out=jev', route => route.abort());
  const failure = page.waitForEvent('requestfailed', req => req.resourceType() === 'fetch');
  await page.locator('a').click();
  await failure;
  await expect.poll(() => navigations).toContain('https://github.com/QwenAudio/Qwen-Audio-Jev');
  expect(errors).toEqual([]);
});
