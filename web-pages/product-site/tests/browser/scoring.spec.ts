import { expect, test } from '@playwright/test';

for (const prefix of ['', 'en/']) {
  test(`Local transcript scoring with aligned IDs (${prefix || 'zh'})`, async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 900 });
    await page.goto(`/${prefix}benchmarks.html#score`);
    const panel = page.locator('#score');
    const result = panel.locator('output');
    const reference = panel.locator('#score-ref');
    const transcript = panel.locator('#score-hyp');
    const calculate = panel.locator('[data-calculate]');
    await expect(result).toContainText(prefix ? 'WER 20.00%' : 'CER 16.67%');
    await panel.locator('[value="word"]').check();
    await reference.fill('A b a');
    await transcript.fill('b c a b');
    await expect(result).toBeEmpty();
    await calculate.click();
    await expect(result).toContainText('WER 100.00%');
    await expect(result).toContainText('S 2 · D 0 · I 1');
    await panel.locator('#score-ids').check();
    await reference.fill('a hello there\nb hello');
    await transcript.fill('a hello there');
    await calculate.click();
    await expect(result).toContainText(prefix ? 'Missing' : '缺少');
    await transcript.fill('a hello there\na hello\nb');
    await calculate.click();
    await expect(result).toContainText(prefix ? 'Duplicate' : '重复');
    await transcript.fill('b\na Hello there');
    await calculate.click();
    await expect(result).toContainText('WER 33.33%');
    await expect(result).toContainText('S 0 · D 1 · I 0');
    await panel.locator('[value="char"]').check();
    await reference.fill('x 你好 🎵');
    await transcript.fill('x 你 好');
    await calculate.click();
    await expect(result).toContainText('CER 33.33%');
    await panel.locator('[data-clear]').click();
    await expect(result).toBeEmpty();
    await expect(reference).toHaveValue('');
    await expect(transcript).toHaveValue('');
    expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(1);
  });
}
