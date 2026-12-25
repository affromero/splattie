import { expect, test, type Page } from '@playwright/test';

/** Open the editor under another host name and return the visits it reports. Nothing leaves the test. */
async function reportsFrom(page: Page, host: string, baseURL: string): Promise<string[]> {
  const reports: string[] = [];
  await page.route('**/track', (route) => {
    reports.push(route.request().url());
    return route.fulfill({ status: 204 });
  });
  await page.route(`https://${host}/**`, async (route) => {
    const { pathname, search } = new URL(route.request().url());
    await route.fulfill({ response: await route.fetch({ url: `${baseURL}${pathname}${search}` }) });
  });

  await page.goto(`https://${host}/editor.html`);
  // The notice is written after the report would have been sent.
  await expect(page.getByText('your file is never uploaded')).toBeVisible();
  return reports;
}

test('splattie.app counts a visit to its editor', async ({ page, baseURL }) => {
  const reports = await reportsFrom(page, 'splattie.app', baseURL!);
  await expect.poll(() => reports).toEqual(['https://api.splattie.app/track']);
});

test('a self-hosted copy reports no visit to its editor', async ({ page, baseURL }) => {
  const reports = await reportsFrom(page, 'splats.example', baseURL!);
  await page.waitForLoadState('networkidle');
  expect(reports).toEqual([]);
});
