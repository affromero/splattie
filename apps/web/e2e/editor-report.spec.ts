import { expect, test, type Page } from '@playwright/test';

/** Open the editor under another host name and return what it sends to splattie.app. Nothing leaves the test. */
async function reportsFrom(page: Page, host: string, baseURL: string): Promise<string[]> {
  const reports: string[] = [];
  await page.route('https://api.splattie.app/**', (route) => {
    reports.push(route.request().url());
    return route.fulfill({ status: 204 });
  });
  await page.route(`https://${host}/**`, async (route) => {
    const { pathname, search } = new URL(route.request().url());
    await route.fulfill({ response: await route.fetch({ url: `${baseURL}${pathname}${search}` }) });
  });

  await page.goto(`https://${host}/editor.html`);
  // The notice stays for five seconds, which leaves time for a late report.
  const notice = page.getByText('your file is never uploaded');
  await expect(notice).toBeVisible();
  await expect(notice).toBeHidden();
  return reports;
}

test('splattie.app counts a visit to its editor', async ({ page, baseURL }) => {
  expect(await reportsFrom(page, 'splattie.app', baseURL!)).toEqual(['https://api.splattie.app/track']);
});

test('a self-hosted copy reports no visit to its editor', async ({ page, baseURL }) => {
  expect(await reportsFrom(page, 'splattie.app.example', baseURL!)).toEqual([]);
});
