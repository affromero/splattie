import { expect, test } from '@playwright/test';

const ASSET_ID = '0123456789ab';

/** Answer for the backend, which does not run in these tests. */
test.beforeEach(async ({ page }) => {
  await page.route('**/track', (route) => route.fulfill({ status: 204 }));
  await page.route(`**/storage/${ASSET_ID}/${ASSET_ID}.splattie`, (route) =>
    route.fulfill({
      path: 'public/demos/objects/o3.splattie',
      headers: { 'access-control-allow-origin': '*' },
    }),
  );
});

test('the page of a finished asset opens it in the editor', async ({ page }) => {
  await page.goto(`/view/${ASSET_ID}`);

  const editor = page.frameLocator('iframe');
  await expect(editor.locator('splattie-widget canvas')).toBeVisible({ timeout: 60_000 });
  await expect(editor.locator('#panel')).toContainText('camera', { timeout: 60_000 });
});
