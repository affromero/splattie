import { expect, test, type Page } from '@playwright/test';

const ASSET_ID = '0123456789ab';
const API = 'http://localhost:8000';

/** Answers for the backend, which does not run in these tests. No other server is asked. */
test.beforeEach(async ({ page }) => {
  await page.route(
    ({ hostname }) => !['localhost', 'cdn.jsdelivr.net'].includes(hostname),
    (route) => route.abort(),
  );
  await page.route(`${API}/track`, (route) => route.fulfill({ status: 204 }));
  await page.route(`${API}/storage/${ASSET_ID}/${ASSET_ID}.splattie`, (route) =>
    route.fulfill({
      path: 'public/demos/objects/o3.splattie',
      headers: { 'access-control-allow-origin': '*' },
    }),
  );
});

function editorIn(page: Page) {
  return page.frameLocator('iframe');
}

test('the page of a finished asset opens it in the editor', async ({ page }) => {
  await page.goto(`/view/${ASSET_ID}`);

  await expect(editorIn(page).locator('splattie-widget canvas')).toBeVisible({ timeout: 60_000 });
  await expect(editorIn(page).locator('#panel')).toContainText('camera', { timeout: 60_000 });
});

test('the page of a finished asset does not claim that the asset is stored nowhere', async ({ page }) => {
  await page.goto(`/view/${ASSET_ID}`);

  await expect(editorIn(page).locator('#editor-home')).toBeVisible();
  // The notice goes away after five seconds, so a check that waits would miss it.
  expect(await editorIn(page).getByText('never uploaded or stored').count()).toBe(0);
});

test('the logo in the editor leads from an asset to the home page', async ({ page }) => {
  await page.goto('/editor.html');
  await page.goto(`/view/${ASSET_ID}`);
  await editorIn(page).getByRole('button', { name: 'Back to Splattie' }).click();

  await expect(page).toHaveURL('/');
});
