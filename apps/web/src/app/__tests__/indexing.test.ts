import { readFileSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import sitemap from '@/app/sitemap';
import { generateMetadata } from '@/app/view/[id]/layout';

const PUBLIC_DIR = path.resolve(__dirname, '../../../public');

const listed = new Map(sitemap().map(({ url }) => [new URL(url).pathname, url]));
const staticPages = readdirSync(PUBLIC_DIR, { recursive: true, encoding: 'utf8' })
  .filter((file) => file.endsWith('.html'))
  .map((file) => `/${file}`);

function read(page: string) {
  const html = readFileSync(path.join(PUBLIC_DIR, page), 'utf8');
  const document = new DOMParser().parseFromString(html, 'text/html');
  const attribute = (selector: string, name: string) =>
    document.querySelector(selector)?.getAttribute(name) || null;
  return { document, attribute };
}

describe('static pages', () => {
  it.each(staticPages.filter((page) => listed.has(page)))(
    '%s is in the sitemap, says what it is and names its own address',
    (page) => {
      const { document, attribute } = read(page);

      expect(document.title).not.toBe('');
      expect(document.documentElement.lang).not.toBe('');
      expect(attribute('meta[name="description"]', 'content')).not.toBeNull();
      expect(attribute('meta[name="robots"]', 'content')).toBeNull();
      const canonical = attribute('link[rel="canonical"]', 'href');
      expect(canonical).not.toBeNull();
      expect(new URL(canonical!, listed.get(page)).href).toBe(listed.get(page));
    },
  );

  it.each(staticPages.filter((page) => !listed.has(page)))(
    '%s is not in the sitemap and asks to stay out of search results',
    (page) => {
      expect(read(page).attribute('meta[name="robots"]', 'content')).toContain('noindex');
    },
  );
});

it('keeps shared assets out of search results', async () => {
  const metadata = await generateMetadata({ params: Promise.resolve({ id: 'abc123' }) });
  expect(metadata.robots).toMatchObject({ index: false, follow: false });
});

describe('the create page', () => {
  beforeEach(() => vi.resetModules());
  afterEach(() => vi.unstubAllEnvs());

  it.each([
    { build: 'self-hosted', selfHost: 'true', offered: true },
    { build: 'public', selfHost: 'false', offered: false },
  ])('is offered: $offered on the $build build', async ({ selfHost, offered }) => {
    vi.stubEnv('NEXT_PUBLIC_SELF_HOST', selfHost);
    const { default: CreateLayout, metadata } = await import('@/app/create/layout');
    const { default: pages } = await import('@/app/sitemap');

    expect(pages().some(({ url }) => url.endsWith('/create'))).toBe(offered);
    expect(metadata.robots).toMatchObject({ index: offered, follow: offered });
    const open = () => CreateLayout({ children: 'form' });
    if (offered) expect(open()).toBe('form');
    else expect(open).toThrow('404');
  });
});
